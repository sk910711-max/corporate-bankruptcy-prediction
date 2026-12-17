# Four-model classification pipeline. Run after the audit script.
# The held-out test set is not used for threshold or hyperparameter tuning.
suppressPackageStartupMessages({
  library(readr); library(dplyr); library(tidyr); library(caret)
  library(glmnet); library(ranger); library(xgboost); library(pROC)
  library(ggplot2); library(tibble); library(here)
})
set.seed(2026)
root <- here::here()
out_tables <- file.path(root, "results", "tables")
out_figures <- file.path(root, "results", "figures")
model_dir <- file.path(root, "models")
dir.create(out_tables, recursive=TRUE, showWarnings=FALSE)
dir.create(out_figures, recursive=TRUE, showWarnings=FALSE)
dir.create(model_dir, recursive=TRUE, showWarnings=FALSE)

raw <- read_csv(file.path(root, "data", "data.csv"), show_col_types=FALSE)
names(raw) <- trimws(names(raw))
y <- as.integer(raw[["Bankrupt?"]])
stopifnot(all(y %in% c(0L,1L)), sum(y==1L)==220L)
x0 <- raw %>% select(-all_of("Bankrupt?"))
constant_cols <- names(x0)[vapply(x0, function(z) n_distinct(z)<=1L, logical(1))]
duplicate_cols <- names(x0)[duplicated(as.list(x0))]
x <- x0 %>% select(-any_of(unique(c(constant_cols,duplicate_cols))))
stopifnot(all(vapply(x,is.numeric,logical(1))), all(as.matrix(x)>=0,na.rm=TRUE))

# Monotone log transform preserves rows while compressing high magnitudes.
x_log <- as.data.frame(lapply(x,log1p),check.names=FALSE)
names(x_log) <- names(x)
y_factor <- factor(ifelse(y==1L,"Bankrupt","Non-bankrupt"),
                   levels=c("Non-bankrupt","Bankrupt"))
idx <- createDataPartition(y_factor,p=.70,list=FALSE)[,1]
x_train <- x_log[idx,,drop=FALSE]; x_test <- x_log[-idx,,drop=FALSE]
y_train <- y[idx]; y_test <- y[-idx]
y_train_factor <- y_factor[idx]
class_weight_ratio <- sum(y_train==0L)/sum(y_train==1L)

# GLM: ridge-penalised binomial logistic regression, alpha = 0.
pre_glm <- preProcess(x_train,method=c("center","scale"))
xt_glm <- as.matrix(predict(pre_glm,x_train))
xv_glm <- as.matrix(predict(pre_glm,x_test))
folds <- createFolds(y_train_factor,k=5,list=FALSE)
glm_cv <- cv.glmnet(xt_glm,y_train,family="binomial",alpha=0,
  weights=ifelse(y_train==1L,class_weight_ratio,1),foldid=folds,
  type.measure="auc",standardize=FALSE)
p_glm <- as.numeric(predict(glm_cv,xv_glm,s="lambda.1se",type="response"))
saveRDS(glm_cv,file.path(model_dir,"ridge_logistic_glm.rds"))

# Random forest probability model with class weights.
rf_data <- data.frame(Bankrupt=y_train_factor,x_train,check.names=FALSE)
rf <- ranger(dependent.variable.name="Bankrupt",data=rf_data,probability=TRUE,
  num.trees=500,mtry=max(1,floor(sqrt(ncol(x_train)))),min.node.size=3,
  class.weights=c("Non-bankrupt"=1,"Bankrupt"=class_weight_ratio),
  importance="permutation",seed=2026,num.threads=4)
p_rf <- predict(rf,data=x_test)$predictions[,"Bankrupt"]
saveRDS(rf,file.path(model_dir,"random_forest.rds"))

# Gradient boosting: shallow, regularised trees and positive-class weighting.
dtrain <- xgb.DMatrix(as.matrix(x_train),label=y_train)
dtest <- xgb.DMatrix(as.matrix(x_test),label=y_test)
xgb <- xgb.train(params=list(objective="binary:logistic",eval_metric="aucpr",
  max_depth=2,eta=.03,subsample=.8,colsample_bytree=.8,min_child_weight=5,
  lambda=5,scale_pos_weight=class_weight_ratio,seed=2026,nthread=4),
  data=dtrain,nrounds=500,verbose=0)
p_xgb <- as.numeric(predict(xgb,dtest))
xgb.save(xgb,file.path(model_dir,"xgboost_model.json"))

# ANN: inner validation split and scaling learned from the core training data.
if (!requireNamespace("keras3",quietly=TRUE))
  stop("Install and configure keras3 with the TensorFlow backend before the ANN step.")
keras3::use_backend("tensorflow")
ann_idx <- createDataPartition(y_train_factor,p=.80,list=FALSE)[,1]
x_core <- x_train[ann_idx,,drop=FALSE]; x_valid <- x_train[-ann_idx,,drop=FALSE]
y_core <- y_train[ann_idx]; y_valid <- y_train[-ann_idx]
pre_ann <- preProcess(x_core,method=c("center","scale"))
x_core_s <- as.matrix(predict(pre_ann,x_core))
x_valid_s <- as.matrix(predict(pre_ann,x_valid))
x_test_s <- as.matrix(predict(pre_ann,x_test))
keras3::set_random_seed(2026)
ann <- keras3::keras_model_sequential(input_shape=c(ncol(x_core_s))) |>
  keras3::layer_dense(units=32,activation="relu",
    kernel_regularizer=keras3::regularizer_l2(.001)) |>
  keras3::layer_dropout(rate=.25) |>
  keras3::layer_dense(units=16,activation="relu",
    kernel_regularizer=keras3::regularizer_l2(.001)) |>
  keras3::layer_dropout(rate=.15) |>
  keras3::layer_dense(units=1,activation="sigmoid")
ann |> keras3::compile(
  optimizer=keras3::optimizer_adam(learning_rate=.001),
  loss="binary_crossentropy",
  metrics=list(keras3::metric_auc(name="auc"))
)
ann_history <- ann |> keras3::fit(
  x=x_core_s,y=y_core,validation_data=list(x_valid_s,y_valid),
  epochs=150,batch_size=128,verbose=0,
  class_weight=list("0"=1,"1"=class_weight_ratio),
  callbacks=list(keras3::callback_early_stopping(
    monitor="val_loss",patience=15,restore_best_weights=TRUE))
)
p_ann <- as.numeric(ann |> predict(x_test_s,verbose=0))
keras3::save_model(ann,file.path(model_dir,"deep_neural_network.keras"))

prob <- list("Ridge logistic GLM"=p_glm,"Random forest"=p_rf,
             "XGBoost"=p_xgb,"Deep neural network"=p_ann)
average_precision <- function(actual,probability) {
  thresholds <- sort(unique(probability),decreasing=TRUE)
  precision <- recall <- numeric(length(thresholds))
  for(i in seq_along(thresholds)) {
    take <- probability>=thresholds[i]
    tp <- sum(actual[take]==1L); fp <- sum(actual[take]==0L)
    precision[i] <- if(tp+fp==0) 1 else tp/(tp+fp)
    recall[i] <- tp/sum(actual==1L)
  }
  sum(diff(c(0,recall))*precision)
}
metrics <- bind_rows(lapply(names(prob),function(nm) {
  p <- prob[[nm]]; pred <- as.integer(p>=.50)
  tp <- sum(pred==1L & y_test==1L); tn <- sum(pred==0L & y_test==0L)
  fp <- sum(pred==1L & y_test==0L); fn <- sum(pred==0L & y_test==1L)
  precision <- if(tp+fp==0) 0 else tp/(tp+fp)
  recall <- if(tp+fn==0) 0 else tp/(tp+fn)
  specificity <- if(tn+fp==0) 0 else tn/(tn+fp)
  roc_value <- as.numeric(pROC::auc(pROC::roc(y_test,p,levels=c(0,1),
                                             direction="<",quiet=TRUE)))
  tibble(Model=nm,Accuracy=(tp+tn)/length(y_test),Precision=precision,
    Recall=recall,F1=if(precision+recall==0) 0 else
      2*precision*recall/(precision+recall),
    Balanced_accuracy=(recall+specificity)/2,ROC_AUC=roc_value,
    PR_AUC_average_precision=average_precision(y_test,p),
    Brier=mean((p-y_test)^2),TN=tn,FP=fp,FN=fn,TP=tp,Threshold=.50)
}))
write_csv(metrics,file.path(out_tables,"model_metrics_R.csv"))
prediction_table <- tibble(Actual=y_test)
for(nm in names(prob)) prediction_table[[nm]] <- prob[[nm]]
write_csv(prediction_table,file.path(out_tables,"test_probabilities_R.csv"))

# ROC curves.
roc_data <- bind_rows(lapply(names(prob),function(nm) {
  z <- pROC::roc(y_test,prob[[nm]],levels=c(0,1),direction="<",quiet=TRUE)
  tibble(Model=nm,FPR=1-as.numeric(z$specificities),
         TPR=as.numeric(z$sensitivities))
}))
roc_plot <- ggplot(roc_data,aes(FPR,TPR,colour=Model))+
  geom_line(linewidth=.8)+geom_abline(linetype="dashed",colour="grey60")+
  coord_equal()+labs(title="ROC curves on held-out test data",
    x="False positive rate",y="True positive rate")+
  theme_minimal(base_size=10)+theme(legend.position="bottom")
ggsave(file.path(out_figures,"roc_curves_R.png"),roc_plot,width=8.5,height=5.5,dpi=220)

# Precision-recall curves.
pr_data <- bind_rows(lapply(names(prob),function(nm) {
  p <- prob[[nm]]; th <- sort(unique(p),decreasing=TRUE)
  bind_rows(lapply(th,function(t) {
    take <- p>=t; tp <- sum(y_test[take]==1L); fp <- sum(y_test[take]==0L)
    tibble(Recall=tp/sum(y_test==1L),
           Precision=if(tp+fp==0) 1 else tp/(tp+fp))
  })) %>% mutate(Model=nm)
}))
pr_plot <- ggplot(pr_data,aes(Recall,Precision,colour=Model))+
  geom_line(linewidth=.8)+geom_hline(yintercept=mean(y_test==1L),
    linetype="dashed",colour="grey60")+
  coord_cartesian(xlim=c(0,1),ylim=c(0,1))+
  labs(title="Precision-recall curves on held-out test data",
    subtitle="Dashed line = test-set prevalence",x="Recall",y="Precision")+
  theme_minimal(base_size=10)+theme(legend.position="bottom")
ggsave(file.path(out_figures,"precision_recall_curves_R.png"),pr_plot,
       width=8.5,height=5.5,dpi=220)

# Threshold-metric comparison.
metric_long <- metrics %>% select(Model,Precision,Recall,F1,Balanced_accuracy) %>%
  pivot_longer(-Model,names_to="Metric",values_to="Score")
metric_plot <- ggplot(metric_long,aes(Model,Score,fill=Metric))+
  geom_col(position=position_dodge(.78),width=.7)+coord_cartesian(ylim=c(0,1))+
  labs(title="Classifier comparison at threshold 0.50",x=NULL,y="Score")+
  theme_minimal(base_size=10)+
  theme(axis.text.x=element_text(angle=12,hjust=1))
ggsave(file.path(out_figures,"metric_comparison_R.png"),metric_plot,
       width=9,height=5,dpi=220)

# Confusion matrices and reproducibility details.
confusions <- bind_rows(lapply(names(prob),function(nm) {
  pred <- ifelse(prob[[nm]]>=.50,"Bankrupt","Non-bankrupt")
  tibble(Model=nm,Actual=ifelse(y_test==1L,"Bankrupt","Non-bankrupt"),
         Predicted=pred)
})) %>% count(Model,Actual,Predicted,name="Count")
write_csv(confusions,file.path(out_tables,"confusion_matrices_R.csv"))
capture.output(sessionInfo(),file=file.path(root,"results","R_sessionInfo.txt"))
message("Model training complete. Review the R-generated outputs before interpreting results.")
