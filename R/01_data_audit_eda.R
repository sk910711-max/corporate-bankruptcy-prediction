# Audit the raw CSV and create descriptive tables and plots.
suppressPackageStartupMessages({
  library(readr); library(dplyr); library(tidyr); library(stringr)
  library(ggplot2); library(tibble); library(here)
})
set.seed(2026)
root <- here::here()
out_tables <- file.path(root, "results", "tables")
out_figures <- file.path(root, "results", "figures")
dir.create(out_tables, recursive = TRUE, showWarnings = FALSE)
dir.create(out_figures, recursive = TRUE, showWarnings = FALSE)

data_path <- file.path(root, "data", "data.csv")
if (!file.exists(data_path)) stop("Place the UCI data.csv file in data/data.csv before running.")
raw <- read_csv(data_path, show_col_types = FALSE)
names(raw) <- str_trim(names(raw))
target <- "Bankrupt?"
stopifnot(target %in% names(raw), nrow(raw) == 6819L, ncol(raw) == 96L)
y <- as.integer(raw[[target]])
stopifnot(all(y %in% c(0L, 1L)), sum(y == 1L) == 220L)

x <- raw %>% select(-all_of(target))
constant_cols <- names(x)[vapply(x, function(z) n_distinct(z) <= 1L, logical(1))]
duplicate_cols <- names(x)[duplicated(as.list(x))]
drop_cols <- unique(c(constant_cols, duplicate_cols))
x_clean <- x %>% select(-any_of(drop_cols))

profile <- tibble(
  Item = c("Observations", "Columns including target", "Predictor count",
           "Missing cells", "Duplicate rows", "Constant predictors",
           "Duplicate predictor copies", "Predictors retained",
           "Predictors with one or more values > 1,000"),
  Value = c(nrow(raw), ncol(raw), ncol(raw)-1L, sum(is.na(raw)),
            sum(duplicated(raw)), length(constant_cols), length(duplicate_cols),
            ncol(x_clean), sum(vapply(x, function(z) any(z > 1000, na.rm=TRUE), logical(1))))
)
write_csv(profile, file.path(out_tables, "data_audit_profile.csv"))
class_counts <- tibble(Class = factor(y, levels=c(0,1),
  labels=c("Non-bankrupt","Bankrupt"))) %>%
  count(Class, name="Count") %>% mutate(Percent=100*Count/sum(Count))
write_csv(class_counts, file.path(out_tables, "class_distribution.csv"))
writeLines(c(
  paste("Constant predictors:", paste(constant_cols, collapse="; ")),
  paste("Duplicate predictor copies removed:", paste(duplicate_cols, collapse="; ")),
  paste("Retained predictor count:", ncol(x_clean))
), file.path(out_tables, "structural_feature_removals.txt"))

high_values <- tibble(
  Feature=names(x),
  Count_over_1000=vapply(x, function(z) sum(z > 1000, na.rm=TRUE), numeric(1)),
  Maximum=vapply(x, function(z) max(z, na.rm=TRUE), numeric(1))
) %>% filter(Count_over_1000 > 0) %>% arrange(desc(Count_over_1000))
write_csv(high_values, file.path(out_tables, "large_value_screening.csv"))

class_plot <- ggplot(class_counts, aes(Class, Count, fill=Class)) +
  geom_col(width=.65, show.legend=FALSE) +
  geom_text(aes(label=sprintf("%s (%.2f%%)", scales::comma(Count), Percent)),
            vjust=-.5, size=4) +
  scale_fill_manual(values=c("Non-bankrupt"="#236B8E","Bankrupt"="#D97757")) +
  labs(title="Bankruptcy class distribution", x=NULL, y="Number of observations") +
  theme_minimal(base_size=12)
ggsave(file.path(out_figures, "class_distribution_R.png"), class_plot,
       width=7.5, height=4.5, dpi=220)

spearman <- vapply(x_clean, function(z)
  suppressWarnings(cor(z, y, method="spearman", use="complete.obs")), numeric(1))
assoc <- tibble(Feature=names(spearman), Spearman_rho=as.numeric(spearman)) %>%
  filter(is.finite(Spearman_rho)) %>% arrange(desc(abs(Spearman_rho)))
write_csv(assoc, file.path(out_tables, "spearman_target_associations.csv"))
assoc_plot <- assoc %>% slice_max(order_by=abs(Spearman_rho), n=12) %>%
  mutate(Feature=factor(Feature, levels=Feature[order(abs(Spearman_rho))])) %>%
  ggplot(aes(abs(Spearman_rho), Feature)) + geom_col(fill="#236B8E") +
  labs(title="Strongest univariate rank associations", x="Absolute Spearman correlation", y=NULL) +
  theme_minimal(base_size=10)
ggsave(file.path(out_figures, "target_association_R.png"), assoc_plot,
       width=8.2, height=5, dpi=220)

# A Spearman predictor correlation heatmap is descriptive, not feature selection.
cor_mat <- cor(x_clean, method="spearman", use="pairwise.complete.obs")
cor_long <- as.data.frame(as.table(cor_mat)) %>%
  rename(Feature_1=Var1, Feature_2=Var2, Correlation=Freq)
cor_plot <- ggplot(cor_long, aes(Feature_1, Feature_2, fill=Correlation)) +
  geom_tile() + scale_fill_gradient2(low="#B94A48", mid="white", high="#236B8E",
                                    midpoint=0, limits=c(-1,1)) +
  labs(title="Spearman predictor correlation heatmap", x=NULL, y=NULL, fill="rho") +
  theme_minimal(base_size=6) +
  theme(axis.text=element_blank(), axis.ticks=element_blank(), panel.grid=element_blank())
ggsave(file.path(out_figures, "correlation_heatmap_R.png"), cor_plot,
       width=10, height=9, dpi=180)
message("Audit and EDA outputs written to results/.")
