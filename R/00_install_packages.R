# Install packages required by the project.
cran_packages <- c(
  "readr", "dplyr", "tidyr", "stringr", "ggplot2", "caret",
  "glmnet", "ranger", "xgboost", "pROC", "here", "tibble",
  "scales", "keras3", "reticulate"
)
missing <- cran_packages[!vapply(cran_packages, requireNamespace, logical(1), quietly = TRUE)]
if (length(missing)) install.packages(missing, repos = "https://cloud.r-project.org")

# Configure the TensorFlow backend once, if required:
# keras3::install_keras(backend = "tensorflow")
message("Package setup complete. Configure Keras 3 / TensorFlow before the ANN run.")
