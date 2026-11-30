# MS&E226 Part 2: Questions 3a and 3b
# Run from the repository root. Base R only.

dev_path <- "data/clean_data/eda_training.csv"
raw_path <- "data/calenviroscreen.csv"
output_folder <- "data/part2"

stopifnot(file.exists(dev_path), file.exists(raw_path))

dev <- read.csv(
  dev_path,
  colClasses = c(census_tract = "character"),
  na.strings = c("", "NA", "N/A")
)

raw <- read.csv(
  raw_path,
  colClasses = c(census_tract = "character"),
  na.strings = c("", "NA", "N/A")
)

tract_id <- function(x) {
  sub("\\.0+$", "", trimws(x))
}

dev_ids <- tract_id(dev$census_tract)
raw_ids <- tract_id(raw$census_tract)

stopifnot(
  nrow(dev) == 6428L,
  nrow(raw) == 8035L,
  !anyNA(dev_ids),
  !anyNA(raw_ids),
  !anyDuplicated(dev_ids),
  !anyDuplicated(raw_ids)
)

idx <- match(dev_ids, raw_ids)
stopifnot(!anyNA(idx))

predictors <- c(
  "poverty",
  "unemployment",
  "linguistic_isolation",
  "ozone",
  "pm2_5"
)

variables <- c("asthma", predictors)

region_for_county <- function(county) {
  groups <- list(
    "Bay Area" = c(
      "Alameda", "Contra Costa", "Marin", "Napa",
      "San Francisco", "San Mateo", "Santa Clara",
      "Solano", "Sonoma"
    ),
    "San Joaquin Valley" = c(
      "San Joaquin", "Stanislaus", "Merced", "Madera",
      "Fresno", "Kings", "Tulare", "Kern"
    ),
    "SoCal" = c(
      "Imperial", "Los Angeles", "Orange", "Riverside",
      "San Bernardino", "San Diego", "San Luis Obispo",
      "Santa Barbara", "Ventura"
    )
  )

  region <- rep("Other", length(county))
  for (group in names(groups)) {
    region[county %in% groups[[group]]] <- group
  }
  region
}

region_levels <- c(
  "Bay Area", "Other", "San Joaquin Valley", "SoCal"
)

# Rebuild from raw values so previous imputation is not inherited.
development <- raw[idx, variables, drop = FALSE]
development$region <- factor(
  region_for_county(raw$california_county[idx]),
  levels = region_levels
)

# Confirm the region mapping matches the saved development export.
stopifnot(
  !anyNA(dev$region),
  all(as.character(development$region) == as.character(dev$region))
)

holdout_idx <- !(raw_ids %in% dev_ids)
stopifnot(sum(holdout_idx) == 1607L)

holdout <- raw[holdout_idx, variables, drop = FALSE]
holdout$region <- factor(
  region_for_county(raw$california_county[holdout_idx]),
  levels = region_levels
)

# Do not impute outcomes.
development <- development[
  !is.na(development$asthma), , drop = FALSE
]
holdout <- holdout[
  !is.na(holdout$asthma), , drop = FALSE
]

stopifnot(
  all(vapply(development[variables], is.numeric, logical(1))),
  all(vapply(holdout[variables], is.numeric, logical(1))),
  !anyNA(development$region),
  !anyNA(holdout$region)
)

# Fit medians ONCE using development predictors only.
development_medians <- vapply(
  development[predictors],
  median,
  numeric(1),
  na.rm = TRUE
)

stopifnot(all(is.finite(development_medians)))

imputation_summary <- data.frame(
  predictor = predictors,
  development_median = unname(development_medians),
  development_n_imputed = colSums(is.na(development[predictors])),
  holdout_n_imputed = colSums(is.na(holdout[predictors])),
  row.names = NULL
)

apply_medians <- function(data, medians) {
  for (column in names(medians)) {
    missing <- is.na(data[[column]])
    data[[column]][missing] <- medians[[column]]
  }
  data
}

development <- apply_medians(development, development_medians)
holdout <- apply_medians(holdout, development_medians)

stopifnot(
  all(is.finite(as.matrix(development[variables]))),
  all(is.finite(as.matrix(holdout[variables])))
)

# Keep the same regression specification in both samples.
spec <- asthma ~ poverty + unemployment +
  linguistic_isolation + ozone + pm2_5 + region

fit <- lm(spec, data = development, na.action = na.fail)
fit_holdout <- lm(spec, data = holdout, na.action = na.fail)

alpha <- 0.05

coefficient_table <- function(model) {
  coefs <- coef(summary(model))
  ci <- confint(model, level = 0.95)

  data.frame(
    term = rownames(coefs),
    estimate = coefs[, "Estimate"],
    ci_lower = ci[, 1],
    ci_upper = ci[, 2],
    p_value = coefs[, "Pr(>|t|)"],
    significant_at_5_pct = coefs[, "Pr(>|t|)"] < alpha,
    row.names = NULL
  )
}

results <- coefficient_table(fit)
holdout_results <- coefficient_table(fit_holdout)

holdout_results <- holdout_results[
  match(results$term, holdout_results$term), ,
  drop = FALSE
]

stopifnot(identical(results$term, holdout_results$term))

comparison <- data.frame(
  term = results$term,
  development_estimate = results$estimate,
  development_ci_lower = results$ci_lower,
  development_ci_upper = results$ci_upper,
  development_p_value = results$p_value,
  development_significant = results$significant_at_5_pct,
  holdout_estimate = holdout_results$estimate,
  holdout_ci_lower = holdout_results$ci_lower,
  holdout_ci_upper = holdout_results$ci_upper,
  holdout_p_value = holdout_results$p_value,
  holdout_significant = holdout_results$significant_at_5_pct
)

cat("\nDevelopment medians and imputation counts:\n")
print(imputation_summary, row.names = FALSE)

cat("\nDevelopment tracts used:", nobs(fit), "\n")
print(results, digits = 4, row.names = FALSE)

cat("\nHoldout tracts used:", nobs(fit_holdout), "\n")
print(comparison, digits = 4, row.names = FALSE)

dir.create(
  output_folder,
  recursive = TRUE,
  showWarnings = FALSE
)

write.csv(
  results,
  file.path(output_folder, "inference_development_imputed.csv"),
  row.names = FALSE
)

write.csv(
  comparison,
  file.path(
    output_folder,
    "inference_development_vs_holdout_imputed.csv"
  ),
  row.names = FALSE
)

write.csv(
  imputation_summary,
  file.path(output_folder, "inference_imputation_summary.csv"),
  row.names = FALSE
)

saveRDS(
  list(
    formula = spec,
    development_medians = development_medians,
    region_levels = region_levels,
    development_model = fit,
    holdout_model = fit_holdout
  ),
  file.path(output_folder, "inference_models_imputed.rds")
)

capture.output(
  sessionInfo(),
  file = file.path(output_folder, "inference_session_info.txt")
)

cat(
  "\nOutputs saved in:\n",
  normalizePath(output_folder),
  "\n"
)
