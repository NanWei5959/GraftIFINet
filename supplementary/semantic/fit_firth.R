#!/usr/bin/env Rscript

suppressPackageStartupMessages({
  library(logistf)
  library(pROC)
})

args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 3L) stop("Usage: fit_firth.R patient_split.csv semantic_features_source.csv output_dir")
split_csv <- args[[1]]
source_csv <- args[[2]]
out <- args[[3]]

split <- read.csv(split_csv, colClasses = c(case_id = "character"))
src <- read.csv(source_csv, check.names = FALSE, colClasses = c(ID = "character"))
src$ID <- sub("\\.0$", "", trimws(src$ID))
stopifnot(!anyDuplicated(split$case_id), !anyDuplicated(src$ID), setequal(split$case_id, src$ID))
stopifnot(!anyNA(split[, c("case_id", "patient_group", "label", "set")]),
          setequal(split$set, c("support", "query")), all(split$label %in% 0:1),
          !anyDuplicated(unique(split[, c("patient_group", "set")])$patient_group))
idx <- match(split$case_id, src$ID)
stopifnot(all(split$label == src$label[idx]))

features <- c("Cholestasis", "Hepatic artery patency", "Portal/hepatic vein patency",
              "Focal liver lesion", "Hepatic abscess", "Wedge shaped hypodensity")
old_venous <- "Portal or hepatic vein thrombosis"
src[[old_venous]] <- 1L - src[[old_venous]]
names(src)[names(src) == old_venous] <- features[[3]]
terms <- c("cholestasis", "hepatic_artery_patency", "venous_patency",
           "focal_liver_lesion", "hepatic_abscess", "wedge_shaped_hypodensity")
values <- src[idx, features]
names(values) <- terms
data <- cbind(split, values)
support <- data[data$set == "support", ]
query <- data[data$set == "query", ]

fit_model <- function(vars) {
  fit <- logistf(reformulate(vars, response = "label"), data = support, pl = TRUE)
  if (any(!is.finite(fit$conv)) || any(abs(fit$conv) >= 1e-5)) stop("Firth model did not converge")
  fit
}

extract_coef <- function(fit, term) {
  i <- match(term, names(coef(fit)))
  j <- match(term, terms)
  is_int <- term == "(Intercept)"
  is_vasc <- !is_int && j %in% c(2L, 3L)
  b <- unname(coef(fit)[i])
  se <- sqrt(diag(vcov(fit)))[[i]]
  data.frame(Term = term, Feature = if (is_int) "Intercept" else features[[j]],
             Reference = if (is_int) NA else if (is_vasc) "Non-patent" else "No",
             Comparison = if (is_int) NA else if (is_vasc) "Patent" else "Yes",
             Beta = b, SE = se, Z = b / se, P = fit$prob[[i]], OR = exp(b),
             OR_L95 = exp(fit$ci.lower[[i]]), OR_U95 = exp(fit$ci.upper[[i]]), row.names = NULL)
}

univariable <- do.call(rbind, lapply(terms, function(t) extract_coef(fit_model(t), t)))
univariable$Selected <- univariable$P < 0.05
fit <- fit_model(univariable$Term[univariable$Selected])
multivariable <- do.call(rbind, lapply(names(coef(fit)), function(t) extract_coef(fit, t)))

predict_rows <- function(df, grp) {
  data.frame(Family = "Semantic", Model = "Semantic_Firth", Group = grp,
             df[c("case_id", "patient_group", "label")],
             score = as.numeric(predict(fit, newdata = df, type = "response")), row.names = NULL)
}
support_pred <- predict_rows(support, "Training/Support")
query_pred <- predict_rows(query, "Test/Query")

cands <- sort(unique(support_pred$score), decreasing = TRUE)
pos <- support_pred$label == 1L
th <- data.frame(
  Threshold = cands,
  Sensitivity = vapply(cands, function(t) mean(support_pred$score[pos] >= t), numeric(1)),
  Specificity = vapply(cands, function(t) mean(support_pred$score[!pos] < t), numeric(1))
)
th$Youden_J <- th$Sensitivity + th$Specificity - 1
best <- which(th$Youden_J >= max(th$Youden_J) - 1e-12)[[1]]
th$Selected <- seq_along(cands) == best
cutoff <- th$Threshold[[best]]

calc_metrics <- function(y, s) {
  p <- s >= cutoff
  tn <- sum(!p & y == 0L); fp <- sum(p & y == 0L)
  fn <- sum(!p & y == 1L); tp <- sum(p & y == 1L)
  ratio <- function(a, b) if (b) a / b else NA_real_
  den <- sqrt(as.numeric(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
  c(AUC = as.numeric(pROC::auc(y, s, quiet = TRUE, direction = "<")),
    MCC = if (den) (tp * tn - fp * fn) / den else 0,
    ACC = (tp + tn) / length(y), Sensitivity = ratio(tp, tp + fn),
    Specificity = ratio(tn, tn + fp), PPV = ratio(tp, tp + fp),
    NPV = ratio(tn, tn + fn), F1 = ratio(2 * tp, 2 * tp + fp + fn),
    Brier = mean((s - y)^2), TN = tn, FP = fp, FN = fn, TP = tp)
}

summarize_cohort <- function(pred) {
  pts <- split(seq_len(nrow(pred)), pred$patient_group)
  lbl <- vapply(pts, function(ix) as.integer(pred$label[ix[[1]]]), integer(1))
  strata <- split(seq_along(pts), lbl)
  point <- calc_metrics(pred$label, pred$score)
  boot <- replicate(1000L, {
    draw <- unlist(lapply(strata, function(g) g[sample.int(length(g), replace = TRUE)]))
    ix <- unlist(pts[draw], use.names = FALSE)
    calc_metrics(pred$label[ix], pred$score[ix])
  })
  row <- data.frame(Group = pred$Group[[1]], N_records = nrow(pred), N_patients = length(pts),
                    Threshold = cutoff, as.list(point), check.names = FALSE)
  for (m in names(point)[seq_len(8L)]) {
    q <- quantile(boot[m, ], c(0.025, 0.975), na.rm = TRUE, names = FALSE)
    row[[paste0(m, "_L95")]] <- q[[1]]
    row[[paste0(m, "_U95")]] <- q[[2]]
  }
  row
}

set.seed(20260606L)
performance <- rbind(summarize_cohort(support_pred), summarize_cohort(query_pred))
predictions <- rbind(support_pred, query_pred)
predictions$threshold <- cutoff
predictions$prediction <- as.integer(predictions$score >= cutoff)

dir.create(out, recursive = TRUE, showWarnings = FALSE)
write.csv(univariable, file.path(out, "Firth_univariable.csv"), row.names = FALSE)
write.csv(multivariable, file.path(out, "Firth_multivariable.csv"), row.names = FALSE)
write.csv(predictions, file.path(out, "Firth_predictions.csv"), row.names = FALSE)
write.csv(th, file.path(out, "Support_Youden_candidates.csv"), row.names = FALSE)
write.csv(performance, file.path(out, "Firth_performance_youden.csv"), row.names = FALSE)
saveRDS(fit, file.path(out, "Firth_model.rds"))

fig_dir <- file.path(out, "forest_source_data")
dir.create(fig_dir, recursive = TRUE, showWarnings = FALSE)
rename_ci <- function(d) { names(d)[names(d) == "OR_L95"] <- "CI_lower"; names(d)[names(d) == "OR_U95"] <- "CI_upper"; d }
write.csv(rename_ci(univariable), file.path(fig_dir, "univariable.csv"), row.names = FALSE)
write.csv(rename_ci(multivariable), file.path(fig_dir, "multivariable.csv"), row.names = FALSE)
train_raw <- src[idx, , drop = FALSE]
train_raw$Group <- ifelse(split$set == "support", "Training cohort", "Test cohort")
train_raw <- train_raw[train_raw$Group == "Training cohort", setdiff(names(train_raw), "group"), drop = FALSE]
write.csv(train_raw, file.path(fig_dir, "training_semantic_features.csv"), row.names = FALSE)
print(performance[, c("Group", "Threshold", "AUC", "AUC_L95", "AUC_U95", "MCC", "ACC")], row.names = FALSE)
