#!/usr/bin/env Rscript

suppressPackageStartupMessages({
  library(logistf)
  library(pROC)
})

args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 3L) stop("Usage: fit_clinical_firth.R patient_split.csv clinical_features_source.csv output_dir")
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

clinical_cols <- setdiff(names(src), c("ID", "label", "group"))
data <- cbind(split, src[idx, clinical_cols, drop = FALSE])
support <- data[data$set == "support", ]
query <- data[data$set == "query", ]

screening_spec <- list(
  list("age_implantation", "Age at implantation (year)", "continuous", "Objective candidate"),
  list("age_explantation", "Age at explantation (year)", "continuous", "Objective candidate"),
  list("meld", "MELD score at retransplantation", "continuous", "Objective candidate"),
  list("creatinine", "Creatinine at retransplantation (mg/dL)", "continuous", "Excluded (MELD component)"),
  list("gfr", "GFR at retransplantation (mL/min/1.73 m2)", "continuous", "Excluded (collinear with creatinine/MELD)"),
  list("tbil", "Total bilirubin at retransplantation (mg/dL)", "continuous", "Excluded (MELD component)"),
  list("inr", "INR at retransplantation", "continuous", "Excluded (MELD component)"),
  list("sex_male", "Sex (male vs female)", "binary", "Objective candidate"),
  list("etiology", "Primary liver disease etiology (6 categories)", "factor", "Objective candidate"),
  list("hcc", "Hepatocellular carcinoma (yes vs no)", "binary", "Objective candidate"),
  list("diabetes", "Diabetes mellitus (yes vs no)", "binary", "Objective candidate"),
  list("cad", "Coronary artery disease (yes vs no)", "binary", "Objective candidate"),
  list("icu_28d", "ICU admission within 28 days (yes vs no)", "binary", "Objective candidate"),
  list("dialysis_28d", "Dialysis within 28 days (yes vs no)", "binary", "Objective candidate"),
  list("bda", "Bilioenteric anastomosis (yes vs no)", "binary", "Objective candidate"),
  list("biliary_pathology", "Biliary tract pathology (yes vs no)", "binary", "Objective candidate"),
  list("bile_leak", "Bile leak (yes vs no)", "binary", "Objective candidate"),
  list("foreign_material", "Foreign material in bile duct (yes vs no)", "binary", "Objective candidate"),
  list("biliary_intervention_type", "Type of biliary intervention (4 categories)", "factor", "Objective candidate"),
  list("cmv", "CMV infection (yes vs no)", "binary", "Objective candidate"),
  list("ppi", "PPI after liver transplantation (yes vs no)", "binary", "Objective candidate"),
  list("mmf_3m", "MMF use within 3 months (yes vs no)", "binary", "Objective candidate")
)

fit_model <- function(vars, df = support) {
  fit <- logistf(reformulate(vars, response = "label"), data = df, pl = TRUE)
  if (any(!is.finite(fit$conv)) || any(abs(fit$conv) >= 1e-5)) stop("Firth model did not converge")
  fit
}

univariable <- do.call(rbind, lapply(screening_spec, function(item) {
  col <- item[[1]]; label_text <- item[[2]]; kind <- item[[3]]; role <- item[[4]]
  eligible <- !grepl("^Excluded", role)
  if (kind == "factor") {
    df_t <- data.frame(label = support$label, x = factor(support[[col]]))
    df_t <- df_t[!is.na(df_t$x), ]
    f <- logistf(label ~ x, data = df_t, pl = TRUE)
    f0 <- logistf(label ~ 1, data = df_t, pl = TRUE)
    lrt <- 2 * (f$loglik["full"] - f0$loglik["full"])
    pv <- pchisq(max(0, lrt), df = length(coef(f)) - 1L, lower.tail = FALSE)
    selected <- eligible && (pv < 0.05)
    status <- if (selected) "Selected (P < 0.05)" else role
    data.frame(Term = col, Feature = label_text, N = nrow(df_t), Beta = NA_real_, SE = NA_real_,
               OR = NA_real_, OR_L95 = NA_real_, OR_U95 = NA_real_, P = pv,
               Eligible = eligible, Selected = selected, Status = status, stringsAsFactors = FALSE)
  } else {
    df_t <- data.frame(label = support$label, x = as.numeric(support[[col]]))
    df_t <- df_t[!is.na(df_t$x), ]
    f <- logistf(label ~ x, data = df_t, pl = TRUE)
    b <- unname(coef(f)[[2]])
    se <- sqrt(diag(vcov(f)))[[2]]
    selected <- eligible && (f$prob[[2]] < 0.05)
    status <- if (selected) "Selected (P < 0.05)" else role
    data.frame(Term = col, Feature = label_text, N = nrow(df_t), Beta = b, SE = se,
               OR = exp(b), OR_L95 = exp(f$ci.lower[[2]]), OR_U95 = exp(f$ci.upper[[2]]),
               P = f$prob[[2]], Eligible = eligible, Selected = selected,
               Status = status, stringsAsFactors = FALSE)
  }
}))

selected_terms <- univariable$Term[univariable$Selected]
stopifnot(length(selected_terms) >= 1L)
fit <- fit_model(selected_terms, support)

coef_rows <- do.call(rbind, lapply(names(coef(fit)), function(term) {
  i <- match(term, names(coef(fit)))
  b <- unname(coef(fit)[i])
  se <- sqrt(diag(vcov(fit)))[[i]]
  data.frame(Term = term,
             Feature = if (term == "(Intercept)") "Intercept" else univariable$Feature[match(term, univariable$Term)],
             Beta = b, SE = se, Z = b / se, P = fit$prob[[i]],
             OR = exp(b), OR_L95 = exp(fit$ci.lower[[i]]), OR_U95 = exp(fit$ci.upper[[i]]),
             row.names = NULL, stringsAsFactors = FALSE)
}))

predict_rows <- function(df, grp) {
  data.frame(Family = "Clinical", Model = "Clinical_Firth", Group = grp,
             df[c("case_id", "patient_group", "label")],
             score = as.numeric(predict(fit, newdata = df, type = "response")),
             row.names = NULL, stringsAsFactors = FALSE)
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
write.csv(univariable, file.path(out, "Clinical_Firth_univariable.csv"), row.names = FALSE)
write.csv(coef_rows, file.path(out, "Clinical_Firth_coefficients.csv"), row.names = FALSE)
write.csv(predictions, file.path(out, "Clinical_Firth_predictions.csv"), row.names = FALSE)
write.csv(th, file.path(out, "Support_Youden_candidates.csv"), row.names = FALSE)
write.csv(performance, file.path(out, "Clinical_Firth_performance_youden.csv"), row.names = FALSE)
saveRDS(fit, file.path(out, "Clinical_Firth_model.rds"))
print(performance[, c("Group", "Threshold", "AUC", "AUC_L95", "AUC_U95", "MCC", "ACC")], row.names = FALSE)
