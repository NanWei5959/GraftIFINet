#!/usr/bin/env Rscript

suppressPackageStartupMessages(library(pROC))
args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 1L) stop("Usage: evaluate_models.R evaluation_dir")
d <- read.csv(file.path(args[[1L]], "Main_model_predictions.csv"), colClasses = c(case_id = "character"))
comparators <- c("Clinical Firth", "Semantic Firth", "Radiomics Random Forest")
anchor <- "DL MIL16 ResNet34"
out <- lapply(c("Training cohort", "Test cohort"), function(g) {
  da <- d[d$Group == g & d$Model == anchor, ]
  da <- da[order(da$case_id), ]
  ra <- roc(da$label, da$Score, levels = c(0, 1), direction = "<", quiet = TRUE)
  res <- do.call(rbind, lapply(comparators, function(comp) {
    dc <- d[d$Group == g & d$Model == comp, ]
    dc <- dc[order(dc$case_id), ]
    stopifnot(all(da$case_id == dc$case_id))
    rc <- roc(dc$label, dc$Score, levels = c(0, 1), direction = "<", quiet = TRUE)
    tst <- roc.test(rc, ra, paired = TRUE, method = "delong")
    data.frame(Group = g, Reference = comp, New = anchor, N = nrow(da),
               AUC_Reference = as.numeric(rc$auc), AUC_New = as.numeric(ra$auc),
               Difference = as.numeric(ra$auc - rc$auc), P = tst$p.value)
  }))
  res$P_Holm <- p.adjust(res$P, method = "holm")
  res
})
write.csv(do.call(rbind, out), file.path(args[[1L]], "DeLong_comparisons.csv"), row.names = FALSE)
