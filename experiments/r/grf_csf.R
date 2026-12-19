# Reference analysis with grf::causal_survival_forest (RMST target): ONE forest with out-of-bag
# (OOB) CATE predictions (not the paper's repeated cross-validation), quartile calibration with the forest's doubly robust scores, RATE (AUTOC)
# with OOB predictions as priorities, best linear projection.
# Usage: Rscript grf_csf.R in.csv out_prefix horizon seed num_trees
suppressPackageStartupMessages(library(grf))
a <- commandArgs(trailingOnly = TRUE)
d <- read.csv(a[1]); prefix <- a[2]; horizon <- as.numeric(a[3]); seed <- as.integer(a[4])
ntrees <- as.integer(a[5])
X <- as.matrix(d[, !(names(d) %in% c("treat", "time", "event"))])
csf <- causal_survival_forest(X, d$time, d$treat, d$event, target = "RMST", horizon = horizon,
                              num.trees = ntrees, seed = seed, num.threads = 1)
pred <- predict(csf)$predictions
sc <- get_scores(csf)
ate <- average_treatment_effect(csf)
r <- rank_average_treatment_effect(csf, pred, target = "AUTOC", R = 200)
b <- best_linear_projection(csf, X)
write.csv(data.frame(pred = pred, score = sc), paste0(prefix, "_unit.csv"), row.names = FALSE)
bt <- data.frame(term = rownames(b), estimate = b[, 1], se = b[, 2], p = b[, 4])
write.csv(bt, paste0(prefix, "_blp.csv"), row.names = FALSE)
write.csv(data.frame(ate = ate[1], ate_se = ate[2], rate = r$estimate, rate_se = r$std.err),
          paste0(prefix, "_summary.csv"), row.names = FALSE)
