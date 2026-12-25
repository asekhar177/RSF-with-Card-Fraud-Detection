## Factorial DGP simulation for Section 3
## 2 predictor structures x 3 censoring levels, fixed n; LR, RSF and RF.
## Run:  Rscript dgp_factorial.R quick    (small test)
##       Rscript dgp_factorial.R          (full run; safe to stop and restart)

## Step 1: Libraries and settings
library(randomForestSRC)
library(survival)
library(PRROC)
library(pander)
library(ggplot2)

QUICK    <- "quick" %in% commandArgs(trailingOnly = TRUE)
SEED     <- 44940076
N        <- if (QUICK) 2000 else 10000
N_REPS   <- if (QUICK) 2 else 30
OUT_FILE <- if (QUICK) "dgp_factorial_quick.csv" else "dgp_factorial_per_rep.csv"
BETAS    <- c(0.5, 0.4, 0.3, 0.3, 0.2, 0.2, 0.1, 0.1, 0.05, 0.05)
GAMMA    <- 0.5

design <- expand.grid(censoring = c(0.30, 0.60, 0.99),
                      interactions = c(FALSE, TRUE))

## Step 2: Data generating process
generate_data <- function(n, censoring, interactions) {
  X <- matrix(rnorm(n * length(BETAS)), nrow = n)
  colnames(X) <- paste0("X", seq_along(BETAS))
  lp <- as.numeric(X %*% BETAS)
  if (interactions) lp <- lp + GAMMA * (X[, 1] * X[, 3] + X[, 2] * X[, 4])
  rate_event <- exp(lp)
  time_event <- rexp(n, rate = rate_event)

  ## Step 2a: Solve for the censoring rate that gives the target proportion
  ## P(censored before event) = mean(rate_c / (rate_c + rate_event))
  gap <- function(log_rc) mean(plogis(log_rc - log(rate_event))) - censoring
  rate_censor <- exp(uniroot(gap, c(-30, 30), tol = 1e-10)$root)
  time_censor <- rexp(n, rate = rate_censor)

  data.frame(X, time = pmin(time_event, time_censor),
             status = as.integer(time_event <= time_censor))
}

## Step 3: Metrics
auprc <- function(score, y) {
  pr.curve(scores.class0 = score[y == 1], scores.class1 = score[y == 0])$auc.integral
}
cindex <- function(score, test) {
  concordance(Surv(time, status) ~ score, data = test, reverse = TRUE)$concordance
}

## Step 4: One replicate of one scenario
run_one <- function(censoring, interactions, rep_id) {
  set.seed(SEED + rep_id)
  dat <- generate_data(N, censoring, interactions)

  ## Step 4a: Stratified 70/30 split
  ev <- which(dat$status == 1)
  ne <- which(dat$status == 0)
  train_idx <- c(sample(ev, floor(0.7 * length(ev))),
                 sample(ne, floor(0.7 * length(ne))))
  train <- dat[train_idx, ]
  test  <- dat[-train_idx, ]

  ## Step 4b: Logistic regression (main effects only)
  lr <- glm(status ~ . - time, data = train, family = binomial)
  p_lr <- predict(lr, newdata = test, type = "response")

  ## Step 4c: Random survival forest
  rsf <- rfsrc(Surv(time, status) ~ ., data = train,
               ntree = 100, nodesize = 15, splitrule = "logrank",
               seed = -(SEED + rep_id))
  pr <- predict(rsf, newdata = test[, rsf$xvar.names])
  p_rsf <- 1 - pr$survival[, ncol(pr$survival)]

  ## Step 4d: Random forest classifier (same ensemble, no survival outcome)
  train_rf <- train[, names(train) != "time"]
  train_rf$status <- factor(train_rf$status, levels = c(0, 1))
  rf <- rfsrc(status ~ ., data = train_rf,
              ntree = 100, nodesize = 15, splitrule = "gini",
              seed = -(SEED + rep_id))
  p_rf <- predict(rf, newdata = test[, rf$xvar.names])$predicted[, "1"]

  scores <- list(LR = p_lr, RSF = p_rsf, RF = p_rf)
  data.frame(censoring = censoring, interactions = interactions,
             rep = rep_id, model = names(scores),
             auprc = sapply(scores, auprc, y = test$status),
             cindex = sapply(scores, cindex, test = test),
             events = sum(dat$status),
             censored_achieved = 1 - mean(dat$status),
             row.names = NULL)
}

## Step 5: Run all scenarios, saving after each one so the run can resume
done <- if (file.exists(OUT_FILE)) read.csv(OUT_FILE) else NULL
for (r in seq_len(N_REPS)) {
  for (s in seq_len(nrow(design))) {
    cens  <- design$censoring[s]
    inter <- design$interactions[s]
    if (!is.null(done) && any(done$rep == r & done$censoring == cens &
                              done$interactions == inter)) next
    t0  <- Sys.time()
    res <- run_one(cens, inter, r)
    write.table(res, OUT_FILE, sep = ",", row.names = FALSE,
                col.names = !file.exists(OUT_FILE), append = file.exists(OUT_FILE))
    message(sprintf("rep %d/%d, censoring %.2f, interactions %s: %.0f seconds",
                    r, N_REPS, cens, inter,
                    as.numeric(difftime(Sys.time(), t0, units = "secs"))))
  }
}

## Step 6: Summary table (mean and SD across independent datasets)
results <- read.csv(OUT_FILE)
keys <- c("interactions", "censoring", "model")
vals <- c("auprc", "cindex", "events", "censored_achieved")
means <- aggregate(results[vals], results[keys], mean)
sds   <- aggregate(results[c("auprc", "cindex")], results[keys], sd)
summary_table <- merge(means, sds, by = keys, suffixes = c("", "_sd"))
panderOptions("table.split.table", Inf)
pander(summary_table, digits = 3)
write.csv(summary_table, sub("\\.csv$", "_summary.csv", OUT_FILE), row.names = FALSE)

## Step 7: Paired differences (RSF minus LR, RSF minus RF) with Wilcoxon tests
wide <- reshape(results[c("interactions", "censoring", "rep", "model", "auprc")],
                idvar = c("interactions", "censoring", "rep"),
                timevar = "model", direction = "wide")
paired <- do.call(rbind, lapply(
  split(wide, list(wide$interactions, wide$censoring), drop = TRUE),
  function(d) {
    do.call(rbind, lapply(c("LR", "RF"), function(m) {
      diff <- d$auprc.RSF - d[[paste0("auprc.", m)]]
      data.frame(interactions = d$interactions[1], censoring = d$censoring[1],
                 comparison = paste("RSF -", m), mean_diff = mean(diff),
                 rsf_wins = sum(diff > 0), reps = length(diff),
                 p = wilcox.test(diff, exact = FALSE)$p.value)
    }))
  }))
rownames(paired) <- NULL
pander(paired, digits = 3)
write.csv(paired, sub("\\.csv$", "_paired.csv", OUT_FILE), row.names = FALSE)

## Step 8: Plot
wide$rsf_lr <- wide$auprc.RSF - wide$auprc.LR
p <- ggplot(wide, aes(factor(censoring), rsf_lr, fill = interactions)) +
  geom_boxplot() +
  geom_hline(yintercept = 0, linetype = "dashed") +
  labs(x = "Censoring proportion", y = "AUPRC difference (RSF - LR)",
       fill = "Interactions") +
  theme_bw()
ggsave(sub("\\.csv$", ".pdf", OUT_FILE), p, width = 6, height = 4)

writeLines(capture.output(sessionInfo()), "dgp_factorial_session.txt")
