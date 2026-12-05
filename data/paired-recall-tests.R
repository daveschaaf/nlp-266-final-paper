# Paired, two-sided t-tests on per-question recall@10 and reciprocal rank. Six comparisons per metric.
run_paired_recall_tests <- function(data_dir = ".") {
  observations <- read.csv(file.path(data_dir, "paired-recall-per-question.csv"),
                           check.names = FALSE, stringsAsFactors = FALSE)
  conditions <- c("Base MPNet", "LoRA trained", "Base MPNet + HyST", "LoRA trained + HyST")
  metrics <- c("R@10", "MRR")
  stopifnot(setequal(unique(observations$condition), conditions),
            !anyDuplicated(observations[c("question_id", "condition")]),
            !anyNA(observations), all(as.matrix(observations[metrics]) >= 0),
            all(as.matrix(observations[metrics]) <= 1))
  ids <- sort(unique(observations$question_id))
  stopifnot(length(ids) == 1185L)
  paired <- lapply(conditions, function(condition) {
    x <- observations[observations$condition == condition, ]
    stopifnot(nrow(x) == length(ids), setequal(x$question_id, ids))
    x[match(ids, x$question_id), ]
  })
  comparisons <- combn(seq_along(conditions), 2)
  alpha <- 0.05
  threshold <- alpha / ncol(comparisons)
  output <- list()
  for (metric in metrics) {
    for (j in seq_len(ncol(comparisons))) {
      a <- comparisons[1, j]; b <- comparisons[2, j]
      # Aligned by question ID. Positive values favor the first named condition.
      difference <- paired[[b]][[metric]] - paired[[a]][[metric]]
      test <- t.test(difference, mu = 0, alternative = "two.sided")
      output[[length(output) + 1L]] <- data.frame(
        metric = metric, first = conditions[b], second = conditions[a],
        n = length(difference), difference_points = 100 * mean(difference),
        t = unname(test$statistic), df = unname(test$parameter),
        p = test$p.value, bonferroni_p = min(1, ncol(comparisons) * test$p.value),
        threshold = threshold, significant = test$p.value < threshold)
    }
  }
  do.call(rbind, output)
}

# Run directly with Rscript data/paired-recall-tests.R; sourcing only defines the function.
if (sys.nframe() == 0L) {
  script <- sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE)[1])
  args <- commandArgs(trailingOnly = TRUE)
  if (length(args) > 1L) stop("Usage: Rscript paired-recall-tests.R [data-directory]")
  data_dir <- if (length(args)) normalizePath(args[1]) else dirname(normalizePath(script))
  result <- run_paired_recall_tests(data_dir)
  write.csv(result, file.path(data_dir, "paired-recall-tests.csv"), row.names = FALSE)
  print(result, row.names = FALSE)
}
