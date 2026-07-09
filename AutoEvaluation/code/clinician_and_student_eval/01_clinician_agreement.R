# =========================================================
# Raw Clinician Agreement (rPLT)
# =========================================================

library(dplyr)
library(irr)

clinician1_scores <- read.csv("clinician1_rplt.csv")
clinician2_scores <- read.csv("clinician2_rplt.csv")

# ---------------------------------------------------------
# Exact agreement (1-6 scale)
# ---------------------------------------------------------

overall_agreement <- mean(
  clinician1_scores == clinician2_scores,
  na.rm = TRUE
)

agreement_per_col <- colMeans(
  clinician1_scores == clinician2_scores,
  na.rm = TRUE
)

# ---------------------------------------------------------
# Exact agreement (1-3 scale)
# ---------------------------------------------------------

recode_scale <- function(x){
  ifelse(x <= 2, 1,
         ifelse(x <= 4, 2, 3))
}

clinician1_3 <- as.data.frame(
  lapply(clinician1_scores, recode_scale)
)

clinician2_3 <- as.data.frame(
  lapply(clinician2_scores, recode_scale)
)

overall_agreement_3 <- mean(
  clinician1_3 == clinician2_3,
  na.rm = TRUE
)

agreement_per_col_3 <- colMeans(
  clinician1_3 == clinician2_3,
  na.rm = TRUE
)

# ---------------------------------------------------------
# Agreement within ±1
# ---------------------------------------------------------

within1_overall <- mean(
  abs(clinician1_scores - clinician2_scores) <= 1,
  na.rm = TRUE
)

within1_per_col <- colMeans(
  abs(clinician1_scores - clinician2_scores) <= 1,
  na.rm = TRUE
)

# ---------------------------------------------------------
# Disagreement Counts
# ---------------------------------------------------------

diff_matrix <- abs(
  clinician1_scores -
    clinician2_scores
)

total_obs <- sum(!is.na(diff_matrix))
total_per_col <- colSums(!is.na(diff_matrix))

disagreement_summary <- data.frame(
  Category = names(total_per_col),
  
  n_ge2 = colSums(
    diff_matrix >= 2,
    na.rm = TRUE
  ),
  
  pct_ge2 = colSums(
    diff_matrix >= 2,
    na.rm = TRUE
  ) / total_per_col,
  
  n_ge3 = colSums(
    diff_matrix >= 3,
    na.rm = TRUE
  ) / total_per_col
)

# ---------------------------------------------------------
# Overall Agreement Statistic
# ---------------------------------------------------------

ratings_all <- cbind(
  as.vector(as.matrix(clinician1_scores)),
  as.vector(as.matrix(clinician2_scores))
)

irr::agree(ratings_all)