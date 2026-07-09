# =========================================================
# Clinician vs Student Agreement (rPLT)
# =========================================================

library(dplyr)

clinician_final_scores <- read.csv(
  "clinician_final_rplt.csv"
)

student_final_scores <- read.csv(
  "student_final_rplt.csv"
)

# ---------------------------------------------------------
# Exact agreement
# ---------------------------------------------------------

overall_agreement <- mean(
  clinician_final_scores ==
    student_final_scores,
  na.rm = TRUE
)

agreement_per_col <- colMeans(
  clinician_final_scores ==
    student_final_scores,
  na.rm = TRUE
)

# ---------------------------------------------------------
# Exact agreement (1-3)
# ---------------------------------------------------------

recode_scale <- function(x){
  ifelse(x <= 2, 1,
         ifelse(x <= 4, 2, 3))
}

clinician_3 <- as.data.frame(
  lapply(clinician_final_scores, recode_scale)
)

student_3 <- as.data.frame(
  lapply(student_final_scores, recode_scale)
)

overall_agreement_3 <- mean(
  clinician_3 == student_3,
  na.rm = TRUE
)

# ---------------------------------------------------------
# Within ±1 agreement
# ---------------------------------------------------------

within1_overall <- mean(
  abs(
    clinician_final_scores -
      student_final_scores
  ) <= 1,
  na.rm = TRUE
)

# ---------------------------------------------------------
# Spearman Correlation
# ---------------------------------------------------------

spearman_test <- cor.test(
  as.vector(
    as.matrix(clinician_final_scores)
  ),
  as.vector(
    as.matrix(student_final_scores)
  ),
  method = "spearman",
  exact = FALSE
)

# ---------------------------------------------------------
# Mean score comparison
# ---------------------------------------------------------

mean_comparison <- data.frame(
  Dimension = names(
    colMeans(clinician_final_scores)
  ),
  Clinician_Mean = colMeans(
    clinician_final_scores
  ),
  Student_Mean = colMeans(
    student_final_scores
  )
)

mean_comparison