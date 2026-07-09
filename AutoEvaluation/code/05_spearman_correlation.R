# =========================================================
# Spearman Correlation Analysis (rPLT)
# =========================================================

library(dplyr)

# ---------------------------------------------------------
# Load Final Consensus Ratings
# ---------------------------------------------------------

student_scores <- read.csv(
  "student_final_rplt.csv"
)

clinician_scores <- read.csv(
  "clinician_final_rplt.csv"
)

# ---------------------------------------------------------
# Keep Evaluation Dimensions
# ---------------------------------------------------------

student_scores <- student_scores %>%
  select(
    Medical.Jargon,
    Clarity,
    Fluency,
    Coherence,
    Relevance,
    User.Trust
  )

clinician_scores <- clinician_scores %>%
  select(
    Medical.Jargon,
    Clarity,
    Fluency,
    Coherence,
    Relevance,
    User.Trust
  )

# =========================================================
# Spearman Correlation
# =========================================================

spearman_test <- cor.test(
  as.vector(as.matrix(student_scores)),
  as.vector(as.matrix(clinician_scores)),
  method = "spearman",
  exact = FALSE
)

spearman_rho <- spearman_test$estimate
spearman_p <- spearman_test$p.value
spearman_ci <- spearman_test$conf.int

spearman_rho
spearman_p
spearman_ci

# =========================================================
# Mean Scores by Dimension
# =========================================================

student_means <- colMeans(
  student_scores,
  na.rm = TRUE
)

clinician_means <- colMeans(
  clinician_scores,
  na.rm = TRUE
)

mean_comparison <- data.frame(
  Dimension = names(student_means),
  Student_Mean = student_means,
  Clinician_Mean = clinician_means
) %>%
  mutate(
    Difference = Clinician_Mean - Student_Mean
  )

mean_comparison

# =========================================================
# Dimensions with Largest Differences
# =========================================================

largest_differences <- mean_comparison %>%
  arrange(
    desc(abs(Difference))
  )

largest_differences

top3_differences <- largest_differences %>%
  slice_head(n = 3)

top3_differences

# =========================================================
# Correlation Interpretation
# =========================================================

agreement_level <- case_when(
  spearman_rho < 0.40 ~ "Low",
  spearman_rho < 0.70 ~ "Moderate",
  TRUE ~ "High"
)

agreement_level

