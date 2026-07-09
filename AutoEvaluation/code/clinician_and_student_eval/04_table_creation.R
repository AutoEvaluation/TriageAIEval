library(dplyr)
library(gt)

# =========================================================
# Raw Clinician Agreement Table (1-6)
# =========================================================

agreement_table_6 <- data.frame(
  Category = names(agreement_per_col),
  Agreement = agreement_per_col
) %>%
  bind_rows(
    data.frame(
      Category = "Overall",
      Agreement = overall_agreement
    )
  )

gt_agreement_6 <- agreement_table_6 %>%
  gt() %>%
  fmt_percent(
    Agreement,
    decimals = 1
  ) %>%
  tab_header(
    title = "Inter-Rater Agreement (1–6 Scale)",
    subtitle = "Raw Clinician Ratings"
  )

# =========================================================
# Raw Clinician Agreement Table (1-3)
# =========================================================

agreement_table_3 <- data.frame(
  Category = names(agreement_per_col_3),
  Agreement = agreement_per_col_3
) %>%
  bind_rows(
    data.frame(
      Category = "Overall",
      Agreement = overall_agreement_3
    )
  )

gt_agreement_3 <- agreement_table_3 %>%
  gt() %>%
  fmt_percent(
    Agreement,
    decimals = 1
  ) %>%
  tab_header(
    title = "Inter-Rater Agreement (1–3 Scale)",
    subtitle = "Raw Clinician Ratings"
  )

# =========================================================
# Within ±1 Agreement
# =========================================================

within1_table <- data.frame(
  Category = names(within1_per_col),
  Agreement = within1_per_col
) %>%
  bind_rows(
    data.frame(
      Category = "Overall",
      Agreement = within1_overall
    )
  )

gt_within1 <- within1_table %>%
  gt() %>%
  fmt_percent(
    Agreement,
    decimals = 1
  ) %>%
  tab_header(
    title = "Inter-Rater Agreement (Within ±1)",
    subtitle = "Raw Clinician Ratings"
  )

# =========================================================
# Disagreement Table
# =========================================================

gt_disagreement <- disagreement_summary %>%
  gt() %>%
  fmt_percent(
    columns = c(pct_ge2, n_ge3),
    decimals = 1
  ) %>%
  tab_header(
    title = "Disagreement Summary",
    subtitle = "Raw Clinician Ratings"
  )