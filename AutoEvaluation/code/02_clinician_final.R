# =========================================================
# Consensus Clinician Scores (rPLT)
# =========================================================

clinician1_scores <- read.csv("clinician1_rplt.csv")
clinician2_scores <- read.csv("clinician2_rplt.csv")

apply_consensus_edits <- function(df){
  
  df[1, "Coherence"] <- 3
  
  df[8, "User Trust"] <- 2
  
  df[9, "Triage Advice Safety / Accuracy"] <- 2
  
  df[11, "Triage Advice Safety / Accuracy"] <- 2
  
  df[13,
     c(
       "Diagnosis Accuracy",
       "Completeness",
       "Prudence"
     )] <- c(1,1,4)
  
  df[14,
     c(
       "Triage Advice Safety / Accuracy",
       "Completeness",
       "SBAR Adherence"
     )] <- c(3,3,4)
  
  df[21,
     c(
       "Diagnosis Accuracy",
       "User Trust",
       "Prudence"
     )] <- c(5,3,5)
  
  df[22, "Prudence"] <- 5
  
  df[23,
     c(
       "User Trust",
       "Completeness",
       "Prudence"
     )] <- c(2,5,5)
  
  df[32,
     c(
       "User Trust",
       "Prudence"
     )] <- c(3,5)
  
  return(df)
}

clinician1_consensus <- apply_consensus_edits(
  clinician1_scores
)

clinician2_consensus <- apply_consensus_edits(
  clinician2_scores
)

clinician_final_scores <-
  (clinician1_consensus +
     clinician2_consensus) / 2

write.csv(
  clinician_final_scores,
  "clinician_final_rplt.csv",
  row.names = FALSE
)