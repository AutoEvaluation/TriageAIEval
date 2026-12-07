"""Classify MIMIC-IV ED encounters by downstream clinical outcome."""

from __future__ import annotations

import json
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"

OUTCOMES = [
    "Discharge home",
    "Hospitalization without ICU",
    "Hospitalization with short ICU stay",
    "Hospitalization with prolonged ICU stay",
    "Death",
    "Unclassified",
]


def load(name: str, usecols: list[str] | None = None) -> pd.DataFrame:
    path = DATA / name
    if not path.exists():
        raise FileNotFoundError(f"Missing input: {path}")
    frame = pd.read_csv(path, usecols=usecols, low_memory=False)
    frame.columns = frame.columns.str.strip().str.lower()
    return frame


def load_filtered(
    name: str,
    id_column: str,
    ids: set[int],
    usecols: list[str],
) -> pd.DataFrame:
    path = DATA / name
    if not path.exists():
        raise FileNotFoundError(f"Missing input: {path}")
    matches = []
    for chunk in pd.read_csv(path, usecols=usecols, chunksize=5000, low_memory=False):
        chunk.columns = chunk.columns.str.strip().str.lower()
        identifier = pd.to_numeric(chunk[id_column], errors="coerce")
        selected = chunk.loc[identifier.isin(ids)].copy()
        if not selected.empty:
            matches.append(selected)
    if not matches:
        return pd.DataFrame(columns=usecols)
    return pd.concat(matches, ignore_index=True)


def as_id(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce").astype("Int64")


def require(frame: pd.DataFrame, columns: set[str], name: str) -> None:
    missing = columns.difference(frame.columns)
    if missing:
        raise ValueError(f"{name} is missing columns: {sorted(missing)}")


def prepare_cohort(cohort: pd.DataFrame, ed: pd.DataFrame) -> pd.DataFrame:
    require(ed, {"subject_id", "stay_id", "hadm_id", "disposition"}, "edstays")
    for column in ["subject_id", "stay_id", "hadm_id"]:
        ed[column] = as_id(ed[column])
        if column in cohort:
            cohort[column] = as_id(cohort[column])

    for column in ["intime", "outtime"]:
        if column in ed:
            ed[column] = pd.to_datetime(ed[column], errors="coerce")

    ed = ed.rename(
        columns={
            "subject_id": "ed_subject_id",
            "hadm_id": "ed_hadm_id",
            "intime": "ed_intime",
            "outtime": "ed_outtime",
            "disposition": "ed_disposition",
        }
    )

    if "stay_id" in cohort:
        columns = [
            column
            for column in [
                "stay_id", "ed_subject_id", "ed_hadm_id", "ed_intime",
                "ed_outtime", "ed_disposition",
            ]
            if column in ed
        ]
        output = cohort.merge(ed[columns], on="stay_id", how="left", validate="many_to_one")
        output["subject_id"] = output.get("subject_id", output["ed_subject_id"])
        output["subject_id"] = output["subject_id"].fillna(output["ed_subject_id"])
        output["hadm_id"] = output.get("hadm_id", output["ed_hadm_id"])
        output["hadm_id"] = output["hadm_id"].fillna(output["ed_hadm_id"])
        return output

    if "hadm_id" in cohort:
        ed = ed.loc[ed["ed_hadm_id"].notna()].copy()
        if "ed_intime" in ed:
            ed = ed.sort_values(["ed_hadm_id", "ed_intime"])
        ed = ed.drop_duplicates("ed_hadm_id").rename(columns={"ed_hadm_id": "hadm_id"})
        columns = [
            column
            for column in [
                "hadm_id", "ed_subject_id", "stay_id", "ed_intime",
                "ed_outtime", "ed_disposition",
            ]
            if column in ed
        ]
        output = cohort.merge(ed[columns], on="hadm_id", how="left", validate="many_to_one")
        output["subject_id"] = output.get("subject_id", output["ed_subject_id"])
        output["subject_id"] = output["subject_id"].fillna(output["ed_subject_id"])
        return output

    raise ValueError("cohort_10k.csv must contain stay_id or hadm_id")


def summarize_icu(icu: pd.DataFrame) -> pd.DataFrame:
    require(icu, {"hadm_id"}, "icustays")
    icu["hadm_id"] = as_id(icu["hadm_id"])
    duration = pd.Series(np.nan, index=icu.index, dtype=float)
    if {"intime", "outtime"}.issubset(icu.columns):
        intime = pd.to_datetime(icu["intime"], errors="coerce")
        outtime = pd.to_datetime(icu["outtime"], errors="coerce")
        duration = (outtime - intime).dt.total_seconds() / 3600
    if "los" in icu:
        duration = duration.fillna(pd.to_numeric(icu["los"], errors="coerce") * 24)
    icu["icu_hours"] = duration.mask(duration < 0)
    summary = (
        icu.loc[icu["hadm_id"].notna()]
        .groupby("hadm_id", as_index=False)
        .agg(
            icu_stay_count=("hadm_id", "size"),
            total_icu_hours=("icu_hours", lambda x: x.sum(min_count=1)),
        )
    )
    summary["total_icu_days"] = summary["total_icu_hours"] / 24
    summary["completed_icu_days"] = np.floor(summary["total_icu_days"])
    return summary


def classify(frame: pd.DataFrame) -> pd.DataFrame:
    disposition = frame["ed_disposition"].fillna("").astype(str).str.upper().str.strip()
    death = frame["hospital_expire_flag"].fillna(0).eq(1)
    death |= frame["deathtime"].notna() | disposition.eq("EXPIRED")
    admitted = frame["hadm_id"].notna() | disposition.eq("ADMITTED")
    has_icu = frame["icu_stay_count"].fillna(0).gt(0)
    completed_days = frame["completed_icu_days"]

    frame["outcome_category"] = np.select(
        [
            death,
            has_icu & completed_days.ge(8),
            has_icu & completed_days.le(7),
            admitted & ~has_icu,
            ~admitted & disposition.eq("HOME"),
        ],
        [
            "Death",
            "Hospitalization with prolonged ICU stay",
            "Hospitalization with short ICU stay",
            "Hospitalization without ICU",
            "Discharge home",
        ],
        default="Unclassified",
    )
    frame["outcome_category"] = pd.Categorical(
        frame["outcome_category"], categories=OUTCOMES, ordered=True
    )
    return frame


def main() -> None:
    global DATA, RESULTS
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA)
    parser.add_argument("--output-dir", type=Path, default=RESULTS)
    args = parser.parse_args()
    DATA, RESULTS = args.data_dir, args.output_dir
    cohort_columns = pd.read_csv(DATA / "cohort_10k.csv", nrows=0).columns.str.lower()
    cohort_usecols = [
        column for column in ["subject_id", "hadm_id", "stay_id", "age", "acuity"]
        if column in cohort_columns
    ]
    cohort = load("cohort_10k.csv", usecols=cohort_usecols)
    encounter_id = "stay_id" if "stay_id" in cohort else "hadm_id"
    duplicate_rows_removed = int(cohort.duplicated(encounter_id).sum())
    cohort = cohort.drop_duplicates(encounter_id, keep="first").copy()
    ids = set(pd.to_numeric(cohort[encounter_id], errors="coerce").dropna().astype(int))

    ed_usecols = ["subject_id", "hadm_id", "stay_id", "intime", "outtime", "disposition"]
    if (DATA / "edstays_cohort.csv").exists():
        ed = load("edstays_cohort.csv", usecols=ed_usecols)
    else:
        ed = load_filtered("edstays.csv.gz", encounter_id, ids, ed_usecols)
    linked = prepare_cohort(cohort, ed)
    hadm_ids = set(pd.to_numeric(linked["hadm_id"], errors="coerce").dropna().astype(int))
    admission_usecols = [
        "hadm_id", "admittime", "dischtime", "deathtime",
        "hospital_expire_flag", "discharge_location",
    ]
    if (DATA / "admissions_cohort.csv").exists():
        admissions = load("admissions_cohort.csv", usecols=admission_usecols)
    else:
        admissions = load_filtered(
            "admissions.csv.gz", "hadm_id", hadm_ids, admission_usecols
        )
    icu_usecols = ["hadm_id", "stay_id", "intime", "outtime", "los"]
    if (DATA / "icustays_cohort.csv").exists():
        icu = load("icustays_cohort.csv", usecols=icu_usecols)
    else:
        icu = load_filtered("icustays.csv.gz", "hadm_id", hadm_ids, icu_usecols)

    require(admissions, {"hadm_id"}, "admissions")
    admissions["hadm_id"] = as_id(admissions["hadm_id"])
    for column in ["admittime", "dischtime", "deathtime"]:
        if column in admissions:
            admissions[column] = pd.to_datetime(admissions[column], errors="coerce")
    if "hospital_expire_flag" not in admissions:
        admissions["hospital_expire_flag"] = 0
    if "deathtime" not in admissions:
        admissions["deathtime"] = pd.NaT

    admission_columns = [
        column for column in [
            "hadm_id", "admittime", "dischtime", "deathtime",
            "hospital_expire_flag", "discharge_location",
        ] if column in admissions
    ]
    linked = linked.merge(
        admissions[admission_columns], on="hadm_id", how="left", validate="many_to_one"
    )
    linked = linked.merge(summarize_icu(icu), on="hadm_id", how="left", validate="many_to_one")
    linked = classify(linked)

    distribution = (
        linked["outcome_category"].value_counts(sort=False)
        .rename("n").rename_axis("outcome_category").reset_index()
    )
    distribution["percent"] = distribution["n"] / len(linked) * 100

    RESULTS.mkdir(parents=True, exist_ok=True)
    linked.to_csv(RESULTS / "downstream_outcomes_encounter_level.csv", index=False)
    distribution.to_csv(RESULTS / "downstream_outcomes_distribution.csv", index=False)
    quality = {
        "encounters": int(len(linked)),
        "duplicate_cohort_rows_removed": duplicate_rows_removed,
        "matched_ed": int(linked["ed_disposition"].notna().sum()),
        "matched_admission": int(linked["admittime"].notna().sum()),
        "with_icu": int(linked["icu_stay_count"].fillna(0).gt(0).sum()),
        "unclassified": int(linked["outcome_category"].eq("Unclassified").sum()),
        "short_icu": "less than 192 hours (0-7 completed days)",
        "prolonged_icu": "at least 192 hours (8 or more completed days)",
    }
    (RESULTS / "downstream_outcomes_quality_summary.json").write_text(
        json.dumps(quality, indent=2), encoding="utf-8"
    )
    print(distribution.to_string(index=False))
    print(json.dumps(quality, indent=2))


if __name__ == "__main__":
    main()
