#!/usr/bin/env python3
"""Replace chief-complaint CUI features with ICPC-2 features for rPLT.

The primary `chief_only` arm preserves HPI-derived CUI information, removes
chief_CUIS, retains the existing LLM-derived CEDIS features, and adds direct
ICPC-2 chief-complaint indicators. X_cc and all non-complaint base columns are
copied unchanged from the historical rPLT matrix.
"""

from __future__ import annotations

import argparse
import os
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd


SOURCE_ARTIFACTS = {"", "#name?", "___", "___ ___", "unknown", "unknown-cc", "1"}
CUI_TOKEN = re.compile(r"^(C\d{7})([YNU]?)$")

# These concepts overlap the frozen Stage-1 X_cc complaint flags and are
# excluded by default, matching the historical removal of CEDIS/X_cc overlap.
XCC_OVERLAP_ICPC2 = {
    "A03", "A06", "A07", "A11",
    "D01", "D02", "D06", "D09", "D10", "D14",
    "K01", "L02", "L03", "N01", "N17", "N89", "N90", "N95",
    "P20", "R02", "W05",
}


def normalize_id(series: pd.Series) -> pd.Series:
    return series.astype(str).str.replace(r"\.0$", "", regex=True).str.strip()


def normalize_text(value: object) -> str:
    return " ".join(str(value if value is not None else "").strip().lower().split())


def validate_alignment(name: str, reference: pd.DataFrame, candidate: pd.DataFrame) -> None:
    if len(reference) != len(candidate):
        raise ValueError(f"{name} row count {len(candidate)} != baseline {len(reference)}")
    for column in ("subject_id", "hadm_id"):
        left = normalize_id(reference[column])
        right = normalize_id(candidate[column])
        mismatch = np.flatnonzero(left.to_numpy() != right.to_numpy())
        if len(mismatch):
            index = int(mismatch[0])
            raise ValueError(
                f"{name} order mismatch at row {index}, {column}: "
                f"baseline={left.iloc[index]!r}, candidate={right.iloc[index]!r}"
            )


def code_to_feature(kept_features: list[str]) -> dict[str, str]:
    result: dict[str, str] = {}
    for feature in kept_features:
        match = re.match(r"^cedis_(\d{3})_", feature)
        if match:
            result[match.group(1)] = feature
    return result


def build_llm_cedis(
    structured: pd.DataFrame,
    mapping: pd.DataFrame,
    kept_features: list[str],
) -> pd.DataFrame:
    code_features = code_to_feature(kept_features)
    output = pd.DataFrame(0, index=structured.index, columns=kept_features, dtype=np.int8)
    llm = mapping[mapping["source"].astype(str).str.upper() == "LLM"].copy()
    llm["cedis_code"] = llm["cedis_code"].astype(str).str.replace(r"\.0$", "", regex=True).str.zfill(3)
    for code, rows in llm.groupby("cedis_code"):
        output_column = code_features.get(code)
        if output_column is None:
            continue
        source_columns = sorted(
            {str(value).strip() for value in rows["original_feature"].dropna() if str(value).strip() in structured.columns}
        )
        if not source_columns:
            continue
        numeric = structured[source_columns].apply(pd.to_numeric, errors="coerce").fillna(0)
        output[output_column] = numeric.gt(0).any(axis=1).astype(np.int8)
    return output


def add_hpi_cui_cedis(
    cedis: pd.DataFrame,
    cohort: pd.DataFrame,
    mapping: pd.DataFrame,
) -> int:
    code_features = code_to_feature(list(cedis.columns))
    cui_to_columns: dict[str, set[str]] = defaultdict(set)
    cui_rows = mapping[mapping["source"].astype(str).str.upper() == "CUI"].copy()
    for _, row in cui_rows.iterrows():
        cui = str(row.get("CUI", "")).strip()
        code = re.sub(r"\.0$", "", str(row.get("cedis_code", "")).strip()).zfill(3)
        feature = code_features.get(code)
        if cui and cui.lower() != "nan" and feature:
            cui_to_columns[cui].add(feature)

    column_index = {name: index for index, name in enumerate(cedis.columns)}
    values = cedis.to_numpy(copy=True)
    positive_mentions = 0
    for row_index, raw in enumerate(cohort["HPI_CUIS"].fillna("").astype(str)):
        active_columns: set[int] = set()
        for token in (item.strip() for item in raw.split(",") if item.strip()):
            match = CUI_TOKEN.fullmatch(token)
            if not match or match.group(2) != "Y":
                continue
            for feature in cui_to_columns.get(match.group(1), ()):
                active_columns.add(column_index[feature])
        if active_columns:
            values[row_index, list(active_columns)] = 1
            positive_mentions += len(active_columns)
    cedis.iloc[:, :] = values
    return positive_mentions


def build_icpc_features(
    icpc_cases: pd.DataFrame,
    *,
    keep_xcc_overlap: bool,
) -> tuple[pd.DataFrame, dict[str, object]]:
    parsed_rows: list[list[str]] = []
    observed_codes: set[str] = set()
    missing_flags: list[bool] = []
    dropped_overlap_mentions = 0

    for _, row in icpc_cases.iterrows():
        missing = normalize_text(row.get("chief_complaint", "")) in SOURCE_ARTIFACTS
        missing_flags.append(missing)
        codes: list[str] = []
        if not missing:
            for code in str(row.get("icpc2_codes", "")).split("|"):
                code = code.strip()
                if not code or code.lower() == "nan":
                    continue
                if not keep_xcc_overlap and code in XCC_OVERLAP_ICPC2:
                    dropped_overlap_mentions += 1
                    continue
                if code not in codes:
                    codes.append(code)
                    observed_codes.add(code)
        parsed_rows.append(codes)

    feature_names = [f"icpc2_{code}" for code in sorted(observed_codes)] + ["icpc2_MISSING"]
    output = pd.DataFrame(0, index=icpc_cases.index, columns=feature_names, dtype=np.int8)
    for row_index, codes in enumerate(parsed_rows):
        for code in codes:
            output.iat[row_index, output.columns.get_loc(f"icpc2_{code}")] = 1
        if missing_flags[row_index]:
            output.iat[row_index, output.columns.get_loc("icpc2_MISSING")] = 1

    summary = {
        "n_icpc_features": len(feature_names),
        "observed_nonoverlap_codes": len(observed_codes),
        "missing_source_artifact_cases": int(sum(missing_flags)),
        "dropped_xcc_overlap_mentions": dropped_overlap_mentions,
        "keep_xcc_overlap": keep_xcc_overlap,
    }
    return output, summary


def main(args: argparse.Namespace) -> None:
    baseline = pd.read_csv(args.baseline_matrix, low_memory=False, encoding="utf-8-sig")
    structured = pd.read_csv(args.structured_matrix, low_memory=False, encoding="utf-8-sig")
    cohort = pd.read_csv(
        args.cohort_cuis,
        usecols=["subject_id", "hadm_id", "chief_CUIS", "HPI_CUIS"],
        low_memory=False,
        encoding="utf-8-sig",
    )
    icpc_cases = pd.read_csv(args.icpc_cases, low_memory=False, encoding="utf-8-sig")
    mapping = pd.read_csv(args.feature_map, low_memory=False, encoding="utf-8-sig")
    kept_table = pd.read_csv(args.baseline_kept_xu, encoding="utf-8-sig")
    kept_features = kept_table["feature_name"].dropna().astype(str).str.strip().tolist()

    if len(baseline) != args.expected_rows:
        raise ValueError(f"Expected {args.expected_rows} baseline rows, found {len(baseline)}")
    validate_alignment("structured matrix", baseline, structured)
    validate_alignment("CUI cohort", baseline, cohort)
    validate_alignment("ICPC cases", baseline, icpc_cases)

    base_columns = [column for column in baseline.columns if not column.startswith("cedis_")]
    base = baseline[base_columns].copy()
    cedis = build_llm_cedis(structured, mapping, kept_features)
    hpi_positive_features = 0
    if args.cui_scope == "chief_only":
        hpi_positive_features = add_hpi_cui_cedis(cedis, cohort, mapping)

    icpc_features, icpc_summary = build_icpc_features(
        icpc_cases,
        keep_xcc_overlap=args.keep_xcc_overlap,
    )
    final = pd.concat([base.reset_index(drop=True), cedis, icpc_features], axis=1)
    args.output_matrix.parent.mkdir(parents=True, exist_ok=True)
    final.to_csv(args.output_matrix, index=False)

    feature_rows = [
        {"feature_name": name, "source": "llm_cedis_or_hpi_cui"}
        for name in kept_features
    ] + [
        {"feature_name": name, "source": "icpc2_chief_complaint"}
        for name in icpc_features.columns
    ]
    pd.DataFrame(feature_rows).to_csv(args.output_kept_xu, index=False)

    summary = {
        "matrix_version": "rplt_icpc2_chief_replacement_v1",
        "cui_scope": args.cui_scope,
        "interpretation": (
            "chief_CUIS replaced by direct ICPC-2 indicators; HPI_CUIS retained"
            if args.cui_scope == "chief_only"
            else "all CUI-derived features removed; direct ICPC-2 chief-complaint indicators added"
        ),
        "n_rows": len(final),
        "n_base_columns": len(base_columns),
        "n_cedis_columns": len(cedis.columns),
        "n_total_xu_features": len(feature_rows),
        "hpi_cui_positive_cedis_cells_added": hpi_positive_features,
        "active_llm_or_hpi_cui_cedis_cells": int(cedis.to_numpy().sum()),
        "active_icpc_cells": int(icpc_features.to_numpy().sum()),
        "inputs": {
            "baseline_matrix": str(args.baseline_matrix),
            "structured_matrix": str(args.structured_matrix),
            "cohort_cuis": str(args.cohort_cuis),
            "feature_map": str(args.feature_map),
            "icpc_cases": str(args.icpc_cases),
        },
        "outputs": {
            "matrix": str(args.output_matrix),
            "kept_xu": str(args.output_kept_xu),
        },
        **icpc_summary,
    }
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))



def external_input(env_name: str, filename: str) -> Path:
    """Restricted inputs live outside the repository; set the variable or pass the flag."""
    return Path(os.environ.get(env_name) or Path(__file__).resolve().parents[1] / "data" / "external" / filename)


def build_parser() -> argparse.ArgumentParser:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--baseline-matrix",
        type=Path,
        default=external_input("TRIAGE_RPLT_BASE_MATRIX", "model_input_for_tree.csv"),
    )
    parser.add_argument(
        "--structured-matrix",
        type=Path,
        default=external_input("TRIAGE_STRUCTURED_10K_MATRIX", "phase2_full_10K_cleaned_structured.csv"),
    )
    parser.add_argument(
        "--cohort-cuis",
        type=Path,
        default=external_input("TRIAGE_COHORT_10K_CUIS", "cohort_10k_with_cuis.csv"),
    )
    parser.add_argument(
        "--feature-map",
        type=Path,
        default=external_input("TRIAGE_FEATURE_CEDIS_MAP", "all_feature_to_cedis_mapping.csv"),
    )
    parser.add_argument(
        "--baseline-kept-xu",
        type=Path,
        default=external_input("TRIAGE_RPLT_BASE_KEPT_XU", "kept_xu_features.csv"),
    )
    parser.add_argument(
        "--icpc-cases",
        type=Path,
        default=root / "data/frozen/cases_10k_icpc2_prepared_draft.csv",
    )
    parser.add_argument(
        "--output-matrix",
        type=Path,
        default=root / "data/analysis/rplt_icpc2_chief_only_matrix.csv",
    )
    parser.add_argument(
        "--output-kept-xu",
        type=Path,
        default=root / "data/analysis/rplt_icpc2_chief_only_kept_xu.csv",
    )
    parser.add_argument(
        "--summary",
        type=Path,
        default=root / "data/analysis/rplt_icpc2_chief_only_summary.json",
    )
    parser.add_argument("--cui-scope", choices=["chief_only", "all_cui"], default="chief_only")
    parser.add_argument("--keep-xcc-overlap", action="store_true")
    parser.add_argument("--expected-rows", type=int, default=10030)
    return parser


if __name__ == "__main__":
    main(build_parser().parse_args())
