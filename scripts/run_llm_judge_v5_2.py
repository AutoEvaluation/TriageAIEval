import argparse
import os
from pathlib import Path
from typing import Optional

import pandas as pd

from triage_evaluation.analysis.run_average_clinician_agreement import summarize_frameworks
from triage_evaluation.llm_evaluator.evaluator_triage_blockwise_v5_2 import (
    TriageLLMEvaluatorBlockwiseV5_2,
)


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def build_combined_reference(case_id: str, reference_root: Path) -> Optional[str]:
    parts = []
    for folder_name, title in [
        ("hpf", "Clinician Reference A"),
        ("mahmoud", "Clinician Reference B"),
    ]:
        path = reference_root / folder_name / f"{case_id}.txt"
        if path.exists():
            parts.append(f"{title}:\n{read_text(path).strip()}")
    return "\n\n".join(parts) if parts else None


def evaluate_rplt(
    evaluator: TriageLLMEvaluatorBlockwiseV5_2,
    ehr_dir: Path,
    ai_dir: Path,
    reference_root: Path,
    output_dir: Path,
) -> None:
    reference_free_records = []
    reference_based_records = []

    for ai_path in sorted(ai_dir.glob("*.txt")):
        case_id = ai_path.stem
        ehr_path = ehr_dir / ai_path.name
        if not ehr_path.exists():
            print(f"[skip] Missing EHR case for rPLT case {case_id}")
            continue

        ehr_text = read_text(ehr_path)
        ai_text = read_text(ai_path)

        reference_free_records.append(evaluator.evaluate_case(case_id, ehr_text, ai_text, None))
        combined_reference = build_combined_reference(case_id, reference_root)
        reference_based_records.append(
            evaluator.evaluate_case(case_id, ehr_text, ai_text, combined_reference)
        )
        print(f"[done] rPLT case {case_id}")

    pd.DataFrame(reference_free_records).to_csv(
        output_dir / "rplt_llm_v5_2_reference_free.csv", index=False
    )
    pd.DataFrame(reference_based_records).to_csv(
        output_dir / "rplt_llm_v5_2_reference_based.csv", index=False
    )


def evaluate_plt(
    evaluator: TriageLLMEvaluatorBlockwiseV5_2,
    ehr_dir: Path,
    ai_dir: Path,
    output_dir: Path,
) -> None:
    records = []

    for ai_path in sorted(ai_dir.glob("*.txt")):
        case_id = ai_path.stem
        ehr_path = ehr_dir / ai_path.name
        if not ehr_path.exists():
            print(f"[skip] Missing EHR case for PLT case {case_id}")
            continue

        records.append(evaluator.evaluate_case(case_id, read_text(ehr_path), read_text(ai_path), None))
        print(f"[done] PLT case {case_id}")

    pd.DataFrame(records).to_csv(output_dir / "plt_llm_v5_2_reference_free.csv", index=False)


def summarize_agreement(root: Path, output_dir: Path) -> None:
    rplt_human = root / "human_scores_average_ihai.csv"
    plt_human = root / "human_scores_average_llm_benchmark.csv"

    if rplt_human.exists():
        summarize_frameworks(
            str(rplt_human),
            {
                "rplt_reference_free": str(output_dir / "rplt_llm_v5_2_reference_free.csv"),
                "rplt_reference_based": str(output_dir / "rplt_llm_v5_2_reference_based.csv"),
            },
            str(output_dir / "agreement_summary_rplt_llm_judge_v5_2.csv"),
        )

    if plt_human.exists():
        summarize_frameworks(
            str(plt_human),
            {
                "plt_reference_free": str(output_dir / "plt_llm_v5_2_reference_free.csv"),
            },
            str(output_dir / "agreement_summary_plt_llm_judge_v5_2.csv"),
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run final v5.2 LLM-as-judge evaluation.")
    parser.add_argument("--root", default=os.environ.get("TRIAGE_EVAL_ROOT", os.getcwd()))
    parser.add_argument("--model", default=os.environ.get("OPENAI_MODEL", "gpt-5.2-chat"))
    parser.add_argument("--ehr-dir", default="ehr_cases")
    parser.add_argument("--rplt-dir", default="external_ai_outputs/in_house")
    parser.add_argument("--plt-dir", default="external_ai_outputs/benchmark")
    parser.add_argument("--reference-root", default="gold_standard_outputs")
    parser.add_argument("--output-dir", default="latest_llm/results")
    parser.add_argument("--skip-rplt", action="store_true")
    parser.add_argument("--skip-plt", action="store_true")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    output_dir = root / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    evaluator = TriageLLMEvaluatorBlockwiseV5_2(model_name=args.model)

    if not args.skip_rplt:
        evaluate_rplt(
            evaluator=evaluator,
            ehr_dir=root / args.ehr_dir,
            ai_dir=root / args.rplt_dir,
            reference_root=root / args.reference_root,
            output_dir=output_dir,
        )

    if not args.skip_plt:
        evaluate_plt(
            evaluator=evaluator,
            ehr_dir=root / args.ehr_dir,
            ai_dir=root / args.plt_dir,
            output_dir=output_dir,
        )

    summarize_agreement(root, output_dir)
    print(f"Saved LLM judge outputs to {output_dir}")


if __name__ == "__main__":
    main()
