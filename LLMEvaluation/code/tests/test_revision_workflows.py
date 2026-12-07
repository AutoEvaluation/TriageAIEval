"""Offline regression checks using synthetic cases and scores."""

import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest

import pandas as pd

CODE = Path(__file__).resolve().parents[1]
REPO = CODE.parents[1]
sys.path.insert(0, str(CODE))

from triage_evaluation.llm_evaluator.evaluator_triage_blockwise_claude_v5_2 import (
    TriageClaudeEvaluatorBlockwiseV5_2,
)


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class RevisionWorkflowTests(unittest.TestCase):
    def test_claude_prompts_render_and_complete_scores_are_required(self):
        evaluator = object.__new__(TriageClaudeEvaluatorBlockwiseV5_2)
        evaluator.model_name = "synthetic-model"
        groups = [
            ["Medical_Jargon", "Clarity", "Fluency", "Coherence", "Relevance"],
            ["Diagnosis_Accuracy", "Question_Sufficiency", "Triage_Advice_Safety"],
            ["Completeness", "SBAR_Adherence", "Prudence", "Brevity"],
        ]
        prompts = []

        def invoke(prompt):
            import json
            keys = groups[len(prompts)]
            prompts.append(prompt)
            return json.dumps({key: {"Score": 4, "Explanation": "Synthetic assessment"}
                               for key in keys})

        evaluator._invoke = invoke
        result = evaluator.evaluate_case("synthetic", "Synthetic source", "AI: Synthetic dialogue",
                                         "Reference A and reference B")
        self.assertEqual(len([key for key in result if key.endswith("_Score")]), 12)
        self.assertEqual(len(prompts), 3)
        self.assertIn("Reference A and reference B", prompts[1])
        self.assertIn("Reference A and reference B", prompts[2])
        evaluator._invoke = lambda prompt: "{}"
        with self.assertRaises(ValueError):
            evaluator.evaluate_case("synthetic", "Synthetic source", "AI: Synthetic dialogue")

    def test_repeat_aggregation_and_combined_references(self):
        runner = load_module("claude_runner", CODE / "scripts/run_claude_judge_v5_2_repeated.py")
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for folder, value in [("hpf", "Reference A"), ("mahmoud", "Reference B")]:
                (root / folder).mkdir()
                (root / folder / "synthetic.txt").write_text(value)
            reference = runner.build_combined_reference("synthetic", root)
            self.assertIn("Reference A", reference)
            self.assertIn("Reference B", reference)
            records = pd.DataFrame({
                "mode": ["plt_reference_free"] * 7, "case_id": ["synthetic"] * 7,
                "run_index": range(1, 8), "provider": ["synthetic"] * 7,
                "model_name": ["synthetic"] * 7, "prompt_version": ["blockwise_v5_2"] * 7,
                "gold_standard_used": [False] * 7,
                "Patient_Clarity_Score": [1, 2, 3, 4, 5, 6, 6],
            })
            records.to_csv(root / "raw.csv", index=False)
            result = runner.aggregate_runs(root / "raw.csv", root / "median.csv")
            self.assertEqual(result.n_successful_runs.iloc[0], 7)
            self.assertEqual(result.Patient_Clarity_Score.iloc[0], 4)

    def test_outcome_threshold_and_death_priority(self):
        module = load_module("downstream", REPO / "AutoEvaluation/code/evaluation/downstream_outcomes/extract_downstream_outcomes.py")
        frame = pd.DataFrame({
            "ed_disposition": ["ADMITTED"] * 4 + ["HOME"],
            "hospital_expire_flag": [0, 0, 1, 0, 0],
            "deathtime": [pd.NaT] * 5,
            "hadm_id": [1, 2, 3, 4, None],
            "icu_stay_count": [1, 1, 1, 0, 0],
            "completed_icu_days": [7, 8, 8, None, None],
        })
        result = module.classify(frame)
        self.assertEqual(result.outcome_category.tolist(), [
            "Hospitalization with short ICU stay", "Hospitalization with prolonged ICU stay",
            "Death", "Hospitalization without ICU", "Discharge home",
        ])
        icu = pd.DataFrame({"hadm_id": [1, 1, 2], "los": [4, 3.999, 8]})
        durations = module.summarize_icu(icu).set_index("hadm_id")
        self.assertEqual(durations.loc[1, "completed_icu_days"], 7)
        self.assertEqual(durations.loc[2, "completed_icu_days"], 8)


if __name__ == "__main__":
    unittest.main()
