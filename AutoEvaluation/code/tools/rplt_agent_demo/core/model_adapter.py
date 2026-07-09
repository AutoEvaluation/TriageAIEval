from __future__ import annotations

import importlib.util
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .paths import PHASE4_MODELS, PHASE4_TRAIN_DATA, PHASE9_INFERENCE_UTILS


ESI_TO_SUGGESTION = {
    1: "Call an ambulance",
    2: "Seek Emergency Care",
    3: "Seek Urgent Medical Care",
    4: "See Primary Care, Non Urgent",
    5: "Self Care",
}


@dataclass
class PredictionResult:
    predicted_esi: int
    suggestion: str
    model_name: str
    probabilities: dict[str, float]


def _load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load module from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Phase4RandomForestAdapter:
    """Lazy loader for the frozen phase4 RF bundle."""

    def __init__(self) -> None:
        self._loaded = False

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return

        utils = _load_module(PHASE9_INFERENCE_UTILS, "ed_triage_phase4_utils")
        joblib, _np, pd = utils.load_runtime_dependencies()
        train_df = pd.read_csv(
            PHASE4_TRAIN_DATA,
            usecols=["age", "pain"],
            low_memory=False,
        )
        bundle = joblib.load(PHASE4_MODELS)

        self._utils = utils
        self._pd = pd
        self._bundle = bundle
        self._training_features = list(bundle["features"])
        self._scale_cols = list(bundle.get("scale_cols", []))
        self._training_medians = utils.compute_training_medians(train_df, pd)
        self._loaded = True

    def predict(self, structured_row: dict[str, Any]) -> PredictionResult:
        self._ensure_loaded()

        df = self._pd.DataFrame([structured_row])
        X = self._utils.build_validation_features(
            df,
            self._training_features,
            self._pd,
            self._training_medians,
        )
        rf = self._bundle["rf"]
        pred = int(rf.predict(X.values)[0])
        proba = rf.predict_proba(X.values)[0]
        probabilities = {
            f"esi_{int(label)}": float(score)
            for label, score in zip(rf.classes_, proba)
        }
        return PredictionResult(
            predicted_esi=pred,
            suggestion=ESI_TO_SUGGESTION[pred],
            model_name="Phase4 Random Forest",
            probabilities=probabilities,
        )
