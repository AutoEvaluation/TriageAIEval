#!/usr/bin/env python3
from __future__ import annotations

import math
import os
import re
from itertools import combinations
from typing import Any

import numpy as np


DEFAULT_BIOCLINICALBERT_MODEL = "emilyalsentzer/Bio_ClinicalBERT"

DIAGNOSIS_SPLIT_RE = re.compile(r"\s*(?:\||;|\r?\n)+\s*")
LEADING_MARKER_RE = re.compile(
    r"^\s*(?:[-*]+|\(?\d+[\).:-]|(?:primary|main|differential)\s+diagnosis\s*:)\s*",
    flags=re.IGNORECASE,
)


def clean_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and math.isnan(value):
        return ""
    text = str(value).strip()
    return "" if text.lower() == "nan" else text


def normalize_item(value: Any) -> str:
    text = clean_text(value)
    if not text:
        return ""
    text = re.sub(r"\s+", " ", text)
    text = LEADING_MARKER_RE.sub("", text)
    return text.strip(" ,;|")


def split_diagnosis_items(value: Any) -> list[str]:
    text = clean_text(value)
    if not text:
        return []
    text = text.replace("\u2022", "\n")
    text = re.sub(r"\s+(?=\d+[\).]\s+)", "\n", text)
    items: list[str] = []
    seen: set[str] = set()
    for part in DIAGNOSIS_SPLIT_RE.split(text):
        item = normalize_item(part)
        key = item.casefold()
        if item and key not in seen:
            items.append(item)
            seen.add(key)
    return items


def diagnosis_item_set(primary: Any, differential: Any) -> list[str]:
    items: list[str] = []
    seen: set[str] = set()
    for item in [normalize_item(primary), *split_diagnosis_items(differential)]:
        key = item.casefold()
        if item and key not in seen:
            items.append(item)
            seen.add(key)
    return items


class BioClinicalBertEmbedder:
    def __init__(
        self,
        model_id: str = DEFAULT_BIOCLINICALBERT_MODEL,
        *,
        batch_size: int = 16,
        max_length: int = 128,
        local_files_only: bool = True,
        device: str | None = None,
    ) -> None:
        self.model_id = model_id
        self.batch_size = batch_size
        self.max_length = max_length
        self.local_files_only = local_files_only
        self.device_name = device
        self._tokenizer = None
        self._model = None
        self._torch = None

    def _load(self) -> None:
        if self._model is not None:
            return
        if self.local_files_only:
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
        os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
        try:
            import torch
            from transformers import AutoModel, AutoTokenizer
            from transformers.utils import logging as hf_logging
        except ImportError as exc:
            raise RuntimeError(
                "BioClinicalBERT scoring requires torch and transformers in the active Python environment."
            ) from exc

        hf_logging.set_verbosity_error()
        device = self.device_name or ("cuda" if torch.cuda.is_available() else "cpu")
        self._torch = torch
        self._tokenizer = AutoTokenizer.from_pretrained(
            self.model_id,
            local_files_only=self.local_files_only,
        )
        self._model = AutoModel.from_pretrained(
            self.model_id,
            local_files_only=self.local_files_only,
            use_safetensors=False,
        ).to(device)
        self._model.eval()
        self.device_name = device

    def encode(self, texts: list[str]) -> np.ndarray:
        cleaned = [clean_text(text) for text in texts]
        if not cleaned:
            return np.zeros((0, 0), dtype=np.float32)
        self._load()
        assert self._torch is not None
        assert self._tokenizer is not None
        assert self._model is not None
        torch = self._torch
        vectors = []
        with torch.no_grad():
            for start in range(0, len(cleaned), self.batch_size):
                batch = cleaned[start : start + self.batch_size]
                encoded = self._tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                )
                encoded = {key: value.to(self.device_name) for key, value in encoded.items()}
                output = self._model(**encoded)
                hidden = output.last_hidden_state
                mask = encoded["attention_mask"].unsqueeze(-1).float()
                pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
                pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
                vectors.append(pooled.cpu().numpy())
        return np.vstack(vectors).astype(np.float32)


def _safe_float(value: float) -> float:
    if math.isnan(value):
        return float("nan")
    return float(value)


def _summary(prefix: str, values: list[float]) -> dict[str, float]:
    arr = np.array([value for value in values if not math.isnan(value)], dtype=np.float64)
    if arr.size == 0:
        return {
            f"{prefix}_cosine_mean": float("nan"),
            f"{prefix}_cosine_median": float("nan"),
            f"{prefix}_cosine_sd": float("nan"),
            f"{prefix}_cosine_min": float("nan"),
            f"{prefix}_cosine_max": float("nan"),
        }
    return {
        f"{prefix}_cosine_mean": _safe_float(float(arr.mean())),
        f"{prefix}_cosine_median": _safe_float(float(np.median(arr))),
        f"{prefix}_cosine_sd": _safe_float(float(arr.std(ddof=0))),
        f"{prefix}_cosine_min": _safe_float(float(arr.min())),
        f"{prefix}_cosine_max": _safe_float(float(arr.max())),
    }


def _soft_set_similarity(left: np.ndarray, right: np.ndarray) -> float:
    if left.size == 0 or right.size == 0:
        return float("nan")
    sims = left @ right.T
    return float(0.5 * (sims.max(axis=1).mean() + sims.max(axis=0).mean()))


def _medoid_text(records: list[dict[str, Any]], embeddings: dict[int, np.ndarray]) -> tuple[str, int | None]:
    indexed = [(idx, records[idx]) for idx in embeddings]
    if not indexed:
        return "", None
    if len(indexed) == 1:
        idx, record = indexed[0]
        return clean_text(record["primary"]), int(record["repeat"])
    idxs = [idx for idx, _ in indexed]
    matrix = np.vstack([embeddings[idx] for idx in idxs])
    sims = matrix @ matrix.T
    means = (sims.sum(axis=1) - 1.0) / (len(idxs) - 1)
    best_idx = idxs[int(np.argmax(means))]
    return clean_text(records[best_idx]["primary"]), int(records[best_idx]["repeat"])


def _medoid_items(
    records: list[dict[str, Any]],
    item_embeddings: dict[str, np.ndarray],
) -> tuple[list[str], int | None]:
    nonempty = [(idx, record) for idx, record in enumerate(records) if record["items"]]
    if not nonempty:
        return [], None
    if len(nonempty) == 1:
        idx, record = nonempty[0]
        return list(record["items"]), int(record["repeat"])
    scores = []
    for idx, record in nonempty:
        left = np.vstack([item_embeddings[item] for item in record["items"]])
        pair_scores = []
        for other_idx, other in nonempty:
            if other_idx == idx:
                continue
            right = np.vstack([item_embeddings[item] for item in other["items"]])
            pair_scores.append(_soft_set_similarity(left, right))
        scores.append(float(np.nanmean(pair_scores)))
    best_position = int(np.nanargmax(scores))
    _, best_record = nonempty[best_position]
    return list(best_record["items"]), int(best_record["repeat"])


def score_diagnosis_records(
    records: list[dict[str, Any]],
    embedder: BioClinicalBertEmbedder,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    sorted_records = sorted(records, key=lambda row: int(row["repeat"]))
    primary_texts = [clean_text(record["primary"]) for record in sorted_records if clean_text(record["primary"])]
    unique_primary_texts = list(dict.fromkeys(primary_texts))
    primary_vectors = embedder.encode(unique_primary_texts) if unique_primary_texts else np.zeros((0, 0))
    primary_by_text = {text: primary_vectors[idx] for idx, text in enumerate(unique_primary_texts)}
    primary_by_record = {
        idx: primary_by_text[clean_text(record["primary"])]
        for idx, record in enumerate(sorted_records)
        if clean_text(record["primary"])
    }

    unique_items = list(dict.fromkeys(item for record in sorted_records for item in record["items"]))
    item_vectors = embedder.encode(unique_items) if unique_items else np.zeros((0, 0))
    item_embeddings = {item: item_vectors[idx] for idx, item in enumerate(unique_items)}

    pair_rows: list[dict[str, Any]] = []
    primary_pair_values: list[float] = []
    all_pair_values: list[float] = []
    for left_idx, right_idx in combinations(range(len(sorted_records)), 2):
        left = sorted_records[left_idx]
        right = sorted_records[right_idx]
        primary_sim = float("nan")
        if left_idx in primary_by_record and right_idx in primary_by_record:
            primary_sim = float(primary_by_record[left_idx] @ primary_by_record[right_idx])
            primary_pair_values.append(primary_sim)

        all_sim = float("nan")
        if left["items"] and right["items"]:
            left_matrix = np.vstack([item_embeddings[item] for item in left["items"]])
            right_matrix = np.vstack([item_embeddings[item] for item in right["items"]])
            all_sim = _soft_set_similarity(left_matrix, right_matrix)
            all_pair_values.append(all_sim)

        pair_rows.append(
            {
                "repeat_a": int(left["repeat"]),
                "repeat_b": int(right["repeat"]),
                "primary_dx_cosine": primary_sim,
                "all_dx_cosine": all_sim,
                "primary_dx_a": clean_text(left["primary"]),
                "primary_dx_b": clean_text(right["primary"]),
                "all_dx_items_a": " | ".join(left["items"]),
                "all_dx_items_b": " | ".join(right["items"]),
            }
        )

    primary_medoid_value, primary_medoid_repeat = _medoid_text(sorted_records, primary_by_record)
    all_medoid_items, all_medoid_repeat = _medoid_items(sorted_records, item_embeddings)
    nonempty_item_counts = [len(record["items"]) for record in sorted_records if record["items"]]

    score: dict[str, Any] = {
        "diagnosis_embedding_model": embedder.model_id,
        "primary_dx_n_nonmissing": len(primary_by_record),
        "primary_dx_medoid_repeat": primary_medoid_repeat,
        "primary_dx_medoid_value": primary_medoid_value,
        "all_dx_n_nonempty_sets": len(nonempty_item_counts),
        "all_dx_mean_item_count": float(np.mean(nonempty_item_counts)) if nonempty_item_counts else float("nan"),
        "all_dx_medoid_repeat": all_medoid_repeat,
        "all_dx_medoid_items": " | ".join(all_medoid_items),
    }
    score.update(_summary("primary_dx", primary_pair_values))
    score.update(_summary("all_dx", all_pair_values))
    return score, pair_rows
