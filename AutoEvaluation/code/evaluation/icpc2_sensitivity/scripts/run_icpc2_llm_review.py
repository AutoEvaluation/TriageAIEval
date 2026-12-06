#!/usr/bin/env python3
"""Run the frozen blinded ICPC-2 review prompt against an OpenAI-compatible API.

This optional reproducibility runner is not invoked by the local preparation
script. It requires explicit API credentials and writes raw, auditable JSONL.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path


PROMPT_VERSION = "icpc2_cleanup_prompt_v1.0"


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def read_codebook(path: Path) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    with path.open("r", encoding="utf-8-sig", errors="replace", newline="") as handle:
        for line in handle:
            if not line.lstrip().startswith('"'):
                continue
            values = next(csv.reader([line], delimiter=";"))
            if len(values) >= 2:
                rows.append({"code": values[0].strip(), "rubric": values[1].strip()})
    if len(rows) != 726:
        raise ValueError(f"Expected 726 official ICPC-2 codes, found {len(rows)}")
    return rows


def chunks(rows: list[dict[str, str]], size: int):
    for start in range(0, len(rows), size):
        yield rows[start : start + size]


def validate_response(payload: dict, batch: list[dict[str, str]], codebook: dict[str, str]) -> None:
    if payload.get("prompt_version") != PROMPT_VERSION:
        raise ValueError("Response prompt_version mismatch")
    response_rows = payload.get("rows")
    if not isinstance(response_rows, list) or len(response_rows) != len(batch):
        raise ValueError("Response row count mismatch")
    expected_ids = [row["mapping_row_id"] for row in batch]
    observed_ids = [row.get("mapping_row_id") for row in response_rows]
    if observed_ids != expected_ids:
        raise ValueError("Response mapping_row_id order mismatch")
    for row in response_rows:
        action = row.get("action")
        selected = row.get("selected_codes")
        if action not in {"keep", "change", "retain_a29", "exclude_source_artifact"}:
            raise ValueError(f"Invalid action for {row.get('mapping_row_id')}: {action}")
        if not isinstance(selected, list):
            raise ValueError("selected_codes must be a list")
        codes = [item.get("code") for item in selected]
        if len(codes) != len(set(codes)):
            raise ValueError("Duplicate selected code")
        if action == "exclude_source_artifact" and selected:
            raise ValueError("Artifact exclusion must have no selected codes")
        if action != "exclude_source_artifact" and not selected:
            raise ValueError("Non-artifact decision must select at least one code")
        if "A29" in codes and codes != ["A29"]:
            raise ValueError("A29 cannot be combined with another code")
        for item in selected:
            code = item.get("code")
            rubric = item.get("rubric")
            if code not in codebook or codebook[code] != rubric:
                raise ValueError(f"Invalid code/rubric pair: {code} / {rubric}")


def main(args: argparse.Namespace) -> None:
    root = Path(__file__).resolve().parents[1]
    scope_path = args.scope or root / "data/icpc/icpc2_llm_review_scope.csv"
    codebook_path = args.codebook or root / "data/icpc/icpc-2e-v7.0-shorttitle-csv.txt"
    system_path = args.system_prompt or root / "prompts/icpc2_cleanup_system_prompt.txt"
    template_path = args.user_template or root / "prompts/icpc2_cleanup_user_prompt_template.txt"
    output_path = args.output or root / "outputs/mapping_review/llm_icpc2_review_raw.jsonl"

    rows = read_rows(scope_path)
    if args.limit is not None:
        rows = rows[: args.limit]
    codebook_rows = read_codebook(codebook_path)
    codebook = {row["code"]: row["rubric"] for row in codebook_rows}
    system_prompt = system_path.read_text(encoding="utf-8")
    user_template = template_path.read_text(encoding="utf-8")

    if args.dry_run:
        preview = {
            "prompt_version": PROMPT_VERSION,
            "scope_path": str(scope_path),
            "scope_rows": len(rows),
            "codebook_path": str(codebook_path),
            "codebook_rows": len(codebook_rows),
            "batch_size": args.batch_size,
            "n_batches": (len(rows) + args.batch_size - 1) // args.batch_size,
            "first_mapping_row_id": rows[0]["mapping_row_id"] if rows else None,
            "system_prompt_sha256": file_sha256(system_path),
            "user_template_sha256": file_sha256(template_path),
            "codebook_sha256": file_sha256(codebook_path),
        }
        print(json.dumps(preview, indent=2))
        return

    try:
        from openai import OpenAI
    except ImportError as exc:
        raise SystemExit("Install openai>=1.0 in the API environment before running this script.") from exc

    api_key = os.environ.get("OPENAI_API_KEY", "")
    endpoint = os.environ.get("OPENAI_ENDPOINT") or os.environ.get("OPENAI_CHAT_ENDPOINT")
    model = args.model or os.environ.get("OPENAI_DEPLOYMENT") or os.environ.get("OPEN_CHAT_MODEL")
    if not api_key or not model:
        raise SystemExit("Set OPENAI_API_KEY and OPENAI_DEPLOYMENT, or pass --model.")

    completed: set[str] = set()
    if output_path.exists() and args.resume:
        for line in output_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                completed.add(json.loads(line)["batch_id"])

    client_kwargs = {"api_key": api_key}
    if endpoint:
        client_kwargs["base_url"] = endpoint
    client = OpenAI(**client_kwargs)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("a", encoding="utf-8") as handle:
        for batch_number, batch in enumerate(chunks(rows, args.batch_size), start=1):
            batch_id = f"{PROMPT_VERSION}_batch_{batch_number:04d}"
            if batch_id in completed:
                continue
            user_prompt = user_template.replace(
                "{{OFFICIAL_CODEBOOK_JSON}}",
                json.dumps(codebook_rows, ensure_ascii=False, separators=(",", ":")),
            ).replace(
                "{{MAPPING_ROWS_JSON}}",
                json.dumps(batch, ensure_ascii=False, separators=(",", ":")),
            )
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                response_format={"type": "json_object"},
                max_completion_tokens=args.max_completion_tokens,
            )
            raw = response.choices[0].message.content or ""
            parsed = json.loads(raw)
            validate_response(parsed, batch, codebook)
            record = {
                "batch_id": batch_id,
                "created_at_utc": datetime.now(timezone.utc).isoformat(),
                "model_or_deployment": model,
                "endpoint_configured": bool(endpoint),
                "request_parameters": {
                    "batch_size": len(batch),
                    "response_format": "json_object",
                    "max_completion_tokens": args.max_completion_tokens,
                    "temperature": "service_default_not_set",
                },
                "prompt_version": PROMPT_VERSION,
                "system_prompt_sha256": file_sha256(system_path),
                "user_template_sha256": file_sha256(template_path),
                "codebook_sha256": file_sha256(codebook_path),
                "input_mapping_row_ids": [row["mapping_row_id"] for row in batch],
                "response": parsed,
            }
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()
            print(f"completed {batch_id}: {len(batch)} rows")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope", type=Path)
    parser.add_argument("--codebook", type=Path)
    parser.add_argument("--system-prompt", type=Path)
    parser.add_argument("--user-template", type=Path)
    parser.add_argument("--model")
    parser.add_argument("--batch-size", type=int, default=15)
    parser.add_argument("--max-completion-tokens", type=int, default=8000)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    return parser


if __name__ == "__main__":
    main(build_parser().parse_args())
