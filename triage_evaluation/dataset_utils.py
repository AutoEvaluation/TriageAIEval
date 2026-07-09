import re
import zipfile
import csv
from pathlib import Path
from typing import Dict, List, Optional


_SECTION_ORDER = [
    "TRIAGE CHAT",
    "TRIAGE LEVEL",
    "DIAGNOSIS",
    "DIFFERENTIAL DIAGNOSIS",
    "AI GENERATED SUMMARY",
]


def _normalize_lines(text: str) -> List[str]:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    return [line.strip() for line in text.splitlines() if line.strip()]


def _extract_docx_lines(path: Path) -> List[str]:
    with zipfile.ZipFile(path) as zf:
        xml = zf.read("word/document.xml").decode("utf-8", errors="replace")
    text = re.sub(r"<w:tab/>", "\t", xml)
    text = re.sub(r"</w:p>", "\n", text)
    text = re.sub(r"<[^>]+>", "", text)
    text = (
        text.replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", '"')
        .replace("&apos;", "'")
    )
    return _normalize_lines(text)


def _canonical_heading(line: str) -> Optional[str]:
    lower = line.strip().lower()
    mapping = {
        "triage chat": "TRIAGE CHAT",
        "triage level": "TRIAGE LEVEL",
        "diagnosis": "DIAGNOSIS",
        "differential diagnosis": "DIFFERENTIAL DIAGNOSIS",
        "ai generated summary": "AI GENERATED SUMMARY",
    }
    return mapping.get(lower)


def _extract_ai_turns(text: str) -> List[str]:
    compact = re.sub(r"\s+", " ", text).strip()
    turns = re.findall(r"AI:\s*(.*?)(?=\s+(?:P:|AI:)\s*|$)", compact, flags=re.DOTALL)
    return [re.sub(r"\s+", " ", turn).strip() for turn in turns if turn.strip()]


def extract_ai_chat_only(text: str) -> str:
    sections = parse_structured_sections(text)
    chat = sections.get("TRIAGE CHAT", "")
    turns = _extract_ai_turns(chat)
    return "\n".join(f"AI: {turn}" for turn in turns)


def extract_ai_authored_for_doctor(text: str) -> str:
    sections = parse_structured_sections(text)
    parts: List[str] = []

    ai_chat = extract_ai_chat_only(text)
    if ai_chat:
        parts.append("TRIAGE CHAT")
        parts.append(ai_chat)

    for heading in _SECTION_ORDER[1:]:
        value = sections.get(heading, "").strip()
        if value:
            parts.append(heading)
            parts.append(value)

    return "\n\n".join(parts).strip()


def parse_structured_sections(text: str) -> Dict[str, str]:
    sections: Dict[str, List[str]] = {heading: [] for heading in _SECTION_ORDER}
    current: Optional[str] = None

    for line in _normalize_lines(text):
        heading = _canonical_heading(line)
        if heading:
            current = heading
            continue
        if current:
            sections[current].append(line)

    return {
        heading: "\n".join(lines).strip()
        for heading, lines in sections.items()
        if lines
    }


def _case_blocks(lines: List[str], source: str) -> List[List[str]]:
    if source == "in_house":
        pattern = re.compile(r"^Case\s+\d+:")
    elif source == "benchmark":
        pattern = re.compile(r"^Case\s+\d+$")
    else:
        raise ValueError(f"Unknown source: {source}")

    blocks: List[List[str]] = []
    current: List[str] = []
    for line in lines:
        if pattern.match(line):
            if current:
                blocks.append(current)
            current = [line]
        elif current:
            current.append(line)
    if current:
        blocks.append(current)
    return blocks


def _parse_case_block(block: List[str], hadm_id: str) -> str:
    sections: Dict[str, List[str]] = {}
    current: Optional[str] = None

    for line in block[1:]:
        heading = _canonical_heading(line)
        if heading:
            current = heading
            sections.setdefault(current, [])
            continue

        if current is None:
            continue

        if current == "TRIAGE CHAT" and line in {"Basic information", "colnames", "contents"}:
            continue
        if current == "TRIAGE CHAT" and line.startswith("• "):
            continue

        sections[current].append(line)

    parts = []
    for heading in _SECTION_ORDER:
        lines = sections.get(heading)
        if lines:
            parts.append(heading)
            parts.append("\n".join(lines).strip())

    return "\n\n".join(parts).strip() + "\n"


def parse_docx_cases(docx_path: str, source: str, mapping_csv: Optional[str] = None) -> Dict[str, str]:
    path = Path(docx_path)
    lines = _extract_docx_lines(path)
    blocks = _case_blocks(lines, source)
    cases: Dict[str, str] = {}

    mapping = None
    if source == "benchmark":
        if mapping_csv is None:
            raise ValueError("mapping_csv is required for benchmark cases")
        mapping = {}
        with open(mapping_csv, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                mapping[int(row["case_num"])] = str(row["hadm_id"])

    for block in blocks:
        header = block[0]
        if source == "in_house":
            match = re.search(r"Admission\s+(\d+)", header)
            if not match:
                raise ValueError(f"Could not find Admission ID in header: {header}")
            hadm_id = match.group(1)
        else:
            match = re.search(r"Case\s+(\d+)", header)
            if not match or mapping is None:
                raise ValueError(f"Could not find case number in header: {header}")
            case_num = int(match.group(1))
            hadm_id = str(mapping[case_num])

        cases[hadm_id] = _parse_case_block(block, hadm_id)

    return cases


def write_case_folder(cases: Dict[str, str], output_dir: str) -> None:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    for hadm_id, text in sorted(cases.items()):
        (out / f"{hadm_id}.txt").write_text(text, encoding="utf-8")
