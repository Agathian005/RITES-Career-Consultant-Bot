import re
from pathlib import Path
from typing import Any
import fitz


# ── Text cleaning ──────────────────────────────────────────────────────────

BROKEN_WORD = re.compile(r"([a-z])[\-\u2010\u2011\u2012\u2013\u2014\u2015]\s*\n\s*([a-z])")
BROKEN_LINE = re.compile(r"\n{2,}")
LIGATURE_FIX = {
    "ﬁ": "fi", "ﬂ": "fl", "ﬃ": "ffi", "ﬄ": "ffl",
    "ﬀ": "ff", "Ĳ": "IJ", "ĳ": "ij", "ſ": "s",
}
MULTI_SPACE = re.compile(r"[ \t]{2,}")
BULLET_LINE = re.compile(r"^[ \t]*[•●▪➢▶▸◦‣⦿○\-\*\+][ \t]")
LEADING_PUNCT = re.compile(r"^[,.:;)\]]+")
TRAILING_PUNCT = re.compile(r"^[,.:;(\[]+", re.MULTILINE)
NUM_LIST = re.compile(r"^[ \t]*(?:\d+\.\s*|\d+\)\s*|[a-zA-Z]\.\s*|[a-zA-Z]\)\s*|\(\d+\)\s*|\(\w\)\s*)")


def fix_ligatures(text: str) -> str:
    for lig, repl in LIGATURE_FIX.items():
        text = text.replace(lig, repl)
    return text


def fix_common_ocr(text: str) -> str:
    text = re.sub(r"(?<=\d)[,](?=\d)", "", text)
    text = text.replace("|", "I")
    text = re.sub(r"([a-z])\(([a-z])", r"\1 (\2", text)
    text = re.sub(r"\)([a-zA-Z])", r") \1", text)
    text = re.sub(r"([0-9])([A-Za-z])", r"\1 \2", text)
    text = re.sub(r"([A-Za-z])([0-9])", r"\1 \2", text)
    return text


def merge_hyphenated_words(text: str) -> str:
    return BROKEN_WORD.sub(r"\1\2", text)


def detect_bullet(text: str) -> bool:
    return bool(BULLET_LINE.match(text))


def detect_numbered_list(text: str) -> bool:
    return bool(NUM_LIST.match(text))


def detect_heading(text: str) -> bool:
    patterns = [
        r"^(?:ADVERTISEMENT|ADVT|VACANCY|ANNEXURE|SECTION|IMPORTANT|NOTE|TERMS|CONDITIONS|ELIGIBILITY|QUALIFICATION|EXPERIENCE|SALARY|PAY\s*SCALE|REMUNERATION|AGE|TENURE|DURATION|PERIOD|LOCATION|POSTING|SELECTION|APPLICATION|HOW\s+TO\s+APPLY|REQUIRED\s+DOCUMENTS|GENERAL\s+(?:INSTRUCTIONS|CONDITIONS|TERMS)|CONTACT|SCHEDULE|INTERVIEW)",
        r"^\d+\.?\s+(?:POST|VACANCY|ADVERTISEMENT|ELIGIBILITY|QUALIFICATION|EXPERIENCE|SALARY|AGE|TENURE|LOCATION|SELECTION|APPLICATION|GENERAL|TERMS|CONDITIONS|IMPORTANT|SCHEDULE)",
        r"^(?:VC\s*(?:No|Number|REF)|Vacancy\s*(?:No|Number|Reference)|Advt?\s*(?:No|Number|Ref))\s*[:\-]?\s*",
    ]
    for pat in patterns:
        if re.search(pat, text.strip(), re.IGNORECASE):
            return True
    return False


def is_table_row(text: str) -> bool:
    return text.count("\t") >= 2 or text.count("  ") >= 3


def normalize_bullet(line: str) -> str:
    line = BULLET_LINE.sub("• ", line)
    return line.strip()


def clean_text(raw: str) -> str:
    if not raw:
        return ""
    text = fix_ligatures(raw)
    text = merge_hyphenated_words(text)
    text = fix_common_ocr(text)
    text = re.sub(r"\s*\n\s*", "\n", text)
    text = MULTI_SPACE.sub(" ", text)
    text = text.strip()
    return text


def structure_text(text: str) -> str:
    lines = text.split("\n")
    out: list[str] = []
    in_table = False
    i = 0

    while i < len(lines):
        line = lines[i].strip()
        if not line:
            out.append("")
            i += 1
            continue

        if detect_heading(line):
            if out and out[-1] != "":
                out.append("")
            out.append(f"## {line}")
            out.append("")
            i += 1
            continue

        if detect_bullet(line):
            out.append(normalize_bullet(line))
            i += 1
            continue

        if detect_numbered_list(line):
            out.append(line)
            i += 1
            continue

        if is_table_row(line):
            cells = [c.strip() for c in re.split(r"\t|\s{3,}", line) if c.strip()]
            if cells:
                out.append("| " + " | ".join(cells) + " |")
            i += 1
            continue

        if len(line) > 120:
            out.append(line)
            i += 1
            continue

        next_lines: list[str] = [line]
        j = i + 1
        while j < len(lines):
            nxt = lines[j].strip()
            if not nxt or detect_heading(nxt) or detect_bullet(nxt) or detect_numbered_list(nxt) or is_table_row(nxt):
                break
            next_lines.append(nxt)
            j += 1

        merged = " ".join(next_lines)
        merged = re.sub(r"\s+", " ", merged).strip()
        out.append(merged)
        i = j

    return "\n".join(out)


def convert_tables_to_markdown(text: str) -> str:
    lines = text.split("\n")
    result: list[str] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        if "|" in line and line.count("|") >= 2:
            rows = [line]
            i += 1
            while i < len(lines) and "|" in lines[i] and lines[i].count("|") >= 2:
                rows.append(lines[i])
                i += 1
            if len(rows) >= 2:
                header_cells = [c.strip() for c in rows[0].split("|") if c.strip()]
                separator = "| " + " | ".join(["---"] * len(header_cells)) + " |"
                result.append(rows[0])
                result.append(separator)
                for row in rows[1:]:
                    result.append(row)
                result.append("")
            else:
                result.extend(rows)
        else:
            result.append(line)
            i += 1
    return "\n".join(result)


def parse_pdf_blocks(pdf_path: str | Path) -> list[dict[str, Any]]:
    doc = fitz.open(str(pdf_path))
    all_blocks: list[dict[str, Any]] = []

    for page_num, page in enumerate(doc, start=1):
        blocks = page.get_text("blocks")
        for block in blocks:
            x0, y0, x1, y1 = block[:4]
            text = (block[4] or "").strip()
            block_type = block[6]
            if not text:
                continue
            cleaned = clean_text(text)
            if not cleaned:
                continue
            all_blocks.append({
                "page": page_num,
                "bbox": {"x0": round(x0, 1), "y0": round(y0, 1),
                         "x1": round(x1, 1), "y1": round(y1, 1)},
                "type": "text" if block_type == 0 else "image",
                "text": cleaned,
            })

    doc.close()
    return all_blocks


def blocks_to_text(blocks: list[dict[str, Any]]) -> str:
    return "\n".join(b["text"] for b in blocks if b["type"] == "text")


def blocks_with_layout(blocks: list[dict[str, Any]]) -> str:
    return "\n\n".join(b["text"] for b in blocks if b["type"] == "text")


def parse_pdf_full(pdf_path: str | Path) -> dict[str, Any]:
    blocks = parse_pdf_blocks(pdf_path)
    raw_full = blocks_to_text(blocks)
    structured = structure_text(raw_full)
    structured = convert_tables_to_markdown(structured)

    return {
        "file": str(pdf_path),
        "total_blocks": len(blocks),
        "blocks": blocks,
        "full_text": raw_full,
        "formatted_text": structured,
    }


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        result = parse_pdf_full(sys.argv[1])
        print(result["formatted_text"])
