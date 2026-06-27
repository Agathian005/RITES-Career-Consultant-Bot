import re
from typing import Any

VACANCY_REF_PATTERN = re.compile(
    r"(?<!\w)([A-Z]{2,5}\s*/\s*\d{1,3}\s*/\s*\d{2,4})(?!\w)"
)

SECTION_HEADINGS = re.compile(
    r"^(ADVT\.?\s*(?:NO\.?|REF\.?|No\.?)?"
    r"|Vacancy\s*(?:No\.?|Reference|Number)?"
    r"|Advertisement\s*(?:No\.?|Reference)?)"
    r".*$",
    re.IGNORECASE,
)

SPLIT_MARKERS = [
    re.compile(r"^(?:ADVT|Advt)[.\s]*?(?:No|no)[.\s]*?\d+"),
    re.compile(r"^Adverti[cs]ement\s+(?:No|Number|Ref)[.\s]*?\d+"),
    re.compile(r"^(?:ANNEXURE|Annexure)[-\s]*[IVXLCDM]+"),
]

COMMON_FALSE_POSITIVES = {"PDF", "HTTP", "HTTPS", "WWW", "RITES", "WWW"}


def is_likely_vacancy_header(text: str) -> bool:
    if not text or len(text) > 200:
        return False
    if text.strip().upper() in COMMON_FALSE_POSITIVES:
        return False
    if VACANCY_REF_PATTERN.search(text):
        return True
    if SECTION_HEADINGS.match(text.strip()):
        return True
    for pat in SPLIT_MARKERS:
        if pat.match(text.strip()):
            return True
    return False


def detect_vacancy_refs(text: str) -> list[str]:
    matches = VACANCY_REF_PATTERN.findall(text)
    cleaned: list[str] = []
    for m in matches:
        normalised = re.sub(r"\s*/\s*", "/", m.strip())
        if normalised not in cleaned:
            cleaned.append(normalised)
    return cleaned


def split_into_vacancies(blocks: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    split_indices: list[int] = []
    for i, block in enumerate(blocks):
        text = block.get("text", "").strip()
        if is_likely_vacancy_header(text) and VACANCY_REF_PATTERN.search(text):
            split_indices.append(i)

    if not split_indices:
        return [blocks]

    vacancies: list[list[dict[str, Any]]] = []
    for idx, start in enumerate(split_indices):
        end = split_indices[idx + 1] if idx + 1 < len(split_indices) else len(blocks)
        vacancy_blocks = blocks[start:end]
        vacancies.append(vacancy_blocks)

    if split_indices[0] > 0:
        preamble = blocks[: split_indices[0]]
        if any(b["text"].strip() for b in preamble):
            vacancies.insert(0, preamble)

    return vacancies


def detect_vacancies_in_pdf(pdf_data: dict[str, Any]) -> list[dict[str, Any]]:
    from extractor.parser import clean_text, structure_text, convert_tables_to_markdown

    blocks = pdf_data.get("blocks", [])
    text_blocks = [b for b in blocks if b["type"] == "text"]

    vacancy_groups = split_into_vacancies(text_blocks)

    results: list[dict[str, Any]] = []
    for group in vacancy_groups:
        full_text = "\n".join(b["text"] for b in group if b["text"])

        cleaned = clean_text(full_text)
        formatted = structure_text(cleaned)
        formatted = convert_tables_to_markdown(formatted)

        refs = detect_vacancy_refs(full_text)
        results.append({
            "blocks": group,
            "full_text": full_text,
            "formatted_text": formatted,
            "detected_refs": refs,
        })
    return results


if __name__ == "__main__":
    sample = (
        "Details for YP/16/26 are as follows.\n"
        "Some content here.\n"
        "Now YP/17/26 starts here.\n"
        "More content.\n"
    )
    print("Refs found:", detect_vacancy_refs(sample))
