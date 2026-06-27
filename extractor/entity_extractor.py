import re
import json
from pathlib import Path
from typing import Any


# ── Label patterns for full_text (original labels preserved) ────────────────

KNOWN_LABELS = [
    r"VC\s*(?:No|Number|REF|Reference)",
    r"Advertisement\s*(?:No|Number|Ref)?",
    r"Advt\.?\s*(?:No|Number|Ref)?",
    r"Vacancy\s*(?:No|Number|Reference)?",
    r"Post\s*(?:Name|Title)?",
    r"Name\s+of\s+(?:the\s+)?Post",
    r"Position",
    r"Number\s+of\s+(?:position|post|vacancies)s?\s*(?:\(s\))?(?:\s*&\s*Location|\s*&\s*Place)?",
    r"Location",
    r"Place\s+of\s+(?:Posting|Work|Duty)",
    r"Educational",
    r"Qualification",
    r"Essential\s*Qualification",
    r"Minimum\s*Qualification",
    r"Experience",
    r"Work\s*Experience",
    r"Professional\s*Experience",
    r"Total\s*Experience",
    r"No\.?\s*of\s+Years(?:\s+of\s+Post)?",
    r"Post[\s-]*Qualification\s*(?:Experience|Exp\.?)?",
    r"Area\s+of\s+Experience",
    r"Age\s*(?:Limit|Criteria|Requirement|Restriction|Bar)?",
    r"Salary",
    r"Pay\s*(?:Scale|Package)",
    r"Remuneration",
    r"Compensation",
    r"CTC",
    r"Consolidated\s*(?:Amount|Fee|Salary)?",
    r"Payment\s+for\s+Services",
    r"Tentative",
    r"Tenure\s*(?:of\s*(?:Engagement|Contract|Appointment))?",
    r"Engagement",
    r"Duration",
    r"Period\s*(?:of\s*(?:Engagement|Contract|Appointment))?",
    r"Contract\s*(?:Period|Duration|Tenure)?",
    r"Selection\s*(?:Process|Procedure|Method|Criteria)?",
    r"How\s+to\s*Apply",
    r"Application\s*(?:Procedure|Process|Instructions?|Fee)",
    r"Required\s*Documents",
    r"Documents\s*(?:Required|to\s+be\s+(?:submitted|attached))",
    r"General\s*(?:Instructions|Conditions|Terms)?",
    r"Terms\s+and\s+Conditions",
    r"Important\s*Dates?",
    r"Last\s*Date",
    r"Closing\s*Date",
    r"Date\s+of\s+(?:Advertisement|Interview)",
    r"Contact\s*(?:Details|Information|Person|Address)?",
    r"Email|E-?mail",
    r"Category",
    r"Note|Notes",
    r"Preference",
    r"Age",
    r"&?\s*Location",
]

LABEL_PATTERN = re.compile(
    r"^(" + "|".join(KNOWN_LABELS) + r")(?:\s|$|[:.\-])",
    re.IGNORECASE,
)

VC_REF = re.compile(
    r"([A-Z]{2,5})\s*/\s*(\d{1,3})\s*/\s*(\d{2,4})",
)

VC_REF_PREFIXED = re.compile(
    r"(?:VC\s*(?:No|Number|REF|Reference)\s*[:\-.\s]*"
    r"|Advertisement\s*(?:No|Number|Ref)\s*[:\-.\s]*"
    r"|Advt\.?\s*(?:No|Number|Ref)\s*[:\-.\s]*"
    r"|Vacancy\s*(?:No|Number|Reference)\s*[:\-.\s]*)\s*"
    r"([A-Z0-9]+/[0-9]+/[0-9]+)",
    re.IGNORECASE,
)

EMAIL_PATTERN = re.compile(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}")
DATE_DMY = re.compile(r"\b(\d{1,2})[-/.](\d{1,2})[-/.](\d{2,4})\b")
TENURE_VALUE = re.compile(r"(\d+\+?\s*(?:Year|Month|Week|Day)s?)", re.IGNORECASE)


# ── Helpers ─────────────────────────────────────────────────────────────────

def _clean(val: str | None) -> str | None:
    if val is None:
        return None
    val = re.sub(r"\s+", " ", val).strip()
    val = re.sub(r"^[:\-.\s]+|[:\-.\s]+$", "", val)
    return val if val else None


FIRST_CLASS = {
    "qualification", "educational", "essential", "minimum",
    "experience", "area", "work", "professional", "total",
    "salary", "pay", "payment", "remuneration", "consolidated",
    "age", "limit",
    "location", "place",
    "tenure", "tentative", "engagement", "duration", "contract",
    "selection", "process", "procedure",
    "application", "fee",
    "contact",
    "required", "documents",
    "preference",
    "note",
    "category",
    "date", "last", "closing",
}


def _key_score(key: str, target: str, related: set[str] | None = None) -> int:
    """
    Score how cleanly a section key matches a target field.
    10 = exact match, 5 = target + only related words,
    1 = target + unrelated words, 0 = no match.
    """
    if related is None:
        related = set()
    words = set(key.split("_"))
    # stemming: normalize plurals / variants
    if target not in words:
        return 0
    if key == target:
        return 10
    others = words - {target} - related
    # only count "other" field words — ignore stop-words like "of", "and", "the"
    field_others = {w for w in others if w in FIRST_CLASS}
    if not field_others:
        return 5
    return 1


_REJECT_CACHE: dict[str, re.Pattern] = {}


def _best(keywords: list[str], sections: dict[str, str], *,
          min_len: int = 5, related: dict[str, set[str]] | None = None,
          reject_content: str | None = None) -> str | None:
    """Pick the section whose key best matches one of *keywords.
    Returns cleaned content, or None.
    If *reject_content* is given, candidates whose content matches the
    regex pattern are skipped.
    """
    related = related or {}
    reject_re = None
    if reject_content:
        if reject_content not in _REJECT_CACHE:
            _REJECT_CACHE[reject_content] = re.compile(reject_content, re.IGNORECASE)
        reject_re = _REJECT_CACHE[reject_content]
    candidates: list[tuple[int, str, str]] = []
    for kw in keywords:
        for key, text in sections.items():
            score = _key_score(key, kw, related.get(kw))
            if score == 0:
                continue
            cleaned = re.sub(r"\s+", " ", text).strip()
            if len(cleaned) < min_len:
                continue
            if reject_re and reject_re.search(cleaned):
                continue
            candidates.append((score, key, cleaned))
    if not candidates:
        return None
    candidates.sort(key=lambda x: (-x[0], -len(x[2])))
    return candidates[0][2]


# ── Extract using full_text (original labels) ──────────────────────────────

def extract_sections_from_raw(text: str) -> dict[str, str]:
    """
    Split full_text into labelled sections using the original PDF labels.
    Handles multi-line labels where label words are on separate lines
    (e.g., "Educational" on line 1, "Qualification" on line 2).
    Returns dict like {"post_name": "Chief Engineer...", "qualification": "B.E...", ...}
    """
    lines = text.split("\n")
    n = len(lines)

    # Step 1: classify each line as label, content, or empty
    # For label lines, record both the matched label portion and any inline content
    is_label = [False] * n
    label_match_text: list[str | None] = [None] * n  # just the matched label portion
    label_inline: list[str | None] = [None] * n  # content after label on same line
    for i in range(n):
        stripped = lines[i].strip()
        if not stripped:
            continue
        m = LABEL_PATTERN.match(stripped)
        if m:
            raw_label = m.group(1).strip()
            after = stripped[m.end():].strip()
            if after and after.startswith(":") or after.startswith("-") or after.startswith("."):
                after = after[1:].strip()
            # Reject single-word labels with long inline content (false positives
            # from body text like "Experience in similar capacity of tunnel...")
            if after and " " not in raw_label and len(after) > 25:
                is_label[i] = False
                continue
            is_label[i] = True
            label_match_text[i] = raw_label
            label_inline[i] = after or None

    # Step 2: merge multi-line labels
    # Consecutive label lines WITHOUT inline content are merged (e.g. "Educational" + "Qualification").
    # A label line WITH inline content (e.g. "Location: Aizawl, Mizoram") starts its own group.
    merged_labels: list[tuple[int, str]] = []  # (start_idx, combined_label_text)
    i = 0
    while i < n:
        if is_label[i]:
            parts = [label_match_text[i] or lines[i].strip()]
            inline_parts: list[str] = []
            if label_inline[i]:
                inline_parts.append(label_inline[i])
            j = i + 1
            # Only merge with next label if current has NO inline content
            if not label_inline[i]:
                while j < n and is_label[j]:
                    parts.append(label_match_text[j] or lines[j].strip())
                    if label_inline[j]:
                        inline_parts.append(label_inline[j])
                        j += 1  # skip past this label too (it's consumed)
                        break
                    j += 1
            label_text = " ".join(parts)
            merged_labels.append((i, label_text, inline_parts))
            i = j
        else:
            i += 1

    # Step 3: extract content for each label range
    sections: dict[str, str] = {}
    for idx, (start_idx, label_text, inline_parts) in enumerate(merged_labels):
        end_idx = merged_labels[idx + 1][0] if idx + 1 < len(merged_labels) else n
        content_parts: list[str] = list(inline_parts)  # start with inline content from labels
        for k in range(start_idx + 1, end_idx):
            if k < n and not is_label[k]:
                content_parts.append(lines[k])
        content = "\n".join(content_parts).strip()
        norm_label = label_text.lower().replace(" ", "_").replace("-", "_")
        norm_label = re.sub(r"[^a-z0-9_]+", "_", norm_label).strip("_")
        sections[norm_label] = content

    # If no labels found, put everything in "general"
    if not merged_labels:
        sections["general"] = "\n".join(lines).strip()

    return sections


def extract_vacancy_no_from_sections(sections: dict[str, str]) -> str | None:
    for label in list(sections.keys()):
        if "vc" in label or "advt" in label or "advertisement" in label or "vacancy" in label:
            content = sections[label]
            m = VC_REF_PREFIXED.search(content)
            if m:
                raw = m.group(1).strip()
                return re.sub(r"\s*/\s*", "/", raw).upper()
            m = VC_REF.search(content)
            if m:
                return f"{m.group(1).upper()}/{m.group(2)}/{m.group(3)}"
    # fallback: search all sections
    for content in sections.values():
        m = VC_REF.search(content)
        if m:
            return f"{m.group(1).upper()}/{m.group(2)}/{m.group(3)}"
    return None


def extract_post_name_from_sections(sections: dict[str, str]) -> str | None:
    key = next((k for k in sections if "post" in k or "position" in k), None)
    if key:
        return _clean(sections[key][:200])
    return None


_QUAL_REJECT = r"\b(details.*experience|category\s+etc|suppression|forfeiture|certify.*documents)\b"


def extract_qualification_from_sections(sections: dict[str, str]) -> str | None:
    val = _best(["qualification"], sections, min_len=10,
                related={"qualification": {"educational", "essential", "minimum"}},
                reject_content=_QUAL_REJECT)
    return val[:600] if val else None


_EXP_REJECT = r"\b(AADHAR|PAN\s+Card|passport\s+(?:size|colour)|photograph|NOC\s*\(For\s+Govt|certificates?\s+submitted)\b"


def extract_experience_from_sections(sections: dict[str, str]) -> str | None:
    val = _best(["experience", "area"], sections, min_len=10,
                related={"experience": {"area", "work", "professional", "total", "years", "post"}},
                reject_content=_EXP_REJECT)
    return val[:800] if val else None


def extract_salary_from_sections(sections: dict[str, str]) -> str | None:
    val = _best(["salary", "pay", "payment", "remuneration", "consolidated"], sections, min_len=5,
                related={})
    if val and re.search(r"rs\.|inr|₹|level|matrix|\d[\d,]+", val, re.IGNORECASE):
        return val[:300]
    return None


def extract_location_from_sections(sections: dict[str, str]) -> str | None:
    val = _best(["location", "place"], sections, min_len=4,
                related={"location": {"place"}, "place": {"location"}})
    return val[:200] if val else None


def extract_age_limit_from_sections(sections: dict[str, str]) -> str | None:
    val = _best(["age"], sections, min_len=5,
                related={"age": {"limit"}})
    if val and re.search(r"\d{2}\s*years?", val, re.IGNORECASE):
        return val[:300]
    return None


def extract_tenure_from_sections(sections: dict[str, str]) -> str | None:
    val = _best(["tenure", "duration", "contract", "engagement"], sections, min_len=3,
                related={"tenure": {"duration", "contract", "tentative", "engagement"},
                         "duration": {"tenure", "contract", "tentative"},
                         "contract": {"tenure", "duration"},
                         "engagement": {"tenure", "tentative"}})
    if val and TENURE_VALUE.search(val):
        return val[:200]
    return None


def extract_dates_from_sections(sections: dict[str, str]) -> dict[str, str]:
    result: dict[str, str] = {}
    for key, text in sections.items():
        if not any(w in key for w in ["date", "last", "closing"]):
            continue
        dates = DATE_DMY.findall(text)
        for d in dates:
            date_str = f"{d[0]}/{d[1]}/{d[2]}"
            result[key.replace("_", " ").title()] = date_str
    if not result:
        for content in sections.values():
            dates = DATE_DMY.findall(content)
            if dates:
                d = dates[0]
                result["Date"] = f"{d[0]}/{d[1]}/{d[2]}"
                break
    return result


def extract_selection_from_sections(sections: dict[str, str]) -> str | None:
    val = _best(["selection"], sections, min_len=5,
                related={"selection": {"process", "procedure", "criteria", "method"}})
    return val[:500] if val else None


def extract_application_fee_from_sections(sections: dict[str, str]) -> str | None:
    val = _best(["fee"], sections, min_len=5)
    if val and re.search(r"rs\.|inr|₹|\d{3,}", val, re.IGNORECASE):
        return val[:200]
    return None


def extract_application_procedure_from_sections(sections: dict[str, str]) -> str | None:
    # Prefer "how_to" or "application" sections that don't have "fee"
    candidates: list[tuple[int, str, str]] = []
    for key, text in sections.items():
        if "fee" in key or "form" in key.lower():
            continue
        if not any(w in key for w in ["how_to", "application", "submission"]):
            continue
        cleaned = re.sub(r"\s+", " ", text).strip()
        if cleaned and len(cleaned) > 20:
            score = _key_score(key, "application",
                               related={"application": {"procedure", "process", "instructions"}})
            score = max(score, _key_score(key, "how_to"))
            candidates.append((score, key, cleaned))
    if candidates:
        candidates.sort(key=lambda x: (-x[0], -len(x[2])))
        return candidates[0][2][:800]
    return None


def extract_required_documents_from_sections(sections: dict[str, str]) -> str | None:
    val = _best(["document"], sections, min_len=10,
                related={"document": {"required"}})
    return val[:600] if val else None


def extract_contact_from_sections(sections: dict[str, str]) -> str | None:
    val = _best(["contact", "email"], sections, min_len=3,
                related={"contact": {"details", "information", "person", "address"}})
    if val:
        return val[:300]
    # fallback: find any email in any section
    for content in sections.values():
        emails = EMAIL_PATTERN.findall(content)
        if emails:
            return ", ".join(emails)
    return None


# ── Section splitting (from formatted_text) ─────────────────────────────────

SECTION_HEADING = re.compile(r"^##\s+(.+)", re.MULTILINE)


def split_into_sections(text: str) -> dict[str, str]:
    sections: dict[str, str] = {}
    current_heading = "general"
    current_lines: list[str] = []

    for line in text.split("\n"):
        hm = SECTION_HEADING.match(line)
        if hm:
            if current_lines:
                sections[current_heading] = "\n".join(current_lines).strip()
            current_heading = hm.group(1).strip().lower().replace(" ", "_")
            current_heading = re.sub(r"[^a-z0-9_]+", "_", current_heading).strip("_")
            current_lines = []
        else:
            current_lines.append(line)

    if current_lines:
        sections[current_heading] = "\n".join(current_lines).strip()

    return sections


# ── Main pipeline ──────────────────────────────────────────────────────────

def extract_entities(full_text: str) -> dict[str, Any]:
    sections_raw = extract_sections_from_raw(full_text)
    dates = extract_dates_from_sections(sections_raw)

    return {
        "vacancy_no": extract_vacancy_no_from_sections(sections_raw),
        "post_name": extract_post_name_from_sections(sections_raw),
        "qualification": extract_qualification_from_sections(sections_raw),
        "experience": extract_experience_from_sections(sections_raw),
        "salary": extract_salary_from_sections(sections_raw),
        "location": extract_location_from_sections(sections_raw),
        "age_limit": extract_age_limit_from_sections(sections_raw),
        "tenure": extract_tenure_from_sections(sections_raw),
        "dates": dates,
        "selection_process": extract_selection_from_sections(sections_raw),
        "application_fee": extract_application_fee_from_sections(sections_raw),
        "application_procedure": extract_application_procedure_from_sections(sections_raw),
        "required_documents": extract_required_documents_from_sections(sections_raw),
        "contact_details": extract_contact_from_sections(sections_raw),
        "sections_raw": sections_raw,
    }


def merge_table_metadata(extracted: dict[str, Any], table_row: dict[str, Any]) -> None:
    if not extracted.get("post_name") and table_row.get("title"):
        extracted["post_name"] = table_row["title"]
    if table_row.get("posting_date"):
        extracted["dates"]["Posting Date"] = table_row["posting_date"]
    if table_row.get("closing_date"):
        extracted["dates"]["Closing Date"] = table_row["closing_date"]
    extracted["posting_date"] = table_row.get("posting_date", "")
    extracted["closing_date"] = table_row.get("closing_date", "")
    extracted["doc_link"] = table_row.get("doc_link", "")
    extracted["_source"] = "pdf+table"


def process_vacancy_document(vacancy_data: dict[str, Any]) -> dict[str, Any]:
    full_text = vacancy_data.get("full_text", "")
    formatted_text = vacancy_data.get("formatted_text", full_text)

    entities = extract_entities(full_text)

    refs = vacancy_data.get("detected_refs", [])
    if not entities["vacancy_no"] and refs:
        entities["vacancy_no"] = refs[0]

    sections = split_into_sections(formatted_text)

    result = {
        "vacancy_no": entities["vacancy_no"],
        "post_name": entities["post_name"],
        "qualification": entities["qualification"],
        "experience": entities["experience"],
        "salary": entities["salary"],
        "location": entities["location"],
        "age_limit": entities["age_limit"],
        "tenure": entities["tenure"],
        "dates": entities["dates"],
        "selection_process": entities["selection_process"],
        "application_fee": entities["application_fee"],
        "application_procedure": entities["application_procedure"],
        "required_documents": entities["required_documents"],
        "contact_details": entities["contact_details"],
        "sections": sections,
        "full_text": full_text,
        "formatted_text": formatted_text,
    }
    return result


def make_vacancy_filename(vacancy_no: str | None, index: int) -> str:
    if vacancy_no:
        safe = re.sub(r"[\\/:*?\"<>|\s]", "_", vacancy_no)
        return f"{safe}.json"
    return f"vacancy_{index:03d}.json"


def save_vacancy_json(
    vacancy: dict[str, Any],
    output_dir: str | Path,
    index: int,
) -> Path:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    fname = make_vacancy_filename(vacancy.get("vacancy_no"), index)
    dest = output_dir / fname
    with open(dest, "w", encoding="utf-8") as f:
        json.dump(vacancy, f, indent=2, ensure_ascii=False)
    print(f"  [save] {dest.name}")
    return dest


if __name__ == "__main__":
    sample = (
        "VC No. YP/16/26\n"
        "Post Name: Chief Resident Engineer / Viaduct\n"
        "Educational Qualification: B.E/B.Tech Civil Engineering from a recognized university\n"
        "Experience: 15 Years of post-qualification experience\n"
        "Salary: Rs. 2,00,000 per month\n"
        "Location: Haryana\n"
        "Age Limit: 45 years\n"
        "Tenure of Engagement: 12 Months\n"
        "Last Date: 15-06-2026\n"
        "Selection Process: Interview\n"
        "Application Fee: Rs. 500\n"
    )
    result = extract_entities(sample)
    print(json.dumps(result, indent=2, ensure_ascii=False))
