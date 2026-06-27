import json
import glob
import tempfile
import re
from pathlib import Path

import streamlit as st
import pandas as pd
import requests

JSON_DIR = Path(__file__).resolve().parent.parent / "output" / "extracted_json"

DISPLAY_FIELDS = [
    "vacancy_no", "post_name", "qualification", "experience", "salary",
    "location", "age_limit", "tenure", "selection_process",
    "application_fee", "posting_date", "closing_date",
]

BLOB_FIELDS = {"full_text", "formatted_text", "sections"}


def load_all_vacancies() -> list[dict]:
    vacancies: list[dict] = []
    for fpath in sorted(glob.glob(str(JSON_DIR / "*.json"))):
        if "_table_vacancies" in Path(fpath).name:
            continue
        try:
            with open(fpath, "r", encoding="utf-8") as f:
                data = json.load(f)
                data["_source_file"] = Path(fpath).name
                vacancies.append(data)
        except (json.JSONDecodeError, UnicodeDecodeError):
            continue
    return vacancies


def build_dataframe(vacancies: list[dict]) -> pd.DataFrame:
    rows = []
    for v in vacancies:
        row = {}
        for key in DISPLAY_FIELDS:
            val = v.get(key, "")
            if isinstance(val, dict):
                val = ", ".join(f"{k}: {v}" for k, v in val.items())
            elif isinstance(val, list):
                val = ", ".join(str(x) for x in val)
            label = key.replace("_", " ").title()
            row[label] = val or ""
        row["Source"] = v.get("_source", "pdf")
        rows.append(row)
    return pd.DataFrame(rows)


def neat_json(v: dict) -> str:
    out = {}
    for key in DISPLAY_FIELDS:
        val = v.get(key)
        if val:
            out[key] = val
    for key in ["selection_process", "application_procedure"]:
        val = v.get(key)
        if val:
            out[key] = val
    extra = {}
    for key in ["contact_details", "required_documents", "_source", "posting_date", "closing_date"]:
        val = v.get(key)
        if val:
            extra[key] = val
    doc_link = v.get("doc_link", "")
    if doc_link:
        out["pdf_reference"] = doc_link
    if extra:
        out["_metadata"] = extra
    return json.dumps(out, indent=2, ensure_ascii=False)


def fmt_schedule_entry(e: dict) -> str:
    return json.dumps(e, indent=2, ensure_ascii=False)


def clean_pdf_text(raw: str) -> str:
    """Clean PDF text: normalize spaces, fix line breaks, collapse consecutive blanks."""
    lines = [l.strip() for l in raw.split("\n")]
    lines = [l for l in lines if len(l) > 1]
    cleaned = "\n".join(lines)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def pdf_text_to_json(text: str) -> str:
    """Convert cleaned PDF text to a structured JSON array of line entries.
    Consecutive short lines are merged into groups for table-like content.
    Each entry displays cleanly as one line in the JSON array.
    """
    raw_lines = text.split("\n")
    merged: list[str] = []
    buf: list[str] = []
    for line in raw_lines:
        entry = re.sub(r"\s+", " ", line).strip()
        if not entry or len(entry) <= 1:
            continue
        is_short = len(entry) < 35
        if is_short:
            buf.append(entry)
        else:
            if buf:
                merged.append(" ".join(buf))
                buf = []
            merged.append(entry)
    if buf:
        merged.append(" ".join(buf))

    if not merged:
        merged = ["[No text content extracted]"]
    return json.dumps(merged, indent=2, ensure_ascii=False)


def _is_multicol_line(words: list[dict]) -> bool:
    """Check if a line has multiple words at distinctly different x0 positions,
    indicating a table row."""
    if len(words) < 3:
        return False
    x0s = [w["x0"] for w in words]
    span = x0s[-1] - x0s[0]
    # Table rows should span a significant width (at least ~2/3 of page width)
    if span < 200:
        return False
    gaps = [x0s[i+1] - x0s[i] for i in range(len(x0s)-1)]
    wide_gaps = sum(1 for g in gaps if g >= 20)
    return wide_gaps >= 2


def _find_table_blocks(lines: list[dict]) -> list[dict]:
    """Group consecutive lines into table blocks and text blocks.
    Derives column centers from the first multi-col line and uses them
    for all subsequent table rows in the same block.
    Single-col lines are treated as cell wraps if they fall within
    a known column x0 range; otherwise they end the table block.
    """
    if not lines:
        return []

    blocks: list[dict] = []
    i = 0
    while i < len(lines):
        if _is_multicol_line(lines[i]["words"]):
            first = lines[i]
            global_centers = _derive_column_centers([first])
            table_lines = [first]
            i += 1
            # Continue while: multi-col lines, or single-col lines that
            # map to a known column (cell wraps), up to 2 consecutive
            # unmapped singles.
            col_map = {}
            if global_centers:
                for ci in range(len(global_centers)):
                    left = 0 if ci == 0 else (global_centers[ci-1] + global_centers[ci]) / 2
                    right = 2000 if ci == len(global_centers)-1 else (global_centers[ci] + global_centers[ci+1]) / 2
                    col_map[ci] = (left, right)

            last_multi_y = table_lines[-1]["y0"]
            while i < len(lines):
                if _is_multicol_line(lines[i]["words"]):
                    table_lines.append(lines[i])
                    last_multi_y = lines[i]["y0"]
                    i += 1
                else:
                    w = lines[i]["words"][0]
                    col_match = False
                    if global_centers:
                        for ci, (left, right) in col_map.items():
                            if left <= w["x0"] < right:
                                col_match = True
                                break
                    y_gap = lines[i]["y0"] - last_multi_y
                    if col_match and y_gap < 35:
                        table_lines.append(lines[i])
                        i += 1
                    else:
                        break
            blocks.append({
                "type": "table",
                "lines": table_lines,
                "col_centers": global_centers,
            })
        else:
            text_lines = [lines[i]]
            i += 1
            while i < len(lines) and not _is_multicol_line(lines[i]["words"]):
                text_lines.append(lines[i])
                i += 1
            blocks.append({"type": "text", "lines": text_lines})
    return blocks


def _cluster_x0s(x0s: list[float], gap_threshold: float = 30) -> list[float]:
    """Cluster consecutive x0 values where gaps are below threshold.
    Returns the mean x0 of each cluster (one per table column)."""
    if not x0s:
        return []
    clusters: list[list[float]] = [[x0s[0]]]
    for i in range(1, len(x0s)):
        if x0s[i] - x0s[i-1] < gap_threshold:
            clusters[-1].append(x0s[i])
        else:
            clusters.append([x0s[i]])
    return [sum(c) / len(c) for c in clusters]


def _derive_column_centers(table_lines: list[dict]) -> list[float]:
    """Derive column centers from the first multi-col line, clustering
    words that belong to the same column."""
    for line in table_lines:
        words = line["words"]
        if _is_multicol_line(words):
            x0s = [w["x0"] for w in words]
            return _cluster_x0s(x0s)
    return []


def _assign_to_column(word_x0: float, col_centers: list[float]) -> int:
    """Assign a word's x0 to the correct column based on midpoint boundaries."""
    if len(col_centers) <= 1:
        return 0
    for i in range(len(col_centers)):
        left = 0 if i == 0 else (col_centers[i-1] + col_centers[i]) / 2
        right = 2000 if i == len(col_centers)-1 else (col_centers[i] + col_centers[i+1]) / 2
        if left <= word_x0 < right:
            return i
    return len(col_centers) - 1


def _table_lines_to_markdown(table_lines: list[dict], col_centers: list[float] | None = None) -> str:
    """Convert a table block (lines with column data) to markdown table.
    Two-pass: first build rows from multi-col lines, then assign
    single-col (cell wrap) lines to the nearest row by y0 proximity."""
    if col_centers is None:
        col_centers = _derive_column_centers(table_lines)
    if not col_centers:
        return "\n".join(_words_to_text(l) for l in table_lines)

    cols = len(col_centers)

    # Pass 1: separate multi-col rows and single-col wraps
    multi_rows: list[dict] = []   # {"y0": y0, "row": [col_str, ...]}
    wraps: list[dict] = []        # {"y0": y0, "col": ci, "text": text}

    for line in table_lines:
        words = line["words"]
        if _is_multicol_line(words):
            row = [""] * cols
            for w in words:
                ci = _assign_to_column(w["x0"], col_centers)
                row[ci] += (" " if row[ci] else "") + w["text"]
            # Strip leading spaces
            row = [c.strip() for c in row]
            multi_rows.append({"y0": line["y0"], "row": row})
        else:
            text = " ".join(w["text"] for w in words)
            ci = _assign_to_column(words[0]["x0"], col_centers)
            wraps.append({"y0": line["y0"], "col": ci, "text": text})

    if not multi_rows:
        return ""

    # Pass 2: assign wraps to rows.
    # For wraps between two multi-col lines, use midpoint boundary to
    # assign to the lower (later) row — PDF cell wraps often appear
    # above/before the rest of the row's columns.
    # For wraps before the first row or after the last, assign to nearest.
    for wrap in wraps:
        # Find if wrap is between two multi-col lines
        assigned = False
        for ri in range(len(multi_rows) - 1):
            upper_y = multi_rows[ri]["y0"]
            lower_y = multi_rows[ri + 1]["y0"]
            if upper_y <= wrap["y0"] <= lower_y:
                midpoint = (upper_y + lower_y) / 2
                # Assign to the LOWER row (data row, not header)
                ci = wrap["col"]
                existing = multi_rows[ri + 1]["row"][ci]
                if existing:
                    multi_rows[ri + 1]["row"][ci] += " " + wrap["text"]
                else:
                    multi_rows[ri + 1]["row"][ci] = wrap["text"]
                assigned = True
                break
        if not assigned:
            # Nearest-row assignment for edge cases
            best_idx = 0
            best_dist = abs(wrap["y0"] - multi_rows[0]["y0"])
            for ri in range(1, len(multi_rows)):
                d = abs(wrap["y0"] - multi_rows[ri]["y0"])
                if d < best_dist:
                    best_dist = d
                    best_idx = ri
            ci = wrap["col"]
            existing = multi_rows[best_idx]["row"][ci]
            if existing:
                multi_rows[best_idx]["row"][ci] += " " + wrap["text"]
            else:
                multi_rows[best_idx]["row"][ci] = wrap["text"]

    out = []
    out.append("| " + " | ".join(multi_rows[0]["row"]) + " |")
    out.append("| " + " | ".join("---" for _ in range(cols)) + " |")
    for mr in multi_rows[1:]:
        out.append("| " + " | ".join(mr["row"]) + " |")
    return "\n".join(out)


def _words_to_text(line: dict) -> str:
    """Convert a line (words list) to plain text."""
    return " ".join(w["text"] for w in line["words"])


def _blocks_to_markdown(lines: list[dict]) -> str:
    """Convert PDF lines to markdown, rendering table blocks as markdown tables."""
    if not lines:
        return ""
    blocks = _find_table_blocks(lines)
    parts: list[str] = []
    for block in blocks:
        if block["type"] == "table":
            parts.append(_table_lines_to_markdown(block["lines"], block.get("col_centers")))
        else:
            for line in block["lines"]:
                parts.append(_words_to_text(line))
    return "\n".join(parts)


def _blocks_contain_table(lines: list[dict]) -> bool:
    """Heuristic: check if any table block has 2+ rows (multi-col lines) or
    one multi-col line with at least one following single-col line that falls
    under a different column (cell wrap/data)."""
    if not lines:
        return False
    blocks = _find_table_blocks(lines)
    for b in blocks:
        if b["type"] == "table":
            multi_lines = [l for l in b["lines"] if _is_multicol_line(l["words"])]
            if len(multi_lines) >= 2:
                return True
            if len(multi_lines) == 1:
                # Check if any subsequent single-col line exists (data row cells)
                rest = [l for l in b["lines"] if not _is_multicol_line(l["words"])]
                if rest:
                    return True
    return False


def _table_lines_to_json(table_lines: list[dict], col_centers: list[float] | None = None) -> dict:
    """Convert a table block to JSON: {"header": [col1, col2, ...], "rows": [[row1c1, ...], ...]}.
    Uses the same two-pass approach as _table_lines_to_markdown.
    """
    if col_centers is None:
        col_centers = _derive_column_centers(table_lines)
    if not col_centers:
        return {"header": [], "rows": []}

    cols = len(col_centers)
    multi_rows: list[dict] = []
    wraps: list[dict] = []

    for line in table_lines:
        words = line["words"]
        if _is_multicol_line(words):
            row = [""] * cols
            for w in words:
                ci = _assign_to_column(w["x0"], col_centers)
                row[ci] += (" " if row[ci] else "") + w["text"]
            row = [c.strip() for c in row]
            multi_rows.append({"y0": line["y0"], "row": row})
        else:
            text = " ".join(w["text"] for w in words)
            ci = _assign_to_column(words[0]["x0"], col_centers)
            wraps.append({"y0": line["y0"], "col": ci, "text": text})

    if not multi_rows:
        return {"header": [], "rows": []}

    for wrap in wraps:
        assigned = False
        for ri in range(len(multi_rows) - 1):
            upper_y = multi_rows[ri]["y0"]
            lower_y = multi_rows[ri + 1]["y0"]
            if upper_y <= wrap["y0"] <= lower_y:
                ci = wrap["col"]
                existing = multi_rows[ri + 1]["row"][ci]
                if existing:
                    multi_rows[ri + 1]["row"][ci] += " " + wrap["text"]
                else:
                    multi_rows[ri + 1]["row"][ci] = wrap["text"]
                assigned = True
                break
        if not assigned:
            best_idx = 0
            best_dist = abs(wrap["y0"] - multi_rows[0]["y0"])
            for ri in range(1, len(multi_rows)):
                d = abs(wrap["y0"] - multi_rows[ri]["y0"])
                if d < best_dist:
                    best_dist = d
                    best_idx = ri
            ci = wrap["col"]
            existing = multi_rows[best_idx]["row"][ci]
            if existing:
                multi_rows[best_idx]["row"][ci] += " " + wrap["text"]
            else:
                multi_rows[best_idx]["row"][ci] = wrap["text"]

    return {
        "header": multi_rows[0]["row"],
        "rows": [mr["row"] for mr in multi_rows[1:]],
    }


def _page_to_struct(page_lines: list[dict]) -> list:
    """Convert a page's lines to structured content preserving table layout.
    Returns list of items: {"type": "text", "text": "..."} or
    {"type": "table", "header": [...], "rows": [[...], ...]}.
    """
    if not page_lines:
        return []
    blocks = _find_table_blocks(page_lines)
    result = []
    for block in blocks:
        if block["type"] == "table":
            tbl = _table_lines_to_json(block["lines"], block.get("col_centers"))
            if tbl["header"] or tbl["rows"]:
                result.append({"type": "table", **tbl})
        else:
            for line in block["lines"]:
                text = _words_to_text(line)
                if text:
                    result.append({"type": "text", "text": text})
    return result


def render_pdf_content(url: str) -> str:
    """Render PDF content as structured JSON preserving table layout,
    ordered by pages.  Each page has a content array mixing text and table entries."""
    pages = _get_pdf_pages(url)
    if not pages:
        pdf_text = fetch_and_parse_pdf(url)
        cleaned = clean_pdf_text(pdf_text)
        return pdf_text_to_json(cleaned)

    result: dict = {"pages": []}
    for page_idx, page_lines in enumerate(pages, 1):
        structured = _page_to_struct(page_lines)
        result["pages"].append({
            "page": page_idx,
            "content": structured,
        })
    return json.dumps(result, indent=2, ensure_ascii=False)


def fetch_and_parse_pdf(url: str) -> str:
    """Download a PDF from URL, parse with PyMuPDF, return extracted text."""
    cache = st.session_state.setdefault("_pdf_cache", {})
    if url in cache and isinstance(cache[url], str):
        return cache[url]

    try:
        resp = requests.get(url, timeout=30)
        resp.raise_for_status()
    except Exception as e:
        return f"[Error downloading PDF: {e}]"

    try:
        import fitz
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
            tmp.write(resp.content)
            tmp_path = tmp.name
        doc = fitz.open(tmp_path)
        blocks = []
        for page in doc:
            blocks.extend(page.get_text("blocks"))
        doc.close()
        Path(tmp_path).unlink(missing_ok=True)
        # Sort blocks by y0 then x0
        blocks.sort(key=lambda b: (b[1], b[0]))
        lines = []
        for b in blocks:
            text = (b[4] or "").strip()
            if text:
                lines.append(text)
        full_text = "\n".join(lines)
        cache[url] = full_text
        return full_text
    except Exception as e:
        return f"[Error parsing PDF: {e}]"


def _get_pdf_lines(url: str) -> list[dict]:
    """Get PDF text as lines with per-word x0 positions (flat list, all pages)."""
    pages = _get_pdf_pages(url)
    flat = []
    for pg in pages:
        flat.extend(pg)
    return flat


# ── keep flat cache alias for old cached data ───────────────────────
# (in case session state has _pdf_lines_cache entries from before refactor)


def _get_pdf_pages(url: str) -> list[list[dict]]:
    """Get PDF text per-page as lines with per-word x0 positions for table reconstruction.
    Uses page.get_text('dict') to extract words with exact coordinates,
    then groups into lines.  Returns list of pages, each page a list of line dicts.
    """
    cache = st.session_state.setdefault("_pdf_pages_cache", {})
    if url in cache:
        return cache[url]

    try:
        resp = requests.get(url, timeout=30)
        resp.raise_for_status()
    except Exception as e:
        return []

    try:
        import fitz
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
            tmp.write(resp.content)
            tmp_path = tmp.name
        doc = fitz.open(tmp_path)

        TOP_TOLERANCE = 3.0
        all_pages: list[list[dict]] = []

        for page in doc:
            page_dict = page.get_text("dict")
            raw_lines: list[dict] = []
            for block in page_dict.get("blocks", []):
                if block.get("type") != 0:
                    continue
                for line in block.get("lines", []):
                    bbox = line["bbox"]
                    y0 = round(bbox[1], 1)
                    words: list[dict] = []
                    for span in line.get("spans", []):
                        text = span.get("text", "").strip()
                        if text:
                            words.append({
                                "text": text,
                                "x0": round(span["bbox"][0], 1),
                            })
                    if words:
                        words.sort(key=lambda w: w["x0"])
                        raw_lines.append({"y0": y0, "words": words})

            # Sort by y0, then first word x0
            raw_lines.sort(key=lambda l: (l["y0"], l["words"][0]["x0"]))

            # Merge lines at same y0 (within tolerance)
            merged: list[dict] = []
            current_y = None
            current_words: list[dict] = []
            for line in raw_lines:
                if current_y is None or abs(line["y0"] - current_y) > TOP_TOLERANCE:
                    if current_words:
                        current_words.sort(key=lambda w: w["x0"])
                        merged.append({
                            "y0": round(current_y, 1),
                            "words": current_words,
                        })
                    current_y = line["y0"]
                    current_words = list(line["words"])
                else:
                    current_words.extend(line["words"])
            if current_words:
                current_words.sort(key=lambda w: w["x0"])
                merged.append({"y0": round(current_y, 1), "words": current_words})

            all_pages.append(merged)

        doc.close()
        Path(tmp_path).unlink(missing_ok=True)
        cache[url] = all_pages
        return all_pages
    except Exception as e:
        return []


def load_known_ids() -> set[str]:
    """Load from state.json the set of known schedule/result entry IDs."""
    state_path = Path(__file__).resolve().parent.parent / "output" / "state.json"
    ids: set[str] = set()
    if state_path.exists():
        try:
            with open(state_path, encoding="utf-8") as f:
                state = json.load(f)
            ids.update(state.get("known_schedule_ids", []))
            ids.update(state.get("known_result_ids", []))
        except Exception:
            pass
    return ids


def load_schedule_results():
    """Load selection schedule and results data (cached)."""
    if "_schedule_data" in st.session_state:
        return st.session_state["_schedule_data"]
    st.session_state["_schedule_data"] = {"selection_schedule": [], "results": []}
    try:
        from scraper.scrape_schedule_results import scrape_all
        with st.spinner("Loading Selection Schedule & Results ..."):
            data = scrape_all(max_rows=10)
        st.session_state["_schedule_data"] = data
    except Exception as e:
        st.session_state["_schedule_data"] = {"selection_schedule": [], "results": []}
        st.session_state["_schedule_load_error"] = str(e)
    return st.session_state["_schedule_data"]


def run_dashboard():
    st.set_page_config(page_title="RITES PDF Intelligence", layout="wide")
    st.title("RITES PDF Intelligence Dashboard")

    # ── Load schedule / results ──────────────────────────────────────────
    schedule_data = load_schedule_results()
    known_ids = load_known_ids()

    def is_new(e: dict) -> str:
        eid = f"{e.get('s_no','')}_{e.get('vacancy_no','')}"
        return " 🆕" if eid not in known_ids else ""

    # ── Sidebar ──────────────────────────────────────────────────────────
    st.sidebar.header("Filters")
    search_vacancy = st.sidebar.text_input("Vacancy No", "")
    search_post = st.sidebar.text_input("Post Name", "")

    # Error message from scraper
    err = st.session_state.get("_schedule_load_error")
    if err:
        st.sidebar.warning(f"Schedule/Results: {err}")

    st.sidebar.divider()
    st.sidebar.header("Selection Schedule")
    if st.sidebar.button("Refresh", key="refresh_sched", help="Re-fetch from website"):
        for k in ["_schedule_data", "_schedule_load_error"]:
            st.session_state.pop(k, None)
        st.rerun()

    for entry in schedule_data.get("selection_schedule", []):
        desc = entry.get("description", "")
        label = entry["vacancy_no"]
        if desc:
            label += f" — {desc[:60]}"
        label += is_new(entry)
        if st.sidebar.button(label, key=f"sel_{entry['s_no']}", use_container_width=True):
            st.session_state["_show_schedule_entry"] = entry
            st.session_state["_show_result_entry"] = None

    st.sidebar.divider()
    st.sidebar.header("Results")

    for entry in schedule_data.get("results", []):
        desc = entry.get("description", "")
        label = entry["vacancy_no"]
        if desc:
            label += f" — {desc[:60]}"
        label += is_new(entry)
        if st.sidebar.button(label, key=f"res_{entry['s_no']}", use_container_width=True):
            st.session_state["_show_result_entry"] = entry
            st.session_state["_show_schedule_entry"] = None

    # ── Main: vacancy table ──────────────────────────────────────────────
    vacancies = load_all_vacancies()

    if not vacancies:
        st.warning("No extracted vacancy JSON files found. Run the pipeline first.")
    else:
        df = build_dataframe(vacancies)
        filtered = df.copy()
        if search_vacancy:
            filtered = filtered[filtered["Vacancy No"].str.contains(search_vacancy, case=False, na=False)]
        if search_post:
            filtered = filtered[filtered["Post Name"].str.contains(search_post, case=False, na=False)]

        st.caption(f"{len(filtered)} vacancies shown / {len(vacancies)} total")
        st.dataframe(filtered, use_container_width=True, hide_index=True)

        selected_vno = st.selectbox(
            "Select vacancy",
            options=[""] + sorted(filtered["Vacancy No"].unique().tolist()),
            label_visibility="collapsed",
        )

        if selected_vno:
            v = next((v for v in vacancies if v.get("vacancy_no") == selected_vno), None)
            if v:
                st.divider()
                st.code(neat_json(v), language="json")

    # ── Main: schedule / result detail ───────────────────────────────────
    entry = st.session_state.get("_show_schedule_entry")
    if entry:
        st.divider()
        st.subheader("Selection Schedule Details")
        st.code(fmt_schedule_entry(entry), language="json")
        doc_link = entry.get("doc_link", "")
        if doc_link:
            with st.spinner("Loading PDF content ..."):
                content = render_pdf_content(doc_link)
            st.subheader("PDF Content")
            st.code(content, language="json")
            st.caption(f"Source: {doc_link}")

    entry = st.session_state.get("_show_result_entry")
    if entry:
        st.divider()
        st.subheader("Result Details")
        st.code(fmt_schedule_entry(entry), language="json")
        doc_link = entry.get("doc_link", "")
        if doc_link:
            with st.spinner("Loading PDF content ..."):
                content = render_pdf_content(doc_link)
            st.subheader("PDF Content")
            st.code(content, language="json")
            st.caption(f"Source: {doc_link}")


if __name__ == "__main__":
    run_dashboard()
