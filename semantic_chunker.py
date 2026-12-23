import os
import re
import fitz  # PyMuPDF
import pdfplumber

def table_to_markdown(table):
    if not table or not table[0]:
        return ""
    # Clean cell text
    headers = [str(cell or '').replace('\n', ' ').strip() for cell in table[0]]
    md = "| " + " | ".join(headers) + " |\n"
    md += "| " + " | ".join(["---" for _ in headers]) + " |\n"
    for row in table[1:]:
        row_cells = [str(cell or '').replace('\n', ' ').strip() for cell in row]
        # Pad row if short
        if len(row_cells) < len(headers):
            row_cells += [""] * (len(headers) - len(row_cells))
        md += "| " + " | ".join(row_cells[:len(headers)]) + " |\n"
    return md

def detect_department(text):
    text_lower = text.lower()
    depts = []
    if "civil" in text_lower:
        depts.append("Civil")
    if "mech" in text_lower:
        depts.append("Mechanical")
    if "elect" in text_lower:
        depts.append("Electrical")
    if "signal" in text_lower or "telecom" in text_lower or "s&t" in text_lower or "communication" in text_lower:
        depts.append("S&T")
    if "finance" in text_lower or "accounts" in text_lower or "ca/icwa" in text_lower:
        depts.append("Finance")
    if "hr" in text_lower or "personnel" in text_lower or "resources" in text_lower:
        depts.append("HR")
    
    if not depts:
        return "General"
    return "/".join(depts)

_SECTION_KEYWORDS = {
    "eligibility": ["eligibility", "qualification", "qualifications", "educational qualification", "experience", "criteria"],
    "salary": ["salary", "remuneration", "pay scale", "pay matrix", "ctc", "emoluments", "consolidated", "per month", "p.m.", "rs."],
    "dates": ["important dates", "schedule", "closing date", "last date", "date of", "timeline", "commencement"],
    "instructions": ["how to apply", "instructions", "general instructions", "application", "apply online", "note", "candidates are advised", "terms & conditions"],
}

_VACANCY_NO_PATTERNS = [
    # Common internal formats like YP/39-58/26, VC/01/24, etc.
    re.compile(r"\b([A-Z]{1,6}\/\d{1,3}(?:[-/]\d{1,3})?\/\d{2,4})\b"),
    # "Vacancy No." / "VC No." like labels
    re.compile(r"\b(?:vacancy\s*no\.?|vc\s*no\.?|vc\s*nos\.?)\s*[:\-]?\s*([A-Z0-9\/\-]{4,})\b", re.I),
]

def _detect_vacancy_numbers(text: str) -> list:
    if not text:
        return []
    found = []
    for pat in _VACANCY_NO_PATTERNS:
        for m in pat.finditer(text):
            v = m.group(1).strip().rstrip(".,;:")
            if v and v not in found:
                found.append(v)
    return found

def _parse_category_profiles(full_text: str, pdf_url: str, document_type: str, source: str, department: str) -> list:
    """
    Parses PDFs like "Advt_YP_16_26_to_YP_38_26..." where the main table is rendered as repeated
    Category blocks in extracted text.

    Returns chunks like:
    - vacancy_no: YP/16/26
    - post_name: Individual Consultant: Chief Resident Engineer / Viaduct
    - fields: positions/location, qualification, experience+area, pay, age limit, tenure
    """
    if not full_text or "category:" not in full_text.lower() or "vc no." not in full_text.lower():
        return []

    # Normalize whitespace but keep newlines for boundary cues
    text = re.sub(r"[ \t]+\n", "\n", full_text)
    text = re.sub(r"\n{3,}", "\n\n", text)

    # Split into category blocks
    parts = re.split(r"\n\s*Category:\s*\d+\s*\n", text, flags=re.I)
    chunks = []
    # First part is preface; category blocks start at index 1
    for block in parts[1:]:
        block = block.strip()
        if not block:
            continue

        def grab(after_label: str, until_labels: list[str]) -> str:
            # Capture text after label until next label
            # Labels appear on separate lines in most PDFs
            pat = re.compile(
                rf"{after_label}\s*\n(.*?)(?=\n(?:{'|'.join(until_labels)})\b|\Z)",
                flags=re.I | re.S,
            )
            m = pat.search(block)
            if not m:
                return ""
            return re.sub(r"\s+\n", "\n", m.group(1)).strip()

        # Vacancy number
        vnos = _detect_vacancy_numbers(block)
        vacancy_no = vnos[0] if vnos else ""
        if not vacancy_no:
            continue

        post_name_raw = grab(r"Post Name", [
            "Number of position", "Educational", "No\\. of Years", "Payment for Services", "Age Limit", "Tentative Tenure"
        ])
        # Sometimes line is like "Post Name Individual Consultant: ..."
        post_name = re.sub(r"^Individual\s+Consultant\s*:\s*", "Individual Consultant: ", post_name_raw, flags=re.I).strip()

        positions_location = grab(r"Number of position\(s\)\s*&\s*Location", [
            "Educational", "No\\. of Years", "Payment for Services", "Age Limit", "Tentative Tenure"
        ])
        qualification = grab(r"Educational\s*Qualification", [
            "No\\. of Years", "Payment for Services", "Age Limit", "Tentative Tenure"
        ])
        experience_area = grab(r"No\\. of Years of Post\s*Qualification\s*Experience.*?Area\s*of Experience", [
            "Payment for Services", "Age Limit", "Tentative Tenure"
        ])
        pay = grab(r"Payment for Services\s*\(in Rs\\. P\\.M\\.\)", [
            "Age Limit", "Tentative Tenure"
        ])
        age_limit = grab(r"Age Limit", [
            "Tentative Tenure", "Payment for Services"
        ])
        tenure = grab(r"Tentative Tenure of\s*Engagement", [
            "Age Limit", "Payment for Services"
        ])

        # Make a clean human-readable chunk (no markdown table)
        lines = []
        if post_name:
            lines.append(f"Post Name: {post_name}")
        if positions_location:
            lines.append(f"Number of positions & Location: {positions_location}")
        if qualification:
            lines.append(f"Educational Qualification: {qualification}")
        if experience_area:
            lines.append(f"Post-qualification Experience & Area of Experience: {experience_area}")
        if pay:
            lines.append(f"Payment for Services (in Rs. P.M.): {pay}")
        if age_limit:
            lines.append(f"Age Limit: {age_limit}")
        if tenure:
            lines.append(f"Tentative Tenure of Engagement: {tenure}")

        chunk_text = "\n".join(lines).strip()
        if not chunk_text:
            continue

        pdf_name_val = ""
        if pdf_url:
            pdf_name_val = pdf_url.split("/")[-1].split("?")[0]
        if not pdf_name_val:
            pdf_name_val = "document.pdf"

        chunks.append({
            "text": chunk_text,
            "metadata": {
                "vacancy_no": vacancy_no,
                "post_name": post_name,
                "section_title": "Post profile (Category table)",
                "page_number": 1,
                "document_type": document_type,
                "department": department,
                "pdf_name": pdf_name_val,
                "source_url": pdf_url,
                "source": source,
                "chunk_type": "post_profile",
                "fields": {
                    "positions_location": positions_location,
                    "educational_qualification": qualification,
                    "post_qualification_experience_area": experience_area,
                    "payment_per_month": pay,
                    "age_limit": age_limit,
                    "tenure": tenure,
                }
            }
        })

    return chunks

def _normalize_heading(text: str) -> str:
    t = re.sub(r"\s+", " ", (text or "").strip())
    return t.strip(":-—–• ")

def _looks_like_heading(text: str) -> bool:
    t = _normalize_heading(text)
    if not t:
        return False
    if len(t) > 120:
        return False
    # Common numbered headings
    if re.match(r"^(?:\d+|[A-Z])[\.\)\-:]\s+\S+", t):
        return True
    # All caps short headings
    if t.isupper() and len(t) >= 4:
        return True
    # Keyword headings
    upper = t.upper()
    return any(kw in upper for kw in [
        "ELIGIBILITY", "QUALIFICATION", "EXPERIENCE", "AGE", "AGE LIMIT",
        "SELECTION", "HOW TO APPLY", "APPLICATION", "GENERAL INSTRUCTIONS",
        "IMPORTANT DATES", "SCHEDULE", "SALARY", "REMUNERATION", "PAY SCALE",
        "TERMS", "CONDITIONS", "INSTRUCTIONS"
    ])

def _extract_heading_candidates_with_fonts(page: fitz.Page):
    """
    Returns list of tuples (y0, x0, text, max_font_size) in reading order.
    Uses PyMuPDF text dict spans to estimate headings via font size.
    """
    items = []
    try:
        d = page.get_text("dict")
        for block in d.get("blocks", []):
            if block.get("type") != 0:
                continue
            for line in block.get("lines", []):
                max_size = 0.0
                parts = []
                for span in line.get("spans", []):
                    s = (span.get("text") or "").strip()
                    if not s:
                        continue
                    parts.append(s)
                    try:
                        max_size = max(max_size, float(span.get("size") or 0.0))
                    except Exception:
                        pass
                if parts:
                    x0, y0, x1, y1 = line.get("bbox", [0, 0, 0, 0])
                    items.append((y0, x0, " ".join(parts), max_size))
    except Exception:
        pass

    items.sort(key=lambda t: (t[0], t[1]))
    return items

def _semantic_tags_for_text(text: str) -> list:
    t = (text or "").lower()
    tags = []
    for tag, kws in _SECTION_KEYWORDS.items():
        if any(kw in t for kw in kws):
            tags.append(tag)
    # Also treat explicit date formats as dates
    if re.search(r"\b\d{1,2}[-/]\d{1,2}[-/]\d{2,4}\b", t) or re.search(r"\b\d{1,2}\s+(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\s+\d{2,4}\b", t, re.I):
        if "dates" not in tags:
            tags.append("dates")
    return tags

def _extract_dates(text: str) -> list:
    if not text:
        return []
    patterns = [
        r"\b\d{1,2}[-/]\d{1,2}[-/]\d{2,4}\b",
        r"\b\d{1,2}\s+(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\s+\d{2,4}\b",
    ]
    dates = []
    for pat in patterns:
        dates.extend(re.findall(pat, text, flags=re.I))
    # De-dupe while preserving order
    seen = set()
    out = []
    for d in dates:
        key = d.lower()
        if key not in seen:
            seen.add(key)
            out.append(d)
    return out

def _split_bullets(block_text: str) -> list:
    """
    If block looks like bullets, return list of bullet lines; else [].
    """
    if not block_text:
        return []
    lines = [l.strip() for l in block_text.splitlines() if l.strip()]
    if not lines:
        return []
    bullet_re = re.compile(r"^(?:[\u2022\-\*\u25CF\u25A0]|o)\s+|^\(?\d+\)?[.)]\s+|^[a-zA-Z][.)]\s+")
    bullet_lines = [l for l in lines if bullet_re.search(l)]
    # Consider it a bullet list if at least 2 bullet lines OR first line is bullet and many lines
    if len(bullet_lines) >= 2 or (bullet_re.search(lines[0]) and len(lines) >= 3):
        return lines
    return []

def semantic_chunk_pdf(pdf_filepath: str, pdf_url: str, vacancy_no: str, document_type: str, source: str) -> list:
    """
    Extracts text, headings, sections, tables, bullet lists, eligibility/salary blocks from a PDF.
    Does semantic chunking (chunk by headings, sections, paragraphs) and creates a list of chunks,
    each with chunk_text and a metadata dict matching the requested reference format.
    """
    chunks_list = []
    
    if not os.path.exists(pdf_filepath):
        print(f"File not found: {pdf_filepath}")
        return chunks_list

    pdf_name = os.path.basename(pdf_filepath) or "document.pdf"

    # 1. Detect overall department from the first page or full document
    full_doc_text = ""
    try:
        doc = fitz.open(pdf_filepath)
        for page in doc:
            full_doc_text += page.get_text()
        doc.close()
    except Exception as e:
        print(f"Error reading doc text: {e}")
        
    full_doc_text = full_doc_text.strip()
    if not full_doc_text:
        print(f"PDF {pdf_filepath} has 0 text. Running layout OCR for semantic chunking...")
        from scraper.ocr_extractor import extract_scanned_pdf_text_via_ocr
        full_doc_text = extract_scanned_pdf_text_via_ocr(pdf_filepath)
        
    # Determine if this PDF is a scanned OCR-only document
    is_scanned_ocr = False
    try:
        doc = fitz.open(pdf_filepath)
        raw_text = "".join(p.get_text().strip() for p in doc)
        doc.close()
        if not raw_text.strip():
            is_scanned_ocr = True
    except Exception:
        pass

    department = detect_department(full_doc_text)

    parent_post_name = ""
    if vacancy_no:
        try:
            from RITES_Career_Chatbot.db.database import SessionLocal
            from RITES_Career_Chatbot.db.models import Vacancy
            db = SessionLocal()
            v_rec = db.query(Vacancy).filter(Vacancy.vacancy_no == vacancy_no).first()
            if v_rec and v_rec.vacancy_description:
                parent_post_name = v_rec.vacancy_description
            db.close()
        except Exception:
            pass

    if is_scanned_ocr:
        print(f"Executing high-fidelity OCR-based chunker for: {pdf_name}")
        pages = re.split(r"--- PAGE \d+ ---\n", full_doc_text)
        page_texts = [p.strip() for p in pages if p.strip()]
        
        for idx, p_text in enumerate(page_texts):
            page_num = idx + 1
            # Split by double newline to get blocks
            blocks = [b.strip() for b in p_text.split("\n\n") if b.strip()]
            
            for b_text in blocks:
                # Skip trivial headers
                if len(b_text) < 15 and any(kw in b_text.lower() for kw in ["page", "rites", "limited", "corporate"]):
                    continue
                    
                detected_vnos = []
                # First, try standard patterns
                vnos = _detect_vacancy_numbers(b_text)
                if vnos:
                    detected_vnos.extend(vnos)
                # Also look for flat numbers matching '\b\d{1,3}/\d{2}(?:\s*\(?[A-Z]\)?)?\b'
                flat_matches = re.finditer(r"\b(\d{1,3}\/\d{2}(?:\s*\([A-Z]\))?)\b", b_text)
                for fm in flat_matches:
                    v = fm.group(1).strip()
                    if v and v not in detected_vnos:
                        detected_vnos.append(v)
                
                # Check if it has a prefix, if not, prepend 'VC No. '
                final_vnos = []
                for v in detected_vnos:
                    if not re.search(r"^[A-Z]", v):
                        final_vnos.append(f"VC No. {v}")
                    else:
                        final_vnos.append(v)
                
                block_vno = final_vnos[0] if final_vnos else vacancy_no
                
                chunk_type = "paragraph"
                if " | " in b_text or "\n|" in b_text or "---" in b_text:
                    chunk_type = "table"
                elif "\n•" in b_text or "\n-" in b_text:
                    chunk_type = "bullet_list"
                    
                tags = sorted(_semantic_tags_for_text(b_text))
                
                meta = {
                    "vacancy_no": block_vno,
                    "post_name": parent_post_name or "",
                    "section_title": "OCR Extracted Block" if chunk_type != "table" else "OCR Extracted Table",
                    "page_number": page_num,
                    "document_type": document_type,
                    "department": department,
                    "pdf_name": pdf_name,
                    "source_url": pdf_url,
                    "source": source,
                    "chunk_type": chunk_type,
                    "semantic_tags": tags,
                }
                
                dates_found = _extract_dates(b_text)
                if dates_found:
                    meta["dates_found"] = dates_found
                    
                chunks_list.append({"text": b_text, "metadata": meta})
                
        return chunks_list

    # 1b. Special case: some PDFs encode the main "table" as repeated Category blocks.
    # Parse those into structured chunks first so Q&A can be clean and precise.
    chunks_list.extend(_parse_category_profiles(
        full_text=full_doc_text,
        pdf_url=pdf_url,
        document_type=document_type,
        source=source,
        department=department,
    ))

    # Map vacancy_no to post_name based on category profile chunks (if any)
    vno_to_post_name = {}
    for c in chunks_list:
        vno = c["metadata"].get("vacancy_no")
        pn = c["metadata"].get("post_name")
        if vno and pn:
            vno_to_post_name[vno] = pn

    parent_post_name = ""
    # Extract parent post name from the first page text
    first_page_text = full_doc_text[:1500]
    pn_match = re.search(r"(?:post\s*name|name\s*of\s*the\s*post|name\s*of\s*post)\s*[:\-]?\s*([^\n]+)", first_page_text, re.I)
    if pn_match:
        parent_post_name = re.sub(r"\s+", " ", pn_match.group(1)).strip(" :-—–•. ")

    if not parent_post_name and vacancy_no:
        try:
            from RITES_Career_Chatbot.db.database import SessionLocal
            from RITES_Career_Chatbot.db.models import Vacancy
            db = SessionLocal()
            v_rec = db.query(Vacancy).filter(Vacancy.vacancy_no == vacancy_no).first()
            if v_rec and v_rec.vacancy_description:
                parent_post_name = v_rec.vacancy_description
            db.close()
        except Exception:
            pass

    # 2. Extract tables page by page using pdfplumber to handle layouts perfectly
    page_tables = {}
    try:
        with pdfplumber.open(pdf_filepath) as pdf:
            for i, page in enumerate(pdf.pages):
                tables = page.extract_tables()
                if tables:
                    page_tables[i + 1] = [table_to_markdown(t) for t in tables if t]
    except Exception as e:
        print(f"pdfplumber table extraction failed: {e}")

    # 3. Read structure page by page using PyMuPDF (fitz)
    try:
        doc = fitz.open(pdf_filepath)
        current_section = "General Info"
        current_heading_path = ["General Info"]
        active_block_tags = []  # tags inherited from section heading (e.g., eligibility/salary)
        current_vacancy_in_pdf = vacancy_no  # supports PDFs containing multiple vacancy numbers
        paragraph_buffer = []
        paragraph_buffer_pages = []

        def flush_paragraph_buffer():
            nonlocal paragraph_buffer, paragraph_buffer_pages
            if not paragraph_buffer:
                return
            text = "\n".join(paragraph_buffer).strip()
            if not text:
                paragraph_buffer = []
                paragraph_buffer_pages = []
                return
            # Use first page in buffer as primary page reference
            page_num = paragraph_buffer_pages[0] if paragraph_buffer_pages else None
            tags = sorted(set(active_block_tags + _semantic_tags_for_text(text)))
            
            pn_val = vno_to_post_name.get(current_vacancy_in_pdf) or parent_post_name or ""
            if len(pn_val) > 200:
                pn_val = pn_val[:197] + "..."

            meta = {
                "vacancy_no": current_vacancy_in_pdf,
                "post_name": pn_val,
                "section_title": current_section,
                "page_number": page_num,
                "document_type": document_type,
                "department": department,
                "pdf_name": pdf_name,
                "source_url": pdf_url,
                "source": source,
                "chunk_type": "paragraph",
                "heading_path": current_heading_path[:],
                "semantic_tags": tags,
            }
            dates_found = _extract_dates(text)
            if dates_found:
                meta["dates_found"] = dates_found
            chunks_list.append({"text": text, "metadata": meta})
            paragraph_buffer = []
            paragraph_buffer_pages = []
        
        for page_idx, page in enumerate(doc):
            page_num = page_idx + 1
            blocks = page.get_text("blocks")
            # Sort blocks top-to-bottom, left-to-right
            blocks.sort(key=lambda b: (b[1], b[0]))

            # Font-based heading hints (used to strengthen heading detection)
            heading_items = _extract_heading_candidates_with_fonts(page)
            font_sizes = [it[3] for it in heading_items if it[2].strip()]
            font_threshold = None
            if font_sizes:
                # Use a robust threshold: > 75th percentile
                font_sizes_sorted = sorted(font_sizes)
                font_threshold = font_sizes_sorted[int(0.75 * (len(font_sizes_sorted) - 1))]
            
            # Extract tables for this page
            tables_md = page_tables.get(page_num, [])
            for table_md in tables_md:
                if table_md.strip():
                    pn_val = vno_to_post_name.get(current_vacancy_in_pdf) or parent_post_name or ""
                    if len(pn_val) > 200:
                        pn_val = pn_val[:197] + "..."

                    meta = {
                        "vacancy_no": current_vacancy_in_pdf,
                        "post_name": pn_val,
                        "section_title": f"{current_section} (Table)",
                        "page_number": page_num,
                        "document_type": document_type,
                        "department": department,
                        "pdf_name": pdf_name,
                        "source_url": pdf_url,
                        "source": source,
                        "chunk_type": "table"
                    }
                    chunks_list.append({
                        "text": table_md,
                        "metadata": meta
                    })
            
            for block in blocks:
                block_text = block[4].strip()
                if not block_text:
                    continue

                # If this block indicates a different vacancy number inside the same PDF, switch context
                detected_vnos = _detect_vacancy_numbers(block_text)
                if detected_vnos:
                    # Choose the first detected as the active vacancy context
                    # (Most PDFs use one vacancy no per section header)
                    vno_new = detected_vnos[0]
                    if vno_new and vno_new != current_vacancy_in_pdf:
                        flush_paragraph_buffer()
                        current_vacancy_in_pdf = vno_new
                
                # Decide if this block is a heading
                is_heading = False
                normalized = _normalize_heading(block_text)
                lines = [l.strip() for l in block_text.split("\n") if l.strip()]
                if len(lines) == 1 and _looks_like_heading(normalized):
                    is_heading = True

                # Strengthen heading detection using font size if available (line-level)
                if not is_heading and len(lines) == 1 and font_threshold is not None:
                    # Match this text to a heading item and compare font size
                    for (_, _, t, max_sz) in heading_items:
                        if _normalize_heading(t).lower() == normalized.lower() and max_sz > font_threshold:
                            is_heading = True
                            break

                # If heading, flush buffer and update section + inherited tags
                if is_heading:
                    flush_paragraph_buffer()
                    current_section = normalized
                    current_heading_path = [normalized]
                    active_block_tags = _semantic_tags_for_text(normalized)
                    
                    pn_val = vno_to_post_name.get(current_vacancy_in_pdf) or parent_post_name or ""
                    if len(pn_val) > 200:
                        pn_val = pn_val[:197] + "..."

                    meta = {
                        "vacancy_no": current_vacancy_in_pdf,
                        "post_name": pn_val,
                        "section_title": current_section,
                        "page_number": page_num,
                        "document_type": document_type,
                        "department": department,
                        "pdf_name": pdf_name,
                        "source_url": pdf_url,
                        "source": source,
                        "chunk_type": "heading",
                        "heading_path": current_heading_path[:],
                        "semantic_tags": active_block_tags[:],
                    }
                    chunks_list.append({"text": normalized, "metadata": meta})
                    continue

                # Tables already handled above; now bullets vs paragraphs
                bullet_lines = _split_bullets(block_text)
                if bullet_lines:
                    flush_paragraph_buffer()
                    text = "\n".join(bullet_lines).strip()
                    tags = sorted(set(active_block_tags + _semantic_tags_for_text(text)))
                    
                    pn_val = vno_to_post_name.get(current_vacancy_in_pdf) or parent_post_name or ""
                    if len(pn_val) > 200:
                        pn_val = pn_val[:197] + "..."

                    meta = {
                        "vacancy_no": current_vacancy_in_pdf,
                        "post_name": pn_val,
                        "section_title": current_section,
                        "page_number": page_num,
                        "document_type": document_type,
                        "department": department,
                        "pdf_name": pdf_name,
                        "source_url": pdf_url,
                        "source": source,
                        "chunk_type": "bullet_list",
                        "heading_path": current_heading_path[:],
                        "semantic_tags": tags,
                    }
                    dates_found = _extract_dates(text)
                    if dates_found:
                        meta["dates_found"] = dates_found
                    chunks_list.append({"text": text, "metadata": meta})
                    continue

                # Otherwise treat as paragraph text; buffer it for "chunk by paragraphs"
                paragraph_buffer.append(block_text)
                paragraph_buffer_pages.append(page_num)

                # Flush if buffer gets large to keep chunk sizes reasonable
                if sum(len(p) for p in paragraph_buffer) >= 1400:
                    flush_paragraph_buffer()

        # Flush any remaining buffered text at end of document
        flush_paragraph_buffer()
                
    except Exception as e:
        print(f"Error semantic chunking {pdf_filepath}: {e}")
        
    return chunks_list
