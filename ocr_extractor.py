import os
import sys
import tempfile
import fitz  # PyMuPDF
import easyocr

_READER = None

def get_easyocr_reader():
    global _READER
    if _READER is None:
        # Initialize EasyOCR reader for English language
        _READER = easyocr.Reader(['en'], gpu=False)
    return _READER

def extract_scanned_pdf_text_via_ocr(pdf_path: str, max_pages: int = 4) -> str:
    """
    Renders the first `max_pages` pages of a scanned PDF, runs EasyOCR on them,
    reconstructs high-fidelity layout-preserving lines (joining columns with ' | '),
    and returns the merged text.
    Uses cached ocr text if available to prevent redundant heavy computations.
    """
    if not os.path.exists(pdf_path):
        return ""

    # Check for cached OCR text first to prevent redundant heavy calculations
    cache_path = pdf_path + ".ocr.txt"
    if os.path.exists(cache_path) and os.path.getsize(cache_path) > 0:
        print(f"Loading layout-preserving OCR text from cache for: {os.path.basename(pdf_path)}")
        try:
            with open(cache_path, "r", encoding="utf-8") as f:
                return f.read()
        except Exception as e:
            print(f"Error reading OCR cache for {pdf_path}: {e}")

    try:
        doc = fitz.open(pdf_path)
    except Exception as e:
        print(f"Error opening PDF {pdf_path}: {e}")
        return ""

    num_pages = len(doc)
    pages_to_ocr = min(num_pages, max_pages)
    print(f"Running layout-preserving OCR on {pages_to_ocr} of {num_pages} pages for: {os.path.basename(pdf_path)}")

    reader = get_easyocr_reader()
    full_text = []

    with tempfile.TemporaryDirectory() as temp_dir:
        for page_idx in range(pages_to_ocr):
            try:
                page = doc[page_idx]
                # Render to high-resolution image for best OCR quality
                pix = page.get_pixmap(dpi=180)
                image_path = os.path.join(temp_dir, f"page_{page_idx}.png")
                pix.save(image_path)

                # Run EasyOCR
                results = reader.readtext(image_path)
                if not results:
                    continue

                # Reconstruct lines with layout sorting
                spans = []
                for bbox, text, conf in results:
                    x0 = min(pt[0] for pt in bbox)
                    x1 = max(pt[0] for pt in bbox)
                    y0 = min(pt[1] for pt in bbox)
                    y1 = max(pt[1] for pt in bbox)
                    yc = (y0 + y1) / 2.0
                    spans.append({
                        "x0": x0,
                        "x1": x1,
                        "y0": y0,
                        "y1": y1,
                        "yc": yc,
                        "text": text
                    })

                lines = []
                while spans:
                    span = spans.pop(0)
                    line_group = [span]
                    remaining = []
                    for s in spans:
                        # Group text spans within 15 vertical pixels of each other
                        if abs(s["yc"] - span["yc"]) < 15:
                            line_group.append(s)
                        else:
                            remaining.append(s)
                    spans = remaining

                    # Sort horizontally left-to-right
                    line_group.sort(key=lambda x: x["x0"])

                    line_text = ""
                    for i, s in enumerate(line_group):
                        if i > 0:
                            prev = line_group[i-1]
                            gap = s["x0"] - prev["x1"]
                            # If gap is significant, represent it as a table column separator
                            if gap > 30:
                                line_text += " | "
                            else:
                                line_text += " "
                        line_text += s["text"]
                    lines.append((min(s["y0"] for s in line_group), line_text))

                lines.sort(key=lambda x: x[0])
                page_text = f"--- PAGE {page_idx + 1} ---\n" + "\n".join(l[1] for l in lines)
                full_text.append(page_text)
            except Exception as page_ex:
                print(f"Error OCR-ing page {page_idx + 1} of {os.path.basename(pdf_path)}: {page_ex}")

    doc.close()
    merged = "\n\n".join(full_text)

    # Save to cache
    try:
        with open(cache_path, "w", encoding="utf-8") as f:
            f.write(merged)
    except Exception as cache_ex:
        print(f"Error writing OCR cache: {cache_ex}")

    return merged
