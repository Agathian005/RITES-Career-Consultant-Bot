import os
import tempfile
import requests
import pdfplumber
import fitz  # PyMuPDF

PDF_DIR = os.path.join(tempfile.gettempdir(), "rites_pdfs")
os.makedirs(PDF_DIR, exist_ok=True)

def download_pdf(pdf_url: str) -> str:
    """
    Downloads a PDF to a stable temp folder and returns the local file path.
    Returns "" if pdf_url is invalid or download fails.
    """
    if not pdf_url or "http" not in pdf_url:
        return ""

    try:
        filename = (pdf_url.split("/")[-1] or "temp.pdf").split("?")[0]
        if not filename.lower().endswith(".pdf"):
            filename += ".pdf"
        filepath = os.path.join(PDF_DIR, filename)

        # Avoid re-downloading if we already have the file
        if os.path.exists(filepath) and os.path.getsize(filepath) > 0:
            return filepath

        response = requests.get(pdf_url, timeout=20)
        response.raise_for_status()
        with open(filepath, "wb") as f:
            f.write(response.content)
        return filepath
    except Exception as e:
        print(f"Error downloading PDF from {pdf_url}: {e}")
        return ""

def download_and_extract_pdf(pdf_url: str) -> str:
    if not pdf_url or "http" not in pdf_url:
        return ""
        
    try:
        filepath = download_pdf(pdf_url)
        if not filepath:
            return ""
            
        text = ""
        try:
            with pdfplumber.open(filepath) as pdf:
                for page in pdf.pages:
                    extracted = page.extract_text()
                    if extracted:
                        text += extracted + "\n"
        except Exception as e:
            print(f"pdfplumber failed for {pdf_url}: {e}, falling back to PyMuPDF")
            try:
                doc = fitz.open(filepath)
                for page in doc:
                    text += page.get_text()
                doc.close()
            except Exception as e2:
                print(f"PyMuPDF fallback failed: {e2}")

        text = text.strip()
        if not text:
            print(f"PDF text extraction returned empty. Running layout OCR for: {pdf_url}")
            from scraper.ocr_extractor import extract_scanned_pdf_text_via_ocr
            text = extract_scanned_pdf_text_via_ocr(filepath)
                
        return text
    except Exception as e:
        print(f"Error extracting PDF from {pdf_url}: {e}")
        return ""
