import os
import re
import requests
from pathlib import Path
from urllib.parse import urlparse, unquote


PDF_DIR = Path(__file__).resolve().parent.parent / "output" / "pdfs"


def sanitise_filename(url: str) -> str:
    parsed = urlparse(url)
    path = unquote(parsed.path)
    name = os.path.basename(path)
    if not name.lower().endswith(".pdf"):
        name += ".pdf"
    name = re.sub(r"[^a-zA-Z0-9_\-\.]", "_", name)
    return name


def download_pdf(url: str, dest: Path) -> Path | None:
    if dest.exists():
        print(f"[downloader] Already exists, skipping: {dest.name}")
        return dest
    try:
        resp = requests.get(url, timeout=60, stream=True)
        resp.raise_for_status()
        with open(dest, "wb") as f:
            for chunk in resp.iter_content(chunk_size=8192):
                f.write(chunk)
        print(f"[downloader] Downloaded: {dest.name}")
        return dest
    except Exception as e:
        print(f"[downloader] FAILED {url}: {e}")
        return None


def download_all_pdfs(pdf_urls: list[str]) -> list[Path]:
    PDF_DIR.mkdir(parents=True, exist_ok=True)
    downloaded: list[Path] = []
    for url in pdf_urls:
        fname = sanitise_filename(url)
        dest = PDF_DIR / fname
        result = download_pdf(url, dest)
        if result:
            downloaded.append(result)
    print(f"[downloader] Total PDFs available: {len(downloaded)}")
    return downloaded


if __name__ == "__main__":
    from scrape_career import scrape_pdf_links
    urls = scrape_pdf_links()
    download_all_pdfs(urls)
