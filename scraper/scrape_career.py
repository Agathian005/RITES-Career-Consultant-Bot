import re
import time
from urllib.parse import urljoin, urlparse
from bs4 import BeautifulSoup
from playwright.sync_api import sync_playwright


CAREER_URL = "https://rites.com/Career"
PDF_PATTERN = re.compile(r"\.pdf$", re.IGNORECASE)


def fetch_rendered_html(url: str, timeout: int = 60000) -> str:
    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True)
        context = browser.new_context(
            user_agent=(
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/120.0.0.0 Safari/537.36"
            )
        )
        page = context.new_page()
        page.goto(url, wait_until="domcontentloaded", timeout=timeout)

        # Wait for DataTable AJAX to populate tbody
        try:
            page.wait_for_selector("table#datatable1 tbody tr", timeout=15000)
        except Exception:
            print("[scraper] Warning: table rows did not appear within timeout")
        time.sleep(3)
        html = page.content()
        browser.close()
    return html


def extract_table_vacancies(html: str) -> list[dict]:
    """Extract vacancy rows from the rendered DataTable."""
    soup = BeautifulSoup(html, "html.parser")
    rows = soup.select("table#datatable1 tbody tr")
    vacancies: list[dict] = []

    for tr in rows:
        cols = tr.find_all("td")
        if len(cols) < 6:
            continue
        vacancy_no_tag = cols[1]
        vacancy_no = vacancy_no_tag.get_text(strip=True)

        desc_tag = cols[2]
        desc_link = desc_tag.find("a")
        if desc_link and desc_link.get("href"):
            detail_link = urljoin(CAREER_URL, desc_link["href"])
        else:
            detail_link = ""

        posting_date = cols[3].get_text(strip=True)
        closing_date = cols[4].get_text(strip=True)

        doc_tag = cols[5]
        doc_link_tag = doc_tag.find("a", href=True)
        doc_link = urljoin(CAREER_URL, doc_link_tag["href"]) if doc_link_tag else ""

        vacancies.append({
            "vacancy_no": vacancy_no,
            "title": desc_tag.get_text(" ", strip=True),
            "detail_link": detail_link,
            "posting_date": posting_date,
            "closing_date": closing_date,
            "doc_link": doc_link,
        })

    return vacancies


def extract_pdf_links(html: str, base_url: str) -> list[str]:
    soup = BeautifulSoup(html, "html.parser")
    pdf_links: set[str] = set()

    for tag in soup.find_all(["a", "iframe", "embed"], href=True):
        href = tag.get("href", "").strip()
        if PDF_PATTERN.search(href):
            absolute = urljoin(base_url, href)
            pdf_links.add(absolute)

    for tag in soup.find_all("source", src=True):
        src = tag.get("src", "").strip()
        if PDF_PATTERN.search(src):
            absolute = urljoin(base_url, src)
            pdf_links.add(absolute)

    return sorted(pdf_links)


def scrape_all() -> dict:
    print(f"[scraper] Fetching {CAREER_URL} ...")
    html = fetch_rendered_html(CAREER_URL)

    table_vacancies = extract_table_vacancies(html)
    pdf_links = extract_pdf_links(html, CAREER_URL)

    print(f"[scraper] Found {len(table_vacancies)} table vacancy row(s)")
    print(f"[scraper] Found {len(pdf_links)} PDF link(s)")

    return {
        "table_vacancies": table_vacancies,
        "pdf_links": pdf_links,
    }


def scrape_pdf_links() -> list[str]:
    return scrape_all()["pdf_links"]


if __name__ == "__main__":
    result = scrape_all()
    print("\n--- Table Vacancies ---")
    for v in result["table_vacancies"]:
        print(f"  {v['vacancy_no']}: {v['title'][:60]}")
    print("\n--- PDF Links ---")
    for link in result["pdf_links"]:
        print(f"  {link}")
