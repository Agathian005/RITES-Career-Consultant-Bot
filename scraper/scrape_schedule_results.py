import re
import time
from urllib.parse import urljoin
from playwright.sync_api import sync_playwright

BASE_URL = "https://rites.com"
PDF_PATTERN = re.compile(r"\.pdf$", re.IGNORECASE)


def fetch_page_table(url: str, table_id: str = "datatable", max_rows: int = 10) -> list[dict]:
    """Render a page with Playwright, extract rows from the DataTable."""
    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True)
        page = browser.new_page()
        page.goto(url, wait_until="domcontentloaded", timeout=60000)
        try:
            page.wait_for_selector(f"table#{table_id} tbody tr", timeout=15000)
        except Exception:
            print(f"[scraper] Warning: no rows appeared for {url}")
        time.sleep(3)

        rows_el = page.query_selector_all(f"table#{table_id} tbody tr")
        entries: list[dict] = []
        for tr in rows_el[:max_rows]:
            cells = tr.query_selector_all("td")
            if len(cells) < 5:
                continue

            sno = cells[0].inner_text().strip()
            vacancy_no = cells[1].inner_text().strip()
            desc = cells[2].inner_text().strip()
            date_text = cells[3].inner_text().strip()

            # PDF download link
            link_tag = cells[4].query_selector("a[href]")
            doc_link = ""
            if link_tag:
                href = link_tag.get_attribute("href")
                if href:
                    doc_link = urljoin(BASE_URL, href)

            entries.append({
                "s_no": sno,
                "vacancy_no": vacancy_no,
                "description": desc,
                "date": date_text,
                "doc_link": doc_link,
            })
        browser.close()
    return entries


def scrape_selection_schedule(max_rows: int = 10) -> list[dict]:
    url = f"{BASE_URL}/SelectionSchedule"
    print(f"[scraper] Fetching {url} ...")
    entries = fetch_page_table(url, table_id="datatable", max_rows=max_rows)
    print(f"[scraper] SelectionSchedule: {len(entries)} entries")
    return entries


def scrape_results(max_rows: int = 10) -> list[dict]:
    url = f"{BASE_URL}/Result"
    print(f"[scraper] Fetching {url} ...")
    entries = fetch_page_table(url, table_id="datatable", max_rows=max_rows)
    print(f"[scraper] Result: {len(entries)} entries")
    return entries


def scrape_all(max_rows: int = 10) -> dict:
    return {
        "selection_schedule": scrape_selection_schedule(max_rows),
        "results": scrape_results(max_rows),
    }


if __name__ == "__main__":
    data = scrape_all(max_rows=10)
    for key, entries in data.items():
        print(f"\n=== {key} ===")
        for e in entries:
            print(f"  {e['s_no']:>3}. {e['vacancy_no']:30s} | {e['description'][:50]:50s} | {e['date']:15s} | {e['doc_link']}")
