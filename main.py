import json
import sys
from pathlib import Path

from scraper.scrape_career import scrape_all
from scraper.pdf_downloader import download_all_pdfs, sanitise_filename
from extractor.parser import parse_pdf_full
from extractor.vacancy_detector import detect_vacancies_in_pdf
from extractor.entity_extractor import (
    process_vacancy_document,
    save_vacancy_json,
    merge_table_metadata,
)

PDF_DIR = Path(__file__).resolve().parent / "output" / "pdfs"
JSON_DIR = Path(__file__).resolve().parent / "output" / "extracted_json"


def save_table_vacancies_json(table_vacancies: list[dict], output_dir: Path) -> Path:
    dest = output_dir / "_table_vacancies.json"
    with open(dest, "w", encoding="utf-8") as f:
        json.dump(table_vacancies, f, indent=2, ensure_ascii=False)
    print(f"  [save] Table vacancies metadata -> {dest.name}")
    return dest


def run_pipeline():
    print("=" * 60)
    print("  RITES PDF INTELLIGENCE PIPELINE")
    print("=" * 60)

    # Step 1 - Scrape (table + PDF links)
    print("\n[Step 1] Scraping career page (table vacancies + PDF links)...")
    scraped = scrape_all()
    table_vacancies = scraped["table_vacancies"]
    pdf_urls = scraped["pdf_links"]

    print(f"  Table vacancies found: {len(table_vacancies)}")
    print(f"  PDF links found      : {len(pdf_urls)}")

    # Build lookup: vacancy_no -> table metadata
    table_lookup: dict[str, dict] = {}
    for tv in table_vacancies:
        vno = tv.get("vacancy_no", "").strip()
        if vno:
            table_lookup[vno] = tv

    # Build lookup: PDF filename -> original download URL
    pdf_url_by_name: dict[str, str] = {}
    for url in pdf_urls:
        pdf_url_by_name[sanitise_filename(url)] = url

    # Step 2 - Download PDFs
    print("\n[Step 2] Downloading PDFs...")
    pdf_files = download_all_pdfs(pdf_urls)

    JSON_DIR.mkdir(parents=True, exist_ok=True)

    # Save table vacancies as a reference JSON
    save_table_vacancies_json(table_vacancies, JSON_DIR)

    # Step 3-6: Parse, Detect, Extract, Save
    print("\n[Step 3] Parsing, detecting vacancies & extracting entities...")
    total_vacancies = 0

    for pdf_path in pdf_files:
        print(f"\n  Processing: {pdf_path.name}")
        pdf_data = parse_pdf_full(pdf_path)
        vacancy_docs = detect_vacancies_in_pdf(pdf_data)

        for idx, vdoc in enumerate(vacancy_docs):
            extracted = process_vacancy_document(vdoc)
            # Attach PDF link
            pdf_url = pdf_url_by_name.get(pdf_path.name)
            if pdf_url:
                extracted["doc_link"] = pdf_url
            if not extracted.get("_source"):
                extracted["_source"] = "pdf"
            # Merge table metadata if vacancy_no matches
            vno = extracted.get("vacancy_no")
            if vno and vno in table_lookup:
                merge_table_metadata(extracted, table_lookup[vno])
            save_vacancy_json(extracted, JSON_DIR, total_vacancies)
            total_vacancies += 1

    # Also create vacancy entries from table rows that had NO matching PDF
    for tv in table_vacancies:
        vno = tv.get("vacancy_no", "").strip()
        if vno and not any(
            (JSON_DIR / f"{vno.replace('/', '_')}.json").exists()
            for _ in [1]
        ):
            alt_name = vno.replace("/", "_").replace("\\", "_")
            alt_path = JSON_DIR / f"{alt_name}.json"
            if alt_path.exists():
                continue
            # Build a basic entry from table data
            basic_entry = {
                "vacancy_no": vno,
                "post_name": tv.get("title", ""),
                "qualification": None,
                "experience": None,
                "salary": None,
                "location": None,
                "tenure": None,
                "dates": [],
                "selection_process": None,
                "full_text": "",
                "_source": "table",
                "posting_date": tv.get("posting_date", ""),
                "closing_date": tv.get("closing_date", ""),
                "doc_link": tv.get("doc_link", ""),
            }
            save_vacancy_json(basic_entry, JSON_DIR, total_vacancies)
            total_vacancies += 1

    # Step 7 - Summary
    print("\n" + "=" * 60)
    print(f"  EXTRACTION SUMMARY")
    print("=" * 60)
    print(f"  Total vacancies extracted: {total_vacancies}")
    print(f"  JSON output dir         : {JSON_DIR}")
    print("=" * 60)

    print("\nTo launch the Streamlit dashboard:")
    print(f"  cd {Path(__file__).resolve().parent}")
    print("  streamlit run viewer/app.py")


def main():
    try:
        run_pipeline()
    except KeyboardInterrupt:
        print("\nInterrupted by user.")
        sys.exit(1)
    except Exception as e:
        print(f"\nERROR: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
