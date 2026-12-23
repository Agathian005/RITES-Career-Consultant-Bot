import datetime
from playwright.sync_api import sync_playwright
from bs4 import BeautifulSoup
from db.database import SessionLocal
from db.crud import insert_schedule
from scraper.pdf_extractor import download_and_extract_pdf, download_pdf

def scrape_schedule():
    db = SessionLocal()
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            page = browser.new_page()
            
            # Scrape Live Selection Schedules
            page.goto("https://www.rites.com/SelectionSchedule")
            process_schedule_page(page, db)
            
            # Scrape Archived Selection Schedules
            page.goto("https://www.rites.com/SelectionScheduleOld")
            process_schedule_page(page, db)
            
            browser.close()
    finally:
        db.close()

def process_schedule_page(page, db):
    html = page.content()
    soup = BeautifulSoup(html, 'html.parser')
    
    tables = soup.find_all('table')
    for table in tables:
        headers = [th.text.strip().lower() for th in table.find_all('th')]
        if any('schedule' in h for h in headers) or any('publish' in h for h in headers):
            rows = table.find_all('tr')[1:]
            for row in rows:
                cols = row.find_all('td')
                if len(cols) >= 5:
                    sno = int(cols[0].text.strip()) if cols[0].text.strip().isdigit() else None
                    vacancy_no = cols[1].text.strip()
                    description = cols[2].text.strip()
                    try:
                        publish_date = datetime.datetime.strptime(cols[3].text.strip(), "%d-%m-%Y").date()
                    except:
                        publish_date = None
                        
                    pdf_links = []
                    for link_tag in cols[4].find_all('a'):
                        if link_tag.has_attr('href'):
                            href = link_tag['href']
                            if not href.startswith("http"):
                                href = "https://www.rites.com" + href
                            pdf_links.append(href)
                    pdf_link = ",".join(pdf_links)
                            
                    extracted_texts = []
                    local_pdf_paths = []
                    for link in pdf_links:
                        local_path = download_pdf(link) if link else ""
                        if local_path:
                            local_pdf_paths.append((link, local_path))
                        txt = download_and_extract_pdf(link) if link else ""
                        if txt:
                            extracted_texts.append(txt)
                    extracted_text = "\n\n".join(extracted_texts)
                    
                    schedule_data = {
                        "sno": sno,
                        "vacancy_no": vacancy_no,
                        "vacancy_description": description,
                        "publish_date": publish_date,
                        "download_pdf_url": pdf_link,
                        "extracted_pdf_text": extracted_text
                    }
                    insert_schedule(db, schedule_data)
                    
                    # Chunk, embed, and store in vacancy_chunks with source schedule
                    import os
                    from pdf_intelligence.pipeline import process_pdf
                    all_chunks = []
                    for link, local_path in local_pdf_paths:
                        if os.path.exists(local_path):
                            result = process_pdf(
                                pdf_path=local_path,
                                pdf_url=link,
                                vacancy_no=vacancy_no,
                                document_type="schedule",
                                source="selection_schedule",
                            )
                            all_chunks.extend(result["chunks"])

                    if all_chunks:
                        chunk_texts = [c["text"] for c in all_chunks]
                        chunk_metas = [c["metadata"] for c in all_chunks]

                        from embeddings.embedder import embeddings
                        chunk_embeddings = []
                        for chunk_t in chunk_texts:
                            try:
                                chunk_emb = embeddings.embed_query(chunk_t)
                                chunk_embeddings.append(chunk_emb)
                            except Exception as chunk_ex:
                                print(f"Error embedding schedule chunk: {chunk_ex}")
                                chunk_embeddings.append(None)

                        valid_chunks = []
                        valid_embs = []
                        valid_metas = []
                        for ct, ce, cm in zip(chunk_texts, chunk_embeddings, chunk_metas):
                            if ce is not None:
                                valid_chunks.append(ct)
                                valid_embs.append(ce)
                                valid_metas.append(cm)

                        if valid_chunks:
                            from db.crud import save_chunks_by_source
                            save_chunks_by_source(db, vacancy_no, valid_chunks, valid_embs, "schedule", valid_metas)

if __name__ == "__main__":
    scrape_schedule()
