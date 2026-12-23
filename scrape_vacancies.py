import os
import json
from playwright.sync_api import sync_playwright
from bs4 import BeautifulSoup
from db.database import SessionLocal
from db.crud import upsert_vacancy, save_chunks_by_source
from scraper.pdf_extractor import download_pdf, download_and_extract_pdf
from embeddings.embedder import embeddings
from pdf_intelligence.pipeline import process_pdf, process_text
import datetime


def build_json_chunks(entity: dict) -> list[dict]:
    """Build 3 structured JSON chunks from an extracted vacancy entity.
    Each chunk contains core identifiers (vacancy_no, post_name, section_title)
    plus domain-specific fields.  Serialised as JSON strings downstream.
    """
    vno = entity.get("vacancy_no", "")
    pn = entity.get("post_name", "")

    # 1 — Eligibility & Qualifications
    elig = {
        "vacancy_no": vno,
        "post_name": pn,
        "section_title": "Eligibility & Qualifications",
        "qualification": entity.get("qualification", ""),
        "experience": entity.get("experience", ""),
        "age_limit": entity.get("age_limit", ""),
    }

    # 2 — Compensation & Tenure
    comp = {
        "vacancy_no": vno,
        "post_name": pn,
        "section_title": "Compensation & Tenure",
        "salary": entity.get("salary", ""),
        "location": entity.get("location", ""),
        "tenure": entity.get("tenure", ""),
    }

    # 3 — Selection & Application Process
    sel = {
        "vacancy_no": vno,
        "post_name": pn,
        "section_title": "Selection & Application Process",
        "selection_process": entity.get("selection_process", ""),
        "application_fee": entity.get("application_fee", ""),
        "application_procedure": entity.get("application_steps", ""),
    }

    return [elig, comp, sel]


def scrape_vacancies():
    url = "https://www.rites.com/Career"

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page()
        page.goto(url)
        process_table(page, "live")
        browser.close()


def process_table(page, status):
    html = page.content()
    soup = BeautifulSoup(html, "html.parser")

    tables = soup.find_all("table")
    db = SessionLocal()
    try:
        for table in tables:
            headers = [th.text.strip().lower() for th in table.find_all("th")]
            if any("vacancy no" in h for h in headers) or any("description" in h for h in headers):
                rows = table.find_all("tr")[1:]
                for row in rows:
                    cols = row.find_all("td")
                    if len(cols) >= 6:
                        try:
                            sno = int(cols[0].text.strip())
                        except Exception:
                            sno = None
                        vacancy_no = cols[1].text.strip()
                        if not vacancy_no:
                            continue
                        description = cols[2].text.strip()

                        try:
                            date_hosting = datetime.datetime.strptime(cols[3].text.strip(), "%d-%m-%Y").date()
                        except Exception:
                            date_hosting = None

                        try:
                            date_closing = datetime.datetime.strptime(cols[4].text.strip(), "%d-%m-%Y").date()
                        except Exception:
                            date_closing = None

                        pdf_links = []
                        for link_tag in cols[5].find_all("a"):
                            if link_tag.has_attr("href"):
                                href = link_tag["href"]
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

                        emb = embeddings.embed_query(description) if description else None

                        vacancy_data = {
                            "sno": sno,
                            "vacancy_no": vacancy_no,
                            "vacancy_description": description,
                            "date_hosting": date_hosting,
                            "date_closing": date_closing,
                            "document_pdf_url": pdf_link,
                            "extracted_pdf_text": extracted_text,
                            "status": status,
                            "embedding": emb,
                        }
                        upsert_vacancy(db, vacancy_data)

                        # Use pdf_intelligence pipeline for smarter chunking
                        all_chunks = []
                        all_entities = []
                        for link, local_path in local_pdf_paths:
                            if os.path.exists(local_path) and local_path.lower().endswith('.pdf'):
                                result = process_pdf(
                                    pdf_path=local_path,
                                    pdf_url=link,
                                    vacancy_no=vacancy_no,
                                    document_type="vacancy",
                                    source="career",
                                )
                                all_chunks.extend(result["chunks"])
                                all_entities.extend(result.get("entities", []))

                        # --- Enriched SQL Metadata ---
                        # Collect enriched fields from ALL entities produced by
                        # the PDFs attached to this vacancy row.  Because vacancy_no
                        # formats differ (scraped: "VC Nos. YP/16-38/26" vs extracted:
                        # "YP/16/26"), we accept any non-empty entity that shares a
                        # common prefix or range overlap with the scraped vacancy_no.
                        from RITES_Career_Chatbot.rag.retriever import retriever as _retriever
                        for entity in all_entities:
                            if not entity.get("post_name") and not entity.get("qualification"):
                                continue
                            en = entity.get("vacancy_no", "")
                            if not en:
                                continue
                            if en == vacancy_no or en in vacancy_no or vacancy_no in en:
                                pass  # good match
                            elif _retriever._vacancy_matches(vacancy_no, en):
                                pass  # range overlap match
                            else:
                                # If the entity has data and no other entity has matched yet,
                                # accept it as a last resort (PDF belongs to this scrape row)
                                if not any(
                                    vacancy_data.get(f)
                                    for f in ("post_name", "qualification")
                                ):
                                    pass  # accept below
                                else:
                                    continue
                            for field in [
                                "post_name", "qualification", "experience",
                                "salary", "age_limit", "location",
                                "number_of_posts", "tenure", "selection_process",
                            ]:
                                val = entity.get(field)
                                if val:
                                    vacancy_data[field] = val
                            dates = entity.get("important_dates")
                            if dates:
                                vacancy_data["important_dates"] = dates
                            steps = entity.get("application_steps")
                            if steps:
                                vacancy_data["application_steps"] = steps

                        # Re-upsert with enriched structured fields
                        upsert_vacancy(db, vacancy_data)

                        # --- Structured JSON Chunking ---
                        json_chunks_built: list[dict] = []
                        for entity in all_entities:
                            json_chunks_built.extend(build_json_chunks(entity))

                        if json_chunks_built:
                            json_chunk_texts = [
                                json.dumps(c, indent=2, ensure_ascii=False)
                                for c in json_chunks_built
                            ]
                            json_chunk_metas = [
                                {
                                    "vacancy_no": c["vacancy_no"],
                                    "post_name": c["post_name"],
                                    "section_title": c["section_title"],
                                    "source": "pdf_intelligence",
                                    "chunk_type": "structured_json",
                                }
                                for c in json_chunks_built
                            ]
                            json_embeddings = []
                            for jt in json_chunk_texts:
                                try:
                                    json_embeddings.append(embeddings.embed_query(jt))
                                except Exception as e:
                                    print(f"Error embedding JSON chunk: {e}")
                                    json_embeddings.append(None)

                            valid_js = [
                                (jt, je, jm)
                                for jt, je, jm in zip(json_chunk_texts, json_embeddings, json_chunk_metas)
                                if je is not None
                            ]
                            if valid_js:
                                save_chunks_by_source(
                                    db, vacancy_no,
                                    [v[0] for v in valid_js],
                                    [v[1] for v in valid_js],
                                    "json_vacancy",
                                    [v[2] for v in valid_js],
                                )

                        # --- Existing text-based chunking (unchanged) ---
                        if all_chunks:
                            chunk_texts = [c["text"] for c in all_chunks]
                            chunk_metas = [c["metadata"] for c in all_chunks]

                            chunk_embeddings = []
                            for chunk_t in chunk_texts:
                                try:
                                    chunk_emb = embeddings.embed_query(chunk_t)
                                    chunk_embeddings.append(chunk_emb)
                                except Exception as chunk_ex:
                                    print(f"Error embedding vacancy chunk: {chunk_ex}")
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
                                save_chunks_by_source(db, vacancy_no, valid_chunks, valid_embs, "vacancy", valid_metas)
    except Exception as e:
        print(f"Error processing table for status {status}: {e}")
    finally:
        db.close()


if __name__ == "__main__":
    scrape_vacancies()
