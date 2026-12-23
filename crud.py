from sqlalchemy.orm import Session
from db.models import Vacancy, VacancyChunk, SelectionSchedule, Result, ScrapeLog
from sqlalchemy.dialects.postgresql import insert
import json


def upsert_vacancy(db: Session, vacancy_data: dict):
    stmt = insert(Vacancy).values(**vacancy_data)

    update_dict = {
        c.name: c
        for c in stmt.excluded
        if c.name not in ["id", "vacancy_no"]
    }

    stmt = stmt.on_conflict_do_update(
        index_elements=["vacancy_no"],
        set_=update_dict,
    )
    db.execute(stmt)
    db.commit()


def save_vacancy_chunks(db: Session, vacancy_no: str, chunks: list, embeddings_list: list):
    db.query(VacancyChunk).filter(VacancyChunk.vacancy_no == vacancy_no).delete()

    for text, emb in zip(chunks, embeddings_list):
        db_chunk = VacancyChunk(
            vacancy_no=vacancy_no,
            chunk_text=text,
            embedding=emb,
        )
        db.add(db_chunk)
    db.commit()


def save_chunks_by_source(
    db: Session, vacancy_no: str, chunks: list, embeddings_list: list,
    source: str, metadata_list: list = None,
):
    source_prefix = f"[SOURCE: {source.upper()}]"
    db.query(VacancyChunk).filter(
        VacancyChunk.vacancy_no == vacancy_no,
        VacancyChunk.chunk_text.like(f"{source_prefix}%"),
    ).delete(synchronize_session=False)

    for i, (text, emb) in enumerate(zip(chunks, embeddings_list)):
        meta = metadata_list[i] if metadata_list and i < len(metadata_list) else {}
        chunk_vacancy_no = meta.get("vacancy_no", vacancy_no)

        db_chunk = VacancyChunk(
            vacancy_no=chunk_vacancy_no,
            post_name=meta.get("post_name", ""),
            section_title=meta.get("section_title", ""),
            page_number=meta.get("page_number"),
            document_type=meta.get("document_type", ""),
            pdf_name=meta.get("pdf_name", ""),
            source_url=meta.get("source_url", ""),
            source=source,
            chunk_type=meta.get("chunk_type", "paragraph"),
            chunk_text=text,
            embedding=emb,
            metadata_json=meta,
            semantic_tags=meta.get("semantic_tags"),
        )
        db.add(db_chunk)
    db.commit()


def insert_schedule(db: Session, schedule_data: dict):
    existing = db.query(SelectionSchedule).filter(
        SelectionSchedule.vacancy_no == schedule_data.get("vacancy_no"),
        SelectionSchedule.publish_date == schedule_data.get("publish_date"),
    ).first()

    if not existing:
        db_schedule = SelectionSchedule(**schedule_data)
        db.add(db_schedule)
        db.commit()
        db.refresh(db_schedule)
        return db_schedule
    return existing


def insert_result(db: Session, result_data: dict):
    existing = db.query(Result).filter(
        Result.vacancy_no == result_data.get("vacancy_no"),
        Result.result_date == result_data.get("result_date"),
    ).first()

    if not existing:
        db_result = Result(**result_data)
        db.add(db_result)
        db.commit()
        db.refresh(db_result)
        return db_result
    return existing


def log_scrape(db: Session, scrape_type: str, status: str, records_upserted: int = 0, error_message: str = None):
    log = ScrapeLog(
        scrape_type=scrape_type,
        status=status,
        records_upserted=records_upserted,
        error_message=error_message,
    )
    db.add(log)
    db.commit()
    db.refresh(log)
    return log
