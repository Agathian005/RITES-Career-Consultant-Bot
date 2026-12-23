from sqlalchemy import Column, Integer, String, Text, Date, DateTime, func, JSON
from pgvector.sqlalchemy import Vector
from RITES_Career_Chatbot.db.database import Base


class Vacancy(Base):
    __tablename__ = "vacancies"
    __table_args__ = {"extend_existing": True}

    id = Column(Integer, primary_key=True, index=True)
    sno = Column(Integer)
    vacancy_no = Column(String(50), unique=True, index=True, nullable=False)
    vacancy_description = Column(Text)
    date_hosting = Column(Date)
    date_closing = Column(Date)
    document_pdf_url = Column(Text)
    extracted_pdf_text = Column(Text)
    status = Column(String(10), default="live")
    embedding = Column(Vector(768))
    scraped_at = Column(DateTime, default=func.now())

    # Structured fields
    post_name = Column(Text)
    qualification = Column(Text)
    experience = Column(Text)
    salary = Column(Text)
    age_limit = Column(Text)
    location = Column(Text)
    number_of_posts = Column(Text)
    tenure = Column(Text)
    selection_process = Column(Text)
    important_dates = Column(JSON)
    application_steps = Column(Text)


class VacancyChunk(Base):
    __tablename__ = "vacancy_chunks"
    __table_args__ = {"extend_existing": True}

    id = Column(Integer, primary_key=True, index=True)
    vacancy_no = Column(String(50), index=True, nullable=False)
    post_name = Column(Text)
    section_title = Column(Text)
    page_number = Column(Integer)
    document_type = Column(String(50))
    pdf_name = Column(Text)
    source_url = Column(Text)
    source = Column(String(50))
    chunk_type = Column(String(50))
    chunk_text = Column(Text, nullable=False)
    embedding = Column(Vector(768))
    metadata_json = Column(JSON, nullable=True)
    semantic_tags = Column(JSON)


class SelectionSchedule(Base):
    __tablename__ = "selection_schedule"
    __table_args__ = {"extend_existing": True}

    id = Column(Integer, primary_key=True, index=True)
    sno = Column(Integer)
    vacancy_no = Column(String(50), index=True)
    vacancy_description = Column(Text)
    publish_date = Column(Date)
    download_pdf_url = Column(Text)
    extracted_pdf_text = Column(Text)
    scraped_at = Column(DateTime, default=func.now())


class Result(Base):
    __tablename__ = "results"
    __table_args__ = {"extend_existing": True}

    id = Column(Integer, primary_key=True, index=True)
    sno = Column(Integer)
    vacancy_no = Column(String(50), index=True)
    vacancy_description = Column(Text)
    result_date = Column(Date)
    download_pdf_url = Column(Text)
    extracted_pdf_text = Column(Text)
    scraped_at = Column(DateTime, default=func.now())


class ScrapeLog(Base):
    __tablename__ = "scrape_log"
    __table_args__ = {"extend_existing": True}

    id = Column(Integer, primary_key=True, index=True)
    scrape_type = Column(String(50))
    status = Column(String(20))
    records_upserted = Column(Integer)
    error_message = Column(Text)
    ran_at = Column(DateTime, default=func.now())
