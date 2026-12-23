import json
import re
from langchain.tools import tool
from RITES_Career_Chatbot.db.database import SessionLocal
from RITES_Career_Chatbot.db.models import Vacancy, SelectionSchedule, Result
from RITES_Career_Chatbot.rag.retriever import retriever

def row_to_dict(row):
    d = {}
    for column in row.__table__.columns:
        if column.name == "embedding":
            continue
        val = getattr(row, column.name)
        if hasattr(val, "isoformat") and val is not None:
            d[column.name] = val.isoformat()
        else:
            d[column.name] = val
    return d

def find_vacancy_by_number(db, vacancy_no):
    if not vacancy_no:
        return None
    
    v_no_clean = vacancy_no.lower().replace("vc nos.", "").replace("vc no.", "").strip()
    
    v = db.query(Vacancy).filter(Vacancy.vacancy_no == vacancy_no).first()
    if v:
        return v
        
    v = db.query(Vacancy).filter(Vacancy.vacancy_no.ilike(vacancy_no)).first()
    if v:
        return v
        
    v = db.query(Vacancy).filter(Vacancy.vacancy_no.ilike(f"%{v_no_clean}%")).first()
    if v:
        return v
        
    all_vacancies = db.query(Vacancy).all()
    for item in all_vacancies:
        item_clean = item.vacancy_no.lower().replace("vc nos.", "").replace("vc no.", "").strip()
        if v_no_clean in item_clean or item_clean in v_no_clean:
            return item
            
    return None

def find_records_by_number(db, model, vacancy_no):
    if not vacancy_no:
        return []
        
    v_no_clean = vacancy_no.lower().replace("vc nos.", "").replace("vc no.", "").strip()
    
    res = db.query(model).filter(model.vacancy_no == vacancy_no).all()
    if res:
        return res
        
    res = db.query(model).filter(model.vacancy_no.ilike(vacancy_no)).all()
    if res:
        return res
        
    res = db.query(model).filter(model.vacancy_no.ilike(f"%{v_no_clean}%")).all()
    if res:
        return res
        
    all_items = db.query(model).all()
    matching_items = []
    for item in all_items:
        if not item.vacancy_no:
            continue
        item_clean = item.vacancy_no.lower().replace("vc nos.", "").replace("vc no.", "").strip()
        if v_no_clean in item_clean or item_clean in v_no_clean:
            matching_items.append(item)
            
    return matching_items

def extract_relevant_snippets(text: str, query: str = None, max_chars: int = 15000) -> str:
    if not text:
        return ""
    if len(text) <= max_chars:
        return text
        
    keywords = [
        "qualification", "experience", "eligibility", "criteria", "education", "age limit", 
        "how to apply", "selection", "interview", "document", "certificate", "apply", 
        "application", "fee", "registration", "written test", "exam", "syllabus", 
        "salary", "pay scale", "remuneration", "venue", "posting", "deadline", "admit card"
    ]
    if query:
        words = re.findall(r'\b\w{4,}\b', query.lower())
        keywords.extend(words)
        
    keywords = list(set(keywords))
    
    locations = []
    text_lower = text.lower()
    for kw in keywords:
        for match in re.finditer(re.escape(kw), text_lower):
            locations.append(match.start())
            
    if not locations:
        return text[:max_chars] + "\n... [Truncated]"
        
    locations.sort()
    snippets = []
    snippet_window = 1000
    
    current_start = max(0, locations[0] - 200)
    current_end = min(len(text), current_start + snippet_window)
    
    for loc in locations[1:]:
        if loc < current_end + 300:
            current_end = min(len(text), loc + snippet_window)
        else:
            snippets.append((current_start, current_end))
            current_start = max(0, loc - 200)
            current_end = min(len(text), current_start + snippet_window)
    snippets.append((current_start, current_end))
    
    snippets = sorted(snippets, key=lambda x: x[1] - x[0], reverse=True)
    
    selected_text = []
    total_len = 0
    for start, end in sorted(snippets[:8]):
        snippet = text[start:end].strip()
        selected_text.append(f"... {snippet} ...")
        total_len += len(snippet)
        if total_len >= max_chars:
            break
            
    return "\n\n".join(selected_text)

@tool
def get_live_vacancies() -> str:
    """Returns a list of all live vacancies currently open for application."""
    db = SessionLocal()
    try:
        vacancies = db.query(Vacancy).filter(Vacancy.status == "live").order_by(Vacancy.date_closing.desc()).all()
        return json.dumps([row_to_dict(v) for v in vacancies])
    finally:
        db.close()

@tool
def get_vacancy_detail(vacancy_no: str) -> str:
    """Returns detailed information about a specific vacancy by its vacancy number."""
    db = SessionLocal()
    try:
        vacancy = find_vacancy_by_number(db, vacancy_no)
        if not vacancy:
            return f"No vacancy found with number {vacancy_no}."
            
        data = row_to_dict(vacancy)
        if vacancy.extracted_pdf_text:
            data["extracted_pdf_text"] = extract_relevant_snippets(vacancy.extracted_pdf_text)
            
        return json.dumps(data)
    finally:
        db.close()

@tool
def get_application_steps(vacancy_no: str) -> str:
    """Returns the steps to apply for a given vacancy number, including any links and specific instructions from the PDF advertisement."""
    db = SessionLocal()
    try:
        vacancy = find_vacancy_by_number(db, vacancy_no)
        if not vacancy:
            return json.dumps({"error": f"No vacancy found with number {vacancy_no}.", "vacancy_no": vacancy_no})
        
        pdf_text = vacancy.extracted_pdf_text or ""
        pdf_link = vacancy.document_pdf_url
        
        apply_keywords = [
            "how to apply", "apply online", "online apply", "application form",
            "registration", "register", "fill up", "submit online",
            "documents required", "necessary documents", "photocopies", "copies of",
            "application fee", "processing fee", "fee", "payment mode", "payment",
            "important dates", "last date", "closing date", "deadline",
            "eligibility criteria", "age limit", "qualification required",
            "terms and conditions", "general instructions"
        ]
        
        apply_content = extract_relevant_snippets(pdf_text, query=" ".join(apply_keywords))
        
        res = {
            "vacancy_no": vacancy.vacancy_no,
            "description": vacancy.vacancy_description,
            "apply_link": "https://recruit.rites.com/frmRegistration.aspx",
            "pdf_link": pdf_link,
            "pdf_application_instructions": apply_content
        }
            
        return json.dumps(res)
    finally:
        db.close()

@tool
def get_selection_schedule(vacancy_no: str) -> str:
    """Returns the selection schedule for a specific vacancy."""
    db = SessionLocal()
    try:
        schedules = find_records_by_number(db, SelectionSchedule, vacancy_no)
        if not schedules:
            return f"No selection schedule found for vacancy {vacancy_no}."
            
        res_list = []
        for s in schedules:
            d = row_to_dict(s)
            if s.extracted_pdf_text:
                d["extracted_pdf_text"] = extract_relevant_snippets(s.extracted_pdf_text)
            res_list.append(d)
            
        return json.dumps(res_list)
    finally:
        db.close()

@tool
def get_results(vacancy_no: str) -> str:
    """Returns the results for a specific vacancy."""
    db = SessionLocal()
    try:
        results = find_records_by_number(db, Result, vacancy_no)
        if not results:
            return f"No results found for vacancy {vacancy_no}."
            
        res_list = []
        for r in results:
            d = row_to_dict(r)
            if r.extracted_pdf_text:
                d["extracted_pdf_text"] = extract_relevant_snippets(r.extracted_pdf_text)
            res_list.append(d)
            
        return json.dumps(res_list)
    finally:
        db.close()

@tool
def search_by_qualification(query: str) -> str:
    """Searches for live vacancies matching a given qualification, experience, job role, title, department, or keywords using semantic similarity."""
    docs = retriever.invoke(query)
    if not docs:
        return "No matching vacancies found."
    
    results = []
    for doc in docs:
        results.append({
            "content": doc.page_content,
            "metadata": doc.metadata
        })
    return json.dumps(results)
