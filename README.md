# RITES PDF Intelligence

Enterprise recruitment document intelligence engine that scrapes the RITES Career website, downloads recruitment PDFs, extracts structured vacancy information, and visualises it in a Streamlit dashboard.

## Features

- **Dynamic Web Scraping**: Uses Playwright (headless Chromium) to render JavaScript-heavy career pages and extract all PDF links
- **Intelligent PDF Parsing**: Layout-preserving extraction using PyMuPDF `get_text("blocks")` — preserves headings, sections, tables and bullet points
- **Multi-Vacancy Detection**: Automatically detects and separates multiple vacancy posts within a single PDF using regex vacancy references
- **Structured Entity Extraction**: Extracts vacancy no, post name, qualification, experience, salary, location, tenure, important dates, and selection process
- **Streamlit Dashboard**: Clean interactive UI to search, filter, and explore extracted recruitment data
- **JSON Export**: Each vacancy saved as a clean, human-readable JSON file
- **RAG-Ready Architecture**: Designed for future integration with pgvector, LangChain, and hybrid retrieval

## Tech Stack

| Component         | Technology                         |
|-------------------|------------------------------------|
| Scraping          | Playwright, BeautifulSoup4, Requests |
| PDF Extraction    | PyMuPDF (fitz), pdfplumber         |
| NLP / Extraction  | spaCy, regex                       |
| Frontend          | Streamlit, Pandas                  |
| Output            | JSON (UTF-8, pretty-printed)       |

## Project Structure

```
rites_pdf_intelligence/
├── scraper/
│   ├── __init__.py
│   ├── scrape_career.py       # Playwright-based career page scraper
│   └── pdf_downloader.py      # PDF downloader with skip logic
├── extractor/
│   ├── __init__.py
│   ├── parser.py              # PyMuPDF layout-preserving parser
│   ├── vacancy_detector.py    # Multi-vacancy boundary detection
│   └── entity_extractor.py    # Structured field extraction + JSON export
├── viewer/
│   └── app.py                 # Streamlit dashboard
├── output/
│   ├── pdfs/                  # Downloaded PDFs (auto-created)
│   └── extracted_json/        # Extracted vacancy JSON (auto-created)
├── main.py                    # End-to-end pipeline orchestrator
├── requirements.txt
└── README.md
```

## Setup

```bash
# 1. Navigate to project directory
cd rites_pdf_intelligence

# 2. Install dependencies
pip install -r requirements.txt

# 3. Install Playwright browsers
playwright install chromium

# 4. (Optional) Download spaCy model
python -m spacy download en_core_web_sm
```

## Usage

### Full Pipeline

```bash
python main.py
```

This will:
1. Scrape https://rites.com/Career for PDF links
2. Download all PDFs to `output/pdfs/`
3. Parse PDFs with layout preservation
4. Detect multiple vacancies within each PDF
5. Extract structured entities
6. Save JSON to `output/extracted_json/`
7. Print extraction summary

### Streamlit Dashboard

```bash
streamlit run viewer/app.py
```

Features:
- Overview table of all extracted vacancies
- Search/filter by vacancy number
- Search/filter by post name
- Expandable detail cards for each vacancy
- Full extracted text viewer

## Output Format

Each vacancy is saved as a separate JSON file:

```json
{
  "vacancy_no": "YP/16/26",
  "post_name": "Chief Resident Engineer / Viaduct",
  "qualification": "B.E/B.Tech Civil Engineering",
  "experience": "15 Years",
  "salary": "Rs. 2,00,000",
  "location": "Haryana",
  "tenure": "12 Months",
  "dates": ["15-06-2026"],
  "selection_process": "Interview based",
  "full_text": "..."
}
```

## Future Roadmap

- pgvector integration for semantic search
- LangChain-based RAG pipeline
- Hybrid retrieval (keyword + vector)
- Reranking with cross-encoders
- Ollama local LLM integration for Q&A

## License

MIT
