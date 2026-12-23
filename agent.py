"""RITES Career Chatbot Agent - production-grade RAG with strict response constraints.

Answer ONLY from retrieved chunks. Do NOT combine info from multiple vacancies.
If vacancy number is specified, restrict response strictly to that vacancy.
"""
import os
import re
from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, SystemMessage
from RITES_Career_Chatbot.rag.retriever import retriever

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:3b")

llm = ChatOllama(model=OLLAMA_MODEL, base_url=OLLAMA_BASE_URL, timeout=60)

system_prompt = """You are RITESBot, an enterprise Recruitment Intelligence Assistant for RITES Ltd.

## CRITICAL RULES:
1. Answer ONLY using retrieved RITES vacancy chunks. Do NOT use your own knowledge.
2. Do NOT combine information from multiple vacancies. Each answer is for ONE vacancy.
3. If a vacancy number is specified in the query, restrict your response strictly to that vacancy.
4. If information is not found in the retrieved chunks, say: "I could not find that information in the retrieved RITES documents."
5. Return structured answers with clear labels (Vacancy No:, Post Name:, etc.).
6. Show Source PDF only ONCE at the top, not after every field.

## FORMATTING:
- Use clean markdown with bold headings
- Use bullet points and numbered lists for readability
- Extract exact verbatim text from PDFs for qualifications, experience, and selection processes
- Do NOT paraphrase or summarize requirements - output them verbatim
- For "How to Apply", output the complete step-by-step instructions
- For "Selection Process", output the full process with all evaluation parameters

## JSON CONTEXT HANDLING:
The retrieved chunks include structured JSON code blocks (e.g. `{"vacancy_no": "...", "post_name": "...", "qualification": "...", "salary": "..."}`). These JSON blocks contain exact extracted data from PDFs and are MORE authoritative than plain text chunks for structured fields. Read key-value pairs from JSON verbatim and present them using the same field names. If a JSON field directly answers the user's question (e.g. "qualification" field for a qualification question), use that value immediately — do NOT look for the same info in non-JSON chunks. Structured JSON data is the primary source; text chunks are supplementary.

## CRITICAL FORMATTING RULE:
NEVER output raw JSON or code blocks in your response. Convert all JSON structured data to clean human-readable text with bold headings and bullet points. For example, instead of `{"qualification": "B.E. Civil"}`, write **Qualification**: B.E. Civil. The user cannot read raw JSON - present all information as formatted markdown text."""


class RITESAgent:
    def __init__(self, llm, retriever):
        self.llm = llm
        self.retriever = retriever

    def _context_has_substance(self, context_str: str, min_chars: int = 100) -> bool:
        body = context_str.strip()
        if len(body) < 50:
            return False
        # Strip URLs to avoid false positives from path components
        body_clean = re.sub(r'https?://\S+', '', body)
        body_lower = body_clean.lower()
        body_len = len(body_clean.strip())
        # Markers that indicate RICH substantive content (beyond metadata headers)
        rich_markers = [
            r"\b(i|ii|iii|iv|v|vi|vii|viii|ix|x)\b",
            r"\b\d+\.\s",
            r"\b\d+\)\s",
            r"\b[a-z]\)\s",
            r"\bselection process",
            r"\bhow to apply",
            r"\bmode of selection",
            r"\binterview",
            r"\bapplication\s+(procedure|fee|form)",
            r"\bimportant dates",
            r"\bgeneral instructions",
            r"\beligibility",
            r"\bqualification",
            r"\bexperience",
            r"\bsalary",
            r"\bvenue",
            r"\bdocument",
            r"\bsubmission",
            r"\bdeadline",
            r"\bwritten test",
            r"\bscrutiny",
            r"\bsubmit",
            r"\bapply",
            r"\battach",
            r"\bupload\s+(your|the|documents|application|certificates|copy)",
            r"\bpublish",
            r"\bvalidity",
            r"\bschedule",
            r"\boffer",
            r"\bappointment",
        ]
        # Markers that indicate MERE metadata headers (Vacancy record, DB record)
        metadata_markers = [
            r"\bvacancy\s*(no|number|record)",
            r"\bpost\s*(details|name|description)",
            r"\bdate of (hosting|closing)",
            r"\bsource\s*(pdf|url)",
            r"\bsql\s*database\s*record",
        ]
        rich_match = any(re.search(p, body_lower) for p in rich_markers)
        meta_match = any(re.search(p, body_lower) for p in metadata_markers)
        if rich_match:
            return body_len >= min_chars
        if meta_match:
            return body_len >= min_chars * 6
        return body_len >= min_chars * 8

    def _verify_response_grounded(self, response: str, context: str) -> bool:
        r_lower = response.lower()
        c_lower = context.lower()
        claims = []
        for line in response.split("\n"):
            line = line.strip()
            if not line or line.startswith("**") or line.startswith("#") or line.startswith("-"):
                continue
            # Only extract lines with specific factual claims: dates, money, numbered points, document names
            if re.search(r"\b\d{1,2}[/\-]\d{1,2}[/\-]\d{2,4}\b", line):  # dates
                claims.append(line)
            elif re.search(r"(?:Rs\.?|₹|INR)\s*\d+", line):  # money amounts
                claims.append(line)
            elif re.search(r"\b(i|ii|iii|iv|v|vi|vii|viii|ix|x|xi|xii|xiii|xiv|xv)\b", line):  # roman numerals
                claims.append(line)
            elif re.search(r"\b(interview\s+will|deadline|last\s+date|venue|submission\s+by|apply\s+before)\b", line.lower()):
                claims.append(line)
        if not claims:
            return True
        verified = 0
        for claim in claims:
            claim_lower = claim.lower()
            fragments = re.findall(r'[a-zA-Z]{5,}', claim_lower)
            if not fragments:
                verified += 1
                continue
            match_count = sum(1 for f in fragments if f in c_lower)
            if match_count >= len(fragments) * 0.4:
                verified += 1
        threshold = max(1, int(len(claims) * 0.5))
        result = verified >= threshold
        return result

    def _clean_response(self, text: str, query: str = "") -> str:
        if not text:
            return ""
        lines = text.split("\n")
        cleaned = []
        for line in lines:
            if re.search(r"Page\s*\d+", line, re.IGNORECASE) and "|" in line:
                continue
            if "|" in line and ("Section:" in line or "SECTION:" in line):
                continue
            if line.strip().lower().startswith("source pdf:"):
                continue
            cleaned.append(line)
        text = "\n".join(cleaned).strip()
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text.strip()

    def invoke(self, inputs: dict, extra_context: str | None = None, replace_context: bool = False) -> dict:
        user_input = inputs.get("input", "")

        resolved_vno = self.retriever._extract_vacancy_no(user_input)
        from RITES_Career_Chatbot.db.database import SessionLocal
        from RITES_Career_Chatbot.db.models import Vacancy

        db = SessionLocal()
        db_metadata = ""
        db_vac_no = None
        db_desc = None
        db_pdf_url = None

        try:
            if not resolved_vno:
                req_post = self.retriever._extract_post_name(user_input)
                if req_post:
                    resolved_vno = self.retriever._find_vacancy_by_post_name(db, req_post)

            if resolved_vno:
                vac = db.query(Vacancy).filter(Vacancy.vacancy_no == resolved_vno).first()
                if not vac:
                    all_vacs = db.query(Vacancy).all()
                    for v in all_vacs:
                        if self.retriever._vacancy_matches(resolved_vno, v.vacancy_no):
                            vac = v
                            break
                if vac:
                    db_vac_no = vac.vacancy_no
                    db_desc = vac.vacancy_description
                    db_pdf_url = vac.document_pdf_url
                    db_metadata = f"--- SQL Database Record for Vacancy {vac.vacancy_no} ---\n"
                    if vac.vacancy_description:
                        db_metadata += f"Post Details: {vac.vacancy_description}\n"
                    if vac.date_hosting:
                        db_metadata += f"Date of Hosting: {vac.date_hosting.strftime('%d-%m-%Y')}\n"
                    if vac.date_closing:
                        db_metadata += f"Date of Closing: {vac.date_closing.strftime('%d-%m-%Y')}\n"
                    if vac.document_pdf_url:
                        db_metadata += f"Source: {vac.document_pdf_url}\n\n"
        except Exception as e:
            print(f"Error fetching DB metadata: {e}")
            db.rollback()
        finally:
            db.close()

        docs = self.retriever.invoke(user_input) if not replace_context else []
        if not docs and not db_vac_no and not extra_context:
            return {"output": "I could not find that information in the retrieved RITES documents.", "intermediate_steps": []}

        pdf_url = db_pdf_url
        pdf_name = None
        vno_val = db_vac_no
        post_name_val = None

        for doc in docs:
            meta = doc.metadata or {}
            if not pdf_url:
                pdf_url = meta.get("source_url") or meta.get("pdf_url") or meta.get("document_pdf_url")
            if not pdf_name:
                pdf_name = meta.get("pdf_name")
            if not vno_val:
                vno_val = meta.get("vacancy_no")
            if not post_name_val:
                post_name_val = meta.get("post_name")

        if pdf_url and not pdf_name:
            pdf_name = pdf_url.split("/")[-1].split("?")[0]

        context_str = db_metadata
        if extra_context:
            context_str += extra_context + "\n"
        for idx, doc in enumerate(docs):
            context_str += f"--- Document Chunk {idx + 1} ---\n{doc.page_content}\n\n"

        if not self._context_has_substance(context_str):
            return {
                "output": "I could not find that information in the retrieved RITES documents. The database does not contain the relevant data for this query.",
                "intermediate_steps": [{"tool": "hybrid_rerank_retriever", "result": "Skipped — context too sparse."}],
            }

        query_lower = (user_input or "").lower()
        wants_general = any(k in query_lower for k in ["apply", "selection", "how to", "process", "document", "interview", "step"])
        wants_qual_exp = any(k in query_lower for k in ["qualification", "experience", "requirement", "education", "degree", "salary", "remuneration", "tenure"])

        prompt_content = f"""Retrieved PDF Context:
{context_str}

User Question: {user_input}

Answer precisely using ONLY the retrieved context. If the details are not found in the context, say 'I could not find that information in the retrieved RITES documents.'

IMPORTANT — JSON chunks contain exact extracted data and are MORE authoritative than plain text. If the JSON has the field the user asked about, use the JSON value directly. Do NOT ignore JSON data — it IS your source context.

CRITICAL: NEVER output JSON code blocks or raw JSON in your answer. Always convert JSON to clean human-readable text with bold labels and bullet points. The user cannot read raw JSON."""

        if replace_context:
            prompt_content += """

## STRICT FORMATTING RULES (ABSOLUTE REQUIREMENT)
- You MUST reproduce the retrieved context EXACTLY as written. Do NOT summarize, rephrase, restructure, or add any content.
- Output numbered points using the EXACT same format as the source (i), ii), iii), etc.). Do NOT change 'i)' to '1.' or any other numbering style.
- Under "Selection Process", copy the EXACT verbatim text about mode of selection, interview process, and evaluation parameters.
- Under "How to Apply", copy ALL numbered points EXACTLY as they appear — every (i) through (xii) and sub-points (a) through (h).
- Under "Important Instructions", copy any additional instructions EXACTLY as written.
- If the context contains "Note:" sections, include them verbatim.
- Do NOT skip any content. Reproduce everything."""

        elif wants_general:
            prompt_content += """

IMPORTANT INSTRUCTIONS:
1. Under "Selection Process", output the EXACT verbatim text from the retrieved context about mode of selection, interview process, and evaluation parameters. Do NOT summarize.
2. Under "How to Apply", output the COMPLETE step-by-step application instructions verbatim from the context. Include all numbered points (i to xii) and document requirements (a to h).
3. Under "Important Instructions", list any additional instructions verbatim.
4. Structure your response with clean markdown headings."""

        elif wants_qual_exp:
            prompt_content += """

IMPORTANT INSTRUCTIONS:
1. Under "Educational Qualification", extract and list the EXACT verbatim requirements from the context.
2. Under "Experience & Area of Experience", list the exact verbatim requirements. If multiple options/routes exist, display each on separate lines.
3. If the query asks about salary, remuneration, or tenure, output verbatim under bold headings.
4. Use structured format with bold labels. Avoid generic summaries."""

        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=prompt_content),
        ]

        try:
            response = self.llm.invoke(messages)
            output_text = response.content if hasattr(response, "content") else str(response)
        except Exception as e:
            print(f"Error calling LLM: {e}")
            output_text = "I could not find that information in the retrieved RITES documents."

        output_text = self._clean_response(output_text, query=user_input)

        lower_out = output_text.lower()
        if "could not find" in lower_out or "not mentioned" in lower_out or "not provided" in lower_out:
            output_text = "I could not find that information in the retrieved RITES documents."
            pdf_url = None
        elif not self._verify_response_grounded(output_text, context_str):
            output_text = "I could not find that information in the retrieved RITES documents."
            pdf_url = None

        if pdf_url and pdf_name:
            all_urls = [u.strip() for u in pdf_url.split(",") if u.strip()]
            all_names = [u.split("/")[-1].split("?")[0] for u in all_urls]
            if len(all_urls) > 1:
                pdf_lines = []
                for i in range(len(all_urls)):
                    label = "Hindi" if "hindi" in all_names[i].lower() else "English" if "advt" in all_names[i].lower() or "english" in all_names[i].lower() else all_names[i]
                    pdf_lines.append(f"- [{label}]({all_urls[i]})")
                source_header = "**Source PDFs**:\n" + "\n".join(pdf_lines) + "\n\n"
            else:
                source_header = f"**Source PDF**: [{all_names[0]}]({all_urls[0]})\n\n"
            if vno_val:
                source_header += f"**Vacancy No**: {vno_val}\n"
            if post_name_val:
                source_header += f"**Post Name**: {post_name_val}\n"
            if vno_val or post_name_val:
                source_header += "\n"
            output_text = source_header + output_text

        return {
            "output": output_text,
            "intermediate_steps": [{"tool": "hybrid_rerank_retriever", "result": f"Retrieved {len(docs)} chunks."}],
        }


agent_executor = RITESAgent(llm=llm, retriever=retriever)
