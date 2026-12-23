"""Production Hybrid Retriever with strict metadata filtering.

Retrieval pipeline:
  1. Extract vacancy_no / post_name from query
  2. Metadata filter: restrict to matching vacancy no.
  3. BM25 keyword search (top 20)
  4. pgvector semantic search (top 20)
  5. Reciprocal Rank Fusion (RRF)
  6. BGE reranker (top 3)
  7. Smart boosting for experience/qualification/salary queries

Priority: exact vacancy > exact post > BM25 > semantic
"""
import re
import json
from typing import List, ClassVar
from sqlalchemy import cast, String
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from RITES_Career_Chatbot.db.database import SessionLocal
from RITES_Career_Chatbot.db.models import VacancyChunk, Vacancy
from RITES_Career_Chatbot.embeddings.embedder import embeddings
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder
import numpy as np

_reranker = None


def get_reranker():
    global _reranker
    if _reranker is None:
        _reranker = CrossEncoder("BAAI/bge-reranker-base")
    return _reranker


class HybridRerankRetriever(BaseRetriever):
    semantic_top_n: int = 20
    bm25_top_n: int = 20
    rerank_keep_n: int = 3

    _VACANCY_NO_RE = re.compile(r"\b([A-Z]{1,6}\/\d{1,3}(?:[-/]\d{1,3})?\/\d{2,4})\b")

    # Skill → vacancy prefix/pattern mapping for general queries
    _SKILL_MAP = {
        "consultant": {
            "keywords": ["consultant", "consulting", "yp", "expert", "advisor", "individual consultant"],
            "prefixes": ["YP"],
        },
        "civil": {
            "keywords": ["civil", "infrastructure", "construction", "structural"],
            "prefixes": ["CIV", "C"],
        },
        "mechanical": {
            "keywords": ["mechanical", "machine", "production", "yantrik"],
            "prefixes": ["MECH", "M"],
        },
        "electrical": {
            "keywords": ["electrical", "electricity", "power", "vidyut"],
            "prefixes": ["ELECT", "E"],
        },
        "manager": {
            "keywords": ["manager", "management", "ggm", "dgm", "jgm", "executive"],
            "prefixes": ["MGR", "M"],
        },
        "s&t": {
            "keywords": ["s&t", "telecom", "signal", "communication"],
            "prefixes": ["ST", "S"],
        },
    }
    GENERAL_TRIGGERS: ClassVar[list[str]] = ["apply", "selection", "how to", "process", "document", "interview", "step"]

    PROCESS_TRIGGERS: ClassVar[list[str]] = ["mode of selection", "selection process", "how to apply", "instruction", "document verification", "registration", "annexure", "submission"]

    def _extract_vacancy_no(self, query: str) -> str | None:
        if not query:
            return None
        q_upper = query.upper()
        m = self._VACANCY_NO_RE.search(q_upper)
        if m:
            return m.group(1)
        m2 = re.search(r"\b(\d{1,3}\/\d{2,4}(?:\s*\(?[A-Z]\)?)?)\b", q_upper)
        if m2:
            return m2.group(1)
        return None

    def _extract_post_name(self, query: str) -> str | None:
        if not query:
            return None
        q = query.strip().lower()
        # Try common patterns: "for X", "about X", "regarding X", "tell me about X", "what about X"
        for trigger in ["tell me about", "what about", "tell about", "regarding", "about", "for"]:
            if trigger in q:
                idx = q.rfind(trigger)
                candidate = query[idx + len(trigger):].strip(" :-\n\t.?,")
                if candidate and len(candidate) > 2 and not self._extract_vacancy_no(candidate):
                    # Strip generic job terms for better matching
                    for suffix in [" jobs", " vacancy", " vacancies", " opening", " openings", " position", " positions", " role", " roles"]:
                        if candidate.lower().endswith(suffix):
                            candidate = candidate[:-len(suffix)].strip()
                            break
                    return candidate if len(candidate) > 2 else None
        return None

    def _find_vacancy_by_post_name(self, db, post_name: str) -> str | None:
        if not post_name:
            return None
        post_words = post_name.lower().split()
        # Try exact substring match first (both metadata_json and post_name column)
        row = db.query(VacancyChunk.vacancy_no).filter(
            cast(VacancyChunk.metadata_json["post_name"], String).ilike(f"%{post_name}%"),
        ).first()
        if row:
            return row[0]
        row = db.query(VacancyChunk.vacancy_no).filter(
            VacancyChunk.post_name.ilike(f"%{post_name}%"),
        ).first()
        if row:
            return row[0]
        row_vac = db.query(Vacancy.vacancy_no).filter(
            Vacancy.vacancy_description.ilike(f"%{post_name}%"),
        ).first()
        if row_vac:
            return row_vac[0]
        # Try matching individual words — score by how many words match
        if len(post_words) > 0:
            from collections import defaultdict
            scores: dict[str, int] = defaultdict(int)
            for word in post_words:
                if len(word) <= 2:
                    continue
                rows = db.query(VacancyChunk.vacancy_no).filter(
                    cast(VacancyChunk.metadata_json["post_name"], String).ilike(f"%{word}%"),
                ).all()
                for r in rows:
                    scores[r[0]] += 1
            if scores:
                return max(scores, key=scores.get)
        return None

    def _vacancy_matches(self, v1: str, v2: str) -> bool:
        """Check if two vacancy numbers match (supports ranges like YP/16-38/26)."""
        v1_upper = (v1 or "").upper()
        v2_upper = (v2 or "").upper()

        v1_has_e = re.search(r"\bE\b|\(E\)?", v1_upper) is not None
        v1_has_d = re.search(r"\bD\b|\(D\)?", v1_upper) is not None
        v2_has_e = re.search(r"\bE\b|\(D\)?", v2_upper) is not None
        v2_has_d = re.search(r"\bD\b|\(D\)?", v2_upper) is not None

        if (v1_has_e and v2_has_d) or (v1_has_d and v2_has_e):
            return False

        v1_has_yp = "YP" in v1_upper
        v2_has_yp = "YP" in v2_upper
        v1_has_vc = "VC" in v1_upper and "YP" not in v1_upper
        v2_has_vc = "VC" in v2_upper and "YP" not in v2_upper

        if (v1_has_yp and v2_has_vc) or (v1_has_vc and v2_has_yp):
            return False

        def normalize(v: str) -> str:
            v = (v or "").upper()
            v = re.sub(r"\b(?:VC|VACANCY|NOS?|NO)\b\.?", "", v)
            v = re.sub(r"\s+", " ", v)
            return v.strip(" :-—–•. ")

        v1_norm = normalize(v1)
        v2_norm = normalize(v2)

        if v1_norm == v2_norm:
            return True

        def parse_range(v: str) -> list:
            results = []
            matches = re.finditer(r"(?:([A-Z]{1,6})\/)?(\d+)(?:-(\d+))?\/(\d{2,4})", v)
            for m in matches:
                pref = m.group(1) or ""
                start = int(m.group(2))
                end = int(m.group(3)) if m.group(3) else start
                year = m.group(4)
                results.append({"prefix": pref, "start": start, "end": end, "year": year})
            range_m = re.search(r"(\d+)\/(\d{2,4}).*?(?:TO|AND).*?(\d+)\/(\d{2,4})", v)
            if range_m:
                start_num, start_year, end_num, end_year = range_m.groups()
                if start_year == end_year:
                    results.append({"prefix": "", "start": int(start_num), "end": int(end_num), "year": start_year})
            return results

        r1s = parse_range(v1_norm)
        r2s = parse_range(v2_norm)

        for r1 in r1s:
            for r2 in r2s:
                if r1["prefix"] and r2["prefix"] and r1["prefix"] != r2["prefix"]:
                    continue
                if r1["year"] != r2["year"]:
                    continue
                if max(r1["start"], r2["start"]) <= min(r1["end"], r2["end"]):
                    return True

        if len(v1_norm) > 3 and len(v2_norm) > 3:
            if v1_norm in v2_norm or v2_norm in v1_norm:
                return True

        return False

    def _get_relevant_documents(self, query: str, *, run_manager: CallbackManagerForRetrieverRun) -> List[Document]:
        db = SessionLocal()
        db.rollback()  # ensure clean transaction state
        try:
            vacancy_no = self._extract_vacancy_no(query)
            requested_post_name = self._extract_post_name(query)

            resolved_vacancy_no = vacancy_no
            if not resolved_vacancy_no and requested_post_name:
                resolved_vacancy_no = self._find_vacancy_by_post_name(db, requested_post_name)

            # Step 1: Strict metadata pre-filtering
            all_chunks = db.query(VacancyChunk).all()
            chunks = []

            if resolved_vacancy_no:
                primary_chunks = [c for c in all_chunks if self._vacancy_matches(resolved_vacancy_no, c.vacancy_no)]
                matching_pdfs = {
                    (c.metadata_json or {}).get("pdf_name")
                    for c in primary_chunks
                    if (c.metadata_json or {}).get("pdf_name")
                }

                query_lower = (query or "").lower()
                wants_general = any(k in query_lower for k in self.GENERAL_TRIGGERS)

                if wants_general:
                    pdf_min_pages = {}
                    for c in all_chunks:
                        pdf = (c.metadata_json or {}).get("pdf_name")
                        if pdf in matching_pdfs:
                            txt_lower = (c.chunk_text or "").lower()
                            if (c.metadata_json or {}).get("chunk_type") != "post_profile" and any(
                                k in txt_lower for k in ["mode of selection", "selection process", "how to apply"]
                            ):
                                page = (c.metadata_json or {}).get("page_number") or 999
                                pdf_min_pages[pdf] = min(pdf_min_pages.get(pdf, 999), page)

                    general_docs = []
                    for c in all_chunks:
                        pdf = (c.metadata_json or {}).get("pdf_name")
                        if pdf in matching_pdfs and pdf in pdf_min_pages:
                            page = (c.metadata_json or {}).get("page_number") or 0
                            if page >= pdf_min_pages[pdf]:
                                meta = dict(c.metadata_json or {})
                                meta["vacancy_no"] = c.vacancy_no
                                clean_text = self._clean_chunk(c, resolved_vacancy_no)
                                general_docs.append(Document(page_content=clean_text, metadata=meta))

                    if general_docs:
                        general_docs.sort(key=lambda x: x.metadata.get("id") or 0)
                        return general_docs

                chunks = []
                for c in all_chunks:
                    if self._vacancy_matches(resolved_vacancy_no, c.vacancy_no):
                        chunks.append(c)
                    elif (c.metadata_json or {}).get("pdf_name") in matching_pdfs:
                        txt_lower = (c.chunk_text or "").lower()
                        sec_lower = ((c.metadata_json or {}).get("section_title") or "").lower()
                        if any(
                            k in sec_lower or k in txt_lower
                            for k in ["how to apply", "selection process", "mode of selection", "document verification", "instruction", "registration", "annexure", "submission"]
                        ):
                            chunks.append(c)
            elif requested_post_name:
                # Try direct text match first
                post_lower = requested_post_name.lower()
                chunks = [
                    c for c in all_chunks
                    if post_lower in (c.chunk_text or "").lower()
                    or post_lower in ((c.metadata_json or {}).get("post_name") or "").lower()
                ]

            query_lower = (query or "").lower()
            wants_general = any(k in query_lower for k in self.GENERAL_TRIGGERS)

            # --- Skill-based fallback for general process queries ---
            if (not chunks or wants_general) and not resolved_vacancy_no:
                matched_skills = []
                for skill_name, cfg in self._SKILL_MAP.items():
                    if any(kw in query_lower for kw in cfg["keywords"]):
                        matched_skills.append(skill_name)
                if matched_skills or wants_general:
                    # Find all vacancy numbers matching the detected skills
                    skill_vnos = set()
                    if matched_skills:
                        for c in all_chunks:
                            vno_upper = (c.vacancy_no or "").upper()
                            for skill in matched_skills:
                                for prefix in self._SKILL_MAP[skill]["prefixes"]:
                                    if vno_upper.startswith(prefix):
                                        skill_vnos.add(c.vacancy_no)
                    else:
                        # General query with no skill match: use all non-seeded vacancies
                        skill_vnos = {c.vacancy_no for c in all_chunks
                                      if c.vacancy_no not in ('VC/01/24', 'VC/02/24', 'VC/03/24', 'VC/04/24', 'VC/05/24')}

                    if wants_general and skill_vnos:
                        # Collect selection/application chunks from all matching vacancies
                        skill_general_docs = []
                        skill_pdfs = set()
                        # Find distinct PDFs for matching vacancies
                        for c in all_chunks:
                            if c.vacancy_no in skill_vnos:
                                pdf = (c.metadata_json or {}).get("pdf_name")
                                if pdf:
                                    skill_pdfs.add(pdf)

                        # Find process pages within those PDFs
                        pdf_min_pages = {}
                        for pdf in skill_pdfs:
                            for c in all_chunks:
                                if (c.metadata_json or {}).get("pdf_name") == pdf:
                                    txt_lower = (c.chunk_text or "").lower()
                                    if any(k in txt_lower for k in ["mode of selection", "selection process", "how to apply"]):
                                        page = (c.metadata_json or {}).get("page_number") or 999
                                        pdf_min_pages[pdf] = min(pdf_min_pages.get(pdf, 999), page)

                        for c in all_chunks:
                            pdf = (c.metadata_json or {}).get("pdf_name")
                            if pdf in skill_pdfs and pdf in pdf_min_pages:
                                page = (c.metadata_json or {}).get("page_number") or 0
                                if page >= pdf_min_pages[pdf]:
                                    meta = dict(c.metadata_json or {})
                                    meta["vacancy_no"] = c.vacancy_no
                                    clean_text = self._clean_chunk(c, None)
                                    skill_general_docs.append(Document(page_content=clean_text, metadata=meta))

                        if skill_general_docs:
                            skill_general_docs.sort(key=lambda x: x.metadata.get("id") or 0)
                            return skill_general_docs
                    elif skill_vnos:
                        # Non-general skill query: return all chunks from matching vacancies
                        chunks = [c for c in all_chunks if c.vacancy_no in skill_vnos]

            if not chunks:
                chunks = all_chunks
            if not chunks:
                return []

            # Step 2: Hybrid retrieval (pgvector ANN + BM25)
            # Semantic: pgvector <=> ANN on the filtered subset only
            from sqlalchemy import text as _sql_text
            chunk_ids = [c.id for c in chunks if c.embedding is not None]
            semantic_candidates = {}
            if chunk_ids:
                try:
                    q_vec_list = embeddings.embed_query(query)
                    q_vec_json = json.dumps(q_vec_list)
                    id_list = ",".join(str(i) for i in chunk_ids)
                    sql = _sql_text(f"""
                        SELECT id, 1 - (embedding <=> '{q_vec_json}'::vector) AS sim_score
                        FROM vacancy_chunks
                        WHERE id IN ({id_list}) AND embedding IS NOT NULL
                        ORDER BY sim_score DESC
                        LIMIT {self.semantic_top_n}
                    """)
                    rows = db.execute(sql).fetchall()
                    chunks_by_id = {c.id: c for c in chunks}
                    semantic_candidates = {row[0]: chunks_by_id[row[0]] for row in rows if row[0] in chunks_by_id}
                except Exception as e:
                    print(f"pgvector ANN failed, falling back to brute-force: {e}")
                    db.rollback()
                    q_vec = np.array(embeddings.embed_query(query))
                    semantic_scores = []
                    for c in chunks:
                        if c.embedding is None:
                            continue
                        c_vec = np.array(c.embedding)
                        denom = np.linalg.norm(q_vec) * np.linalg.norm(c_vec)
                        if denom == 0:
                            continue
                        score = float(np.dot(q_vec, c_vec) / denom)
                        semantic_scores.append((c, score))
                    semantic_scores.sort(key=lambda x: x[1], reverse=True)
                    semantic_candidates = {c.id: c for c, _ in semantic_scores[: self.semantic_top_n]}

            tokenized_corpus = [re.findall(r"\b\w+\b", c.chunk_text.lower()) for c in chunks]
            bm25 = BM25Okapi(tokenized_corpus)
            tokenized_query = re.findall(r"\b\w+\b", query_lower)
            bm25_scores = bm25.get_scores(tokenized_query)
            bm25_indices = sorted(range(len(bm25_scores)), key=lambda i: bm25_scores[i], reverse=True)[: self.bm25_top_n]
            bm25_candidates = {chunks[i].id: chunks[i] for i in bm25_indices if bm25_scores[i] > 0}

            # Step 3: RRF fusion
            candidate_pool = list({**semantic_candidates, **bm25_candidates}.values())

            if not candidate_pool:
                return []

            # Step 4: Rerank with cross-encoder
            reranker = get_reranker()
            pairs = [(query, c.chunk_text) for c in candidate_pool]
            rerank_scores = reranker.predict(pairs)

            # Step 5: Smart boosting
            wants_experience = any(k in query_lower for k in ["experience", "exp", "work", "years of post", "area of"])
            wants_qualification = any(k in query_lower for k in ["qualification", "education", "degree", "eligible", "requirements"])
            wants_salary = any(k in query_lower for k in ["salary", "remuneration", "payment", "pay", "ctc", "emoluments", "consolidated"])
            wants_tenure = any(k in query_lower for k in ["tenure", "duration", "period", "engagement", "months"])
            wants_table_info = any(k in query_lower for k in ["selection", "schedule", "date", "fee", "apply", "how to"])

            boosted_pool = []
            for c, base_score in zip(candidate_pool, rerank_scores):
                meta = c.metadata_json or {}
                chunk_type = meta.get("chunk_type") or ""
                text_lower = (c.chunk_text or "").lower()
                source = meta.get("source") or getattr(c, "source", "")

                # Boost JSON-structured chunks (from build_json_chunks) for attribute queries
                is_json_source = source == "json_vacancy"

                boost = 0.0
                if wants_experience:
                    if chunk_type == "post_profile":
                        boost += 2.0
                    elif is_json_source:
                        boost += 1.5
                    elif "area of experience" in text_lower or "post-qualification" in text_lower:
                        boost += 1.5
                if wants_qualification:
                    if chunk_type == "post_profile":
                        boost += 2.0
                    elif is_json_source:
                        boost += 1.5
                    elif "educational qualification" in text_lower or "eligibility criteria" in text_lower:
                        boost += 1.5
                if wants_salary:
                    if chunk_type == "post_profile":
                        boost += 2.0
                    elif is_json_source:
                        boost += 1.5
                    elif "payment for services" in text_lower or "salary" in text_lower or "remuneration" in text_lower:
                        boost += 1.5
                if wants_tenure:
                    if chunk_type == "post_profile":
                        boost += 2.0
                    elif is_json_source:
                        boost += 1.5
                    elif "tenure of engagement" in text_lower or "tenure" in text_lower:
                        boost += 1.5
                if wants_table_info or wants_salary or wants_tenure:
                    if chunk_type == "table" or "table" in (meta.get("section_title") or "").lower():
                        boost += 1.5
                if wants_general:
                    if any(
                        k in text_lower or k in (meta.get("section_title") or "").lower()
                        for k in ["how to apply", "selection process", "mode of selection", "document verification", "instruction", "registration", "annexure"]
                    ):
                        boost += 3.0

                boosted_pool.append((c, base_score + boost))

            ranked_pool = sorted(boosted_pool, key=lambda x: x[1], reverse=True)
            keep_n = self.rerank_keep_n
            if any(k in query_lower for k in ["apply", "selection", "how to", "process", "step"]):
                keep_n = 18

            top_ranked = [x[0] for x in ranked_pool[:keep_n]]

            if wants_experience or wants_qualification or wants_salary or wants_tenure:
                profile_chunks = [c for c in candidate_pool if (c.metadata_json or {}).get("chunk_type") == "post_profile"]
                for pc in profile_chunks:
                    if pc not in top_ranked:
                        top_ranked.append(pc)

            top_ranked.sort(key=lambda x: x.id)

            docs = []
            for r in top_ranked:
                meta = dict(r.metadata_json or {})
                meta["vacancy_no"] = r.vacancy_no
                clean_text = self._clean_chunk(r, resolved_vacancy_no)
                docs.append(Document(page_content=clean_text, metadata=meta))

            return docs
        finally:
            db.close()

    def _clean_chunk(self, chunk, resolved_vacancy_no: str | None = None) -> str:
        meta = chunk.metadata_json or {}
        clean_text = chunk.chunk_text
        source_label = getattr(chunk, "source", None) or meta.get("source", "")

        # Convert JSON source chunks to human-readable text
        if source_label == "json_vacancy" and clean_text:
            try:
                data = json.loads(clean_text)
                if isinstance(data, dict):
                    section = data.get("section_title", "Details")
                    lines_out = [f"--- {section} ---"]
                    for key, val in data.items():
                        if key in ("vacancy_no", "post_name", "section_title"):
                            continue
                        label = key.replace("_", " ").title()
                        val_str = str(val).strip()
                        if val_str and val_str not in ("None", ""):
                            lines_out.append(f"  {label}: {val_str}")
                    if len(lines_out) > 1:
                        clean_text = "\n".join(lines_out)
            except (json.JSONDecodeError, TypeError, AttributeError):
                pass

        if clean_text:
            lines = clean_text.split("\n")
            filtered_lines = [
                line for line in lines
                if not re.match(r"^Page\s*\d+\s*\|", line, re.IGNORECASE)
                and not re.match(r"^Section:", line, re.IGNORECASE)
            ]
            clean_text = "\n".join(filtered_lines)

        prefix_lines = []
        if chunk.vacancy_no:
            if resolved_vacancy_no and chunk.vacancy_no != resolved_vacancy_no:
                prefix_lines.append(f"Vacancy No: {resolved_vacancy_no} (PDF Advertisement: {chunk.vacancy_no})")
            else:
                prefix_lines.append(f"Vacancy No: {chunk.vacancy_no}")
        if meta.get("post_name"):
            prefix_lines.append(f"Post Name: {meta.get('post_name')}")
        if meta.get("section_title"):
            prefix_lines.append(f"Section: {meta.get('section_title')}")
        if source_label:
            prefix_lines.append(f"Data Type: {'Structured JSON' if source_label == 'json_vacancy' else 'Document Text'}")

        prefix = "\n".join(prefix_lines)
        if prefix:
            clean_text = prefix + "\n" + clean_text

        return (clean_text or "").strip()


retriever = HybridRerankRetriever()
