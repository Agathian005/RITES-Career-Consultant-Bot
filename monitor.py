"""
Monitor: change detector for RITES vacancies, selection schedule & results.
Runs the pipeline, detects new items, saves state, returns new-item report.
"""
import json
import sys
from datetime import datetime
from pathlib import Path

from scraper.scrape_career import scrape_all
from scraper.scrape_schedule_results import scrape_selection_schedule, scrape_results

BASE = Path(__file__).resolve().parent
STATE_FILE = BASE / "output" / "state.json"
JSON_DIR = BASE / "output" / "extracted_json"


def load_state() -> dict:
    if STATE_FILE.exists():
        with open(STATE_FILE, encoding="utf-8") as f:
            return json.load(f)
    return {
        "known_vacancies": [],
        "known_schedule_ids": [],
        "known_result_ids": [],
        "last_run": None,
    }


def save_state(state: dict) -> None:
    state["last_run"] = datetime.now().isoformat(timespec="seconds")
    STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(STATE_FILE, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2, ensure_ascii=False)


def collect_vacancy_ids() -> set[str]:
    """Read all extracted JSON files and collect unique vacancy_no values."""
    ids: set[str] = set()
    for fpath in JSON_DIR.glob("*.json"):
        if "_table_vacancies" in fpath.name:
            continue
        try:
            with open(fpath, encoding="utf-8") as f:
                data = json.load(f)
            vno = data.get("vacancy_no", "").strip()
            if vno:
                ids.add(vno)
        except (json.JSONDecodeError, Exception):
            pass
    return ids


def entry_id(e: dict) -> str:
    """Unique identifier for a schedule/result entry (vacancy_no + s_no)."""
    return f"{e.get('s_no','')}_{e.get('vacancy_no','')}"


def detect_and_report() -> dict:
    state = load_state()
    report: dict[str, list] = {
        "new_vacancies": [],
        "new_schedule_entries": [],
        "new_result_entries": [],
    }

    # ── 1. Detect new vacancies ──────────────────────────────────────────
    known = set(state.get("known_vacancies", []))
    current = collect_vacancy_ids()
    new_vacancies = sorted(current - known)
    if new_vacancies:
        print(f"[monitor] New vacancies detected: {len(new_vacancies)}")
        for vno in new_vacancies:
            print(f"  + {vno}")
        report["new_vacancies"] = new_vacancies
    state["known_vacancies"] = sorted(current)

    # ── 2. Detect new schedule entries ───────────────────────────────────
    try:
        schedule = scrape_selection_schedule(max_rows=10)
        known_sched = set(state.get("known_schedule_ids", []))
        new_sched = [e for e in schedule if entry_id(e) not in known_sched]
        if new_sched:
            print(f"[monitor] New selection schedule entries: {len(new_sched)}")
            for e in new_sched:
                print(f"  + {e['vacancy_no']} — {e.get('description','')[:60]}")
            report["new_schedule_entries"] = new_sched
        state["known_schedule_ids"] = [entry_id(e) for e in schedule]
        state["last_schedule_snapshot"] = schedule
    except Exception as e:
        print(f"[monitor] Schedule scrape failed: {e}")

    # ── 3. Detect new result entries ─────────────────────────────────────
    try:
        results = scrape_results(max_rows=10)
        known_res = set(state.get("known_result_ids", []))
        new_res = [e for e in results if entry_id(e) not in known_res]
        if new_res:
            print(f"[monitor] New result entries: {len(new_res)}")
            for e in new_res:
                print(f"  + {e['vacancy_no']} — {e.get('description','')[:60]}")
            report["new_result_entries"] = new_res
        state["known_result_ids"] = [entry_id(e) for e in results]
        state["last_result_snapshot"] = results
    except Exception as e:
        print(f"[monitor] Results scrape failed: {e}")

    save_state(state)
    return report


def run():
    """Run the full pipeline first, then detect changes."""
    print("=" * 60)
    print("  RITES MONITOR — Change Detector")
    print("=" * 60)

    # Run pipeline
    from main import run_pipeline
    run_pipeline()

    print("\n--- Change Detection ---")
    report = detect_and_report()

    total = sum(len(v) for v in report.values())
    if total == 0:
        print("[monitor] No new items detected.")
    else:
        print(f"[monitor] {total} new item(s) detected — state saved.")

    return report


if __name__ == "__main__":
    report = run()
    # Print JSON report to stdout for Task Scheduler logging
    print("\n[REPORT]")
    print(json.dumps(report, indent=2, ensure_ascii=False))
