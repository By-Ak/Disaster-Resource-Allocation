import argparse
import json
import os
import re
import time
from datetime import datetime, timedelta, timezone

from analyzer import DisasterAnalyzer
from credibility import CredibilityScorer
from display import aggregate, format_console, slim
from fake_news import generate

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
INDIA_ONLY = False   # demo data is all Indian already; set True when using real feeds
MAX_AGE_MINUTES = 10   # only keep posts published within this many minutes

INDIA_RE = re.compile(r"\b(india|indian|andhra pradesh|arunachal|assam|bihar|chhattisgarh|goa|gujarat|haryana|"
                      r"himachal|jharkhand|karnataka|kerala|madhya pradesh|maharashtra|manipur|meghalaya|mizoram|"
                      r"nagaland|odisha|punjab|rajasthan|sikkim|tamil nadu|telangana|tripura|uttar pradesh|"
                      r"uttarakhand|west bengal|delhi|jammu|kashmir|ladakh|chandigarh|puducherry|andaman|"
                      r"mumbai|pune|bengaluru|bangalore|chennai|kolkata|hyderabad|ahmedabad|surat|jaipur|lucknow|"
                      r"kanpur|nagpur|patna|bhopal|indore|kochi|thiruvananthapuram|guwahati|shimla|dehradun|"
                      r"wayanad|sylhet)\b", re.I)


def run_once(source, analyzer, scorer, seen, max_age_minutes, files, records, verbose=False):
    cutoff = datetime.now(timezone.utc) - timedelta(minutes=max_age_minutes)
    # items with no timestamp are skipped: their age can't be verified
    posts = [p for p in source() if p["timestamp"] and p["timestamp"] >= cutoff]
    posts.sort(key=lambda p: p["timestamp"])
    kept = checked = 0
    for p in posts:
        key = p.get("link") or p["text"]
        if key in seen:               # already processed in an earlier pass
            continue
        seen.add(key)
        checked += 1
        a = analyzer.analyze(p["text"])
        tag = f"{p['source_name']} | {p['timestamp'].strftime('%H:%M')} UTC | {p['text'][:90]!r}"
        if not a["is_disaster"]:
            if verbose:
                print(f"  - skipped (not disaster-related): {tag}")
            continue
        if INDIA_ONLY and not (INDIA_RE.search(p["text"]) or any(INDIA_RE.search(l) for l in a["locations"])):
            if verbose:
                print(f"  - skipped (not India): {tag}")
            continue
        record = {**a, "source": p["source_name"], "platform": p["source_type"],
                  "published": p["timestamp"].isoformat(), "link": p.get("link"),
                  "credibility": scorer.score(p, a)}
        kept += 1
        records.append(record)
        print(json.dumps(record, indent=2) if verbose else format_console(record), end="\n\n")
        files["slim"].write(json.dumps(slim(record)) + "\n")
        files["slim"].flush()
        files["full"].write(json.dumps(record) + "\n")
        files["full"].flush()
    # drop reports older than 24h, then refresh the per-place summary
    day_ago = (datetime.now(timezone.utc) - timedelta(hours=24)).isoformat()
    records[:] = [r for r in records if r["published"] >= day_ago]
    if kept:
        with open(os.path.join(RESULTS_DIR, "events.json"), "w", encoding="utf-8") as f:
            json.dump(aggregate(records), f, indent=2)
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {checked} new item(s) from the last "
          f"{max_age_minutes:g} min, {kept} disaster report(s) kept" + (" -> events.json updated" if kept else ""))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=MAX_AGE_MINUTES,
                    help="maximum age of news/posts to collect (default %(default)s)")
    ap.add_argument("--watch", type=float, default=None, metavar="EVERY_MIN",
                    help="keep running, re-checking every N minutes")
    ap.add_argument("--verbose", action="store_true",
                    help="show skipped items and the full raw output for every report")
    ap.add_argument("--count", type=int, default=None, help="number of fake reports (default: random 3-5)")
    ap.add_argument("--seed", type=int, default=None, help="fix the randomness for repeatable demos")
    cli = ap.parse_args()
    print("*** DEMO MODE: all reports below are fabricated for testing ***\n")

    analyzer = DisasterAnalyzer()
    scorer = CredibilityScorer(window_hours=6)   # kept alive between passes so corroboration builds up
    os.makedirs(RESULTS_DIR, exist_ok=True)
    seen, records = set(), []
    source = lambda: generate(cli.count, cli.seed)
    with open(os.path.join(RESULTS_DIR, "results.jsonl"), "a", encoding="utf-8") as slim_f, \
         open(os.path.join(RESULTS_DIR, "results_full.jsonl"), "a", encoding="utf-8") as full_f:
        while True:
            run_once(source, analyzer, scorer, seen, cli.minutes, {"slim": slim_f, "full": full_f}, records, cli.verbose)
            if cli.watch is None:
                break
            time.sleep(cli.watch * 60)
