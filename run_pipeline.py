import argparse
import json
import os
import sys
from datetime import datetime

import zone_bridge as zb                                   # sets up sys.path for every folder
from zone_bridge import ROOT                               # noqa: F401

from allocator_interface import allocate                   # noqa: E402  (partner's)
from analyzer import DisasterAnalyzer                      # noqa: E402
from credibility import CredibilityScorer                  # noqa: E402
from display import aggregate, format_console              # noqa: E402
from fake_news import generate                             # noqa: E402
from fusion import format_table, save_fused                # noqa: E402
from result_log import LOG_FOLDER, log_photos, log_zones   # noqa: E402

RESULTS = os.path.join(ROOT, "results")


def get_reports(count, seed):
    return generate(count, seed)          # <- replace with real reports later


def extract_events(posts):
    analyzer, scorer, records = DisasterAnalyzer(), CredibilityScorer(), []
    for p in sorted(posts, key=lambda p: p["timestamp"]):
        a = analyzer.analyze(p["text"])
        if not a["is_disaster"]:
            continue
        rec = {**a, "source": p["source_name"], "platform": p["source_type"],
               "published": p["timestamp"].isoformat(), "link": p.get("link"),
               "credibility": scorer.score(p, a)}
        records.append(rec)
        print(format_console(rec), end="\n\n")
    return aggregate(records)


def analyse_photos(option, places):
    """-> list of vision results, each with "sector" = "1".."8" (None if photos are off or unavailable)."""
    if option == "none":
        return None
    if option in ("demo", "demo-more"):
        entries = zb.demo_photos() + (zb.extra_demo_photos() if option == "demo-more" else [])
    else:
        entries = zb.read_photo_list(option)
    try:
        from vision_perception import VisionPerception
        vision = VisionPerception()
    except Exception as e:                                         # no torch / transformers / model files
        print(f"(photos skipped: vision model could not be loaded: {e})\n")
        return None
    results = []
    for path, label in entries:
        sector = zb.sector_number(label, places)
        if sector is None:
            print(f"photo skipped, sector '{label}' is not 1-{zb.NUM_SECTORS}: {os.path.basename(path)}")
            continue
        if not os.path.exists(path):
            print("photo not found, skipped:", path)
            continue
        r = vision.analyse(path)
        r["sector"] = str(sector)
        results.append(r)
        n = r["numbers"]
        print(f"photo {os.path.basename(path):12s} -> Sector {sector} damage {n['damage_extent']:.2f} | "
              f"road {n['road_access']} | confidence {n['confidence']:.2f} | flooded {n['flooded']}")
    print()
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--count", type=int, default=None, help="number of fake reports (default random 3-5)")
    ap.add_argument("--seed", type=int, default=None, help="fix the fake reports")
    ap.add_argument("--photos", default="demo", help='"demo" (default), "demo-more", "none", or a CSV with columns photo,sector')
    ap.add_argument("--model", default="noisy", help='"noisy" / "clean" (trained agents), "greedy", or a .pt path')
    ap.add_argument("--noise", type=float, default=0.0, help="perception noise (0 = agents see the fused numbers exactly)")
    ap.add_argument("--sim-seed", type=int, default=0, help="how the simulated world changes after step 1")
    args = ap.parse_args()

    print("*** DEMO: text reports are fabricated; demo photos are real flood photos assigned to sectors by the photo list ***\n")
    events = extract_events(get_reports(args.count, args.seed))
    if not events:
        sys.exit("No disaster events extracted - nothing to allocate.")
    chosen, skipped = zb.select_zone_events(events)
    if not chosen:
        sys.exit("No event has a usable place and an actionable need - nothing to allocate.")
    places = zb.place_names(chosen)
    print("Sectors (priority order):", "; ".join(f"Sector {i + 1} = {p}" for i, p in enumerate(places) if i < len(chosen)), "\n")

    photo_results = analyse_photos(args.photos, places)
    situation = zb.fuse_situation(events, photo_results)
    fused = situation["fused"]
    print("FUSED STATE sent to the allocator (8 numbers per zone):")
    print(format_table(fused))
    for z in fused["zones"]:
        if z["text_reports"] or z["photos"]:
            print(f"  {z['label']} ({z['place']}) road: {z['road_source']} | damage: {z['damage_source']} | "
                  f"{z['text_reports']} text report(s), {z['photos']} photo(s)")
    for w in situation["warnings"]:
        print("  warning:", w)
    if skipped:
        print(f"  left out: {', '.join(e['location'] + ' (' + why.split(' - ')[0] + ')' for e, why in skipped)}")
    print()

    model = None if args.model == "greedy" else (
        zb.default_model_path(args.model + ".pt") if args.model in ("noisy", "clean") else args.model)
    plan = allocate(fused, model_path=model, perception_noise=args.noise, seed=args.sim_seed)

    os.makedirs(RESULTS, exist_ok=True)
    os.makedirs(LOG_FOLDER, exist_ok=True)
    run_time = datetime.now().isoformat(timespec="seconds")
    json.dump(events, open(os.path.join(RESULTS, "events.json"), "w"), indent=2)
    json.dump(plan, open(os.path.join(RESULTS, "allocation_plan.json"), "w"), indent=2, default=str)
    save_fused(fused, os.path.join(LOG_FOLDER, "fused_state.json"))
    log_photos(photo_results, run_time)
    log_zones(fused, run_time)
    print("\nsaved: results/events.json, results/allocation_plan.json, logs/fused_state.json (+ logs/*.csv)")
