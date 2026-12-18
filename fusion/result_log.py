"""
result_log.py  -  keeps a record of what the pipeline concluded, so you can look at it afterwards.

Two files are written to the logs/ folder at the repository root (logs/ is ignored by Git, it is only your local record).
New rows are ADDED on every run, so the history grows:
    logs/photo_log.csv : one row per photo  - sector, flooded yes/no, damage, road, confidence, GPS/time if the photo has them
    logs/zone_log.csv  : one row per zone   - the fused numbers that were handed to the allocator

Open them in Excel (close the file before the next run, or Windows will not let the script add rows).
photo_log.csv has an empty "your_note" column: after looking at the photo yourself, write whether the answer looked right.
That is the only way to get a real accuracy figure for photos that have no answer mask.
To start a fresh log, delete the file.
"""
import csv
import os

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))     # this file lives in fusion/
LOG_FOLDER = os.path.join(PROJECT_ROOT, "logs")
PHOTO_LOG = os.path.join(LOG_FOLDER, "photo_log.csv")
ZONE_LOG = os.path.join(LOG_FOLDER, "zone_log.csv")

PHOTO_COLUMNS = ["run_time", "photo", "sector", "flooded", "damage_extent", "road_access", "road_visible",
                 "confidence", "gps", "taken_at", "your_note"]
ZONE_COLUMNS = ["run_time", "zone", "sector", "photos", "text_reports", "flooded", "trapped", "injured", "food_need",
                "road_access", "severity", "confidence", "damage_extent", "reported_deaths"]


def _append(path, columns, rows):
    if not rows:
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    new_file = (not os.path.exists(path)) or os.path.getsize(path) == 0
    try:
        with open(path, "a", newline="", encoding="utf-8-sig") as f:      # utf-8-sig: Excel shows special characters right
            writer = csv.DictWriter(f, fieldnames=columns)
            if new_file:
                writer.writeheader()
            writer.writerows(rows)
        print(f"logged {len(rows)} row(s) to {os.path.relpath(path, PROJECT_ROOT)}")
    except PermissionError:
        print(f"warning: could not write {path}. Is it open in Excel? Close it and run again.")


def _yes_no(value):
    if value is None:
        return "no photo"
    return "yes" if value else "no"


def log_photos(photo_results, run_time, path=PHOTO_LOG):
    rows = []
    for item in photo_results or []:
        numbers, metadata = item["numbers"], item.get("metadata") or {}
        gps = metadata.get("gps")
        rows.append({
            "run_time": run_time,
            "photo": os.path.basename(str(item.get("photo_path", ""))),
            "sector": item.get("sector", ""),
            "flooded": _yes_no(numbers["flooded"]),
            "damage_extent": round(numbers["damage_extent"], 3),
            "road_access": numbers["road_access"],
            "road_visible": _yes_no(numbers["road_visible"]),
            "confidence": round(numbers["confidence"], 3),
            "gps": f"{gps[0]:.5f},{gps[1]:.5f}" if gps else "",
            "taken_at": metadata.get("taken_at") or "",
            "your_note": "",
        })
    _append(path, PHOTO_COLUMNS, rows)


def log_zones(fused, run_time, path=ZONE_LOG):
    rows = []
    for zone in fused["zones"]:
        rows.append({
            "run_time": run_time,
            "zone": zone["zone"],
            "sector": ",".join(map(str, zone["sectors"])),
            "photos": zone["photos"],
            "text_reports": zone["text_reports"],
            "flooded": _yes_no(zone["flooded"]),
            "trapped": zone["trapped"],
            "injured": zone["injured"],
            "food_need": zone["food_need"],
            "road_access": zone["road_access"],
            "severity": round(zone["severity"], 3),
            "confidence": round(zone["confidence"], 3),
            "damage_extent": round(zone["damage_extent"], 3),
            "reported_deaths": zone["reported_deaths"],
        })
    _append(path, ZONE_COLUMNS, rows)
