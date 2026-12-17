"""
fusion.py  -  combine the text numbers and the photo numbers into one state per zone for the allocator.

No training here, only plain rules. Needs only numpy.

THE SHARED KEY IS THE SECTOR. Every text report and every photo carries a sector label ("3", "5", ...).
ZONE_SECTORS below says which sector is which zone, e.g. ["3", "5", "7", "9"]: zone 0 = sector 3, zone 1 = sector 5, ...

INPUT 1: text_reports  (from your NLP file) - a list of dictionaries, one per report (or per sector, both work):
    {"sector": "3",        # the sector the report is about ("Sector 3" and 3 also work)
     "trapped": 12,        # people needing rescue
     "injured": 5,         # people needing medical help
     "food_need": 30,      # people needing supplies
     "deaths": 1,          # reported deaths (a report that mentions deaths without a count: use 1)
     "urgency": 0.6,       # 0 to 1, from your text rules
     "confidence": 0.8}    # 0 to 1, from BERT
  Any key except "sector" may be missing. Several entries for one sector are fine: the largest count is kept.

INPUT 2: photo_results (from VisionPerception.analyse_manifest) - a list, one entry per photo, each with
    "sector" and "numbers". Several photos of one sector are combined (averaged). Use None for no photos.

OUTPUT: a dictionary with
    "array"  : numpy array, 4 zones x 8 numbers, in the order of FIELD_ORDER (the order your simulator uses)
    "zones"  : the same numbers as readable dictionaries, plus extra info (sector, flooded yes/no, report/photo counts)
    "photo_metadata", "skipped_text_reports", "skipped_photos"
"""
import json
import numpy as np

# the order of the 8 numbers per zone, as in the handoff card
FIELD_ORDER = ["trapped", "injured", "food_need", "road_access", "severity", "confidence", "waiting", "damage_extent"]

# ---------------- settings you may change ----------------
# PLACEHOLDER: which sector is which zone. Index = zone number. Must be exactly the simulator's number of zones (4).
# The labels can be any words or numbers, as long as the NLP file and photos.csv use the same ones.
ZONE_SECTORS = ["3", "5", "7", "9"]

MAX_COUNT = 60                          # counts are capped, as in text_perception.py
DEATH_URGENCY_BOOST = 0.1               # each reported death adds this to severity (a hand-chosen value)
TEXT_DEFAULT_CONFIDENCE = 0.5           # used when a text report has no confidence
SINGLE_SOURCE_CONFIDENCE_FACTOR = 0.7   # only text OR only photos for a zone: trust it less
NO_INFORMATION_CONFIDENCE = 0.1         # neither text nor photos for a zone
FLOOD_CUTOFF = 0.2                      # same value as in vision_zones.py

NUMBER_OF_ZONES = len(ZONE_SECTORS)


def normalise_sector(value):
    """'Sector 3', ' 3 ', 3 and 'sector3' all become '3'."""
    return str(value).strip().lower().replace("sector", "").strip()


def zone_of_sector(value):
    """Zone number for a sector label, or None if that sector is not one of the zones."""
    wanted = normalise_sector(value)
    for zone_number, sector in enumerate(ZONE_SECTORS):
        if normalise_sector(sector) == wanted:
            return zone_number
    return None


def combine_text_reports(text_reports):
    per_zone = [{"trapped": 0, "injured": 0, "food_need": 0, "deaths": 0, "urgency": 0.0,
                 "confidences": [], "reports": 0} for _ in range(NUMBER_OF_ZONES)]
    skipped = 0
    for report in text_reports or []:
        zone = zone_of_sector(report.get("sector", ""))
        if zone is None:
            skipped += 1                       # report with an unknown sector: not used, but counted
            continue
        entry = per_zone[zone]
        entry["reports"] += 1
        for field in ["trapped", "injured", "food_need", "deaths"]:
            value = report.get(field) or 0
            entry[field] = max(entry[field], int(min(max(value, 0), MAX_COUNT)))      # largest count wins
        entry["urgency"] = max(entry["urgency"], float(report.get("urgency") or 0.0))
        if report.get("confidence") is not None:
            entry["confidences"].append(float(report["confidence"]))
    return per_zone, skipped


def combine_photos(photo_results):
    """Several photos of one sector -> one set of numbers for that zone (None if the zone has no photo)."""
    photos_of_zone = [[] for _ in range(NUMBER_OF_ZONES)]
    skipped = []
    for item in photo_results or []:
        zone = zone_of_sector(item.get("sector", ""))
        if zone is None:
            skipped.append(item.get("photo_path", "?"))
            continue
        photos_of_zone[zone].append(item)

    combined = []
    for items in photos_of_zone:
        if not items:
            combined.append(None)
            continue
        numbers = [item["numbers"] for item in items]
        damage_extent = float(np.mean([n["damage_extent"] for n in numbers]))
        # road: average over the photos that really show a road, then snap to 0 / 0.5 / 1 (the levels the simulator knows)
        roads = [n["road_access"] for n in numbers if n["road_visible"]]
        road_access = float(np.round(np.mean(roads) * 2) / 2) if roads else 1.0
        combined.append({"damage_extent": damage_extent, "road_access": road_access,
                         "confidence": float(np.mean([n["confidence"] for n in numbers])),
                         "flooded": damage_extent >= FLOOD_CUTOFF, "photos": len(items)})
    return combined, skipped


def fuse(text_reports, photo_results=None):
    text, skipped_reports = combine_text_reports(text_reports)
    photos, skipped_photos = combine_photos(photo_results)

    zones = []
    for zone_number in range(NUMBER_OF_ZONES):
        from_text, from_photos = text[zone_number], photos[zone_number]

        # confidence: both sources -> average; one source -> that value, trusted less; none -> very low
        text_confidence = None
        if from_text["reports"] > 0:
            text_confidence = float(np.mean(from_text["confidences"])) if from_text["confidences"] else TEXT_DEFAULT_CONFIDENCE
        photo_confidence = from_photos["confidence"] if from_photos else None
        known = [c for c in (text_confidence, photo_confidence) if c is not None]
        if len(known) == 2:
            confidence = float(np.mean(known))
        elif len(known) == 1:
            confidence = known[0] * SINGLE_SOURCE_CONFIDENCE_FACTOR
        else:
            confidence = NO_INFORMATION_CONFIDENCE

        zones.append({
            "zone": zone_number,
            "sector": ZONE_SECTORS[zone_number],
            "trapped": from_text["trapped"],
            "injured": from_text["injured"],
            "food_need": from_text["food_need"],
            "road_access": from_photos["road_access"] if from_photos else 1.0,      # no photo: assume open
            "severity": min(1.0, from_text["urgency"] + DEATH_URGENCY_BOOST * from_text["deaths"]),
            "confidence": confidence,
            "waiting": 0.0,                                                         # the simulator tracks waiting itself
            "damage_extent": from_photos["damage_extent"] if from_photos else 0.0,  # no photo: assume none seen
            # extra information, not part of the 8 numbers:
            "flooded": from_photos["flooded"] if from_photos else None,
            "text_reports": from_text["reports"],
            "reported_deaths": from_text["deaths"],
            "photos": from_photos["photos"] if from_photos else 0,
        })

    array = np.array([[zone[field] for field in FIELD_ORDER] for zone in zones], dtype=np.float32)
    photo_metadata = [{"photo": item.get("photo_path"), "sector": item.get("sector"), **item.get("metadata", {})}
                      for item in (photo_results or [])]
    return {"array": array, "zones": zones, "field_order": FIELD_ORDER, "photo_metadata": photo_metadata,
            "skipped_text_reports": skipped_reports, "skipped_photos": skipped_photos}


def format_table(result):
    header = f"{'zone':>4} | {'sector':>6} | " + " | ".join(f"{field:>13}" for field in FIELD_ORDER)
    lines = [header, "-" * len(header)]
    for zone, row in zip(result["zones"], result["array"]):
        lines.append(f"{zone['zone']:>4} | {zone['sector']:>6} | " + " | ".join(f"{value:>13.2f}" for value in row))
    return "\n".join(lines)


def save_fused(result, path="fused_state.json"):
    with open(path, "w") as f:
        json.dump({"field_order": result["field_order"], "array": result["array"].tolist(), "zones": result["zones"],
                   "photo_metadata": result["photo_metadata"], "skipped_text_reports": result["skipped_text_reports"],
                   "skipped_photos": result["skipped_photos"]}, f, indent=2, default=str)
