import csv
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
for _folder in ("pipeline", "extraction", "image_processing", "fusion", "allocation_rl"):     # modules import each other by plain name
    sys.path.insert(0, os.path.join(ROOT, _folder))

import numpy as np                                            # noqa: E402

import fusion                                                 # noqa: E402  (partner's)
from disaster_pz import NUM_ZONES, PEOPLE_AT_RISK_AT_FULL_DAMAGE   # noqa: E402

FOOD_SUPPLIES = {"food", "water", "shelter", "clothing", "blankets", "hygiene"}
BASELINE_FOOD_NEED = 5
ROAD_ACCESS = {"blocked": 0.0, "partly": 0.5}
ALLOCATOR_DIR = os.path.join(ROOT, "results_and_weights", "allocator")
DEMO_DIR = os.path.join(ROOT, "pipeline", "demo_data")
DEMO_MANIFEST = os.path.join(DEMO_DIR, "photo_list.csv")      # the partner's demo list (photo,sector)
SECTORS = [[str(i + 1)] for i in range(NUM_ZONES)]            # one sector per zone: [["1"], ["2"], ["3"], ["4"]]


def sector_labels():
    return [f"Sector {i + 1}" for i in range(NUM_ZONES)]


def estimate_damage(trapped, injured, dead):
    """Used only for zones WITHOUT a photo: more casualties -> bigger share of the zone hit."""
    return float(np.clip((trapped + injured + dead) / (1.5 * PEOPLE_AT_RISK_AT_FULL_DAMAGE), 0.1, 1.0))


def default_model_path(name="noisy.pt"):
    """Trained agents if the file exists AND torch is installed, otherwise None (= greedy rule)."""
    path = os.path.join(ALLOCATOR_DIR, name)
    if not os.path.exists(path):
        return None
    try:
        import torch  # noqa: F401
    except ImportError:
        return None
    return path


# ---------------- demo photos ----------------
def read_photo_list(csv_path):
    """Reads a photo list CSV (columns: photo, sector) like the partner's photo_list.csv.
    Photo paths are relative to the CSV's folder. -> [(absolute photo path, sector label as text), ...]"""
    folder = os.path.dirname(os.path.abspath(csv_path))
    out = []
    with open(csv_path, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            row = {k.strip().lower(): (v or "").strip() for k, v in row.items() if k}
            if row.get("photo") and row.get("sector"):
                path = row["photo"] if os.path.isabs(row["photo"]) else os.path.join(folder, row["photo"])
                out.append((path, row["sector"]))
    return out


def demo_photos():
    """The partner's demo photo list (pipeline/demo_data/photo_list.csv): [(photo path, sector as text), ...]."""
    return read_photo_list(DEMO_MANIFEST)


def extra_demo_photos():
    """Two more demo photos (a lake and dry farmland, cropped from the repo's sample_predictions.png)."""
    return [(os.path.join(DEMO_DIR, "photos", "flood_c.jpg"), "1"), (os.path.join(DEMO_DIR, "photos", "flood_d.jpg"), "2")]


def sector_number(label, places=None):
    """'3', 'Sector 3', 3 -> 3.  A place name that is one of `places` (list, index = sector-1) -> its sector.
    Anything else -> None (fusion would skip it too)."""
    text = fusion.normalise_sector(label)
    if text.isdigit() and 1 <= int(text) <= NUM_ZONES:
        return int(text)
    for i, p in enumerate(places or []):
        if p and p.lower() == str(label).strip().lower():
            return i + 1
    return None


# ---------------- choosing the zones ----------------
def _priority(e):
    return e["confidence"] * ((e.get("need_rescue") or 0) + (e.get("injured") or 0) + 1)


def select_zone_events(events):
    """-> (events that become Sector 1..4 in order of priority, [(event, reason it was left out), ...])"""
    usable, skipped = [], []
    for e in events:
        if e["location"] == "Unknown location":
            skipped.append((e, "no usable location - units cannot be sent anywhere"))
        elif not ((e.get("need_rescue") or 0) + (e.get("injured") or 0) > 0 or e.get("supplies_needed")):
            skipped.append((e, "no rescue, injury or supply need reported"))
        else:
            usable.append(e)
    ranked = sorted(usable, key=_priority, reverse=True)
    skipped += [(e, f"lower priority than the {NUM_ZONES} sectors the simulator supports") for e in ranked[NUM_ZONES:]]
    return ranked[:NUM_ZONES], skipped


def place_names(chosen):
    """Place each sector's text came from (information only), '(no report)' for sectors without a text event."""
    names = [e["location"].split(",")[0] for e in chosen]
    return names + ["(no report)"] * (NUM_ZONES - len(names))


def event_to_text_report(event, sector):
    trapped, injured = event.get("need_rescue") or 0, event.get("injured") or 0
    wants_food = bool(FOOD_SUPPLIES & set(event.get("supplies_needed") or []))
    return {"sector": str(sector), "trapped": trapped, "injured": injured,
            "food_need": max(trapped + injured, 10) if wants_food else BASELINE_FOOD_NEED,
            "deaths": event.get("dead") or 0,
            "urgency": min(1.0, (trapped + injured) / 100.0),
            "confidence": float(event["confidence"])}


# ---------------- fusion ----------------
def fuse_situation(events, photo_results=None):
    """events: from extraction/display.aggregate.  photo_results: from VisionPerception, each with "sector" set to a
    sector number ("1".."4" or "Sector 3"); photos with any other sector are reported by fusion as skipped."""
    chosen, skipped = select_zone_events(events)
    places = place_names(chosen)
    labels = sector_labels()
    fusion.ZONE_SECTORS[:] = SECTORS                   # in place: allocator_interface holds the same list object
    text_reports = [event_to_text_report(e, i + 1) for i, e in enumerate(chosen)]
    fused = fusion.fuse(text_reports, photo_results)

    idx = {f: fusion.FIELD_ORDER.index(f) for f in ("road_access", "damage_extent")}
    notes = []
    for i, zone in enumerate(fused["zones"]):
        event = chosen[i] if i < len(chosen) else None
        has_photo = zone["photos"] > 0
        # ---- road ----
        text_road = ROAD_ACCESS.get(event.get("road_status")) if event else None
        photo_road_seen = any(r["numbers"]["road_visible"] for r in (photo_results or [])
                              if fusion.zone_of_sector(r.get("sector", "")) == i)
        if text_road is not None and photo_road_seen:
            road, source = min(zone["road_access"], text_road), "photo + text (worse of the two)"
            if zone["road_access"] != text_road:
                notes.append(f"{labels[i]}: photo says road access {zone['road_access']}, text says {text_road} - using {road}")
        elif text_road is not None:
            road = text_road
            source = "text (no road visible in the photo)" if has_photo else "text"
        elif photo_road_seen:
            road, source = zone["road_access"], "photo"
        elif has_photo:
            road, source = 1.0, "no road visible in photo (assumed open)"
        else:
            road, source = 1.0, "not reported (assumed open)"
        zone["road_access"], zone["road_source"] = road, source
        fused["array"][i, idx["road_access"]] = road
        # ---- damage ----
        if has_photo:
            zone["damage_source"] = "photo"
        elif event:
            damage = estimate_damage(zone["trapped"], zone["injured"], zone["reported_deaths"])
            zone["damage_extent"], zone["damage_source"] = damage, "estimated from casualty counts"
            fused["array"][i, idx["damage_extent"]] = damage
        else:
            zone["damage_source"] = "none"
        zone["food_need_source"] = "estimate" if event else "none"
        zone["label"], zone["place"] = labels[i], places[i]
    warnings = list(notes)
    if fused["skipped_photos"]:
        warnings.append("Photos skipped because their sector was not 1-4: "
                        + ", ".join(os.path.basename(str(p)) for p in fused["skipped_photos"]))
    return {"fused": fused, "names": labels, "places": places, "chosen": chosen, "skipped": skipped,
            "text_reports": text_reports, "notes": notes, "warnings": warnings}
