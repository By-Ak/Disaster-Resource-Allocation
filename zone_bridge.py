import csv
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
for _folder in ("pipeline", "extraction", "image_processing", "fusion", "allocation_rl"):
    sys.path.insert(0, os.path.join(ROOT, _folder))

import numpy as np  # noqa: E402

import fusion  # noqa: E402
from disaster_pz import NUM_ZONES, PEOPLE_AT_RISK_AT_FULL_DAMAGE  # noqa: E402

FOOD_SUPPLIES = {"food", "water", "shelter", "clothing", "blankets", "hygiene"}
BASELINE_FOOD_NEED = 5
ROAD_ACCESS = {"blocked": 0.0, "partly": 0.5}
ALLOCATOR_DIR = os.path.join(ROOT, "results_and_weights", "allocator")
DEMO_DIR = os.path.join(ROOT, "pipeline", "demo_data")
DEMO_MANIFEST = os.path.join(DEMO_DIR, "photo_list.csv")

# Use the sector-to-zone mapping already defined by fusion.py.
# Current mapping: Zone 1 = Sectors 1-2, ..., Zone 4 = Sectors 7-8.
SECTORS = [list(map(str, group)) for group in fusion.ZONE_SECTORS]
NUM_SECTORS = sum(len(group) for group in SECTORS)


def sector_labels():
    return [f"Sector {i + 1}" for i in range(NUM_SECTORS)]


def zone_labels():
    return [f"Zone {i + 1}" for i in range(NUM_ZONES)]


def estimate_damage(trapped, injured, dead):
    """Estimate damage only for a zone that has no usable photo."""
    return float(np.clip((trapped + injured + dead) / (1.5 * PEOPLE_AT_RISK_AT_FULL_DAMAGE), 0.1, 1.0))


def default_model_path(name="noisy.pt"):
    """Return a trained checkpoint if it exists and PyTorch is installed; otherwise use greedy fallback."""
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
    """Read a CSV with columns photo,sector; resolve relative photos from the CSV folder."""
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
    return read_photo_list(DEMO_MANIFEST)


def extra_demo_photos():
    return [(os.path.join(DEMO_DIR, "photos", "flood_c.jpg"), "1"),
            (os.path.join(DEMO_DIR, "photos", "flood_d.jpg"), "2")]


def sector_number(label, places=None):
    """Convert 3, '3', or 'Sector 3' to a sector number (1-8); optionally resolve a place name."""
    text = fusion.normalise_sector(label)
    if text.isdigit() and 1 <= int(text) <= NUM_SECTORS:
        return int(text)
    for i, place in enumerate(places or []):
        if place and place.lower() == str(label).strip().lower():
            return i + 1
    return None


# ---------------- choosing the sectors ----------------
def _priority(event):
    return event["confidence"] * ((event.get("need_rescue") or 0) + (event.get("injured") or 0) + 1)


def select_zone_events(events):
    """Return up to eight actionable events, assigned to Sectors 1-8 by descending priority."""
    usable, skipped = [], []
    for event in events:
        if event["location"] == "Unknown location":
            skipped.append((event, "no usable location - units cannot be sent anywhere"))
        elif not ((event.get("need_rescue") or 0) + (event.get("injured") or 0) > 0
                  or event.get("supplies_needed")):
            skipped.append((event, "no rescue, injury or supply need reported"))
        else:
            usable.append(event)
    ranked = sorted(usable, key=_priority, reverse=True)
    skipped += [(event, f"lower priority than the {NUM_SECTORS} sectors supported by the current mapping")
                for event in ranked[NUM_SECTORS:]]
    return ranked[:NUM_SECTORS], skipped


def place_names(chosen):
    """Return the text event's place for each sector; empty sectors are marked '(no report)'."""
    names = [event["location"].split(",")[0] for event in chosen]
    return names + ["(no report)"] * (NUM_SECTORS - len(names))


def event_to_text_report(event, sector):
    trapped = event.get("need_rescue") or 0
    injured = event.get("injured") or 0
    wants_food = bool(FOOD_SUPPLIES & set(event.get("supplies_needed") or []))
    return {
        "sector": str(sector),
        "trapped": trapped,
        "injured": injured,
        "food_need": max(trapped + injured, 10) if wants_food else BASELINE_FOOD_NEED,
        "deaths": event.get("dead") or 0,
        "urgency": min(1.0, (trapped + injured) / 100.0),
        "confidence": float(event["confidence"]),
    }


# ---------------- fusion ----------------
def fuse_situation(events, photo_results=None):
    """Assign priority-ranked events to sectors, then fuse text/photos into the four simulator zones."""
    chosen, skipped = select_zone_events(events)
    places = place_names(chosen)
    sector_names = sector_labels()

    # Keep the shared list object in sync for allocator_interface, which imports ZONE_SECTORS.
    fusion.ZONE_SECTORS[:] = [list(group) for group in SECTORS]

    text_reports = [event_to_text_report(event, i + 1) for i, event in enumerate(chosen)]
    fused = fusion.fuse(text_reports, photo_results)

    idx = {field: fusion.FIELD_ORDER.index(field) for field in ("road_access", "damage_extent")}
    notes = []

    events_by_zone = [[] for _ in range(NUM_ZONES)]
    for sector_index, event in enumerate(chosen):
        zone_index = fusion.zone_of_sector(str(sector_index + 1))
        if zone_index is not None:
            events_by_zone[zone_index].append(event)

    for zone_index, zone in enumerate(fused["zones"]):
        zone_events = events_by_zone[zone_index]
        has_photo = zone["photos"] > 0
        sector_places = [places[int(sector) - 1] for sector in SECTORS[zone_index]]
        reported_places = [name for name in sector_places if name != "(no report)"]
        zone_place = " / ".join(reported_places) if reported_places else "(no report)"

        text_road_values = [ROAD_ACCESS[event.get("road_status")] for event in zone_events
                            if event.get("road_status") in ROAD_ACCESS]
        text_road = min(text_road_values) if text_road_values else None
        photo_road_seen = any(
            r.get("numbers", {}).get("road_visible", False)
            and fusion.zone_of_sector(r.get("sector", "")) == zone_index
            for r in (photo_results or [])
        )

        if text_road is not None and photo_road_seen:
            road = min(float(zone["road_access"]), text_road)
            source = "photo + text (worse of the two)"
            if float(zone["road_access"]) != text_road:
                notes.append(f"{zone_labels()[zone_index]}: photo and text road-access values differ; using {road}")
        elif text_road is not None:
            road = text_road
            source = "text (no road visible in the photo)" if has_photo else "text"
        elif photo_road_seen:
            road, source = float(zone["road_access"]), "photo"
        elif has_photo:
            road, source = 1.0, "no road visible in photo (assumed open)"
        else:
            road, source = 1.0, "not reported (assumed open)"

        zone["road_access"], zone["road_source"] = road, source
        fused["array"][zone_index, idx["road_access"]] = road

        if has_photo:
            zone["damage_source"] = "photo"
        elif zone_events:
            damage = estimate_damage(zone["trapped"], zone["injured"], zone["reported_deaths"])
            zone["damage_extent"], zone["damage_source"] = damage, "estimated from casualty counts"
            fused["array"][zone_index, idx["damage_extent"]] = damage
        else:
            zone["damage_source"] = "none"

        zone["food_need_source"] = "estimate" if zone_events else "none"
        zone["label"] = f"Zone {zone_index + 1}"
        zone["place"] = zone_place

    warnings = list(notes)
    if fused["skipped_photos"]:
        warnings.append(
            f"Photos skipped because their sector was not 1-{NUM_SECTORS}: "
            + ", ".join(os.path.basename(str(path)) for path in fused["skipped_photos"])
        )

    return {
        "fused": fused,
        "names": sector_names,
        "places": places,
        "chosen": chosen,
        "skipped": skipped,
        "text_reports": text_reports,
        "notes": notes,
        "warnings": warnings,
    }
