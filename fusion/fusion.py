
import json
import numpy as np

# Order of the 8 numbers expected by the RL simulator
FIELD_ORDER = [
    "trapped",
    "injured",
    "food_need",
    "road_access",
    "severity",
    "confidence",
    "waiting",
    "damage_extent"
]

# Each RL zone contains multiple geographical sectors.
# Index = RL zone number.
ZONE_SECTORS = [
    ["1", "2"],
    ["3", "4"],
    ["5", "6"],
    ["7", "8"]
]

MAX_COUNT = 60
DEATH_URGENCY_BOOST = 0.1
TEXT_DEFAULT_CONFIDENCE = 0.5
SINGLE_SOURCE_CONFIDENCE_FACTOR = 0.7
NO_INFORMATION_CONFIDENCE = 0.1
FLOOD_CUTOFF = 0.2

NUMBER_OF_ZONES = len(ZONE_SECTORS)


def normalise_sector(value):
    """Convert Sector 3, sector3, 3 and ' 3 ' into the same label."""
    return str(value).strip().lower().replace("sector", "").strip()


def zone_of_sector(value):
    """Return the RL zone number for a given sector."""
    wanted = normalise_sector(value)

    for zone_number, sectors in enumerate(ZONE_SECTORS):
        if any(normalise_sector(s) == wanted for s in sectors):
            return zone_number

    return None


# --------------------------------------------------
# 1. COMBINE TEXT REPORTS
# --------------------------------------------------

def combine_text_reports(text_reports):

    per_zone = []

    for _ in range(NUMBER_OF_ZONES):
        per_zone.append({
            "trapped": 0,
            "injured": 0,
            "food_need": 0,
            "deaths": 0,
            "urgency": 0.0,
            "confidences": [],
            "reports": 0,
            "sector_data": {}
        })

    skipped = 0

    for report in text_reports or []:

        sector = normalise_sector(report.get("sector", ""))
        zone = zone_of_sector(sector)

        if zone is None:
            skipped += 1
            continue

        entry = per_zone[zone]

        # Create a separate temporary record for each sector.
        # This prevents double-counting reports within a sector.
        if sector not in entry["sector_data"]:
            entry["sector_data"][sector] = {
                "trapped": 0,
                "injured": 0,
                "food_need": 0,
                "deaths": 0
            }

        sector_entry = entry["sector_data"][sector]

        entry["reports"] += 1

        # Within the same sector, keep the largest reported count.
        for field in ["trapped", "injured", "food_need", "deaths"]:

            value = report.get(field) or 0

            sector_entry[field] = max(
                sector_entry[field],
                int(min(max(value, 0), MAX_COUNT))
            )

        # Keep the highest urgency across reports in the zone.
        entry["urgency"] = max(
            entry["urgency"],
            float(report.get("urgency") or 0.0)
        )

        if report.get("confidence") is not None:
            entry["confidences"].append(
                float(report["confidence"])
            )

    # Aggregate distinct sectors into their respective zones.
    for entry in per_zone:

        for field in ["trapped", "injured", "food_need", "deaths"]:

            entry[field] = min(
                sum(
                    sector[field]
                    for sector in entry["sector_data"].values()
                ),
                MAX_COUNT
            )

        # Temporary sector-level data is no longer needed.
        del entry["sector_data"]

    return per_zone, skipped


# --------------------------------------------------
# 2. COMBINE PHOTOS
# --------------------------------------------------

def combine_photos(photo_results):

    photos_of_zone = [
        {} for _ in range(NUMBER_OF_ZONES)
    ]

    skipped = []

    for item in photo_results or []:

        sector = normalise_sector(item.get("sector", ""))
        zone = zone_of_sector(sector)

        if zone is None:
            skipped.append(item.get("photo_path", "?"))
            continue

        if sector not in photos_of_zone[zone]:
            photos_of_zone[zone][sector] = []

        photos_of_zone[zone][sector].append(item)

    combined = []

    for sector_groups in photos_of_zone:

        if not sector_groups:
            combined.append(None)
            continue

        sector_damage = []
        sector_confidence = []
        sector_roads = []
        total_photos = 0

        # First average photos belonging to each sector.
        for items in sector_groups.values():

            numbers = [item["numbers"] for item in items]

            total_photos += len(items)

            sector_damage.append(
                float(np.mean([
                    n["damage_extent"] for n in numbers
                ]))
            )

            sector_confidence.append(
                float(np.mean([
                    n["confidence"] for n in numbers
                ]))
            )

            # Only consider photos where a road is visible.
            roads = [
                n["road_access"]
                for n in numbers
                if n["road_visible"]
            ]

            if roads:
                sector_roads.append(
                    float(np.round(np.mean(roads) * 2) / 2)
                )

        # Then combine sector-level averages into one zone value.
        damage_extent = float(np.mean(sector_damage))

        road_access = (
            float(np.round(np.mean(sector_roads) * 2) / 2)
            if sector_roads else 1.0
        )

        confidence = float(np.mean(sector_confidence))

        combined.append({
            "damage_extent": damage_extent,
            "road_access": road_access,
            "confidence": confidence,
            "flooded": damage_extent >= FLOOD_CUTOFF,
            "photos": total_photos
        })

    return combined, skipped


# --------------------------------------------------
# 3. FUSE TEXT AND IMAGE INFORMATION
# --------------------------------------------------

def fuse(text_reports, photo_results=None):

    text, skipped_reports = combine_text_reports(text_reports)

    photos, skipped_photos = combine_photos(photo_results)

    zones = []

    for zone_number in range(NUMBER_OF_ZONES):

        from_text = text[zone_number]
        from_photos = photos[zone_number]

        # Calculate combined confidence.
        text_confidence = None

        if from_text["reports"] > 0:

            text_confidence = (
                float(np.mean(from_text["confidences"]))
                if from_text["confidences"]
                else TEXT_DEFAULT_CONFIDENCE
            )

        photo_confidence = (
            from_photos["confidence"]
            if from_photos else None
        )

        known = [
            c for c in (text_confidence, photo_confidence)
            if c is not None
        ]

        if len(known) == 2:
            confidence = float(np.mean(known))

        elif len(known) == 1:
            confidence = (
                known[0] * SINGLE_SOURCE_CONFIDENCE_FACTOR
            )

        else:
            confidence = NO_INFORMATION_CONFIDENCE

        # Calculate severity from text urgency and reported deaths.
        severity = min(
            1.0,
            from_text["urgency"]
            + DEATH_URGENCY_BOOST * from_text["deaths"]
        )

        zones.append({

            "zone": zone_number,

            # A zone now contains multiple sectors.
            "sectors": ZONE_SECTORS[zone_number],

            "trapped": from_text["trapped"],

            "injured": from_text["injured"],

            "food_need": from_text["food_need"],

            "road_access": (
                from_photos["road_access"]
                if from_photos else 1.0
            ),

            "severity": severity,

            "confidence": confidence,

            # Waiting is maintained by the RL simulator.
            "waiting": 0.0,

            "damage_extent": (
                from_photos["damage_extent"]
                if from_photos else 0.0
            ),

            # Additional information, not part of the RL array.
            "flooded": (
                from_photos["flooded"]
                if from_photos else None
            ),

            "text_reports": from_text["reports"],

            "reported_deaths": from_text["deaths"],

            "photos": (
                from_photos["photos"]
                if from_photos else 0
            )
        })

    # Convert zone dictionaries into the RL numerical state.
    array = np.array(
        [
            [zone[field] for field in FIELD_ORDER]
            for zone in zones
        ],
        dtype=np.float32
    )

    photo_metadata = [
        {
            "photo": item.get("photo_path"),
            "sector": item.get("sector"),
            **item.get("metadata", {})
        }
        for item in (photo_results or [])
    ]

    return {
        "array": array,
        "zones": zones,
        "field_order": FIELD_ORDER,
        "photo_metadata": photo_metadata,
        "skipped_text_reports": skipped_reports,
        "skipped_photos": skipped_photos
    }


# --------------------------------------------------
# 4. DISPLAY RESULTS
# --------------------------------------------------

def format_table(result):

    header = (
        f"{'zone':>4} | {'sectors':>12} | "
        + " | ".join(
            f"{field:>13}" for field in FIELD_ORDER
        )
    )

    lines = [header, "-" * len(header)]

    for zone, row in zip(result["zones"], result["array"]):

        sectors = ",".join(zone["sectors"])

        lines.append(
            f"{zone['zone']:>4} | {sectors:>12} | "
            + " | ".join(
                f"{value:>13.2f}" for value in row
            )
        )

    return "\n".join(lines)


# --------------------------------------------------
# 5. SAVE FUSED STATE
# --------------------------------------------------

def save_fused(result, path="fused_state.json"):

    with open(path, "w") as f:

        json.dump(
            {
                "field_order": result["field_order"],
                "array": result["array"].tolist(),
                "zones": result["zones"],
                "photo_metadata": result["photo_metadata"],
                "skipped_text_reports": result["skipped_text_reports"],
                "skipped_photos": result["skipped_photos"]
            },
            f,
            indent=2,
            default=str
        )
