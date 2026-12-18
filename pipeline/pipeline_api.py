"""
pipeline_api.py  -  ONE function a user interface (or any other program) calls.

    from pipeline_api import run_scenario, to_json_safe
    result = run_scenario(text_reports, photos)          # photos = [("photos/a.jpg", "3"), ("photos/b.jpg", "5")]
    data = to_json_safe(result)                          # plain dictionary, ready to send to a web page

(from another folder, add pipeline/ to sys.path first; this file then finds the other project folders by itself)

INPUT
    text_reports : list of dictionaries from the text-extraction code (keys listed at the top of fusion/fusion.py;
                   "sector" is required)
    photos       : list of (photo file path, sector label) pairs, or None for text only
    model_path   : trained agents, results_and_weights/allocator/noisy.pt by default (greedy rule if the file is missing)
    vision       : an already created VisionPerception(), so the model is loaded only once per program

OUTPUT  (a dictionary)
    "photos"     : one entry per photo: photo_path, sector, numbers (flooded, damage_extent, road_access, ...), metadata,
                   predicted_map (the coloured class map, a numpy array, in case the UI draws an overlay)
    "fused"      : fusion result: "zones" (readable, one per zone), "array" (4 x 8 table), warnings counts
    "allocation" : first_allocation, steps (one per step: situation, allocation, team_reward, ...), total_return, deaths
    "warnings"   : list of plain-language problems (photo file missing, sector not recognised, ...)

pipeline_api.py

Main interface between the pipeline and the UI.

The UI or another Python program calls:

    from pipeline_api import run_scenario, to_json_safe

    result = run_scenario(
        text_reports,
        photos=[
            ("pipeline/demo_data/photos/flood_a.jpg", "3"),
            ("pipeline/demo_data/photos/flood_b.jpg", "5")
        ]
    )

    data = to_json_safe(result)

INPUT:
    text_reports:
        List of NLP-extracted dictionaries.

    photos:
        List of (photo_path, sector) pairs.
        Can be None for text-only processing.

    model_path:
        Path to the trained RL model.

    vision:
        Optional existing VisionPerception instance.
        Allows the model to be loaded only once.

OUTPUT:
    {
        "photos": [...],
        "fused": {...},
        "allocation": {...},
        "warnings": [...]
    }

"""

import json
import os
import sys

from datetime import datetime


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

PIPELINE_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

DEMO_DATA_DIR = os.path.join(
    PIPELINE_DIR,
    "demo_data"
)

PHOTOS_DIR = os.path.join(
    DEMO_DATA_DIR,
    "photos"
)

DEFAULT_MODEL_PATH = os.path.join(
    PROJECT_ROOT,
    "results_and_weights",
    "allocator",
    "noisy.pt"
)


# --------------------------------------------------
# MAKE PROJECT FOLDERS IMPORTABLE
# --------------------------------------------------

for folder in ("allocation_rl", "image_processing", "fusion"):

    folder_path = os.path.join(PROJECT_ROOT, folder)

    if folder_path not in sys.path:
        sys.path.insert(0, folder_path)


# --------------------------------------------------
# IMPORTS
# --------------------------------------------------

from fusion import fuse

from allocator_interface import allocate

from result_log import (
    log_photos,
    log_zones
)


# --------------------------------------------------
# PATH RESOLUTION
# --------------------------------------------------

def resolve_project_path(path):

    """
    Resolve paths relative to the project root,
    pipeline folder, or current working directory.
    """

    if os.path.isabs(path):
        return os.path.abspath(path)

    candidates = [
        os.path.abspath(path),

        os.path.join(
            PROJECT_ROOT,
            path
        ),

        os.path.join(
            PIPELINE_DIR,
            path
        )
    ]

    for candidate in candidates:

        if os.path.exists(candidate):
            return os.path.abspath(candidate)

    return os.path.abspath(
        os.path.join(PROJECT_ROOT, path)
    )


# --------------------------------------------------
# MAIN PIPELINE API
# --------------------------------------------------

def run_scenario(
    text_reports,
    photos=None,
    model_path=DEFAULT_MODEL_PATH,
    perception_noise=0.0,
    seed=0,
    vision=None,
    write_logs=True,
    verbose=False
):

    warnings = []

    photo_results = None

    # --------------------------------------------------
    # 1. VISION PROCESSING
    # --------------------------------------------------

    if photos:

        if vision is None:

            from vision_perception import VisionPerception

            vision = VisionPerception()

        photo_results = []

        for photo_path, sector in photos:

            photo_path = resolve_project_path(
                photo_path
            )

            # Check whether the photograph exists.
            if not os.path.isfile(photo_path):

                warnings.append(
                    f"Photo not found, skipped: {photo_path}"
                )

                continue

            try:

                # Analyse photograph.
                result = vision.analyse(
                    photo_path
                )

                # Attach sector information.
                result["sector"] = str(sector)

                # Ensure the photo path is available.
                result.setdefault(
                    "photo_path",
                    photo_path
                )

                photo_results.append(result)

            except Exception as error:

                warnings.append(
                    f"Photo processing failed: "
                    f"{photo_path} - {error}"
                )

    # --------------------------------------------------
    # 2. INFORMATION FUSION
    # --------------------------------------------------

    fused = fuse(
        text_reports,
        photo_results
    )

    if fused["skipped_text_reports"]:

        warnings.append(
            f"{fused['skipped_text_reports']} text report(s) "
            "skipped because their sector was not recognised."
        )

    if fused["skipped_photos"]:

        warnings.append(
            "Photos skipped because their sector was "
            f"not recognised: {fused['skipped_photos']}"
        )

    # --------------------------------------------------
    # 3. LOGGING
    # --------------------------------------------------

    if write_logs:

        from result_log import LOG_FOLDER

        os.makedirs(
            LOG_FOLDER,
            exist_ok=True
        )

        run_time = datetime.now().isoformat(
            timespec="seconds"
        )

        log_photos(
            photo_results,
            run_time
        )

        log_zones(
            fused,
            run_time
        )

    # --------------------------------------------------
    # 4. RL ALLOCATION
    # --------------------------------------------------

    model_path = resolve_project_path(
        model_path
    )

    allocation = allocate(
        fused,
        model_path=model_path,
        perception_noise=perception_noise,
        seed=seed,
        verbose=verbose
    )

    # --------------------------------------------------
    # 5. RETURN RESULTS
    # --------------------------------------------------

    return {

        "photos": photo_results or [],

        "fused": fused,

        "allocation": allocation,

        "warnings": warnings

    }


# --------------------------------------------------
# CONVERT NUMPY VALUES TO PYTHON VALUES
# --------------------------------------------------

def _plain(value):

    """
    Convert NumPy arrays and scalar values
    into JSON-compatible Python values.
    """

    if hasattr(value, "tolist"):

        return value.tolist()

    return str(value)


# --------------------------------------------------
# JSON-SAFE OUTPUT FOR UI
# --------------------------------------------------

def to_json_safe(result):

    """
    Convert pipeline results into a JSON-safe dictionary.

    Large predicted image maps are excluded.
    The UI receives the numerical vision results,
    metadata, fused zones and RL allocation.
    """

    data = {

        "photos": [

            {
                "photo": os.path.basename(
                    str(p.get("photo_path", "unknown"))
                ),

                "sector": p.get("sector"),

                "numbers": p.get("numbers", {}),

                "metadata": p.get("metadata", {})

            }

            for p in result["photos"]

        ],

        "zones": result["fused"]["zones"],

        "field_order": result["fused"]["field_order"],

        "array": result["fused"]["array"],

        "allocation": result["allocation"],

        "warnings": result["warnings"]

    }

    return json.loads(
        json.dumps(
            data,
            default=_plain
        )
    )
