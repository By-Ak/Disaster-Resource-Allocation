
import os
import sys
from datetime import datetime


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

PIPELINE_DIR = os.path.dirname(os.path.abspath(__file__))

DEMO_DATA_DIR = os.path.join(PIPELINE_DIR, "demo_data")

PHOTOS_DIR = os.path.join(DEMO_DATA_DIR, "photos")

DEFAULT_MANIFEST = os.path.join(
    DEMO_DATA_DIR, "photo_list.csv"
)

MODEL_PATH = os.path.join(
    PROJECT_ROOT,
    "results_and_weights",
    "allocator",
    "noisy.pt"
)

PERCEPTION_NOISE = 0.0
SEED = 0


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

from fusion import fuse, format_table, save_fused

from result_log import (
    log_photos,
    log_zones,
    LOG_FOLDER
)


# --------------------------------------------------
# PATH RESOLUTION
# --------------------------------------------------

def resolve_path(path):

    if os.path.isabs(path):
        return path

    candidates = [
        os.path.abspath(path),
        os.path.join(PROJECT_ROOT, path),
        os.path.join(PIPELINE_DIR, path)
    ]

    for candidate in candidates:

        if os.path.exists(candidate):
            return os.path.abspath(candidate)

    return os.path.abspath(path)


# --------------------------------------------------
# TEXT INPUT
# --------------------------------------------------

def get_text_reports():

    """
    Connect your NLP/text extraction module here.

    Expected output:

    [
        {
            "sector": "3",
            "trapped": 12,
            "injured": 5,
            "food_need": 30,
            "deaths": 1,
            "urgency": 0.6,
            "confidence": 0.8
        }
    ]

    These are currently example values.
    Replace them with actual NLP extraction results.
    """

    return [

        {
            "sector": "3",
            "trapped": 12,
            "injured": 5,
            "food_need": 30,
            "deaths": 1,
            "urgency": 0.6,
            "confidence": 0.8
        },

        {
            "sector": "Sector 3",
            "trapped": 8,
            "injured": 9,
            "confidence": 0.7
        },

        {
            "sector": "5",
            "trapped": 20,
            "injured": 14,
            "food_need": 45,
            "deaths": 3,
            "urgency": 0.9,
            "confidence": 0.85
        },

        {
            "sector": "7",
            "food_need": 25,
            "urgency": 0.3,
            "confidence": 0.6
        }

    ]


# --------------------------------------------------
# SEND FUSED DATA TO RL ALLOCATOR
# --------------------------------------------------

def send_to_allocator(fused):

    print("\n========== FUSED ZONE DATA ==========\n")

    print(format_table(fused))

    os.makedirs(LOG_FOLDER, exist_ok=True)

    fused_path = os.path.join(
        LOG_FOLDER,
        "fused_state.json"
    )

    save_fused(fused, fused_path)

    print(f"\nSaved fused state: {fused_path}")

    from allocator_interface import allocate

    print("\n========== RL ALLOCATION ==========\n")

    allocate(
        fused,
        model_path=MODEL_PATH,
        perception_noise=PERCEPTION_NOISE,
        seed=SEED
    )


# --------------------------------------------------
# MAIN PIPELINE
# --------------------------------------------------

def main(manifest_path=None):

    # Default: text only, no photos
    photo_results = None

    # --------------------------------------------------
    # 1. VISION PROCESSING
    # --------------------------------------------------

    if manifest_path:

        manifest_path = resolve_path(manifest_path)

        if not os.path.exists(manifest_path):

            print(f"ERROR: Photo manifest not found: {manifest_path}")

            sys.exit(1)

        if not os.path.isdir(PHOTOS_DIR):

            print(f"ERROR: Photos directory not found: {PHOTOS_DIR}")

            sys.exit(1)

        print("\n========== VISION PROCESSING ==========\n")

        from vision_perception import VisionPerception

        vision = VisionPerception()

        # Use project root as the working directory so that
        # relative paths inside photo_list.csv resolve consistently.
        previous_directory = os.getcwd()

        try:

            os.chdir(PROJECT_ROOT)

            photo_results = vision.analyse_manifest(manifest_path)

        finally:

            os.chdir(previous_directory)

        print(
            f"Photos analysed: {len(photo_results)}\n"
        )

    else:

        print("\nRunning without photographs (text only).\n")

    # --------------------------------------------------
    # 2. TEXT PROCESSING
    # --------------------------------------------------

    print("========== TEXT PROCESSING ==========\n")

    text_reports = get_text_reports()

    print(f"Text reports received: {len(text_reports)}")

    # --------------------------------------------------
    # 3. FUSION
    # --------------------------------------------------

    print("\n========== INFORMATION FUSION ==========\n")

    fused = fuse(
        text_reports,
        photo_results
    )

    # --------------------------------------------------
    # 4. LOGGING
    # --------------------------------------------------

    run_time = datetime.now().isoformat(
        timespec="seconds"
    )

    os.makedirs(LOG_FOLDER, exist_ok=True)

    log_photos(
        photo_results,
        run_time
    )

    log_zones(
        fused,
        run_time
    )

    # --------------------------------------------------
    # 5. WARNINGS
    # --------------------------------------------------

    if fused["skipped_text_reports"]:

        print(
            "WARNING:",
            fused["skipped_text_reports"],
            "text report(s) skipped because their sector "
            "was not recognised."
        )

    if fused["skipped_photos"]:

        print(
            "WARNING: Photos skipped because their sector "
            "was not recognised:",
            fused["skipped_photos"]
        )

    # --------------------------------------------------
    # 6. RL ALLOCATION
    # --------------------------------------------------

    send_to_allocator(fused)

    print("\n========== PIPELINE COMPLETED ==========\n")


# --------------------------------------------------
# ENTRY POINT
# --------------------------------------------------

if __name__ == "__main__":

    manifest = (
        sys.argv[1]
        if len(sys.argv) > 1
        else None
    )

    main(manifest)
