"""
run_pipeline.py  -  the whole chain in one place:

    NLP file  ->  text reports (with a sector each)  \
                                                      >  fusion  ->  8 numbers x 4 zones  ->  allocator
    photos.csv -> vision numbers (with a sector each) /

Run:   python run_pipeline.py photos.csv       (text + photos)
       python run_pipeline.py                  (text only, no photos)

get_text_reports() is the only PLACEHOLDER left: connect your NLP file there.
The allocator hand-over is done in allocator_interface.py.
"""
import sys
from datetime import datetime
from fusion import fuse, format_table, save_fused
from result_log import log_photos, log_zones


def get_text_reports():
    """PLACEHOLDER - connect your NLP file here.

    Replace the body with a call into your NLP code, for example (names are made up):
        from nlp_file import read_reports
        return read_reports(...)
    It must return a list of dictionaries like the example below (see the top of fusion.py for each key).
    "sector" must use the same labels as photos.csv and ZONE_SECTORS in fusion.py.
    The example numbers are invented so the pipeline can be tried before the NLP file is connected."""
    return [
        {"sector": "3", "trapped": 12, "injured": 5, "food_need": 30, "deaths": 1, "urgency": 0.6, "confidence": 0.8},
        {"sector": "Sector 3", "trapped": 8, "injured": 9, "confidence": 0.7},
        {"sector": "5", "trapped": 20, "injured": 14, "food_need": 45, "deaths": 3, "urgency": 0.9, "confidence": 0.85},
        {"sector": "7", "food_need": 25, "urgency": 0.3, "confidence": 0.6},
    ]


MODEL_PATH = "noisy.pt"        # trained agents (noisy.pt or clean.pt). If the file is missing, the greedy rule is used
PERCEPTION_NOISE = 0.0         # 0: the agents see exactly the fused numbers
SEED = 0                       # only affects how the simulated world changes after the first allocation


def send_to_allocator(fused):
    """Hands the fused situation to the simulator and the trained agents (see allocator_interface.py)."""
    print(format_table(fused))
    save_fused(fused, "fused_state.json")
    print("\nsaved fused_state.json\n")
    from allocator_interface import allocate
    allocate(fused, model_path=MODEL_PATH, perception_noise=PERCEPTION_NOISE, seed=SEED)


def main(manifest_path=None):
    photo_results = None
    if manifest_path:
        from vision_perception import VisionPerception        # loaded only when photos are given
        photo_results = VisionPerception().analyse_manifest(manifest_path)
        print("photos analysed:", len(photo_results), "\n")

    fused = fuse(get_text_reports(), photo_results)
    run_time = datetime.now().isoformat(timespec="seconds")
    log_photos(photo_results, run_time)        # photo_log.csv: what the model concluded for each photo
    log_zones(fused, run_time)                 # zone_log.csv: what was handed to the allocator
    if fused["skipped_text_reports"]:
        print("warning:", fused["skipped_text_reports"], "text report(s) had a sector that is not in ZONE_SECTORS and were skipped")
    if fused["skipped_photos"]:
        print("warning: photos with a sector that is not in ZONE_SECTORS were skipped:", fused["skipped_photos"])
    send_to_allocator(fused)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
