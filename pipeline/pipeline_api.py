"""
pipeline_api.py  -  ONE function a user interface (or any other program) calls.

    from pipeline_api import run_scenario, to_json_safe
    result = run_scenario(text_reports, photos)          # photos = [("photos/a.jpg", "3"), ("photos/b.jpg", "5")]
    data = to_json_safe(result)                          # plain dictionary, ready to send to a web page

INPUT
    text_reports : list of dictionaries from your NLP file (keys listed at the top of fusion.py; "sector" is required)
    photos       : list of (photo file path, sector label) pairs, or None for text only
    model_path   : trained agents, "noisy.pt" by default (greedy rule is used if the file is missing)

OUTPUT  (a dictionary)
    "photos"     : one entry per photo: photo_path, sector, numbers (flooded, damage_extent, road_access, ...), metadata,
                   predicted_map (the coloured class map, a numpy array, in case the UI draws an overlay)
    "fused"      : fusion result: "zones" (readable, one per zone), "array" (4 x 8 table), warnings counts
    "allocation" : first_allocation, steps (one per step: situation, allocation, team_reward, ...), total_return, deaths
    "warnings"   : list of plain-language problems (photo file missing, sector not recognised, ...)
"""
import json
import os
from datetime import datetime

from fusion import fuse
from allocator_interface import allocate
from result_log import log_photos, log_zones


def run_scenario(text_reports, photos=None, model_path="noisy.pt", perception_noise=0.0, seed=0,
                 vision=None, write_logs=True, verbose=False):
    warnings = []

    photo_results = None
    if photos:
        if vision is None:
            from vision_perception import VisionPerception     # loads the model; pass `vision=` in to load it only once
            vision = VisionPerception()
        photo_results = []
        for photo_path, sector in photos:
            if not os.path.exists(photo_path):
                warnings.append(f"photo not found, skipped: {photo_path}")
                continue
            result = vision.analyse(photo_path)
            result["sector"] = str(sector)
            photo_results.append(result)

    fused = fuse(text_reports, photo_results)
    if fused["skipped_text_reports"]:
        warnings.append(f"{fused['skipped_text_reports']} text report(s) skipped: their sector is not one of the zones")
    if fused["skipped_photos"]:
        warnings.append(f"photos skipped because their sector is not one of the zones: {fused['skipped_photos']}")

    if write_logs:
        run_time = datetime.now().isoformat(timespec="seconds")
        log_photos(photo_results, run_time)
        log_zones(fused, run_time)

    allocation = allocate(fused, model_path=model_path, perception_noise=perception_noise, seed=seed, verbose=verbose)
    return {"photos": photo_results or [], "fused": fused, "allocation": allocation, "warnings": warnings}


def _plain(value):
    """Converts numpy numbers and arrays to ordinary Python values for JSON."""
    if hasattr(value, "tolist"):
        return value.tolist()
    return str(value)


def to_json_safe(result):
    """The same result without the big numpy maps, as a plain dictionary a web page or app can receive."""
    data = {
        "photos": [{"photo": os.path.basename(str(p["photo_path"])), "sector": p["sector"],
                    "numbers": p["numbers"], "metadata": p["metadata"]} for p in result["photos"]],
        "zones": result["fused"]["zones"],
        "field_order": result["fused"]["field_order"],
        "array": result["fused"]["array"],
        "allocation": result["allocation"],
        "warnings": result["warnings"],
    }
    return json.loads(json.dumps(data, default=_plain))
