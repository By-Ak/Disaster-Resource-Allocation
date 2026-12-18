"""
vision_perception.py  -  give it photos, it returns the numbers for each photo (using the weights trained on Colab).

Expected layout (relative to the repository root):
    image_processing/vision_zones.py                    the rules that turn a coloured photo into numbers
    results_and_weights/segformer_floodnet/             the trained model: config.json, model.safetensors, image_settings.json
Runs on the CPU. Needs torch and transformers (see requirements.txt).

HOW A PHOTO GETS ITS SECTOR NAME
Write a small table called photos.csv (Excel or Notepad, saved as CSV), one row per photo:

    photo,sector
    photos/flood_a.jpg,3
    photos/flood_b.jpg,3
    photos/flood_c.jpg,5

Photo paths are relative to the CSV file's folder. Photos with the same sector end up in the same zone
(fusion/fusion.py decides which zone a sector is).

Use from Python:
    from vision_perception import VisionPerception
    vision = VisionPerception()                        # loads the model once (a few seconds)
    one = vision.analyse("photo.jpg")                  # one photo
    many = vision.analyse_manifest("photos.csv")       # every photo in the table, each with its sector
    each result has: "numbers"  -> damage_extent, road_access, road_visible, confidence, flooded
                     "metadata" -> {"gps": (lat, lon) or None, "taken_at": text or None}

Use from the command line (one photo, prints the numbers):
    python image_processing/vision_perception.py path/to/photo.jpg

Limits: the model learned FloodNet-style drone/aerial photos. Ground-level photos will give nonsense.
"""
import os
import csv
from PIL import Image
import torch
import vision_zones

# the trained model sits in results_and_weights/ at the repository root, whatever folder you start Python from
MODEL_FOLDER = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                             "..", "results_and_weights", "segformer_floodnet"))
vision_zones.MODEL_FOLDER = MODEL_FOLDER


def _to_degrees(dms, reference):
    """EXIF stores GPS as (degrees, minutes, seconds) plus N/S/E/W."""
    degrees = float(dms[0]) + float(dms[1]) / 60.0 + float(dms[2]) / 3600.0
    return -degrees if reference in ("S", "W") else degrees


def read_photo_metadata(image_path):
    """Reads GPS position and time from the photo's hidden EXIF data. Both are None when the photo has none
    (many photos, especially from social media, have it removed). Not used for the sector: the sector comes from photos.csv."""
    metadata = {"gps": None, "taken_at": None}
    try:
        exif = Image.open(image_path).getexif()
        metadata["taken_at"] = exif.get(306)                       # tag 306 = date/time
        gps = exif.get_ifd(0x8825)                                 # tag 0x8825 = GPS block
        if gps and 1 in gps and 2 in gps and 3 in gps and 4 in gps:
            metadata["gps"] = (_to_degrees(gps[2], gps[1]), _to_degrees(gps[4], gps[3]))
    except Exception:
        pass                                                       # unreadable metadata is not an error
    return metadata


def read_manifest(manifest_path):
    """Reads photos.csv (columns: photo, sector). Photo paths are relative to the csv file's folder."""
    folder = os.path.dirname(os.path.abspath(manifest_path))
    entries = []
    with open(manifest_path, newline="", encoding="utf-8-sig") as f:       # utf-8-sig: Excel adds a hidden marker
        for row in csv.DictReader(f):
            row = {key.strip().lower(): (value or "").strip() for key, value in row.items() if key}
            if not row.get("photo") or not row.get("sector"):
                continue
            path = row["photo"] if os.path.isabs(row["photo"]) else os.path.join(folder, row["photo"])
            entries.append({"photo_path": path, "sector": row["sector"]})
    return entries


class VisionPerception:
    def __init__(self):
        if not os.path.exists(os.path.join(MODEL_FOLDER, "image_settings.json")):
            raise FileNotFoundError(
                f"Trained vision model not found in:\n  {MODEL_FOLDER}\n"
                "It must contain config.json, model.safetensors and image_settings.json "
                "(the folder downloaded from Colab after training).")
        self.device = torch.device("cpu")
        self.model, self.mean, self.std = vision_zones.load_model(self.device)

    def analyse(self, image_path):
        image = vision_zones.shrink_image(image_path)
        numbers, predicted_map = vision_zones.predict_photo(self.model, self.mean, self.std, image, self.device)
        return {"photo_path": image_path, "numbers": numbers,
                "metadata": read_photo_metadata(image_path), "predicted_map": predicted_map}

    def analyse_manifest(self, manifest_path):
        results = []
        for entry in read_manifest(manifest_path):
            if not os.path.exists(entry["photo_path"]):
                print("warning: photo not found, skipped:", entry["photo_path"])
                continue
            result = self.analyse(entry["photo_path"])
            result["sector"] = entry["sector"]
            results.append(result)
        return results


if __name__ == "__main__":
    import sys
    if len(sys.argv) != 2:
        print("usage: python image_processing/vision_perception.py path/to/photo.jpg")
        sys.exit(1)
    outcome = VisionPerception().analyse(sys.argv[1])
    numbers = outcome["numbers"]
    print("photo metadata:", outcome["metadata"])
    print(f"damage {numbers['damage_extent']:.2f} | road {numbers['road_access']} "
          f"| confidence {numbers['confidence']:.2f} | flooded {numbers['flooded']}")
