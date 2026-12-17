"""
vision_zones.py  -  turn ONE photo into ONE set of numbers, and measure how wrong those numbers are.

For every photo we compute:
    damage_extent : share of the photo that is water, flooded building or flooded road (0 to 1)
    road_access   : 1.0 open, 0.5 partly blocked, 0.0 blocked (from flooded vs non-flooded road pixels)
    road_visible  : False if the photo shows (almost) no road
    confidence    : the model's average certainty over the photo (0 to 1)
    flooded       : True if damage_extent >= FLOOD_CUTOFF
The same numbers are also computed from the TRUE masks, so predicted vs true shows the photo-level error.
That error is what sets the simulator's perception_noise.

Run on Colab (same session as training, or after re-downloading and unzipping segformer_floodnet.zip):
    !pip install -q -U kagglehub transformers
    exec(open("vision_zones.py").read())

vision_perception.py (on your PC) imports photo_numbers / predict_photo / load_model / shrink_image from here.
"""
import os, json, csv, shutil
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import SegformerForSemanticSegmentation

# ---------------- settings ----------------
MODEL_FOLDER = "segformer_floodnet"
RESULT_FOLDER = "zone_results"
IMAGE_WIDTH, IMAGE_HEIGHT = 512, 384          # must match training

FLOODED_CLASSES = [1, 3, 5]                   # building-flooded, road-flooded, water
FLOODED_ROAD, OPEN_ROAD = 3, 4

OPEN_ROAD_SHARE = 0.7                         # open road share >= 70%  -> road_access 1.0
PARTLY_OPEN_SHARE = 0.3                       # open road share >= 30%  -> road_access 0.5, otherwise 0.0
MIN_ROAD_SHARE = 0.01                         # less than 1% road pixels in the photo = "no visible road"
NO_ROAD_CONFIDENCE_FACTOR = 1.0               # no visible road: treated as open. 1.0 = confidence stays the model's own certainty (0.5 would halve it)
FLOOD_CUTOFF = 0.2                            # damage_extent at or above this = "flooded"


# ---------------- reusable pieces ----------------
def photo_numbers(class_map, certainty_map):
    """class_map: 2D array of class numbers. certainty_map: same shape, values 0-1. Returns one dictionary."""
    total_pixels = class_map.size
    damage_extent = float(np.isin(class_map, FLOODED_CLASSES).sum() / total_pixels)

    flooded_road_pixels = int((class_map == FLOODED_ROAD).sum())
    open_road_pixels = int((class_map == OPEN_ROAD).sum())
    road_pixels = flooded_road_pixels + open_road_pixels
    confidence = float(certainty_map.mean())

    if road_pixels < MIN_ROAD_SHARE * total_pixels:
        road_visible = False
        road_access = 1.0                                  # no road seen: assume open
        confidence *= NO_ROAD_CONFIDENCE_FACTOR            # (factor 1.0 = no change; below 1.0 = trust it less)
    else:
        road_visible = True
        open_share = open_road_pixels / road_pixels
        road_access = 1.0 if open_share >= OPEN_ROAD_SHARE else (0.5 if open_share >= PARTLY_OPEN_SHARE else 0.0)

    return {"damage_extent": damage_extent, "road_access": road_access, "road_visible": road_visible,
            "confidence": confidence, "flooded": damage_extent >= FLOOD_CUTOFF}


def shrink_image(path):
    picture = Image.open(path)
    picture.draft("RGB", (1024, 768))
    return np.array(picture.convert("RGB").resize((IMAGE_WIDTH, IMAGE_HEIGHT), Image.BILINEAR))


def shrink_mask(path):
    return np.array(Image.open(path).resize((IMAGE_WIDTH, IMAGE_HEIGHT), Image.NEAREST))   # NEAREST: keep class numbers


def load_model(device):
    settings = json.load(open(os.path.join(MODEL_FOLDER, "image_settings.json")))
    model = SegformerForSemanticSegmentation.from_pretrained(MODEL_FOLDER).to(device).eval()
    mean = torch.tensor(settings["mean"]).view(1, 3, 1, 1)
    std = torch.tensor(settings["std"]).view(1, 3, 1, 1)
    return model, mean, std


@torch.no_grad()
def predict_photo(model, mean, std, image_uint8, device):
    """image_uint8: 384x512x3 array. Returns (the photo's numbers, the predicted class map)."""
    x = torch.from_numpy(image_uint8).permute(2, 0, 1).float().div(255.0)[None]
    x = ((x - mean) / std).to(device)
    logits = model(pixel_values=x).logits
    logits = F.interpolate(logits.float(), size=(IMAGE_HEIGHT, IMAGE_WIDTH), mode="bilinear", align_corners=False)
    certainty, predicted = logits.softmax(1)[0].max(0)       # best class and how sure the model is
    predicted, certainty = predicted.cpu().numpy(), certainty.cpu().numpy()
    return photo_numbers(predicted, certainty), predicted


# ---------------- error summary ----------------
def summarise(rows, title):
    damage_true = np.array([r["true_damage"] for r in rows])
    damage_predicted = np.array([r["predicted_damage"] for r in rows])
    error = damage_predicted - damage_true
    lines = [title, f"  photos: {len(rows)}"]

    correlation = np.corrcoef(damage_true, damage_predicted)[0, 1] if damage_true.std() > 0 and damage_predicted.std() > 0 else float("nan")
    lines.append(f"  damage extent: mean absolute error {np.abs(error).mean():.3f} | bias (predicted - true) {error.mean():+.3f} "
                 f"| error spread (std) {error.std():.3f} | correlation {correlation:.2f}")

    true_flag, predicted_flag = damage_true >= FLOOD_CUTOFF, damage_predicted >= FLOOD_CUTOFF
    lines.append(f"  flooded yes/no (cutoff {FLOOD_CUTOFF}): correct for {100 * (true_flag == predicted_flag).mean():.1f}% of photos "
                 f"({true_flag.sum()} photos are truly flooded)")

    with_road = [r for r in rows if r["true_road_visible"]]
    if with_road:
        true_access = np.array([r["true_road"] for r in with_road])
        predicted_access = np.array([r["predicted_road"] for r in with_road])
        lines.append(f"  road access, photos where a road really is visible ({len(with_road)}): exact level correct for "
                     f"{100 * (true_access == predicted_access).mean():.1f}% | mean absolute error {np.abs(true_access - predicted_access).mean():.3f}")
    missed = sum(r["true_road_visible"] and not r["predicted_road_visible"] for r in rows)
    invented = sum((not r["true_road_visible"]) and r["predicted_road_visible"] for r in rows)
    lines.append(f"  road seen in truth but missed by model: {missed} photos | road predicted where truth has none: {invented} photos")

    confidence = np.array([r["confidence"] for r in rows])
    middle = np.median(confidence)
    low, high = confidence <= middle, confidence > middle
    if low.any() and high.any():
        lines.append(f"  does confidence mean anything? damage error in the less-confident half {np.abs(error[low]).mean():.3f} "
                     f"vs more-confident half {np.abs(error[high]).mean():.3f}")
    return lines


# ---------------- main ----------------
def main():
    import kagglehub
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, mean, std = load_model(device)

    split = json.load(open(os.path.join(MODEL_FOLDER, "split_files.json")))
    split_of = {name: "validation" for name in split["validation"]}
    split_of.update({name: "test" for name in split["test"]})

    dataset_path = kagglehub.dataset_download("aletbm/aerial-imagery-dataset-floodnet-challenge")   # reuses files if present
    track1 = os.path.join(dataset_path, "FloodNet Challenge - Track 1")
    items = []
    for group in ["Flooded", "Non-Flooded"]:
        folder = os.path.join(track1, "Train", "Labeled", group)
        for mask_name in sorted(os.listdir(os.path.join(folder, "mask"))):
            image_name = mask_name.replace("_lab.png", "") + ".jpg"
            if image_name in split_of:
                items.append((image_name, split_of[image_name], group,
                              os.path.join(folder, "image", image_name), os.path.join(folder, "mask", mask_name)))
    assert len(items) == len(split_of), f"found {len(items)} of {len(split_of)} images; is this the same dataset as in training?"
    print("photos to process:", len(items))

    rows, demo = [], None
    for number, (image_name, which_split, group, image_path, mask_path) in enumerate(items, start=1):
        image = shrink_image(image_path)
        true = photo_numbers(shrink_mask(mask_path), np.ones((IMAGE_HEIGHT, IMAGE_WIDTH)))   # certainty irrelevant for truth
        predicted, predicted_map = predict_photo(model, mean, std, image, device)
        rows.append({"image": image_name, "split": which_split, "group": group,
                     "true_damage": true["damage_extent"], "predicted_damage": predicted["damage_extent"],
                     "true_road": true["road_access"], "predicted_road": predicted["road_access"],
                     "true_road_visible": true["road_visible"], "predicted_road_visible": predicted["road_visible"],
                     "confidence": predicted["confidence"], "predicted_flooded": predicted["flooded"]})
        if demo is None and group == "Flooded" and which_split == "test":
            demo = (image_name, image, predicted_map, predicted)
        if number % 20 == 0:
            print("  processed", number, "of", len(items))

    os.makedirs(RESULT_FOLDER, exist_ok=True)
    with open(os.path.join(RESULT_FOLDER, "photo_errors.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    test_rows = [r for r in rows if r["split"] == "test"]
    lines = summarise(rows, "VALIDATION + TEST photos together")
    lines += [""] + summarise(test_rows, "TEST photos only (the validation photos were used to pick the best epoch)")
    lines += ["", "perception_noise idea: use the 'error spread (std)' of damage extent as the noise level, "
                  "and check it is in the same units as the simulator's damage extent (0 to 1)."]
    report = "\n".join(lines)
    print("\n" + report)
    with open(os.path.join(RESULT_FOLDER, "photo_report.txt"), "w") as f:
        f.write(report)

    # demo picture: one flooded test photo and what the model made of it
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        palette = np.array([[0, 0, 0], [255, 0, 0], [180, 120, 120], [255, 140, 0], [120, 120, 120],
                            [0, 120, 255], [0, 100, 0], [255, 255, 0], [0, 255, 255], [140, 220, 90]], dtype=np.uint8)
        image_name, image, predicted_map, numbers = demo
        figure, axes = plt.subplots(1, 2, figsize=(13, 5))
        axes[0].imshow(image)
        axes[0].set_title(f"{image_name} photo")
        axes[1].imshow(palette[predicted_map])
        axes[1].set_title(f"damage {numbers['damage_extent']:.2f} | road {numbers['road_access']} | confidence {numbers['confidence']:.2f}")
        for axis in axes:
            axis.axis("off")
        plt.tight_layout()
        plt.savefig(os.path.join(RESULT_FOLDER, "demo_photo.png"), dpi=100)
        print("saved demo_photo.png")
    except Exception as error:
        print("demo picture skipped:", error)

    shutil.make_archive(RESULT_FOLDER, "zip", RESULT_FOLDER)
    try:
        from google.colab import files
        files.download(RESULT_FOLDER + ".zip")
    except ImportError:
        print("Not on Colab: the zip is in the current folder.")


if __name__ == "__main__":
    main()
