"""
runner.py - the data layer behind the dashboard (no Streamlit code here).
  analyze_posts()     text reports -> extraction + credibility
  fuse_situation()    events (+ photo results) -> the 4 fused zones (partner's fusion.py)
  analyse_photo()     one photo -> vision numbers + segmentation map
  simulate()          run the allocation simulator from the fused state and record every step
  compare_policies    same situation under different decision rules
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import zone_bridge as zb                                                   # noqa: E402  (sets sys.path for all folders)

import numpy as np                                                         # noqa: E402
import pandas as pd                                                        # noqa: E402

import fusion                                                              # noqa: E402,F401
from allocator_interface import DisasterEnvFromState, allocate, load_policy as _load_agents   # noqa: E402
from pipeline_api import to_json_safe                                      # noqa: E402  (partner's UI-facing API)
from baselines import (FOOD, INJURED, TRAPPED, greedy_policy,              # noqa: E402
                       greedy_single_zone_policy, random_policy, zone_table)
from credibility import WEIGHTS, CredibilityScorer                         # noqa: E402
from disaster_pz import IDLE_ACTION, MAX_PEOPLE_PER_ZONE, NUM_ZONES        # noqa: E402,F401
from display import aggregate                                              # noqa: E402

UNIT_LABELS = {"rescue": "Rescue team", "medical": "Ambulance", "logistics": "Supply truck"}
ROAD_WORDS = {1.0: "open", 0.5: "partly blocked", 0.0: "BLOCKED"}
PLATFORM_LABEL = {"official": "Official agency", "news": "News outlet",
                  "social_verified": "Social (verified)", "social": "Social media"}

# colours and names of the 10 classes the vision model predicts (palette as in image_processing/vision_zones.py main())
CLASS_NAMES = ["background", "building-flooded", "building-non-flooded", "road-flooded", "road-non-flooded",
               "water", "tree", "vehicle", "pool", "grass"]
PALETTE = np.array([[0, 0, 0], [255, 0, 0], [180, 120, 120], [255, 140, 0], [120, 120, 120],
                    [0, 120, 255], [0, 100, 0], [255, 255, 0], [0, 255, 255], [140, 220, 90]], dtype=np.uint8)
FLOODED_CLASSES = [1, 3, 5]

# approximate coordinates, only so events can be drawn on a map
COORDS = {"Guwahati": (26.14, 91.74), "Wayanad": (11.69, 76.13), "Chamoli": (30.40, 79.32),
          "Puri": (19.81, 85.83), "Patna": (25.59, 85.14), "Kullu": (31.96, 77.11),
          "Chennai": (13.08, 80.27), "Bhuj": (23.25, 69.67), "Siliguri": (26.72, 88.40),
          "Nashik": (19.99, 73.79), "Imphal": (24.82, 93.94), "Surat": (21.17, 72.83),
          "Mumbai": (19.08, 72.88), "Delhi": (28.61, 77.21), "Kolkata": (22.57, 88.36),
          "Hyderabad": (17.39, 78.49), "Pune": (18.52, 73.86), "Bengaluru": (12.97, 77.59)}


# ---------------- extraction ----------------
def analyze_posts(posts, analyzer):
    scorer = CredibilityScorer()          # fresh each run: it remembers earlier reports for corroboration
    records = []
    for p in sorted(posts, key=lambda p: p["timestamp"]):
        a = analyzer.analyze(p["text"])
        records.append({**a, "text": p["text"], "source": p["source_name"], "platform": p["source_type"],
                        "published": p["timestamp"].isoformat(), "link": p.get("link"),
                        "credibility": scorer.score(p, a)})
    return records


def make_events(records):
    return aggregate([r for r in records if r["is_disaster"]])


def sector_of_event(events, chosen):
    """{place of event: 'Sector N' or 'left out'} using the order of the chosen events."""
    ids = {id(e): f"Sector {i + 1}" for i, e in enumerate(chosen)}
    return {e["location"]: ids.get(id(e), "left out") for e in events}


def event_map_frame(events):
    rows = []
    for e in events:
        city = e["location"].split(",")[0].strip()
        if city in COORDS:
            lat, lon = COORDS[city]
            people = (e.get("need_rescue") or 0) + (e.get("injured") or 0) + (e.get("dead") or 0)
            rows.append({"place": city, "lat": lat, "lon": lon, "size": 15000 + 600 * people,
                         "color": {"high": "#2e9e4f", "medium": "#f0a020", "low": "#d64545"}[e["level"]]})
    return pd.DataFrame(rows)


# ---------------- vision ----------------
def load_vision():
    from vision_perception import VisionPerception          # needs torch + transformers; raises if missing
    return VisionPerception()


def analyse_photo(vision, path, label):
    """-> a vision result (as fusion expects) plus the picture the model saw, for display."""
    import vision_zones
    result = vision.analyse(path)
    result["photo_path"] = label
    result["image"] = vision_zones.shrink_image(path)
    return result


def overlay(image, predicted_map, alpha=0.55):
    colour = PALETTE[predicted_map]
    return (image * (1 - alpha) + colour * alpha).astype(np.uint8)


def class_share(predicted_map):
    counts = np.bincount(predicted_map.ravel(), minlength=len(CLASS_NAMES))[:len(CLASS_NAMES)]
    share = counts / counts.sum()
    return pd.DataFrame({"Class": CLASS_NAMES, "Share of photo": share,
                         "Counts as flooded": [i in FLOODED_CLASSES for i in range(len(CLASS_NAMES))]})


# ---------------- fusion ----------------
def fuse_situation(events, photo_results=None):
    return zb.fuse_situation(events, photo_results)


def zones_table(situation):
    rows = []
    for z in situation["fused"]["zones"]:
        has_data = z["text_reports"] or z["photos"]
        rows.append({
            "Zone": z["label"],
            "Sectors": ", ".join(map(str, z["sectors"])),
            "Place(s) (from text)": z["place"],
            "Trapped": int(z["trapped"]), "Injured": int(z["injured"]),
            "Deaths (reported)": z["reported_deaths"],
            "Food/water need": int(z["food_need"]),
            "Road": ROAD_WORDS[float(z["road_access"])],
            "Road from": z["road_source"],
            "Damage": f"{z['damage_extent'] * 100:.0f}%",
            "Damage from": z["damage_source"],
            "Severity": round(z["severity"], 2),
            "Confidence": round(z["confidence"], 2),
            "Text reports": z["text_reports"], "Photos": z["photos"],
            "Flooded (photo)": "-" if z["flooded"] is None else ("yes" if z["flooded"] else "no"),
        } if has_data else {"Zone": z["label"], "Sectors": ", ".join(map(str, z["sectors"])),
                            "Place(s) (from text)": z["place"], "Confidence": round(z["confidence"], 2)})
    return pd.DataFrame(rows).fillna("-").astype(str)       # strings: empty sectors have "-" in numeric columns


def raw_array_table(fused):
    df = pd.DataFrame(fused["array"], columns=fused["field_order"])
    df.insert(0, "zone", [z["label"] for z in fused["zones"]])
    return df.round(3)


# ---------------- policies / simulation ----------------
def available_policies():
    """name -> loader. Trained agents appear only if their file exists and torch is installed."""
    pols = {"Greedy (spread across zones)": lambda: greedy_policy,
            "Greedy (one zone at a time)": lambda: greedy_single_zone_policy,
            "Random": lambda: random_policy}
    trained = {}
    for name in ("noisy", "clean"):
        path = zb.default_model_path(name + ".pt")
        if path:
            trained[f"Trained agents ({name}.pt)"] = (lambda p=path: _load_agents(p)[0])
    return {**trained, **pols}


def simulate(policy, fused_array, noise=0.0, seed=0):
    env = DisasterEnvFromState(perception_noise=noise)
    obs, _ = env.reset(seed=seed, options={"zone_state": np.array(fused_array)})
    frames, step, total = [], 0, 0.0
    while env.agents:
        f = _frame(env, obs, step)
        actions = policy(env, obs)
        f["actions"] = {a: [int(z) for z in zs] for a, zs in actions.items()}
        obs, rewards, *_ = env.step(actions)
        f["reward"] = float(rewards["rescue"])
        total += f["reward"]
        frames.append(f)
        step += 1
    frames.append(_frame(env, None, step))             # final state
    last = frames[-1]
    return frames, {"return": total, "deaths": float(last["dead"].sum()),
                    "still_trapped": float(last["trapped"].sum()), "still_injured": float(last["injured"].sum()),
                    "minutes": 15 * step}


def _frame(env, obs, step):
    seen = zone_table(obs["rescue"]) * MAX_PEOPLE_PER_ZONE if obs else None
    return {"step": step, "trapped": env.trapped_people.copy(), "injured": env.injured_people.copy(),
            "food": env.food_need.copy(), "dead": env.dead_people.copy(), "road": env.road_access.copy(),
            "damage": env.damage_extent.copy(), "confidence": env.confidence.copy(),
            "hospital": env.hospital_capacity.copy(), "supply": float(env.supply_stock),
            "seen": None if seen is None else {"trapped": seen[:, TRAPPED], "injured": seen[:, INJURED],
                                               "food": seen[:, FOOD]},
            "actions": None, "reward": None}


def compare_policies(fused_array, noise, seed, random_runs=10):
    rows = []
    for name, loader in available_policies().items():
        pol = loader()
        runs = random_runs if pol is random_policy else 1
        res = [simulate(pol, fused_array, noise, seed + k)[1] for k in range(runs)]
        rows.append({"Decision rule": name + (f" (avg of {runs})" if runs > 1 else ""),
                     "Team return": round(np.mean([r["return"] for r in res]), 1),
                     "Deaths": round(np.mean([r["deaths"] for r in res]), 1),
                     "Still trapped": round(np.mean([r["still_trapped"] for r in res]), 1),
                     "Still injured": round(np.mean([r["still_injured"] for r in res]), 1)})
    return pd.DataFrame(rows)


# ---------------- tables for the dashboard ----------------
def series(frames, key, names):
    return pd.DataFrame([f[key] for f in frames], columns=names,
                        index=[f"{15 * f['step']} min" for f in frames])


def situation_table(frame, names, use_seen=False):
    src = frame["seen"] if use_seen else {"trapped": frame["trapped"], "injured": frame["injured"], "food": frame["food"]}
    return pd.DataFrame({"Sector": names, "Trapped": src["trapped"].round(0).astype(int),
                         "Injured": src["injured"].round(0).astype(int),
                         "Food/water need": src["food"].round(0).astype(int),
                         "Road": [ROAD_WORDS[float(r)] for r in frame["road"]],
                         "Damage": [f"{d * 100:.0f}%" for d in frame["damage"]]})


def _why(agent, z, f):
    t, i, fd = f["trapped"][z], f["injured"][z], f["food"][z]
    road, dmg = float(f["road"][z]), f["damage"][z]
    road_txt = ROAD_WORDS[road]
    if agent == "rescue":
        extra = f", {i:.0f} injured with no ambulance access" if road == 0 else ""
        return f"{t:.0f} trapped{extra}; road {road_txt}; damage {dmg * 100:.0f}%"
    if agent == "medical":
        return f"{i:.0f} injured waiting; road {road_txt}" + (" (ambulance can't enter)" if road == 0 else "")
    return f"{fd:.0f} people need food/water; road {road_txt}" + (" (air-drop, slower)" if road == 0 else "")


def decisions_table(frame, names):
    rows = []
    if not frame["actions"]:
        return pd.DataFrame(rows)
    for agent, zs in frame["actions"].items():
        for n, z in enumerate(zs, 1):
            rows.append({"Unit": f"{UNIT_LABELS[agent]} {n}",
                         "Goes to": "stays idle" if z == IDLE_ACTION else names[z],
                         "Why (what it was facing)": "nothing useful left to do" if z == IDLE_ACTION
                         else _why(agent, z, frame)})
    return pd.DataFrame(rows)


def timeline_table(frames, names):
    rows = {}
    for f in frames[:-1]:
        for agent, zs in f["actions"].items():
            for n, z in enumerate(zs, 1):
                rows.setdefault(f"{UNIT_LABELS[agent]} {n}", []).append("idle" if z == IDLE_ACTION else names[z])
    return pd.DataFrame(rows, index=[f"{15 * f['step']} min" for f in frames[:-1]]).T


def credibility_factor_table(cred):
    rows = []
    for k, v in cred["factors"].items():
        rows.append({"Factor": k.replace("_", " "), "Score (0-1)": "not used" if v is None else f"{v:.2f}",
                     "Weight": f"{WEIGHTS[k] * 100:.0f}%"})
    return pd.DataFrame(rows)


def vision_accuracy_text():
    """The partner's measured vision results, shown in the dashboard (read from his report files)."""
    out = {}
    for key, rel in (("photos", "results_and_weights/zone_results/photo_report.txt"),
                     ("segmentation", "results_and_weights/segformer_floodnet/vision_test_report.txt")):
        path = os.path.join(ROOT, rel)
        out[key] = open(path, encoding="utf-8", errors="replace").read() if os.path.exists(path) else None
    return out


def export_json(situation, photo_results, policy_name, noise, seed):
    """The whole result as JSON in the partner's pipeline_api format (his to_json_safe). The allocation in it is run by
    his allocate(): trained agents if that policy is selected, otherwise his greedy rule."""
    import json
    model_path = None
    if policy_name.startswith("Trained agents"):
        model_path = zb.default_model_path(policy_name.split("(")[1].rstrip(")"))
    allocation = allocate(situation["fused"], model_path=model_path, perception_noise=noise, seed=seed, verbose=False)
    result = {"photos": photo_results or [], "fused": situation["fused"], "allocation": allocation,
              "warnings": situation["warnings"]}
    return json.dumps(to_json_safe(result), indent=2)
