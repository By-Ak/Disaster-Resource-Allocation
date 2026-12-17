"""
runner.py - the data layer behind the dashboard (no Streamlit code here).
  analyze_posts()   text reports -> extraction + credibility
  build_zones()     events -> the 4 simulator zones (and what was left out)
  simulate()        run the allocation simulator and record every step
  compare_policies  same scenario under different decision rules
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "allocation_rl"), os.path.join(ROOT, "extraction")]

import numpy as np                                                         # noqa: E402
import pandas as pd                                                        # noqa: E402

from baselines import (FOOD, INJURED, TRAPPED, greedy_policy,              # noqa: E402
                       greedy_single_zone_policy, random_policy, zone_table)
from credibility import WEIGHTS, CredibilityScorer                         # noqa: E402
from disaster_pz import (IDLE_ACTION, MAX_PEOPLE_PER_ZONE, NUM_ZONES,      # noqa: E402
                         UNITS_PER_AGENT, DisasterEnv)
from display import aggregate                                              # noqa: E402
from zone_bridge import events_to_zones, select_zone_events               # noqa: E402

UNIT_LABELS = {"rescue": "Rescue team", "medical": "Ambulance", "logistics": "Supply truck"}
ROAD_WORDS = {1.0: "open", 0.5: "partly blocked", 0.0: "BLOCKED"}
PLATFORM_LABEL = {"official": "Official agency", "news": "News outlet",
                  "social_verified": "Social (verified)", "social": "Social media"}

# approximate coordinates, only so events can be drawn on a map
COORDS = {"Guwahati": (26.14, 91.74), "Wayanad": (11.69, 76.13), "Chamoli": (30.40, 79.32),
          "Puri": (19.81, 85.83), "Patna": (25.59, 85.14), "Kullu": (31.96, 77.11),
          "Chennai": (13.08, 80.27), "Bhuj": (23.25, 69.67), "Siliguri": (26.72, 88.40),
          "Nashik": (19.99, 73.79), "Imphal": (24.82, 93.94), "Surat": (21.17, 72.83),
          "Mumbai": (19.08, 72.88), "Delhi": (28.61, 77.21), "Kolkata": (22.57, 88.36),
          "Hyderabad": (17.39, 78.49), "Pune": (18.52, 73.86), "Bengaluru": (12.97, 77.59)}

POLICIES = {"Greedy (spread across zones)": greedy_policy,
            "Greedy (one zone at a time)": greedy_single_zone_policy,
            "Random": random_policy}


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


# ---------------- zones ----------------
def build_zones(events):
    zones, names = events_to_zones(events)
    names = [n if not n.startswith("(no report") else f"(empty zone {i + 1})" for i, n in enumerate(names)]
    chosen, skipped = select_zone_events(events)
    return zones, names, chosen, skipped


def zones_table(zones, names, chosen):
    rows = []
    for i, n in enumerate(names):
        e = chosen[i] if i < len(chosen) else None
        rows.append({"Zone": n,
                     "Trapped": int(zones["trapped_people"][i]), "Injured": int(zones["injured_people"][i]),
                     "Dead (reported)": int(zones["dead_people"][i]),
                     "Food/water need (estimate)": int(zones["food_need"][i]),
                     "Road": ROAD_WORDS[float(zones["road_access"][i])],
                     "Confidence": round(float(zones["confidence"][i]), 2),
                     "Damage (estimate)": f"{zones['damage_extent'][i] * 100:.0f}%",
                     "Built from": f"{e['reports']} report(s), {e['independent_sources']} source(s)" if e else "-"})
    return pd.DataFrame(rows)


# ---------------- simulation ----------------
def load_policy(name, checkpoint=None):
    if name == "Trained agents (MAPPO checkpoint)":
        import show_allocation                          # needs torch
        return show_allocation.load_trained_policy(checkpoint)
    return POLICIES[name]


def _frame(env, obs, step):
    seen = zone_table(obs["rescue"]) * MAX_PEOPLE_PER_ZONE if obs else None
    return {"step": step, "trapped": env.trapped_people.copy(), "injured": env.injured_people.copy(),
            "food": env.food_need.copy(), "dead": env.dead_people.copy(), "road": env.road_access.copy(),
            "damage": env.damage_extent.copy(), "confidence": env.confidence.copy(),
            "hospital": env.hospital_capacity.copy(), "supply": float(env.supply_stock),
            "seen": None if seen is None else {"trapped": seen[:, TRAPPED], "injured": seen[:, INJURED],
                                               "food": seen[:, FOOD]},
            "actions": None, "reward": None}


def simulate(policy, zones, noise=0.0, seed=0):
    env = DisasterEnv(perception_noise=noise)
    obs, _ = env.reset(seed=seed, options={"zones": zones})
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


def compare_policies(zones, noise, seed, random_runs=10):
    rows = []
    for name, pol in POLICIES.items():
        runs = random_runs if pol is random_policy else 1
        res = [simulate(pol, zones, noise, seed + k)[1] for k in range(runs)]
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
    return pd.DataFrame({"Zone": names, "Trapped": src["trapped"].round(0).astype(int),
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
