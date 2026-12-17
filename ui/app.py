import json
import os
import sys
from datetime import datetime, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np                      # noqa: E402
import pandas as pd                     # noqa: E402
import streamlit as st                  # noqa: E402

import runner as R                      # noqa: E402
from analyzer import DEFAULT_MODEL_DIR, DisasterAnalyzer   # noqa: E402
from fake_news import generate          # noqa: E402

st.set_page_config(page_title="Disaster Response Dashboard", layout="wide")
LEVEL_COLOR = {"high": "green", "medium": "orange", "low": "red"}
ZONE_COLORS = ["#cfe8ff", "#ffe3b8", "#d6f2d0", "#f3d1f0"]


@st.cache_resource
def get_analyzer():
    return DisasterAnalyzer()


@st.cache_data(show_spinner=False)
def cached_simulation(zones_json, policy_name, noise, seed, checkpoint):
    zones = {k: np.array(v) for k, v in json.loads(zones_json).items()}
    return R.simulate(R.load_policy(policy_name, checkpoint), zones, noise, seed)


@st.cache_data(show_spinner=False)
def cached_comparison(zones_json, noise, seed):
    zones = {k: np.array(v) for k, v in json.loads(zones_json).items()}
    return R.compare_policies(zones, noise, seed)


def num(v):
    return "-" if v is None else f"{v:,}"


if "posts" not in st.session_state:
    st.session_state.posts, st.session_state.extra = generate(4), []

with st.sidebar:
    st.title("Controls")
    st.subheader("1. Reports")
    count = st.slider("Fake reports per batch", 3, 5, 4)
    seed_text = st.text_input("Seed for reports (blank = random)", "")
    if st.button("Generate new fake reports"):
        seed = int(seed_text) if seed_text.strip().isdigit() else None
        st.session_state.posts, st.session_state.extra = generate(count, seed), []
    with st.form("own_report", clear_on_submit=True):
        st.caption("Or add your own report")
        own_text = st.text_area("Text", placeholder="Flood in Patna, 20 dead, 100 stranded. Roads blocked. Need boats.")
        own_type = st.selectbox("Source type", list(R.PLATFORM_LABEL), index=1,
                                format_func=R.PLATFORM_LABEL.get)
        if st.form_submit_button("Add report") and own_text.strip():
            st.session_state.extra.append({"text": own_text.strip(), "source_name": "you (manual)",
                                           "source_type": own_type, "timestamp": datetime.now(timezone.utc),
                                           "link": None, "has_link": False})
    st.subheader("2. Allocation")
    policy_options = list(R.POLICIES) + ["Trained agents (MAPPO checkpoint)"]
    policy_name = st.selectbox("Decision rule", policy_options)
    checkpoint = st.text_input("Checkpoint file", "clean.pt") if policy_name.startswith("Trained") else None
    noise = st.slider("Perception noise", 0.0, 0.6, 0.0, 0.05,
                      help="Higher = agents see noisier numbers in low-confidence zones")
    sim_seed = st.number_input("Simulation seed", 0, 99999, 0)
    st.divider()
    st.caption("Classifier: " + ("trained model loaded" if os.path.isdir(DEFAULT_MODEL_DIR)
                                 else "not trained - using rules + spaCy only"))
    st.caption("All reports are fabricated for testing unless you add your own.")

# ======================= pipeline =======================
posts = st.session_state.posts + st.session_state.extra
records = R.analyze_posts(posts, get_analyzer())
events = R.make_events(records)
zones, names, chosen, skipped = R.build_zones(events) if events else (None, None, [], [])

st.title("Disaster Response Dashboard")
st.caption("Reports -> extraction -> credibility -> events per place -> zones -> resource allocation")

frames = summary = None
if zones is not None:
    zones_json = json.dumps({k: v.tolist() for k, v in zones.items()})
    try:
        frames, summary = cached_simulation(zones_json, policy_name, float(noise), int(sim_seed), checkpoint)
    except Exception as e:                                   # e.g. missing checkpoint or torch
        st.error(f"Could not run '{policy_name}': {e}")

k = st.columns(6)
k[0].metric("Reports received", len(records))
k[1].metric("Disaster-related", sum(r["is_disaster"] for r in records))
k[2].metric("Events (places)", len(events))
k[3].metric("Zones in simulator", len(chosen))
k[4].metric("People trapped + injured", int(zones["trapped_people"].sum() + zones["injured_people"].sum()) if zones else 0)
k[5].metric("Deaths in simulation", int(summary["deaths"]) if summary else "-")

tab_news, tab_events, tab_zones, tab_alloc, tab_how = st.tabs(
    ["News received", "Events & map", "Zones for the simulator", "Allocation", "How it works"])

# ======================= news =======================
with tab_news:
    f1, f2 = st.columns([2, 1])
    levels = f1.multiselect("Credibility level", ["high", "medium", "low"], ["high", "medium", "low"])
    show_ignored = f2.checkbox("Show reports not classified as disaster-related", True)
    for r in sorted(records, key=lambda r: r["published"], reverse=True):
        c = r["credibility"]
        if (r["is_disaster"] and c["level"] not in levels) or (not r["is_disaster"] and not show_ignored):
            continue
        with st.container(border=True):
            head = st.columns([4, 1])
            head[0].markdown(f"**{r['source']}** · {R.PLATFORM_LABEL.get(r['platform'], r['platform'])} · "
                             f"{r['published'][11:16]} UTC")
            if r["is_disaster"]:
                head[1].markdown(f":{LEVEL_COLOR[c['level']]}[**{c['level'].upper()} {c['credibility']:.2f}**]")
            else:
                head[1].markdown(":gray[**IGNORED**]")
            st.markdown(f"> {r['text']}")
            if not r["is_disaster"]:
                st.caption("No casualty or rescue numbers and the classifier did not flag it as a disaster.")
                continue
            m = st.columns(4)
            m[0].metric("Dead", num(r["dead"]))
            m[1].metric("Injured", num(r["injured"]))
            m[2].metric("Need rescue", num(r["need_rescue"]))
            m[3].metric("Missing", num(r["missing"]))
            bits = [f"**Place:** {', '.join(r['locations']) or 'not found'}",
                    f"**Type:** {', '.join(t.replace('_', ' ') for t in r['disaster_types']) or 'unknown'}",
                    f"**Roads:** {r['road_status'] or 'not mentioned'}",
                    f"**Needs:** {', '.join(s.replace('_', ' ') for s in r['supplies_needed']) or 'none stated'}"]
            st.markdown("  ·  ".join(bits))
            with st.expander("Why this credibility score"):
                st.dataframe(R.credibility_factor_table(c), hide_index=True)
                for flag in c["flags"]:
                    st.write("- " + flag)
                if r["scores"]:
                    st.caption("Classifier probabilities: " + ", ".join(
                        f"{k} {v:.2f}" for k, v in sorted(r["scores"].items(), key=lambda kv: -kv[1])[:6]))

# ======================= events & map =======================
with tab_events:
    if not events:
        st.info("No disaster events extracted yet.")
    else:
        st.markdown("Reports about the same place are merged. Figures use the **highest** number from "
                    "medium/high-confidence reports (never summed, never from low-confidence posts).")
        rows = [{"Place": e["location"], "Type": ", ".join(e.get("disaster_types", [])).replace("_", " "),
                 "Dead": e.get("dead"), "Injured": e.get("injured"), "Need rescue": e.get("need_rescue"),
                 "Missing": e.get("missing"), "Roads": e.get("road_status"),
                 "Supplies": ", ".join(e.get("supplies_needed", [])).replace("_", " "),
                 "Confidence": e["confidence"], "Level": e["level"], "Reports": e["reports"],
                 "Sources": e["independent_sources"],
                 "Low-confidence ignored": e.get("low_confidence_reports_ignored", 0)} for e in events]
        st.dataframe(pd.DataFrame(rows), hide_index=True)
        mp = R.event_map_frame(events)
        if len(mp):
            st.subheader("Map (circle size = people affected, colour = confidence)")
            st.map(mp, latitude="lat", longitude="lon", size="size", color="color")
            st.caption("Green = high, amber = medium, red = low confidence. Coordinates are approximate.")
        else:
            st.caption("No map: none of these places are in the built-in coordinate list.")

# ======================= zones =======================
with tab_zones:
    if zones is None:
        st.info("No events to turn into zones.")
    else:
        st.markdown(f"The simulator has **{R.NUM_ZONES} zones**, so the highest-priority events "
                    "(confidence × people affected) become zones.")
        st.dataframe(R.zones_table(zones, names, chosen), hide_index=True)
        if skipped:
            st.subheader("Events left out")
            st.dataframe(pd.DataFrame([{"Place": e["location"], "Confidence": e["confidence"], "Reason": why}
                                       for e, why in skipped]), hide_index=True)
        st.warning("**Estimates, not extracted facts:** food/water need (the text gives no head-count, so it is "
                   "set to trapped + injured when food, water or shelter is requested) and damage extent "
                   "(normally from an image model; here guessed from casualty counts). Roads not mentioned "
                   "are assumed open.")

# ======================= allocation =======================
with tab_alloc:
    if frames is None:
        st.info("Nothing to allocate yet.")
    else:
        s = summary
        a = st.columns(5)
        a[0].metric("Team return", f"{s['return']:.0f}")
        a[1].metric("Deaths", f"{s['deaths']:.0f}")
        a[2].metric("Still trapped at end", f"{s['still_trapped']:.0f}")
        a[3].metric("Still injured at end", f"{s['still_injured']:.0f}")
        a[4].metric("Time simulated", f"{s['minutes']} min")

        st.subheader("Step by step")
        step = st.slider("Time step (each step = 15 minutes)", 0, len(frames) - 1, 0, format="step %d")
        fr = frames[step]
        c1, c2 = st.columns(2)
        with c1:
            st.markdown(f"**True situation at minute {15 * step}**")
            st.dataframe(R.situation_table(fr, names), hide_index=True)
        with c2:
            if fr["seen"] is not None:
                st.markdown("**What the agents saw** " + ("(exact)" if noise == 0 else f"(noise {noise})"))
                st.dataframe(R.situation_table(fr, names, use_seen=True), hide_index=True)
        h = st.columns(4)
        h[0].metric("Hospital 1 space", f"{fr['hospital'][0] * 100:.0f}%")
        h[1].metric("Hospital 2 space", f"{fr['hospital'][1] * 100:.0f}%")
        h[2].metric("Supply stock", f"{fr['supply']:.0f}")
        h[3].metric("Reward this step", "-" if fr["reward"] is None else f"{fr['reward']:+.1f}")
        if fr["actions"]:
            st.markdown("**Decisions at this step**")
            st.dataframe(R.decisions_table(fr, names), hide_index=True)
        else:
            st.caption("Final state - the episode is over.")

        st.subheader("Where every unit goes, over time")
        tl = R.timeline_table(frames, names)
        colors = dict(zip(names, ZONE_COLORS))

        def paint(v):
            return f"background-color: {colors.get(v, '#eeeeee')}; color: #222"
        styled = tl.style.map(paint) if hasattr(tl.style, "map") else tl.style.applymap(paint)
        st.dataframe(styled)

        st.subheader("How the situation changes")
        g1, g2 = st.columns(2)
        g1.markdown("Trapped people per zone");  g1.line_chart(R.series(frames, "trapped", names))
        g2.markdown("Injured people per zone");  g2.line_chart(R.series(frames, "injured", names))
        g3, g4 = st.columns(2)
        g3.markdown("Food/water need per zone"); g3.line_chart(R.series(frames, "food", names))
        g4.markdown("Deaths so far per zone");   g4.line_chart(R.series(frames, "dead", names))
        g5, g6 = st.columns(2)
        g5.markdown("Hospital space left")
        g5.line_chart(pd.DataFrame([f["hospital"] for f in frames], columns=["Hospital 1", "Hospital 2"],
                                   index=[f"{15 * f['step']} min" for f in frames]))
        g6.markdown("Cumulative team reward")
        rewards = [f["reward"] for f in frames[:-1]]
        g6.line_chart(pd.DataFrame({"reward": np.cumsum(rewards)}, index=[f"{15 * (i + 1)} min" for i in range(len(rewards))]))

        st.subheader("Is the decision rule any good? Same scenario, different rules")
        cmp_df = cached_comparison(zones_json, float(noise), int(sim_seed))
        st.dataframe(cmp_df, hide_index=True)
        st.caption("Higher return and fewer deaths are better. Random is averaged over 10 runs. "
                   "Trained agents can be compared by selecting them in the sidebar.")

# ======================= how it works =======================
with tab_how:
    st.graphviz_chart("""
    digraph G { rankdir=LR; node [shape=box, style="rounded,filled", fillcolor="#eef3fb", fontname="Helvetica"];
      reports [label="Reports\\n(news / social / official)"];
      extract [label="Extraction\\ncounts, supplies,\\nplace, roads"];
      cred [label="Credibility\\nscore 0-1"];
      events [label="Events\\none per place"];
      zones [label="4 zones\\nfor the simulator"];
      alloc [label="Allocation\\nrescue / medical /\\nlogistics units"];
      reports -> extract -> cred -> events -> zones -> alloc; }
    """)
    st.markdown("""
**Extraction** pulls dead, injured, need-rescue and missing counts, supplies, place names, disaster type and road
status from each text (rules + spaCy, plus an optional trained classifier).

**Credibility** (0-1) combines source type, account quality, how specific the text is, the classifier's confidence
and — most importantly — whether *independent* sources report the same place. Rumour wording, shouting and
copy-pasted text lower it. The weights are judgement calls, not learned.

**Events** merge reports about the same place. Figures come from medium/high-confidence reports only.

**Zones**: the simulator handles 4 zones. Trapped, injured, road access and confidence come straight from the text;
food need and damage extent are estimates (see the Zones tab).

**Allocation**: rescue teams, ambulances and supply trucks choose a zone (or idle) every 15 minutes for 3 hours.
Blocked roads stop ambulances and trucks (trucks air-drop at reduced speed); waiting makes trapped people more
likely to die. Compare decision rules at the bottom of the Allocation tab.

**Limits:** demo reports are fabricated and cleaner than real news; counts are rule-based; spaCy misses places in
ALL-CAPS text; accuracy on real news is untested.
""")
