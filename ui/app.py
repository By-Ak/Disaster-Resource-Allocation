import json
import os
import sys
import tempfile
from datetime import datetime, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np                      # noqa: E402
import pandas as pd                     # noqa: E402
import streamlit as st                  # noqa: E402

import runner as R                      # noqa: E402
import zone_bridge as zb                # noqa: E402
from analyzer import DEFAULT_MODEL_DIR, DisasterAnalyzer   # noqa: E402
from fake_news import generate          # noqa: E402

st.set_page_config(page_title="Disaster Response Dashboard", layout="wide")
LEVEL_COLOR = {"high": "green", "medium": "orange", "low": "red"}
ZONE_COLORS = ["#cfe8ff", "#ffe3b8", "#d6f2d0", "#f3d1f0"]


@st.cache_resource
def get_analyzer():
    return DisasterAnalyzer()


@st.cache_resource
def get_vision():
    """-> (vision model or None, error text or None). Needs torch + transformers."""
    try:
        return R.load_vision(), None
    except Exception as e:
        return None, f"{type(e).__name__}: {e}"


@st.cache_data(show_spinner="Analysing photo...")
def analyse_cached(name, data):
    vision, err = get_vision()
    if vision is None:
        raise RuntimeError(err)
    with tempfile.NamedTemporaryFile(suffix=os.path.splitext(name)[1] or ".jpg", delete=False) as f:
        f.write(data)
        path = f.name
    try:
        return R.analyse_photo(vision, path, name)
    finally:
        os.unlink(path)


@st.cache_data(show_spinner=False)
def cached_simulation(array_json, policy_name, noise, seed):
    return R.simulate(R.available_policies()[policy_name](), json.loads(array_json), noise, seed)


@st.cache_data(show_spinner=False)
def cached_comparison(array_json, noise, seed):
    return R.compare_policies(json.loads(array_json), noise, seed)


def num(v):
    return "-" if v is None else f"{v:,}"


def legend_html():
    chips = []
    for name, (r, g, b) in zip(R.CLASS_NAMES, R.PALETTE.tolist()):
        fg = "#000" if 0.299 * r + 0.587 * g + 0.114 * b > 140 else "#fff"
        chips.append(f"<span style='background:rgb({r},{g},{b});color:{fg};padding:2px 8px;border-radius:4px;"
                     f"margin-right:4px;font-size:0.8em'>{name}</span>")
    return " ".join(chips)


# ======================= sidebar, part 1: reports =======================
if "posts" not in st.session_state:
    st.session_state.posts, st.session_state.extra = generate(4), []

with st.sidebar:
    st.title("Controls")
    st.subheader("1. Text reports")
    count = st.slider("Fake reports per batch", 3, 5, 4)
    seed_text = st.text_input("Seed for reports (blank = random)", "")
    if st.button("Generate new fake reports"):
        seed = int(seed_text) if seed_text.strip().isdigit() else None
        st.session_state.posts, st.session_state.extra = generate(count, seed), []
    with st.form("own_report", clear_on_submit=True):
        st.caption("Or add your own report")
        own_text = st.text_area("Text", placeholder="Flood in Patna, 20 dead, 100 stranded. Roads blocked. Need boats.")
        own_type = st.selectbox("Source type", list(R.PLATFORM_LABEL), index=1, format_func=R.PLATFORM_LABEL.get)
        if st.form_submit_button("Add report") and own_text.strip():
            st.session_state.extra.append({"text": own_text.strip(), "source_name": "you (manual)",
                                           "source_type": own_type, "timestamp": datetime.now(timezone.utc),
                                           "link": None, "has_link": False})

# ======================= pipeline, part 1: text =======================
posts = st.session_state.posts + st.session_state.extra
records = R.analyze_posts(posts, get_analyzer())
events = R.make_events(records)
chosen, skipped = zb.select_zone_events(events) if events else ([], [])
names = zb.sector_labels()                       # ["Sector 1", ..., "Sector 8"]
places = zb.place_names(chosen)                  # information only: where each sector's text came from

# ======================= sidebar, part 2: photos and allocation =======================
vision, vision_err = get_vision()
with st.sidebar:
    st.subheader("2. Aerial photos (vision)")
    use_demo = st.checkbox("Use the demo photo list (pipeline/demo_data/photo_list.csv)", True,
                           help="The partner's list: 2 real flood photos, both assigned to Sector 3. "
                                "Change the sector of each photo below.")
    more_demo = st.checkbox("Add 2 more demo photos (a lake, dry farmland)", False,
                            help="Cropped from the repo's sample_predictions.png; assigned to Sectors 1 and 2.")
    uploads = st.file_uploader("Or upload aerial / drone photos", type=["jpg", "jpeg", "png"],
                               accept_multiple_files=True)
    if vision is None:
        st.warning("Vision model not available - photos are ignored. Install torch and transformers "
                   "(see README).")
    items = []                                    # (label, bytes, default sector number)
    if vision is not None:
        if use_demo:
            items += [(os.path.basename(p), open(p, "rb").read(), zb.sector_number(sec) or 1) for p, sec in zb.demo_photos()]
        if more_demo:
            items += [(os.path.basename(p), open(p, "rb").read(), zb.sector_number(sec) or 1) for p, sec in zb.extra_demo_photos()]
        items += [(u.name, u.getvalue(), 1 + i % zb.NUM_SECTORS) for i, u in enumerate(uploads or [])]
    photo_sector = {}
    if items:
        with st.expander("Which sector is each photo from?", expanded=True):
            for label, data, default in items:
                photo_sector[label] = st.selectbox(label, names, index=default - 1, key=f"sector_{label}")

    st.subheader("3. Allocation")
    policy_options = list(R.available_policies())
    policy_name = st.selectbox("Decision rule", policy_options)
    noise = st.slider("Perception noise", 0.0, 0.6, 0.0, 0.05,
                      help="Higher = agents see noisier numbers. The vision model's measured damage-extent "
                           "error spread is about 0.13.")
    sim_seed = st.number_input("Simulation seed", 0, 99999, 0,
                               help="Only changes how the simulated world evolves after the first allocation.")
    st.divider()
    st.caption("Classifier: " + ("trained model loaded" if os.path.isdir(DEFAULT_MODEL_DIR)
                                 else "not trained - using rules + spaCy only"))
    st.caption("Vision: " + ("SegFormer loaded" if vision is not None else "not available"))
    st.caption("Text reports are fabricated for testing unless you add your own.")

# ======================= pipeline, part 2: photos, fusion, allocation =======================
photo_results, photo_errors = [], []
for label, data, _ in items:
    try:
        photo_results.append({**analyse_cached(label, data), "sector": photo_sector[label].split()[-1]})
    except Exception as e:
        photo_errors.append(f"{label}: {e}")

situation = R.fuse_situation(events, photo_results or None) if (chosen or photo_results) else None
fused = situation["fused"] if situation else None

frames = summary = array_json = None
if fused is not None:
    array_json = json.dumps(fused["array"].tolist())
    try:
        frames, summary = cached_simulation(array_json, policy_name, float(noise), int(sim_seed))
    except Exception as e:
        st.error(f"Could not run '{policy_name}': {e}")

st.title("Disaster Response Dashboard")
st.caption("Reports + photos -> extraction / vision -> credibility -> fusion -> zones -> resource allocation")
for msg in photo_errors:
    st.warning("Photo problem - " + msg)
for msg in (situation["warnings"] if situation else []):
    st.warning(msg)

k = st.columns(7)
k[0].metric("Reports received", len(records))
k[1].metric("Disaster-related", sum(r["is_disaster"] for r in records))
k[2].metric("Events (places)", len(events))
k[3].metric("Sectors with reports", len(chosen))
k[4].metric("Photos analysed", len(photo_results))
k[5].metric("People trapped + injured",
            int(fused["array"][:, 0].sum() + fused["array"][:, 1].sum()) if fused is not None else 0)
k[6].metric("Deaths in simulation", int(summary["deaths"]) if summary else "-")

tab_news, tab_events, tab_photos, tab_fusion, tab_alloc, tab_how = st.tabs(
    ["News received", "Events & map", "Photos (vision)", "Fusion: sectors for the simulator",
     "Allocation", "How it works"])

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
        sector_of = R.sector_of_event(events, chosen)
        rows = [{"Place": e["location"], "Becomes": sector_of[e["location"]], "Type": ", ".join(e.get("disaster_types", [])).replace("_", " "),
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

# ======================= photos / vision =======================
with tab_photos:
    st.markdown("Each aerial photo is segmented by the vision model (SegFormer trained on FloodNet). From the "
                "segmentation come **damage extent** (share of the photo that is water, flooded building or flooded "
                "road), **road access** (open / partly blocked / blocked), and a **confidence**. These numbers "
                "replace the estimates the text alone would give for that sector.")
    if vision is None:
        st.error("The vision model could not be loaded: " + str(vision_err))
        st.caption("Install the vision packages: `pip install torch transformers` (see README).")
    elif not photo_results:
        st.info("No photos selected. Tick 'Use the demo photo list' or upload aerial photos in the sidebar.")
    for r in photo_results:
        n = r["numbers"]
        with st.container(border=True):
            st.markdown(f"**{r['photo_path']}** → **Sector {r['sector']}**")
            c1, c2, c3 = st.columns([2, 2, 1.4])
            c1.image(r["image"], caption="Photo (as the model sees it)")
            c2.image(R.overlay(r["image"], r["predicted_map"]), caption="Model's segmentation (coloured by class)")
            with c3:
                st.metric("Damage extent", f"{n['damage_extent'] * 100:.0f}%")
                st.metric("Flooded?", "yes" if n["flooded"] else "no", help="damage extent >= 20%")
                st.metric("Road access", R.ROAD_WORDS[float(n["road_access"])] if n["road_visible"] else "no road visible",
                          help="Not visible -> treated as open (not a measurement)." if not n["road_visible"] else None)
                st.metric("Model confidence", f"{n['confidence']:.2f}")
            st.markdown(legend_html(), unsafe_allow_html=True)
            with st.expander("What the model saw in this photo"):
                share = R.class_share(r["predicted_map"])
                st.bar_chart(share.set_index("Class")["Share of photo"])
                md = r.get("metadata") or {}
                st.caption(f"Photo metadata - GPS: {md.get('gps') or 'none'} · taken: {md.get('taken_at') or 'unknown'}. "
                           "The sector comes from the photo list / your assignment in the sidebar, not from GPS.")
    acc = R.vision_accuracy_text()
    with st.expander("How accurate is the vision model? (measured by your partner on held-out photos)"):
        if acc["photos"]:
            st.code(acc["photos"])
        if acc["segmentation"]:
            st.code(acc["segmentation"])
        st.caption("Limits: trained on FloodNet-style aerial/drone photos - ground-level photos give nonsense. "
                   "Only 40 test photos, 12 of them flooded.")

# ======================= fusion / zones =======================
with tab_fusion:
    if situation is None:
        st.info("No events or photos to turn into sectors.")
    else:
        st.markdown(f"The simulator has **{R.NUM_ZONES} zones** and **{zb.NUM_SECTORS} sectors**. "
                    "The highest-priority actionable events are assigned to Sectors 1-8 in order of priority. "
                    "Sectors 1-2 form Zone 1, Sectors 3-4 form Zone 2, Sectors 5-6 form Zone 3, "
                    "and Sectors 7-8 form Zone 4. The place associated with each sector is shown for context. "
                    "Fusion combines the **text numbers** and **photo numbers** within each zone:")
        st.dataframe(R.zones_table(situation), hide_index=True)
        for note in situation["notes"]:
            st.warning(note)
        F = R.fusion
        st.markdown(
            f"- **Counts** (trapped, injured, food need, deaths): from text; within a sector the largest value wins, "
            f"sectors of one zone are added, capped at {F.MAX_COUNT}.\n"
            f"- **Damage and road**: from photos (several photos of a sector are averaged). Without a photo, damage is "
            f"*estimated* from casualty counts and the road comes from the text (if it says anything), otherwise it is "
            f"assumed open. A sector with a photo but no text report has the photo's damage and no people counts.\n"
            f"- **Confidence**: text and photo confidence are averaged; with only one source it is multiplied by "
            f"{F.SINGLE_SOURCE_CONFIDENCE_FACTOR}; with none it is {F.NO_INFORMATION_CONFIDENCE}. "
            f"The allocator clips it to its trained range 0.5-1.\n"
            f"- **Severity** = urgency + {F.DEATH_URGENCY_BOOST} per reported death (max 1); the allocator turns it into "
            f"'steps already waited' (0-4).")
        if skipped:
            st.subheader("Events left out")
            st.dataframe(pd.DataFrame([{"Place": e["location"], "Confidence": e["confidence"], "Reason": why}
                                       for e, why in skipped]), hide_index=True)
        st.info("**Estimates, not extracted facts:** food/water need (no head-count in text: set to trapped + injured "
                "when food, water or shelter is requested), urgency (share of 100 people in need), and damage extent "
                "for sectors without a photo.")
        with st.expander("The raw table handed to the allocator (8 numbers × 4 zones)"):
            st.dataframe(R.raw_array_table(fused), hide_index=True)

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
        st.caption("Step 0 is the first allocation for the situation reported (the partner's allocator calls it step 1); later steps show how the agents "
                   "reallocate as the simulated world changes (new victims appear, people deteriorate).")

        try:
            st.download_button("Download the full result as JSON (partner's pipeline_api format)",
                               R.export_json(situation, photo_results, policy_name, float(noise), int(sim_seed)),
                               file_name="disaster_result.json", mime="application/json",
                               help="Photos, fused sectors, field order, the 8-number array, the allocation and warnings.")
        except Exception as e:
            st.caption(f"JSON export unavailable: {e}")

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
        g6.line_chart(pd.DataFrame({"reward": np.cumsum(rewards)},
                                   index=[f"{15 * (i + 1)} min" for i in range(len(rewards))]))

        st.subheader("Is the decision rule any good? Same situation, different rules")
        cmp_df = cached_comparison(array_json, float(noise), int(sim_seed))
        st.dataframe(cmp_df, hide_index=True)
        st.caption("Higher return and fewer deaths are better. Random is averaged over 10 runs.")

# ======================= how it works =======================
with tab_how:
    st.graphviz_chart("""
    digraph G { rankdir=LR; node [shape=box, style="rounded,filled", fillcolor="#eef3fb", fontname="Helvetica"];
      reports [label="Text reports\\n(news / social / official)"];
      extract [label="Extraction\\ncounts, supplies,\\nplace, roads"];
      cred [label="Credibility\\nscore 0-1"];
      events [label="Events\\none per place"];
      photos [label="Aerial photos"];
      vision [label="Vision (SegFormer)\\ndamage, road,\\nconfidence"];
      fusion [label="Fusion\\n4 zones x 8 numbers", fillcolor="#fdf0d5"];
      alloc [label="Allocation\\nrescue / medical /\\nlogistics units"];
      reports -> extract -> cred -> events -> fusion; photos -> vision -> fusion; fusion -> alloc; }
    """)
    st.markdown("""
**Extraction** pulls dead, injured, need-rescue and missing counts, supplies, place names, disaster type and road
status from each text (rules + spaCy, plus an optional trained classifier).

**Credibility** (0-1) combines source type, account quality, how specific the text is, the classifier's confidence
and — most importantly — whether *independent* sources report the same place. Weights are judgement calls.

**Events** merge reports about the same place. Figures come from medium/high-confidence reports only.

**Vision** measures each aerial photo: how much of it is flooded, whether roads are open, and how sure the model is.
Photos are assigned to a **sector** by the photo list (or by you in the sidebar), not read from GPS.

**Sectors and zones**: the system has 8 geographical sectors grouped into 4 simulator zones. Sectors 1-2 form Zone 1,
Sectors 3-4 form Zone 2, Sectors 5-6 form Zone 3, and Sectors 7-8 form Zone 4. Up to 8 highest-priority actionable
events are assigned to sectors in priority order (the Events tab shows which place became which sector).

**Fusion** (`fusion/fusion.py`) combines sector-level text and photo information into one row of 8 features per simulator
zone. Sector-level information is aggregated into its corresponding zone. Where a photo exists it supplies damage and
road access; otherwise damage may be estimated from casualty counts and road access comes from text when available.

**Allocation**: rescue teams, ambulances and supply trucks choose a zone (or idle) every 15 minutes for 3 hours.
Blocked roads stop ambulances and trucks (trucks air-drop at reduced speed); waiting makes trapped people more
likely to die.

**Limits:** text reports are fabricated and cleaner than real news; counts are rule-based; spaCy misses places in
ALL-CAPS text; the vision model only works on aerial photos and was tested on 40 photos; the demo photos are not from
the places in the fictional reports; accuracy on real news is untested.
""")
