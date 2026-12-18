# Disaster-Resource-Allocation
Disaster Resource Allocation

Text reports and aerial photos go in; a dispatch plan for rescue teams, ambulances and supply trucks comes out.
The four zones the simulator works with are labelled **Sector 1 - Sector 4** everywhere.

```
text reports -> extraction -> credibility -> events per place ┐
                                                              ├-> fusion (Sector 1-4 x 8 numbers) -> allocation -> plan
aerial photos -> vision (SegFormer): damage, road, confidence ┘
```

## Folders
| Path | What it is |
|---|---|
| `extraction/` | Text part: `analyzer.py` (counts, supplies, locations, road status), `credibility.py` (0-1 confidence), `display.py` (events per place), `fake_news.py` (fabricated test reports), `train.py` (optional classifier), `collect.py` (extraction-only demo) |
| `image_processing/` | Vision part: `vision_zones.py`, `vision_perception.py` (photo -> damage extent, road access, confidence) |
| `fusion/` | `fusion.py` (text + photo numbers -> sectors/zones x 8 numbers), `result_log.py` (CSV logs) |
| `allocation_rl/` | Simulator, baselines, MAPPO agents, `allocator_interface.py` (fused state -> allocation) |
| `pipeline/` | Partner's pipeline: `run_pipeline.py`, `pipeline_api.py` (interface for a UI), `demo_data/` (`photo_list.csv` + demo photos) |
| `results_and_weights/` | Trained weights (`allocator/`, `segformer_floodnet/`) and the measured results |
| `zone_bridge.py` | Glue: extracted events (+ photo results) -> `fusion.fuse()` |
| `run_pipeline.py` | Runs everything end to end in the terminal (text + photos) |
| `ui/` | Streamlit dashboard |
| `results/`, `logs/` | Output of `run_pipeline.py` (git-ignored) |

## Setup
```
pip install -r requirements.txt            # pinned packages (torch, transformers, numpy ...)
pip install -r extraction/requirements.txt # adds spaCy
pip install -r ui/requirements.txt         # adds Streamlit
python -m spacy download en_core_web_sm
```

## Run
```
python run_pipeline.py                  # 3-5 fabricated reports + the demo photo list, trained agents
python run_pipeline.py --photos none    # text only
python run_pipeline.py --photos my.csv  # photo list CSV with columns photo,sector (sector 1-4; paths relative to the CSV)
python run_pipeline.py --photos demo-more   # demo photos + 2 extra (lake, dry farmland)
python run_pipeline.py --seed 7         # repeatable fake reports
python run_pipeline.py --model greedy   # simple greedy rule instead of the trained agents
python run_pipeline.py --noise 0.13     # perception noise (~ the vision model's measured error spread)

streamlit run ui/app.py                 # dashboard
```
If torch or the vision model cannot be loaded, photos are skipped; if the agent file or torch is missing the greedy
rule is used. Both are reported on screen.

## Dashboard tabs
**News received** (each report, extracted details, why that credibility score) · **Events & map** (also shows which
sector each place became) · **Photos (vision)** (photo, segmentation overlay, damage / road / confidence, measured
accuracy) · **Fusion** (what is sent to the allocator and where each number came from) · **Allocation** (step slider,
what the agents saw, decisions with reasons, unit timeline, charts, comparison of decision rules, JSON download in the
`pipeline_api` format) · **How it works**. Reports can be regenerated or typed in, and photos assigned to a sector, from
the sidebar.

## Sectors, text and photos (`zone_bridge.py`)
`fusion.py` identifies a zone by its sector labels (a zone may hold several sectors). Here every zone holds exactly
one, so Zone 1 = Sector 1 ... Zone 4 = Sector 4. The 4 highest-priority events (confidence x people affected) become
Sector 1-4 in order of priority; events with no usable place or no actionable need are left out. The place name is kept
only as information (Events and Fusion tabs). A photo joins the text of its sector (photo list: sector `3` = Sector 3);
a sector with a photo but no text has the photo's damage and no people counts.

| Number | Source |
|---|---|
| trapped, injured, deaths | text |
| food/water need | **estimate** (text has no head-count): trapped + injured if food/water/shelter is requested, else 5 |
| urgency | **estimate**: share of 100 people needing rescue or medical help (fusion adds +0.1 per death) |
| damage extent | photo; **estimated from casualty counts** for sectors without a photo |
| road access | photo if a road is visible; text ("roads blocked") otherwise; both -> the worse of the two; neither -> assumed open |
| confidence | text credibility averaged with photo confidence (fusion's rules) |

To give each zone two sectors (as `fusion.py`'s default does) change `SECTORS` in `zone_bridge.py`.

## Known limitations
- Text reports are fabricated; the demo photos are real flood photos but not from the places in the fictional reports.
- Counts are rule-based; vague phrases ("hundreds dead") return nothing; spaCy's small model misses places in ALL-CAPS text.
- The vision model only works on aerial/drone photos and was tested on 40 photos (see the dashboard's Photos tab).
- Credibility weights are judgement calls, not learned.
