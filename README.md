# Disaster Resource Allocation

A disaster-response decision-support prototype. It takes disaster-related text reports and aerial photographs, combines the extracted information into a structured situation state, and uses multi-agent reinforcement learning (MARL) to simulate the allocation of rescue teams, ambulances, and supply vehicles.

```text
Text reports -> extraction and credibility assessment --+
                                                        +-> Fusion -> MAPPO / greedy allocation -> dispatch plan
Aerial photos -> SegFormer vision ----------------------+
```

The main terminal workflow and Streamlit dashboard use **eight geographical sectors grouped into four simulator zones**. The allocator still receives a **4 x 8 state array**: four zones, each represented by eight features.

## Sector-to-zone mapping

| Simulator zone | Geographical sectors |
|---|---|
| Zone 1 | Sector 1 and Sector 2 |
| Zone 2 | Sector 3 and Sector 4 |
| Zone 3 | Sector 5 and Sector 6 |
| Zone 4 | Sector 7 and Sector 8 |

The root pipeline selects up to eight actionable text events, ranks them by confidence and reported rescue/injury need, and assigns them to Sectors 1–8 in priority order. Photos are assigned to sectors through the photo CSV or dashboard. Text and photo information from each pair of sectors is combined into its simulator zone. A sector may have multiple photos or no photo/report.

This changes the geographical grouping only; it does not create eight RL zones or change the allocator's input dimensions.

## How it works

1. **Text processing:** disaster reports are analysed for locations, rescue/injury/death counts, supply needs, and road status. A credibility score is assigned to each usable report, and events are grouped by place.
2. **Image processing:** the trained SegFormer model analyses aerial/drone photographs and provides segmentation-derived information such as damage extent, road access, and confidence.
3. **Fusion:** text and photo information are combined by sector and then aggregated into the four simulator zones. When a zone has no photo, the root bridge can estimate damage from casualty counts. Food/supply need is also an estimate because reports do not provide a consistent head-count for it.
4. **Allocation:** trained MAPPO agents or the greedy baseline allocate the available response units across the four zones in the simulator.

### NLP and report understanding

The NLP stage is implemented in `extraction/` and turns unstructured disaster reports into structured records for fusion. It combines rule-based extraction, spaCy location recognition, an optional transformer classifier, and a separate credibility assessment.

- **Information extraction:** `analyzer.py` extracts casualty/rescue/missing-person counts, supply requests, disaster types, road status, and locations. Number and keyword patterns are rule-based; locations are recognized with spaCy's `en_core_web_sm` model.
- **Optional DistilBERT classifier:** a multi-label disaster-message classifier that supplements the rule-based results. Its labels include disaster relevance, requests, rescue/medical needs, missing people, supply categories, and disaster types. It works as follows:
  1. `distilbert-base-uncased` is downloaded from Hugging Face.
  2. `extraction/train.py` fine-tunes it on a Hugging Face dataset.
  3. The fine-tuned model is saved locally in `extraction/disaster_model/`.
  4. `analyzer.py` (`DisasterAnalyzer`) loads the saved model if it is available.
  5. Without the fine-tuned model, rule-based extraction and spaCy NER still work.
- **Credibility assessment:** `credibility.py` scores reports using source trust, account/content signals, optional model relevance, and corroboration from other reports. It also flags duplicated or uncorroborated reports. The weights are hand-designed heuristics, not a separately trained fake-news detector.
- **Event aggregation:** `display.py` groups reports by place, combines their extracted details, and prioritizes events using credibility. Counts are taken from trusted reports where possible to reduce the effect of low-credibility reports.

The text pipeline is therefore a hybrid NLP approach: rule-based extraction and spaCy NER are part of the default path, while DistilBERT is an optional enhancement that must be trained and saved before it can be loaded.

### Features passed to the allocator

The eight values are supplied in this order:

| Feature | Description |
|---|---|
| `trapped` | Reported people needing rescue |
| `injured` | Reported injured people |
| `food_need` | Estimated food/water/supply need |
| `road_access` | Road status: 0 blocked, 0.5 partly blocked, 1 open |
| `severity` | Estimated urgency, including the fusion death adjustment |
| `confidence` | Combined confidence from available text and photo sources |
| `waiting` | Waiting feature maintained/used by the simulator |
| `damage_extent` | Photo-derived damage value or bridge estimate when no photo is available |

## Main project components

- `run_pipeline.py` and `zone_bridge.py`: main end-to-end terminal workflow and the connection between extracted events, photo results, and fusion.
- `fusion/fusion.py`: shared sector-to-zone aggregation and construction of the 4 x 8 fused state.
- `allocation_rl/`: disaster simulator, MAPPO agents, greedy baseline, and allocation interface.
- `image_processing/`: SegFormer inference and photo-derived measurements.
- `extraction/`: report analysis, credibility scoring, and event aggregation.
- `ui/`: Streamlit dashboard for viewing reports, photos, fusion, and allocation results.
- `results_and_weights/`: trained allocator checkpoints, SegFormer weights, and evaluation artifacts.

The repository also contains a separate `pipeline/` integration/API workflow. It is retained independently; the root `run_pipeline.py` is the main command shown below.

## Model weights

The included trained models are:

- **MAPPO allocator:** `results_and_weights/allocator/noisy.pt`, `clean.pt`, and `mappo_checkpoint.pt`.
- **SegFormer vision model:** `results_and_weights/segformer_floodnet/`, including `model.safetensors`, `config.json`, and `image_settings.json`.

The included SegFormer test report records 40 test images, a test mean IoU of 0.518, and pixel accuracy of 0.834. These are results on the recorded test set, not a guarantee of performance on new imagery.

## Installation

Run commands from the repository root. Create and activate a virtual environment if desired, then install the dependencies:

```bash
pip install -r requirements.txt
pip install -r extraction/requirements.txt
pip install -r ui/requirements.txt
python -m spacy download en_core_web_sm
```

## Train the text classifier (optional)

The fine-tuned DistilBERT model is not included in the repository. To create it, run:

```bash
python extraction/train.py
```

The base model and dataset are downloaded from Hugging Face, so an internet connection is needed. The result is saved in `extraction/disaster_model/`. You can skip this step and use the rule-based extraction and spaCy path.

## Run the project

### End-to-end terminal demo

```bash
python run_pipeline.py
```

By default, the root pipeline generates fabricated disaster reports, uses the demo photo list, performs fusion, and runs allocation with the default noisy MAPPO checkpoint when available.

Useful options:

```bash
python run_pipeline.py --photos none             # text only
python run_pipeline.py --photos path/to/my.csv   # custom photo manifest
python run_pipeline.py --photos demo-more        # demo photos plus extra examples
python run_pipeline.py --seed 7                  # repeatable fabricated reports
python run_pipeline.py --count 4                 # set number of fabricated reports
python run_pipeline.py --model clean             # clean MAPPO checkpoint
python run_pipeline.py --model noisy             # noisy MAPPO checkpoint (default)
python run_pipeline.py --model greedy            # greedy baseline
python run_pipeline.py --noise 0.13               # add observation/perception noise
python run_pipeline.py --sim-seed 7              # simulator seed
```

A custom checkpoint can also be supplied with `--model path/to/checkpoint.pt`.

### Streamlit dashboard

```bash
streamlit run ui/app.py
```

The dashboard supports report generation/entry, photo-to-sector assignment, and inspection of the text, vision, fusion, and allocation stages.

## Photo CSV format

A custom photo manifest must contain the columns `photo` and `sector`:

```csv
photo,sector
photos/flood_a.jpg,3
photos/flood_b.jpg,8
```

Sector values can be 1–8 (or labels such as `Sector 3`). Relative image paths are resolved from the folder containing the CSV file. Multiple photos may be assigned to the same sector.

## Outputs

The root pipeline writes generated event and allocation results under `results/`, and fused-state/photo/zone logs under `logs/`. These are runtime outputs rather than model weights.

## Limitations

- The default text reports are fabricated; the project does not connect to a live news or social-media feed.
- Demo flood photos are not necessarily from the fictional locations in the generated reports. Their sector is assigned by the manifest or dashboard, not inferred from their location.
- Text extraction and credibility scoring use rules and hand-designed weights; they can miss vague or unusual wording.
- Food need, urgency, and some damage values are estimates rather than verified measurements.
- The vision model was evaluated on a limited set of 40 images and is intended for aerial/drone-style imagery. Results may differ on other image types and real disaster conditions.
- The allocator is evaluated in a simulator. Its dispatch plan is a simulation output, not a validated real-world emergency-response recommendation.