# PRIVATE SHIELD

PRIVATE SHIELD is a CSE499B research project on federated intrusion detection.
The original federated experiments use a 46-feature MLP with 34 traffic
categories to compare FedAvg, adapted FedMADE, SecureDyn-inspired temporal
trust, and an equal blend of temporal and class-utility weights. The N-BaIoT
benchmark uses 115 features to study how false alarms change when an alert
threshold is transferred to a held-out device.

The GitHub package includes the code, four saved clean IID seed-42 models,
their validation histories, the final comparison summaries, and a small
20-record prediction demo. These files are enough to run the local dashboard
and the synthetic FedAvg framework check.

## Capstone demo screenshots

[![Visitor overview](Support/frontend/screenshots/19_visitor_overview.png)](Support/frontend/screenshots/19_visitor_overview.png)

| Live device lab | N-BaIoT benchmark |
| :--- | :--- |
| [![Live device lab shows an isolated device](Support/frontend/screenshots/20_autonomous_incident.png)](Support/frontend/screenshots/20_autonomous_incident.png) | [![N-BaIoT false alarms on a held-out device](Support/frontend/screenshots/18_nbaiot_benchmark.png)](Support/frontend/screenshots/18_nbaiot_benchmark.png) |

[Traffic replay](Support/frontend/screenshots/11_console_replay.png) · [Earlier results](Support/frontend/screenshots/12_console_research.png)

| Model comparison | Recorded packets |
| :--- | :--- |
| [![Two predictions with the revealed answer](Support/frontend/screenshots/13_model_comparison.png)](Support/frontend/screenshots/13_model_comparison.png) | [![Packet replay and measured alert](Support/frontend/screenshots/14_packet_replay.png)](Support/frontend/screenshots/14_packet_replay.png) |

[Input sensitivity panel](Support/frontend/screenshots/16_input_sensitivity.png)

## Earlier dashboard screenshots

The archive below shows the 25 November 2026 dashboard before the replay and sensor lab were added.
Click an image to open it at full size. Predictions use the bundled 20 prepared
records. Research comparisons are saved final-test means across three seeds;
training charts show saved validation history.

| Dashboard view | Dashboard view |
| :--- | :--- |
| **1. Overview**<br>[![Overview](Support/frontend/screenshots/01_overview.png)](Support/frontend/screenshots/01_overview.png) | **2. FedAvg predictions**<br>[![FedAvg predictions](Support/frontend/screenshots/02_fedavg_predictions.png)](Support/frontend/screenshots/02_fedavg_predictions.png) |
| **3. Fusion predictions**<br>[![Fusion predictions](Support/frontend/screenshots/03_fusion_predictions.png)](Support/frontend/screenshots/03_fusion_predictions.png) | **4. Saved IID research results**<br>[![Saved IID research results](Support/frontend/screenshots/04_iid_research_results.png)](Support/frontend/screenshots/04_iid_research_results.png) |
| **5. Saved non-IID research results**<br>[![Saved non-IID research results](Support/frontend/screenshots/05_non_iid_research_results.png)](Support/frontend/screenshots/05_non_iid_research_results.png) | **6. FedAvg validation history**<br>[![FedAvg validation history](Support/frontend/screenshots/06_fedavg_training_history.png)](Support/frontend/screenshots/06_fedavg_training_history.png) |
| **7. Fusion validation history**<br>[![Fusion validation history](Support/frontend/screenshots/07_fusion_training_history.png)](Support/frontend/screenshots/07_fusion_training_history.png) |  |

## Setup

The pinned environment was tested with Python 3.14.4 on Linux. From the project
folder, create an environment and install the dependencies:

```bash
python3.14 -m venv shield_env
shield_env/bin/python -m pip install -r Requirements.txt
```

If `shield_env` is already installed, use it directly.

## Open the dashboard

From the project folder, start the local dashboard:

```bash
shield_env/bin/python -m Support.frontend.dashboard
```

Open **http://127.0.0.1:8502/**. The repository includes the built dashboard.
The existing Python environment is all you need for the presentation.

The dashboard opens in Monitoring mode and starts the six simulated devices
when the Python server starts. See the [quick start and two-minute demo script](Support/frontend/QUICK_START.md)
or the [dashboard user guide](Support/frontend/USER_GUIDE.md).

### Dashboard implementation

The browser uses the five views defined in
`Support/frontend/dashboard_web/src/main.tsx`. The Python server in
`Support/frontend/dashboard.py` serves the built site and local API. The
fleet detector and scenario controller are in `Support/frontend/autonomous_lab.py`.
A separate process, `Support/frontend/lab_telemetry.py`, sends the simulated
UDP readings.

Every two seconds the gateway counts the readings and records their maximum
size. After at least 120 seconds and four populated windows per device, the
gateway sets the count limit to the observed maximum plus one reading and the
size limit to the observed maximum plus eight bytes. Presenter mode uses a
12-second learning period. These are lab settings, separate from the scored
N-BaIoT threshold. The current simulation changes message sizes or reporting
rates. The saved model checkpoints require different prepared input fields.

The backend owns the demo schedule and continues after the browser closes.
A mode switch starts a fresh simulated run. In Demo mode, the next scenario
waits for any required approval and recovery. Presenter mode selects a
noncritical device and stages reconnect once incoming readings settle. The
gateway records confirmed incidents and actions in SQLite. Entries identify
their source as Gateway, Local operator, or Presenter mode.

By default the SQLite file is in `~/.local/state/private-shield/dashboard.sqlite3`
or under `XDG_STATE_HOME` when set. Supply `--state-db /path/to/dashboard.sqlite3`
to choose a file. The dashboard listens on localhost. Operator labels identify
the local action source.

### How this was tested

Check the bundled demo through its localhost API with one command:

```bash
shield_env/bin/python -m Support.frontend.verify_demo
```

The check starts a temporary local server. It verifies an accepted and an
unregistered UDP reading, both one-minute IoT-23 packet clips, and both saved
model predictions on Example 7 before fetching the label separately. The
IoT-23 clips preserve recorded timing and frame lengths. The first clip has
zero alerts on three labeled connection starts. The separate peak clip has one
volume alert in a different window from its labeled start.

The 46-feature comparison uses curated validation records. The separate
115-feature N-BaIoT study holds out an entire device per fold. Two source
devices supply benign calibration rows and six supply fitting rows. Scaling
uses the fitting rows. The study reports exact-input overlap and evaluates
subsets that exclude matching inputs.

The live device lab uses simulated devices and real localhost UDP transport.
In the earlier fixed-limit simulator, the gateway recognized all 50 programmed
behavior changes. In four short benign stress checks, firmware-like traffic and gradual message-size
drift each triggered one false alert. The brief camera motion and packet loss
checks triggered none. Run the same checks with
`shield_env/bin/python -m Support.frontend.evaluate_lab --seed 42`.
Physical deployment, firmware behavior, wireless conditions, and sustained
real-world load are outside the current evidence.

[Packet and model replay provenance](Support/docs/capstone_replay/README.md) ·
[N-BaIoT manuscript and study methods](Support/frontend/dashboard_web/public/PRIVATE_SHIELD_NBaIoT_Manuscript.pdf)

### Edit the dashboard

The frontend uses React, TypeScript, Vite, Tailwind, Lucide and Recharts.
The source is under `Support/frontend/dashboard_web`. Use Node.js 22.12+
with npm for frontend development. Start the Python server on port 8502 in
one terminal. In another, run:

```bash
cd Support/frontend/dashboard_web
npm ci
npm run dev
```

Open **http://127.0.0.1:5173/** for live editing. Run `npm run build` to
type-check the source and refresh the built dashboard served by Python.
The packet replay uses a separate traffic-volume check calibrated on a
benign recording. The 46-feature federated models run on prepared inputs
in **Traffic samples** and **Compare models**.
[Replay provenance, limits and reproduction](Support/docs/capstone_replay/README.md)

### N-BaIoT dashboard data

The bundled [benchmark snapshot](Support/frontend/dashboard_web/src/nbaiot.json)
contains 135 saved results (nine devices × three seeds × five alert scores),
with source calibration and held-out counts. It records the SHA-256 hashes of
the verified summary and frozen protocol manifest used to build it. The
[benchmark detail export](Support/frontend/dashboard_web/src/nbaiot_details.json)
adds attack-subtype counts and compact PR and ROC curves, with exact average
precision and ROC AUC computed before reducing the display points. Binary
precision, recall, F1 and the confusion matrix use the fixed source threshold on
all held-out rows. The PR and ROC charts show what would happen across score
thresholds on that same device. The raw N-BaIoT archive and a training run
are unnecessary to open this view.

Regenerate the detail export from the verified research checkpoint:

```bash
shield_env/bin/python Support/frontend/dashboard_web/tools/build_benchmark_details.py \
  /path/to/research/support/results/nbaiot_device_v1 \
  Support/frontend/dashboard_web/src/nbaiot.json \
  Support/frontend/dashboard_web/src/nbaiot_details.json
```

[Research manuscript](Support/frontend/dashboard_web/public/PRIVATE_SHIELD_NBaIoT_Manuscript.pdf)
[UCI N-BaIoT dataset](https://doi.org/10.24432/C5RC8J)

## Run the small FedAvg check

```bash
shield_env/bin/python main.py --dummy-test \
  --config Support/configs/fedavg_dummy_test.yaml
```

This runs three synthetic clients for three rounds and prints the output
directory. Its metrics verify the framework and are not research results.
For saved-model prediction from the terminal:

```bash
shield_env/bin/python main.py --prepared \
  --config Support/configs/demo_predict.yaml
```

## Rebuild the automatic replay sample

Use the original prepared files plus the matching frozen CP1 manifest:

```bash
shield_env/bin/python Support/docs/capstone_replay/build_automatic_replay.py \
  /path/to/research/data/processed/research_cp1_v1 \
  /path/to/research/support/docs/cp1_evidence/frozen_manifest.json \
  /path/to/new-replay-directory
```

The packaged [provenance](data/processed/automatic_replay/provenance.json)
contains the sampled source row indices and hashes. The full test dataset is
unnecessary for the demo.

## Research results

The saved final comparison covers four methods, two client partitions, three
seeds, and clean/poisoned conditions: 48 cases in total. The controlled attack
changed DoS-HTTP_Flood labels to BenignTraffic on two of ten simulated clients
in rounds 4–20.

Mean target-recall drop, in percentage points (lower is better):

| Method | IID | Non-IID |
|---|---:|---:|
| FedAvg | 5.72 | 9.49 |
| Adapted FedMADE | 0.10 | 3.75 |
| Temporal trust | 5.58 | 9.25 |
| Equal blend | 1.87 | 6.73 |

Fusion reduced mean damage compared with FedAvg and temporal trust. Adapted
FedMADE had less damage on this measure. Some rare classes had zero recall.
The clients are simulated; device/capture independence cannot be established
from the supplied CSV identities. These methods include documented adaptations
rather than exact reproductions of both papers.

## Files and folders

| Path | Purpose |
|---|---|
| `main.py` | Command-line entry point |
| `Requirements.txt` | Pinned runtime dependencies |
| `Support/frontend/` | Dashboard and prediction service |
| `Support/models/` | MLP architecture and saved-model loading |
| `Support/federated/` | Clients, server and aggregation methods |
| `Support/data/` | Data contracts, loading and preparation code |
| `Support/configs/` | YAML experiment settings |
| `Support/Utils/` | Configuration, logging, seeds and path utilities |
| `Support/tests/` | Software checks |
| `data/processed/demo_predict/` | Small prepared prediction input |
| `Support/results/cp7_v1/analysis/` | Saved final comparison summaries |

Use the capitalized `Support` and `Requirements.txt` paths shown here on Linux.

## Full research artifacts

Large raw datasets, complete prepared training/validation/test partitions,
per-round checkpoints, saved test predictions, and bulk evidence archives are
excluded from Git. Removing them from Git tracking does not delete local files.
The repository therefore supports the lightweight demo without distributing
the complete research bundle.

Full training, full-validation evaluation and offline verification of all 48
test cases need the matching research assets at the paths recorded in their
configs and `Support/runtime_manifest.json`. That manifest retains the full
research inventory and checksums. Full-bundle verification requires those
assets; the dashboard checks only the assets it uses. The `demo_fedavg.yaml`,
`demo_fedmade.yaml`, `demo_temporal.yaml` and `demo_fusion.yaml` configurations
are full-validation evaluation configs, not the small prediction workflow.

## Frontend checks

Install pytest as a development tool, then run:

```bash
shield_env/bin/python -m pip install pytest
shield_env/bin/python -m pytest -q --noconftest \
  Support/tests/test_frontend_service.py Support/tests/test_frontend_app.py \
  Support/tests/test_capstone_monitor.py Support/tests/test_dashboard.py \
  Support/tests/test_packet_replay.py \
  -p no:cacheprovider
```

The frontend suite has 69 checks. The existing legacy test fixture imports
lowercase `support`; these self-contained frontend tests use `--noconftest`.
Separate historical preparation tests also require at least 1 GiB of available
RAM. The safeguards remain in place.
