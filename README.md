# PRIVATE SHIELD

PRIVATE SHIELD is a CSE499B research project on federated intrusion detection for IoT. We study how alert settings transfer to devices held out from training and how different ways of combining client models handle corrupted training labels.

The dashboard lets you inspect the research results, run trained models on recorded traffic, and watch a simulated gateway respond to unusual device behavior. [Read the N-BaIoT manuscript](Support/frontend/dashboard_web/public/PRIVATE_SHIELD_NBaIoT_Manuscript.pdf).

## Run the dashboard

The environment was tested on Linux with Python 3.14.4. If you already have `shield_env`, skip the setup commands. Otherwise, run these from the repository root.

```bash
python3.14 -m venv shield_env
shield_env/bin/python -m pip install -r Requirements.txt
```

Start the local dashboard and open [http://127.0.0.1:8502/](http://127.0.0.1:8502/).

```bash
shield_env/bin/python -m Support.frontend.dashboard
```

The repository includes the built interface, saved models, and small replay samples for the demo. Monitoring starts with the server. Choose **Presenter mode** in **Live monitor** to see warning, isolation, and recovery after a 12-second warm-up.

[Two-minute demo script](Support/frontend/QUICK_START.md) · [Dashboard user guide](Support/frontend/USER_GUIDE.md)

[![PRIVATE SHIELD Live monitor](Support/frontend/screenshots/19_visitor_overview.png)](Support/frontend/screenshots/19_visitor_overview.png)

[Presenter isolation](Support/frontend/screenshots/20_autonomous_incident.png) · [N-BaIoT results](Support/frontend/screenshots/18_nbaiot_benchmark.png)

## Research findings

### Alert settings on a held-out device

The main study uses the official N-BaIoT release with nine IoT devices and 115 traffic features. Each fold holds out one device, uses two other devices for benign calibration, and uses the remaining six as fitting clients. The study covers three training seeds per held-out device.

- **98.49%** of attack rows have an exact feature match in another device's records. Across the held-device folds, **35.03%** of attack rows match a standardized input used for fitting or calibration.
- The **1% source false-alarm target** was exceeded on the same three held-out devices across all three seeds for ordinary and prior-adjusted FedAvg pooling. The highest observed false-alarm rate was **49.97%**.
- These results describe the released benchmark. Repeated features and shared collection conditions limit what device holdout tells us about independent traffic.

[Manuscript](Support/frontend/dashboard_web/public/PRIVATE_SHIELD_NBaIoT_Manuscript.pdf) · [N-BaIoT dataset](https://doi.org/10.24432/C5RC8J)

### Per-device calibration follow-up

A separate offline comparison used 20% of one SimpleHome device's normal records to set its own cutoff. Both cutoffs were evaluated on the same remaining normal records and the same attack records in each of 20 splits.

| Measurement | Original cutoff | Device cutoff |
| --- | ---: | ---: |
| Average false-alarm rate | 49.98% | 0.88% |
| Average attack recall | 99.99% | 99.95% |

After calibration, false alarms ranged from **0.27% to 1.53%**. Some splits still exceeded 1%. The original 49.97% result uses the device's full set of normal records. The matched follow-up sets some records aside to choose the new cutoff. [Calibration method and results](Support/docs/capstone_replay/calibration_review.md)

### Earlier federated aggregation comparison

The earlier experiments use a 46-feature PyTorch MLP with 34 traffic categories. The final comparison averages three seeds and covers 48 cases across four methods, two client data distributions, and clean or corrupted training labels. The table shows how much recall dropped for the targeted attack. Lower is better.

| Method | Similar client data (IID) | Skewed client data (non-IID) |
| --- | ---: | ---: |
| FedAvg | 5.72 pp | 9.49 pp |
| Adapted FedMADE | 0.10 pp | 3.75 pp |
| SecureDyn-inspired temporal trust | 5.58 pp | 9.25 pp |
| Equal-blend Fusion | 1.87 pp | 6.73 pp |

Fusion reduced the targeted recall loss compared with FedAvg. Adapted FedMADE had a smaller loss than Fusion in both conditions. Here, **pp** means percentage points. The clients were simulated from a CSV export, and the available identifiers do not establish device or capture independence. [Saved final comparison](Support/results/cp7_v1/analysis/comparison.json)

## Dashboard tour

| Page | What you can do |
| --- | --- |
| **Live monitor** | Watch six simulated devices report over local UDP. The gateway learns each device's limits for message size and frequency, confirms unusual behavior, and applies the selected response. Presenter mode stages reconnect and checks that readings recover. |
| **Incidents** | Inspect the saved timeline for an alert and download an HTML report. Confirmed incidents and actions are stored locally in SQLite. |
| **Devices** | Check when a device last reported, its learned limits, and whether it is critical. Choose monitoring only, approval before isolation, or automatic isolation for noncritical devices. |
| **Evaluation** | Run Automatic replay, compare two saved models on the same record, or inspect the N-BaIoT charts and calibration results. Automatic replay runs FedAvg on 48 recorded examples and reveals their answers after prediction. |
| **Research / About** | Open the manuscript, inspect the earlier experiments, and replay two IoT-23 excerpts. The volume rule missed all three labeled starts in the first clip. |

The live lab checks timing and message size and blocks readings inside the simulation. The trained classifiers use prepared features from recorded traffic in Evaluation. [Replay data and limits](Support/docs/capstone_replay/README.md) · [Automatic replay sample provenance](data/processed/automatic_replay/provenance.json)

## Run from the terminal

Run a saved model on the bundled prepared examples.

```bash
shield_env/bin/python main.py --prepared \
  --config Support/configs/demo_predict.yaml
```

Check that the federated training framework runs on synthetic data. The printed results are for software testing.

```bash
shield_env/bin/python main.py --dummy-test \
  --config Support/configs/fedavg_dummy_test.yaml
```

Check that the bundled models and packet replay work through the local dashboard API.

```bash
shield_env/bin/python -m Support.frontend.verify_demo
```

## Code and research files

| Path | Contents |
| --- | --- |
| [main.py](main.py) | Command-line entry point |
| [Requirements.txt](Requirements.txt) | Pinned Python dependencies |
| [Support/federated/](Support/federated/) | Client training, server rounds, FedAvg, and experimental aggregation |
| [Support/models/](Support/models/) and [Support/evaluation/](Support/evaluation/) | Model architecture, checkpoints, inference, and metrics |
| [Support/frontend/](Support/frontend/) | Local dashboard server, simulator, incident history, and replay |
| [Support/frontend/dashboard_web/](Support/frontend/dashboard_web/) | React and TypeScript interface and its built assets |
| [Support/configs/](Support/configs/) and [Support/tests/](Support/tests/) | Experiment settings and software tests |
| [data/processed/](data/processed/) | Prepared inputs, including the bundled demo samples |
| [Others/](Others/) | Course reports and presentations |

Full training and research reproduction use separate raw datasets, prepared splits, and archived checkpoints. The lightweight GitHub package contains the assets needed for the dashboard demo. [Research asset inventory and checksums](Support/runtime_manifest.json)

## Edit the frontend

Use Node.js 22.12 or newer. Start the Python dashboard on port 8502. In a second terminal, run:

```bash
cd Support/frontend/dashboard_web
npm ci
npm run dev
```

Open [http://127.0.0.1:5173/](http://127.0.0.1:5173/) for live editing. Run `npm run build` to type-check and rebuild the files served by Python.
