# Alert performance on saved CP7 predictions

This checkpoint measures the alerts the existing models would raise on saved CP7 records and checks whether a separate public packet recording can be matched to its published connection labels.

## What the existing models detected

A record raises an alert whenever the original 34-class prediction is any class other than BenignTraffic. This exploratory analysis uses all 48 frozen test cases and the original decisions. Each case contains the same 698,914 attack and 26,078 benign records. A wrong subtype still raises an alert if the predicted class is an attack.

| Poisoned training, non-IID clients | Attack records alerted | Benign records falsely alerted |
|---|---:|---:|
| FedAvg | 98.59% | 3.28% |
| Adapted FedMADE | 99.32% | 21.10% |
| Temporal trust | 98.58% | 3.25% |
| Equal blend | 98.89% | 8.06% |

Percentages are means across seeds 42, 43 and 44. The table uses the same decision rule across methods. False-alarm rates differ. About 96.4% of records are attacks. Operational precision and false alerts per hour require deployment-like traffic and timing. Rare-class performance varies: in the clean IID seed-42 fusion model, 23 of 127 BrowserHijacking records raised an alert and zero received the correct subtype.

The CSVs include per-run confusion counts, rates, group means and sample standard deviations, the class map, and the 34-class alert breakdown. In per_class_alerts.csv the benign row's nonbenign_predictions counts false alerts. Rerun from the demonstration repository with the full frozen research bundle available separately:

```bash
research='/path/to/frozen-research-checkout'
audit=Support/docs/alert_feasibility
out=$(mktemp -d)
python3 "$audit/audit_binary_metrics.py" --repo "$research" --output "$out"
shield_env/bin/python "$audit/verify_saved_predictions.py" --repo "$research" --output "$out"
```

## One public capture

Scenario CTU-IoT-Malware-Capture-21-1 was used only for feasibility. A passive, file-only scan counted 50,277 packets. We matched connection starts to packets using exact microsecond timestamps, IPv4 addresses, protocol, and source and destination ports in the same direction. Of 3,272 source-labeled benign connections, 3,270 matched uniquely, one fell outside the supported protocol/address scope, and one eligible row had no match. All 14 source-labeled malicious connections matched uniquely. No matched keys had collisions. These counts describe alignment between packets and connection labels. The later [IoT-23 replay](../capstone_replay/README.md#offline-packet-replay) uses two short excerpts from this recording.

The providers are Stratosphere Laboratory, Agustin Parmisano, Sebastian Garcia and Maria Jose Erquiaga. The dataset is distributed under CC BY. [Dataset description](https://www.stratosphereips.org/datasets-iot23) and [scenario files](https://mcfp.felk.cvut.cz/publicDatasets/IoT-23-Dataset/IndividualScenarios/CTU-IoT-Malware-Capture-21-1/).

Download the 3.9 MiB PCAP and the labeled connection log from that scenario into a local scratch directory. The published filenames are 2018-10-03-15-22-32-192.168.100.113.pcap and bro/conn.log.labeled. From the repository root:

```bash
python3 Support/docs/alert_feasibility/join_starts.py /path/to/capture.pcap /path/to/conn.log.labeled
```

The join_summary.json file records both input SHA-256 hashes and the reference output. The script reads only microsecond-resolution classic Ethernet PCAP and the supplied Zeek-style label schema. It does not send packets.

## Scope of these checks

The 46-feature model scores prepared traffic records. The packet check matches connection labels to packet timestamps. The project would need a compatible live feature extractor to apply the saved model to incoming packets.
