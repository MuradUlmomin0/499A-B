# Capstone replay

## Labeled model comparison

The eight examples use the frozen validation arrays and the clean IID seed-42
FedAvg and adapted FedMADE checkpoints. They were selected from the first 20,000
rows to include six traffic classes, a model disagreement, and a mistake. The
inference endpoint receives only the features. The answer button reads a
separate label file after both models predict. Example 7 shows disagreement.
Example 6 shows both models raising an attack alert while guessing the wrong
attack category. The selected records form a small comparison set. Training and final-test results
are recorded in CP7.

Rebuild the examples from the project root by passing the frozen validation
folder and a new output directory. The model and input hashes are stored in
`data/processed/faculty_replay/provenance.json`.

```bash
shield_env/bin/python -m Support.docs.capstone_replay.build_faculty_examples /path/to/research_cp1_v1 /path/to/new-output
```

## Input sensitivity

The dashboard reruns both saved models after replacing one input group with its
training averages. In CP1, raw values were transformed with
`(value - training_mean) / training_scale`, so zero is the training average in
each standardized column. The timing group uses `flow_duration` and `IAT`.
The rate group uses `Rate`, `Srate`, and `Drate`. The similarly named
`Duration` column is identified as IP time-to-live in the published feature
table. [CICIoT2023 feature definitions](https://doi.org/10.3390/s23135941)

The panel compares the softmax score of the same class before and after the
input change in each model. It also shows the predicted class for the adjusted
record. Replacing related measurements can create a combination seldom found
in real traffic. This demonstration describes model sensitivity on a curated
example. The local report exports the original predictions, the label if
revealed, both saved model identifiers, and the last completed sensitivity check.

## Offline packet replay

The dashboard reads two 60-second clips of a public IoT-23 recording. For each requested window, it counts eligible IPv4 TCP and UDP packets and sums their original Ethernet frame lengths from the PCAP record headers. Windows cover half-open intervals of one epoch second and include empty seconds. The rule alerts when the packet count exceeds 22 or the byte count exceeds 5,980.

## Reference and clip selection

The limits come from a separate, source-designated benign Somfy-01 recording. The first and last observed seconds are excluded because their coverage may be partial. Of the 5,087 remaining seconds, 965 contain eligible traffic. The 956th value in each independently sorted feature list supplies the nearest-rank 99th percentile. The rule uses strict exceedance, and the two clips use the same limits.

The labeled log is joined locally to packets on the exact microsecond timestamp and directional IPv4 source and destination addresses, transport protocol and source and destination ports. Only one-to-one matches supply a source-labeled malicious connection start. All 14 eligible source-labeled malicious rows in the complete capture match uniquely. The display identifies their start times only. Other windows have unknown malicious-start status for this demonstration.

| Clip | Selection | Source-labeled malicious starts | Alert result |
| --- | --- | ---: | --- |
| First labeled start | Begins 10 seconds before the earliest uniquely matched malicious start. | 3 | 0 of 60 windows. The maxima were 5 packets and 429 bytes. |
| Peak traffic | Begins 10 seconds before the highest eligible wire-byte total in the recording. Ties favor the earliest second. | 1 | 1 of 60 windows. Window 10 had 14 packets and 8,694 bytes and crossed the byte limit. |

In the peak clip, the source-labeled start is in window 9 and the alert is in window 10. The clips have zero same-window overlaps. The peak selection illustrates a volume alert in this recording. These two selected clips and one calibration recording cannot establish attack detection, false-alarm rates on new traffic or the performance of the separate CP7 model.

## Data and artifacts

Sebastian Garcia, Agustin Parmisano, and Maria Jose Erquiaga published IoT-23 under CC BY. The replay captures derive from CTU-IoT-Malware-Capture-21-1. The calibration derives from CTU-Honeypot-Capture-7-1, Somfy-01. [Dataset citation](https://doi.org/10.5281/zenodo.4743746), [dataset description](https://www.stratosphereips.org/datasets-iot23), [provider license and scenario details](https://mcfp.felk.cvut.cz/publicDatasets/IoT-23-Dataset/README.html).

The original inputs are identified by their filenames and SHA-256 digests.

| Input | Filename | SHA-256 |
| --- | --- | --- |
| Capture-21-1 packet capture | `2018-10-03-15-22-32-192.168.100.113.pcap` | `40b6928cedcda03fe5ded8a9994ec007a6d784028f37cbc00bbe3a26a7893023` |
| Capture-21-1 connection log | `bro/conn.log.labeled` | `b63db259aead078f50fc150aa97ace4d1f69576e1245334962759d978ce437eb` |
| Somfy-01 benign packet capture | `2019-07-03-15-15-47-first_start_somfy_gateway.pcap` | `0ec756ff0e26fc6c7d985178a35206bd7bc5b8a33cc5c7a23d6bb0b103db2a2a` |

The two Capture-21-1 inputs appear in the provider's scenario directory. The Somfy recording is the first-start gateway capture. [Capture-21-1 scenario](https://mcfp.felk.cvut.cz/publicDatasets/IoT-23-Dataset/IndividualScenarios/CTU-IoT-Malware-Capture-21-1/), [Somfy-01 calibration capture](https://mcfp.felk.cvut.cz/publicDatasets/IoT-23-Dataset/IndividualScenarios/CTU-Honeypot-Capture-7-1/Somfy-01/2019-07-03-15-15-47-first_start_somfy_gateway.pcap).

The prepared `demo_packets/` and `demo_packets/peak/` directories each contain a header-only `replay.pcap`, a `calibration.json` file with provenance and frozen limits, and a `labels.json` sidecar with matched start times and categories. Both PCAPs preserve microsecond timestamps, transport ports and PCAP original wire lengths. They synthesize Ethernet, IPv4 and transport headers using fixed MACs and deterministic IPv4 aliases. They contain no packet payloads. The labels sidecar is read only on request. Alert decisions are computed from the packaged packet records.

## Reproduction

Run these commands from the project root. Python 3.10 or newer is sufficient for the packet replay tools.

```bash
out=$(mktemp -d)
python3 -m Support.docs.capstone_replay.prepare_packet_demo /path/to/capture.pcap /path/to/conn.log.labeled /path/to/benign.pcap "$out"
diff -r Support/frontend/demo_packets "$out"
python3 -m unittest -v Support.tests.test_packet_replay
```

The preparation command reads local input files and verifies the packet counts and byte totals in every packaged second against the original capture. It prints local calibration and clip results. The runtime API starts with `load_replay(Path("demo_packets"))` or `load_replay(Path("demo_packets/peak"))`. Call `.info()` for the limits and interval, `.window(index)` for inference on one second, and `.labels()` for the optional source labels.

The parser supports classic, microsecond-resolution Ethernet PCAP 2.4. It recognizes up to two VLAN tags and counts IPv4 TCP/UDP frames with visible ports, including initial fragments. It skips other protocols, noninitial fragments and frames without the necessary headers. PCAP file size and record lengths are bounded. Original captures, labels and calibration data are never transmitted by the tool.
