# Offline per-device calibration

This follow-up uses the existing N-BaIoT models, scores, source cutoffs, and
exact prepared-input group IDs. Each original model held out the test device.
The frozen archive lacks verified capture timing for these rows, so this is
a grouped offline comparison. It does not establish time-ordered onboarding,
independence of near-duplicates, or performance on a live network.

For each device, training run, and scoring method, twenty seeded group
permutations (0 through 19) reserve approximately 5%, 10%, 20%, or 50% of the
device's benign records. A group shared with attack records is ineligible
for calibration. Whole groups can change the calibration count slightly.
The device cutoff uses the score at descending rank
`floor(calibration_rows / 100) + 1`. An alert requires a strictly larger
score. Ties at the cutoff therefore stay below the calibration alert budget.

The saved source cutoff stays fixed. Both cutoffs evaluate exactly the same
remaining benign records in each split and all attack records. The range
shows variation across split seeds on this archive, not a confidence
interval or a measure of variation across independent deployments. All
benchmarked test devices are held out from training. A separate evaluation
with disjoint test records is needed for devices included in training.

## Headline case

SimpleHome XCS7-1003, prior-adjusted score, training run 42.

| Calibration fraction | Mean calibration rows | False alarms with original cutoff | False alarms with device cutoff | Device false-alarm range | Attack recall before → after |
| --- | ---: | ---: | ---: | ---: | ---: |
| 5% | 976 | 49.96% | 0.85% | 0.01%–1.98% | 99.99% → 99.88% |
| 10% | 1,953 | 50.00% | 0.95% | 0.02%–1.58% | 99.99% → 99.93% |
| 20% | 3,906 | 49.98% | 0.88% | 0.27%–1.53% | 99.99% → 99.95% |
| 50% | 9,764 | 49.90% | 0.94% | 0.54%–1.29% | 99.99% → 99.95% |

The original full-device benchmark is 49.97% before reserving calibration
records. At 20%, the matched comparison averages 49.98% versus 0.88%.
Some splits still exceed 1%. The archive's observed class mix is retained.
It does not establish precision at the prevalence of attacks on a live
network.

The dashboard histogram shows the declared first split (seed 0) for the
selected case and fraction. The headline, table and size curve summarize all
20 splits.

## Reproduce the export

```bash
shield_env/bin/python Support/frontend/dashboard_web/tools/build_calibration_review.py \
  /path/to/research/support/results/nbaiot_device_v1 \
  Support/frontend/dashboard_web/src/nbaiot.json \
  /tmp/nbaiot-calibration-review.json
```

The exporter checks the frozen manifest, each saved score archive's hash,
and the original alert counts. It writes a separate file for the comparison.
