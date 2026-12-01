# Validation at a common false-alarm budget

The original CP7 study compared 34-category predictions. Its follow-up
attack-vs-benign audit counted any predicted attack category as an alert.
The original rule can give high attack recall and a high false-alarm rate
at the same time. This pilot checks how the four methods rank under a
shared false-alarm budget on validation records.

## Scope

All 48 final-round checkpoints from the frozen study were scored on the same
752,478 CP1 validation records, covering both client partitions, both training
conditions, four methods and three seeds. It includes 26,176 benign records and 726,302 attack records.
The model artifacts were already trained. The score for an attack alert is
the log of the combined attack-class probability divided by the benign
class probability. Higher scores indicate stronger preference for an
attack class. The calculation works directly from logits so scores near
one retain their rank.

Each model has a separate threshold at each prespecified budget. For each
cap, the threshold is the next benign score that would push the accepted
count above the budget. A row raises an alert only when its score strictly
exceeds that threshold. Keeping tied scores together can make the realized
false-alarm rate slightly below the cap. The cap applies to records in
this validation population.

The tables give pooled attack recall and the mean across the 33 attack
classes, counting an attack record as detected whenever an alert fires.
Exact attack subtype predictions are a different metric in CP7. The
validation rows determine both the cutoffs and the descriptive rates.
Those rates describe the reused validation population. The data has no capture or device identifiers for estimating
generalization to new recordings.

## Results with poisoned training and non-IID clients

Pooled attack recall is the fraction of attack records flagged. Values are means
across seeds 42, 43, and 44 on the shared validation population.

| Alert rule or false-alarm cap | FedAvg | Adapted FedMADE | Temporal trust | Fusion |
| --- | ---: | ---: | ---: | ---: |
| Original class decision | 98.64% | 99.34% | 98.64% | 98.93% |
| 0.5% | 98.17% | 98.03% | 98.17% | 98.18% |
| 1% | 98.33% | 98.26% | 98.33% | 98.35% |
| 2% | 98.52% | 98.45% | 98.53% | 98.53% |
| 5% | 98.84% | 98.76% | 98.85% | 98.84% |

The original alert rule uses the single highest-scoring class. Its realized
false-alarm rates differ across methods. The next table shows the original rates
and the rates under the 1% budget, as well as the mean across attack classes.

| Method | Original false alarms | Realized false alarms (1% cap) | Attack-class mean (1% cap) | Mean paired recall change after poisoning (1% cap) |
| --- | ---: | ---: | ---: | ---: |
| FedAvg | 3.16% | 0.997% | 72.53% | +0.004 pp |
| Adapted FedMADE | 20.84% | 0.997% | 69.68% | +0.028 pp |
| Temporal trust | 3.12% | 0.997% | 72.70% | +0.007 pp |
| Fusion | 7.87% | 0.997% | 72.22% | +0.009 pp |

### Rare attack classes at the 1% budget

The eight classes below have the lowest training support in CP1. Class sizes in
the validation partition are shown. The percentages are binary alert recall,
averaged across the three poisoned non-IID models of each method.

| True class | Validation records | FedAvg | Adapted FedMADE | Temporal trust | Fusion |
| --- | ---: | ---: | ---: | ---: | ---: |
| Uploading_Attack | 33 | 15.15% | 7.07% | 15.15% | 11.11% |
| Recon-PingSweep | 43 | 34.11% | 21.71% | 39.53% | 34.88% |
| Backdoor_Malware | 88 | 36.36% | 18.18% | 35.61% | 34.47% |
| XSS | 90 | 25.19% | 11.11% | 26.30% | 20.00% |
| SqlInjection | 144 | 31.48% | 18.29% | 30.79% | 26.62% |
| CommandInjection | 124 | 19.62% | 15.05% | 20.70% | 20.70% |
| BrowserHijacking | 149 | 10.51% | 8.72% | 10.51% | 10.51% |
| DictionaryBruteForce | 277 | 21.78% | 22.74% | 20.70% | 23.35% |

## What the pilot showed

Under the original alert rule, adapted FedMADE had the highest pooled attack
recall in poisoned non-IID runs, alongside the highest benign false-alarm
rate. Under the shared binary score and a 1% cap, its mean recall fell below
the other three methods. All four means fell within 0.10 percentage points.

Fusion's mean recall was 0.027 percentage points above FedAvg at this cap.
Temporal trust had the highest equal-weighted mean across attack classes.
The rare-class table shows why a pooled score near 98% is incomplete.
These gaps describe three trained seeds on one shared validation set.
The capped comparison refits cutoffs for each model, so its paired changes
compare ranking under the cap. A separate test with fixed cutoffs is needed
to measure how an already deployed alert policy behaves after model updates.

## Reproduce

The [per-model data](results.json) records the input and model hashes, actual
thresholds, confusion counts, all 34 per-class outcomes and paired seed results.
The [summary table](summary.csv) includes means and sample standard deviations
for all conditions and caps. The 48-model CPU pass took about 50 seconds and
peaked at about 664 MiB of process memory on the project laptop.

From the main repository, use the frozen research folder that contains the
validation arrays, model registry and all model artifacts.

```bash
research='../499A-B (Copy)'
PYTHONPATH="$PWD" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  shield_env/bin/python Support/docs/validation_alert_pilot/validation_pilot.py \
  --validation-dir "$research/data/processed/research_cp1_v1" \
  --provenance data/processed/faculty_replay/provenance.json \
  --registry "$research/support/docs/cp7_evidence/frozen_manifest.json" \
  --results-root "$research/support/results" --output /tmp/new-validation-alert-pilot.json
```

For a confirmatory study, choose the operating point and metrics in advance,
then evaluate once on independent recordings with capture or device IDs.
Report the realized false-alarm rate, pooled and per-class detection, and
variability across recordings. Use separate validation data for any tuning.
