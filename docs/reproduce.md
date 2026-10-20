# Reproducing the paper

The imaging cannot be shared, so this is a description of exactly what was
run rather than a script anyone can execute end to end. Everything below is
deterministic given the same segmentations: one seed (42), fixed folds, and
no hyperparameter search anywhere.

## Cohort

322 consecutive contrast-enhanced head-and-neck CT angiograms with a
thin-slice series, September to December 2025, three Siemens systems. 283
segmented, 266 with an evaluable phenotype. One examination per patient, so
cross-validation is already patient-level.

| Phenotype | n |
|---|---:|
| confluent | 117 |
| SS-divergent | 104 |
| SSS-divergent | 12 |
| circular | 22 |
| trifurcated | 11 |

## Commands

```bash
python scripts/01_extract.py  --config config.yaml
python scripts/02_describe.py --config config.yaml
python scripts/03_classify.py --config config.yaml
python scripts/04_validate.py phantom      --sweep separation --spacings 0.4 0.6 0.8 1.0
python scripts/04_validate.py phantom      --sweep tilt       --spacings 0.8
python scripts/04_validate.py phantom      --sweep ring       --spacings 0.4 0.6 0.8 1.0
python scripts/04_validate.py perturbation --n-cases 15 --repeats 3
python scripts/05_figures.py  --config config.yaml
```

## Numbers each step should print

**Step 1, extraction.** 266 valid cases. All four limbs recovered in 95.1%.
The eight classifier measures jointly present without imputation in 97.4%.

**Step 2, morphometry.** 12 of 22 measures at BH-FDR q < 0.05. The largest
effect is `gap_sss_straight` (eps^2 = 0.131, defined in 122 of 266 cases),
then `tda_H1_sum` (0.066) and `sss_lateral_dev` (0.061). Post-hoc against the
confluent reference: `sss_lateral_dev` separates SSS-divergent
(|r| = 0.60, p = 0.006); `gap_sss_straight` separates SS-divergent
(|r| = 0.47, p < 0.001); `tda_H1_sum` separates circular (0.38) and
trifurcated (0.56); `ang_sss_straight` separates trifurcated (0.57).
This step also writes `effects_vs_reference.csv`: the rank-biserial effect
against the confluent group for all 22 measures and all four other
phenotypes, 88 rows, each with a 1000-resample percentile interval, whether
or not the pairwise test passed. Two of the 88 come back as `nan`, both on
`dr_mixing_index`, where fewer than three SSS-divergent or trifurcated cases
have the measure defined. That file is what `scripts/05_figures.py` turns
into the paper's Figure 3, and reporting it in full is the point: quoting
effect sizes only where a test was significant is a selected summary.

**Step 3, classification.**

| Target | Model | macro-F1 | AUC |
|---|---|---|---|
| five phenotypes | forest | 0.243 +/- 0.060 | 0.611 +/- 0.083 |
| three mechanism groups | forest | 0.397 +/- 0.047 | 0.607 +/- 0.052 |
| binary variant vs common | forest | 0.623 +/- 0.077 | 0.728 +/- 0.086 |
| binary | cascade | 0.610 +/- 0.067 | 0.716 +/- 0.094 |
| five phenotypes | cascade | 0.191 +/- 0.057 | n/a |
| binary | L2 logistic | n/a | 0.743 +/- 0.054 |

Majority-class baseline: macro-F1 0.454, accuracy 0.831. Cascade against
forest on the binary target: delta AUC -0.012, Nadeau-Bengio p = 0.765.

At the nested operating point (median threshold 0.60), the detector
identifies 13 of 45 variants at precision 0.342, with common-class precision
0.860 and recall 0.887; macro-F1 0.593, accuracy 0.786. Raw Brier 0.187
against a no-skill reference of 0.141; intercept-only recalibration
(a = -1.287) brings it to 0.129.

Leave-one-measure-out: `sss_lateral_dev` is the only measure whose removal
costs discrimination past correction (delta AUC -0.048, p = 0.038);
`tda_H1_sum` is close (-0.055, p = 0.187); the other six can each be dropped
without a distinguishable loss (p >= 0.30).

**Step 4, validation.** Junction separation resolves from 2.75 mm upward at
the cohort's native spacing; SSS lateral tilt from 1.03 degrees; a ring from
1 mm interior diameter at 0.4 to 0.6 mm spacing but only from 2 mm at 0.8 to
1.0 mm. Perturbation ICC(1), pooled over rotation, resampling and
erosion/dilation on 15 cases: transverse limb angle 0.91, graph endpoints
0.77, SSS lateral direction cosine 0.72, inflow/outflow ratio 0.68,
SSS-to-transverse angular asymmetry 0.63, `tda_H1_sum` 0.36, confluence
degree 0.29, outflow dominance 0.27.

## Two things that are easy to break

**The panel is fixed before the statistics run.** The Benjamini-Hochberg
correction in `scripts/02_describe.py` spans every measure in
`torcula.measures.PANEL`. Filtering the panel first and correcting afterwards
produces q values that do not mean what they claim.

**Every threshold is chosen inside the training fold.** The forest's
operating point comes from inner five-fold posteriors on the training
partition alone (`models.nested_threshold`), and the cascade's four
thresholds from a grid search on the training fold only
(`models.rule_cascade_*`). Picking either on the full cohort inflates
macro-F1 by a visible margin here, and it is the single easiest way to get a
number that will not replicate.

## Deviations to expect

Different segmentation model, different numbers. The measures are defined on
a label map, so they inherit whatever the segmentation does. In particular a
model that labels the occipital sinus separately, which ours does not, should
change the trifurcated and circular groups.
