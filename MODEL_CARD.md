# Model card — torcula-graph confluence detector

This card covers the two classifiers in this repository. It does **not** cover
the nnU-Net segmentation model that produces the masks: that model is reported
separately and is not distributed here.

## What the models do

Given the 22-measure panel extracted from one dural venous sinus segmentation,
they return either

- a **binary** call: is this confluence structurally atypical (SSS-divergent,
  circular or trifurcated) rather than common (confluent or SS-divergent); or
- a **five-way** call: which of the five phenotypes of the visual taxonomy.

Two models are provided deliberately, and they are meant to be read together:

| | Inputs | Form |
|---|---|---|
| Rule cascade | 4 measures | four thresholds applied in a fixed order, confluent by default |
| Balanced random forest | 8 measures | 500 trees, minimum leaf 3, no search |

The cascade exists so that a reader can check a decision by hand. The forest
exists as the upper bound a conventional model reaches on the same folds.

## Intended use

Research on the anatomy of the confluence: describing a cohort, comparing
groups, or screening a dataset for configurations worth a human look.

## Out of scope

**Not for clinical use.** Not for individual surgical or interventional
planning, not as a second reader, and not as a filter that decides which
studies a human sees.

## Training data

266 consecutive contrast-enhanced head-and-neck CT angiograms from one centre,
acquired September to December 2025, each labelled by a senior
neuroradiologist. Class frequencies: confluent 117, SS-divergent 104,
SSS-divergent 12, circular 22, trifurcated 11. Slice thickness 0.6 to 1.0 mm,
in-plane voxel 0.31 to 0.98 mm, mostly supra-aortic protocols.

## Evaluation

5 by 5 repeated stratified cross-validation, 25 folds, seed 42. Every
threshold, including the forest's operating point, is selected inside the
training partition. Fold-paired comparisons use the Nadeau and Bengio (2003)
corrected paired t-test, because the 25 folds resample the same 266 cases.

| Target | Metric | Cascade | Forest |
|---|---|---|---|
| Binary | AUC | 0.716 ± 0.094 | 0.728 ± 0.086 |
| Binary | macro-F1 | 0.610 ± 0.067 | — |
| Five-way | macro-F1 | 0.191 ± 0.057 | — |

## Known limitations

- **The ceiling is the label, and it depends on the target.** An independent
  second reading of the whole cohort (262 of 266 cases) agreed with the
  reference on 88.2% of cases for the common-versus-variant distinction these
  models are trained on (Cohen's kappa 0.627), but on only 63.4% over the five
  classes (kappa 0.445). The binary model rests on substantial agreement; the
  five-way model does not.
- **The trifurcated category is not reproduced by a second reader at all.** In
  262 cases the second reader never used that label once, assigning seven of
  the eleven reference trifurcated cases to circular. Treat any trifurcated
  output as a claim about the reference reader, not about the anatomy.
- **At the operating point the binary model found 13 of 45 variants, at a
  precision of 0.34.** Read as a screening aid, it misses most of what it is
  looking for.
- **Three of the eight inputs are not reproducible under perturbation**
  (confluence degree ICC 0.29, Murray outflow dominance 0.27, total H1
  persistence 0.35). They carry effect-size information, not per-case values.
- **The rare classes are rare.** Twelve SSS-divergent and eleven trifurcated
  cases; every estimate for those classes is wide.
- **The SS-divergent stage of the cascade is close to a default**: its
  threshold, 11.8 mm, sits below the confluent group's median separation of
  18.2 mm.
- **Single centre, single reference reader, no temporal or external
  validation.** Nothing here says how it behaves on another scanner fleet or
  another reader's labels.
- **Topology does not isolate the circular type.** Persistent homology and the
  graph's own Betti number are elevated across all the uncommon
  configurations, tracking graded channel complexity rather than a ring.

## Fairness and subgroup analysis

No subgroup analysis by sex, age or any protected attribute was performed; the
cohort is a consecutive clinical series from one hospital and was not designed
to support one. Coverage of the junction-separation measures is not random:
the cases in which they exist have richer graphs than those in which they do
not, so any comparison restricted to them is conditioned on a subgroup.

## Ethics and data

The imaging data are pseudonymised clinical studies whose sharing is not
covered by the study's ethics approval. The repository ships a synthetic
phantom generator so the pipeline runs end to end with no patient data.

## Licence and citation

MIT for the code; see `CITATION.cff` for the paper and for the
VesselGraphCreator extractor this work is built on.
