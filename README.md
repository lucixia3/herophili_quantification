# torcula-graph

Automated graph-based morphometry of the torcular Herophili on CT angiography.

The torcular Herophili, the confluence where the superior sagittal and
straight sinuses hand cerebral venous return to the transverse sinuses, is
still described in radiology reports with visual typologies of three to seven
categories that disagree about where the categories begin. This repository
turns that visual label into something measurable: it takes a dural venous
sinus segmentation of a routine head CT angiogram and returns a structured
description of the confluence, 22 numbers with units, plus a classification
of its configuration.

```
segmentation ──▶ anchor and crop ──▶ vascular graph ──▶ 22 measures ──▶ phenotype
  (nnU-Net)        ±35 mm cube       VesselGraphCreator    3 families     + atypia flag
```

Every measure is computed on a graph produced by
[VesselGraphCreator](https://github.com/jqmcginnis/vessel_graph_pipeline)
(Voreen), a published and externally validated extractor that we use
unmodified. No in-house centreline is involved anywhere in the pipeline, so
the description does not depend on a skeletonisation only we have.

This is the code behind the paper listed in [Citation](#citation). Imaging
data cannot be shared under the study's ethics approval, but the repository
ships a synthetic phantom generator, so the whole pipeline runs end to end
with no patient data at all.

---

## Contents

- [Install](#install)
- [Quick start with no data](#quick-start-with-no-data)
- [Running it on your own cohort](#running-it-on-your-own-cohort)
- [What gets measured](#what-gets-measured)
- [What the pipeline does and does not do well](#what-the-pipeline-does-and-does-not-do-well)
- [Repository layout](#repository-layout)
- [Reproducing the paper](#reproducing-the-paper)
- [Citation](#citation)
- [License](#license)

---

## Install

Python 3.10 or newer.

```bash
git clone https://github.com/USER/torcula-graph.git
cd torcula-graph
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

`gudhi` is only needed for the three persistent-homology measures. If it will
not install on your platform, everything else still runs; those three columns
come back empty.

VesselGraphCreator is a separate install and is the one step that is not
`pip`. It ships inside Voreen, runs headlessly through `voreentool`, and
**[docs/voreen.md](docs/voreen.md) walks through it on Linux, macOS and
Windows**, including the Windows gzip quirk that silently produces a
zero-byte graph if you are not expecting it.

## Quick start with no data

```bash
cp config.example.yaml config.yaml
# edit the voreentool path in config.yaml, then:
python examples/run_synthetic_demo.py
```

This builds five phantom confluences, one per phenotype, runs the full
pipeline on each and prints the measures. It is the fastest way to confirm
that the install works and to see what the output looks like. Add
`--no-voreen` to stop after the crop and the mask-based measures if you have
not installed Voreen yet.

Expect the SSS-divergent phantom to show the highest `sss_lateral_dev`, the
SS-divergent phantom a non-zero `gap_sss_straight`, and loop persistence
(`tda_H1_sum`) to be zero in the confluent and SS-divergent phantoms and
non-zero in the other three. If those hold, the pipeline is wired up
correctly.

That last one is the paper's negative finding in miniature: the loop summary
goes up for anything structurally unusual, not specifically for the ring that
defines the circular type. Sweeping the ring on its own does behave, and it
is the cleanest check of the resolution floor:

```python
from torcula import phantoms, mask, topology
for d in (0, 2, 4, 6, 10):
    labels, spacing = phantoms.synthetic_confluence("circular", ring_diameter_mm=d)
    crop = mask.crop_from_array(labels, spacing)
    print(d, topology.persistence_measures(crop.union)["tda_H1_sum"])
# 0 -> 0.00   2 -> 0.00   4 -> 0.41   6 -> 1.00   10 -> 5.83
```

## Running it on your own cohort

You need two things.

**1. Segmentations.** One NIfTI per case in `data/segmentations/<pid>.nii.gz`,
containing at least these three labels:

| Label | Structure |
|------:|-----------|
| `2` | straight sinus |
| `5` | superior sagittal sinus |
| `6` | transverse sinuses, both sides under one label |

Other labels are ignored. Any segmentation source works; ours was an
nnU-Net model trained on cerebral veins. If your labels use different
integers, change them in `torcula/labels.py`.

**2. A label table.** `data/labels.csv` with columns `pid` and `label_gt`,
the phenotype code `1` to `5` (confluent, SSS-divergent, SS-divergent,
circular, trifurcated). To use the pipeline descriptively, without training
or evaluating a classifier, put any placeholder code in `label_gt` and run
only step 1.

Then:

```bash
cp config.example.yaml config.yaml    # point it at your data and voreentool
python scripts/01_extract.py          # crop, run Voreen, compute the panel
python scripts/02_describe.py         # morphometry by phenotype
python scripts/03_classify.py         # the three targets, cascade, calibration
python scripts/05_figures.py          # figures from the CSVs above
```

Step 1 is the slow one, a few seconds to a minute per case, almost all of it
Voreen. It caches per case in `work/<pid>/`, so it is safe to interrupt and
restart, and `--skip-voreen` re-reads graphs that are already there.

Technical validation is separate, because it re-runs the pipeline many times:

```bash
python scripts/04_validate.py phantom --sweep separation
python scripts/04_validate.py perturbation --n-cases 15 --repeats 3
```

## What gets measured

22 measures in three families. The full dictionary, with definition, unit,
expected range and known failure mode for each one, is in
**[docs/descriptors.md](docs/descriptors.md)**. In brief:

**Geometry (12).** The angle between the two transverse limbs and between the
SSS and the straight sinus; the SSS-to-transverse angular asymmetry; the
lateral direction cosine of the SSS and of the straight sinus, 0 at the
midline and 1 fully lateral; the confluence degree and radius; three junction
separations measured as geodesic distances along the graph; and the
left-right asymmetries of transverse calibre and volume.

**Topology (6).** Graph endpoints and branch points, the first Betti number,
and three persistent-homology summaries computed on the mask rather than the
graph, so they do not depend on the extractor.

**Drainage (4).** The confluence treated as a circuit, with proximal radii
from the graph's own local-radius estimate: outflow dominance under Murray's
law, the inflow/outflow area ratio, an SSS drainage-asymmetry index over
shortest-resistance paths weighted by Poiseuille resistance, and a mixing
index.

Eight of these, one per anatomical concept the taxonomy names, are the
classifier's inputs. They were fixed before any modelling, not chosen by
cross-validated performance:

```python
from torcula.measures import DETECTOR_MEASURES
# ang_transL_transR, sss_trans_ang_asym, sss_lateral_dev, graph_endpoints,
# tda_H1_sum, dr_outflow_dominance, degree, dr_io_ratio
```

## What the pipeline does and does not do well

Worth knowing before you trust a number.

**Reproducible under perturbation.** The transverse limb angle (ICC 0.91),
the graph endpoint count (0.77), the SSS lateral direction cosine (0.72) and
the inflow/outflow ratio (0.68), measured by re-running the whole pipeline
under rotation, resampling and one-voxel erosion or dilation.

**Not reproducible.** Confluence degree (0.29), Murray outflow dominance
(0.27) and total `H1` persistence (0.36). Read these as effect sizes, not as
per-case values.

**Undefined in many cases.** Junction separations exist only where the graph
connects the two limbs. In the paper's cohort the SSS-to-straight separation
was defined in 122 of 266 cases, and the drainage asymmetry and mixing index
in fewer still, because they need a shortest-resistance path across a graph
that is sometimes fragmented. These come back as `nan`, never as a silent
zero, and the coverage should be reported alongside any value.

**Degenerate by construction.** `gap_sss_trans` is exactly zero whenever the
SSS and transverse limbs attach to the same graph node, which is most cases.
`degree` saturates at 4. Both are estimator limits to be redesigned, not
findings about anatomy.

**Below the resolution floor.** VesselGraphCreator merges a segment shorter
than `minBulgeSize` (3 mm) into its neighbour, so junction separations below
roughly 2.75 mm come back undefined rather than imprecise. Real confluence
separations are an order of magnitude above this, so it rarely bites, but it
is a hard floor rather than a gradual loss of precision.

**Not isolated by topology.** Neither persistent homology nor the graph's own
Betti number separates the circular phenotype from the others. Both are
elevated across all the uncommon configurations, tracking graded channel
complexity rather than an anatomical ring. If you were hoping to detect a
circular confluence with a loop count, this repository is the evidence that
it does not work at CT angiography resolution.

## Repository layout

```
torcula/
  labels.py      label constants, phenotype codes, region geometry
  mask.py        anchoring and cropping the confluence out of a whole-head mask
  voreen.py      driving voreentool, reading the .vvg graph back
  measures.py    the 22 measures, computed on the graph
  topology.py    persistent homology on the mask
  stats.py       Kruskal-Wallis, Holm post-hoc, BH-FDR, effect sizes, ICC(1)
  models.py      folds, balanced forest, nested threshold, rule cascade,
                 Nadeau-Bengio corrected paired t-test
  phantoms.py    synthetic confluences of known geometry
  config.py      paths and settings, from YAML or the environment

scripts/
  01_extract.py  crop, run Voreen, compute the panel for a whole cohort
  02_describe.py morphometry by phenotype
  03_classify.py the three targets, the cascade, calibration, contribution
  04_validate.py phantom sweeps and perturbation ICC
  05_figures.py  the paper's figures from the result CSVs

voreen/
  vesselgraph_workspace.vws   the VesselGraphCreator workspace, unmodified
                              apart from four placeholder paths

examples/run_synthetic_demo.py   the whole pipeline on phantoms
docs/                            descriptor dictionary, Voreen setup, reproduction
tests/                           a fast check that the measures behave
```

## Reproducing the paper

[docs/reproduce.md](docs/reproduce.md) lists the exact commands, the random
seeds and the numbers each step should print. Two design choices there are
easy to undo by accident and worth repeating here:

- **The panel is fixed before the statistics.** The Benjamini-Hochberg
  correction spans all 22 measures. Selecting measures first and correcting
  afterwards gives q values that mean nothing.
- **Every threshold is chosen inside the training fold.** Both the forest's
  operating point and the cascade's four thresholds. Tuning on the data that
  scores you inflates macro-F1 by a visible margin in this cohort.

## Citation

If you use this code, please cite the paper:

> Borrego L, Zhang H, García-Hidalgo C, de Anta-Azkarate I, Molina R,
> Granell E, Mata C, Giraldo BF, Munuera J. From visual typology to computable
> anatomy: graph-based morphometry of the torcular Herophili on CT
> angiography. *Under review.*

and the graph extractor it is built on:

> Paetzold JC, McGinnis J, Shit S, et al. Whole Brain Vessel Graphs: A Dataset
> and Benchmark for Graph Learning and Neuroscience (VesselGraph). NeurIPS
> Datasets and Benchmarks, 2021. arXiv:2108.13233

`CITATION.cff` has both in machine-readable form.

## License

MIT, see [LICENSE](LICENSE). The Voreen workspace in `voreen/` is derived from
the [vessel_graph_pipeline](https://github.com/jqmcginnis/vessel_graph_pipeline)
project and carries its original license.

## Acknowledgements

Supported in part by the SEARCH initiative, funded by the Innovative Health
Initiative Joint Undertaking (IHI JU) under Grant Agreement No. 101172997.
