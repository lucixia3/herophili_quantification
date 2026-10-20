<div align="center">

# 🧠 Herophili Quantification

### From a visual label to 22 numbers: graph-based morphometry of the torcular Herophili on CT angiography

[![tests](https://github.com/lucixia3/herophili_quantification/actions/workflows/tests.yml/badge.svg)](https://github.com/lucixia3/herophili_quantification/actions/workflows/tests.yml)
![python](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)
![license](https://img.shields.io/badge/license-MIT-green)
![status](https://img.shields.io/badge/paper-under%20review-orange)
![data](https://img.shields.io/badge/patient%20data-none%20included-lightgrey)

</div>

---

## 💡 The idea

The torcular Herophili is where the superior sagittal and straight sinuses hand
cerebral venous return to the transverse sinuses. Radiology reports still
describe it with typologies of three to seven categories that disagree about
where one category ends and the next begins.

This repository replaces the label with measurements. Give it a dural venous
sinus segmentation from a routine head CT angiogram and it returns **22
measures with units** plus a **common-versus-variant** classification.

```mermaid
flowchart LR
    A["🩻 Sinus segmentation<br/>(nnU-Net)"] --> B["✂️ Anchor and crop<br/>±35 mm cube"]
    B --> C["🕸️ Vascular graph<br/>VesselGraphCreator"]
    C --> D["📐 22 measures<br/>geometry · topology · drainage"]
    D --> E["🏷️ Phenotype<br/>+ atypia flag"]
```

Every graph comes from [VesselGraphCreator](https://github.com/jqmcginnis/vessel_graph_pipeline)
(Voreen), a published extractor used **unmodified**. No in-house centreline is
involved, so nothing depends on a skeletonisation only we have.

## 🔬 What the paper found

> *The five-type torcular Herophili taxonomy is only moderately reproducible:
> a graph-based CT angiography study.* 266 consecutive CT angiograms, two
> blinded neuroradiologists.

| | Result |
|---|---|
| Five-type agreement between readers | **63.4 %** (Cohen's κ = 0.445) |
| Common vs variant agreement | **88.2 %** (κ = 0.627, Gwet's AC₁ = 0.827) |
| Measures that differ across phenotypes | **12 of 22** |
| Threshold rule / random forest AUC | 0.716 / 0.728 |
| Forest vs second reader on 45 variants | 13 detected (precision 0.34) vs 36 (0.62) |

**Take-away:** the finer categories of the taxonomy are not reliable. Common vs
variant is. Confluence anatomy is better reported as continuous measurements,
which routine CT angiography can provide.

## 🚀 Try it in two minutes, no patient data needed

```bash
git clone https://github.com/lucixia3/herophili_quantification.git
cd herophili_quantification
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python examples/run_synthetic_demo.py --no-voreen      # phantom confluences, one per phenotype
python -m pytest tests                                 # fast sanity check
```

`--no-voreen` stops after the crop and the mask-based measures. For the full
pipeline install Voreen once, following [docs/voreen.md](docs/voreen.md)
(Linux, macOS, Windows), then drop the flag. `gudhi` is optional and only
needed for the three persistent-homology measures.

## 🧪 On your own cohort

You need one NIfTI per case in `data/segmentations/<pid>.nii.gz` with labels
`2` straight sinus, `5` superior sagittal sinus, `6` transverse sinuses, and a
`data/labels.csv` with `pid` and `label_gt` (1 confluent, 2 SSS-divergent,
3 SS-divergent, 4 circular, 5 trifurcated).

```bash
cp config.example.yaml config.yaml     # point it at your data and voreentool
python scripts/01_extract.py           # crop, run Voreen, compute the 22 measures
python scripts/02_describe.py          # morphometry and effects by phenotype
python scripts/03_classify.py          # rule, forest, cascade, calibration
python scripts/05_figures.py           # figures
```

## 📐 The 22 measures

| Family | # | Examples |
|---|:-:|---|
| **Geometry** | 12 | limb angles, lateral deviation, junction separations, left-right asymmetry |
| **Topology** | 6 | endpoints, branch points, Betti number, persistent homology |
| **Drainage** | 4 | outflow dominance (Murray), inflow/outflow ratio, Poiseuille asymmetry, mixing |

The full dictionary, with definition, unit, range and failure mode of each
measure, is in **[docs/descriptors.md](docs/descriptors.md)**.

## ⚠️ Read before trusting a number

- **Reproducible under perturbation:** transverse limb angle (ICC 0.91), graph
  endpoints (0.77), SSS lateral deviation (0.72), inflow/outflow ratio (0.68).
- **Not reproducible per case:** confluence degree (0.29), outflow dominance
  (0.27), total H₁ persistence (0.36). Use them as effect sizes only.
- **Undefined in many cases:** junction separations need a connected graph
  (SSS-straight defined in 122 of 266). They return `nan`, never a silent zero.
- **Persistence is in grid units**, about 0.9 to 1.3 mm each, not millimetres.
- **Topology does not isolate the circular type.** Loop counts rise for any
  uncommon configuration; they do not detect an anatomical ring at CT
  angiography resolution.

More in [MODEL_CARD.md](MODEL_CARD.md) and [docs/reproduce.md](docs/reproduce.md).

## 🗂️ Layout

```
torcula/      the package: mask, voreen, measures, topology, stats, models, phantoms
scripts/      01 extract · 02 describe · 03 classify · 04 validate · 05 figures
voreen/       VesselGraphCreator workspace (four placeholder paths)
examples/     synthetic end-to-end demo
docs/         descriptors, Voreen setup, reproduction steps
tests/        fast checks
```

## 🔒 Data and weights

Imaging data are pseudonymised clinical studies and cannot be shared under the
study's ethics approval (IIB Sant Pau, IIBSP-HOP-2021-01); they are available
from the corresponding author on reasonable request. The weights of the
in-house sinus segmentation model are not released here and will accompany the
companion segmentation manuscript.

## 📝 Citation

> Borrego L, García-Hidalgo C, Zhang H, Bolukcu A, de Anta-Azkarate I, Granell E,
> Mata C, Giraldo BF, Munuera J. The five-type torcular Herophili taxonomy is
> only moderately reproducible: a graph-based CT angiography study. *Under review.*

Please also cite the extractor this builds on: Paetzold et al., *Whole Brain
Vessel Graphs*, NeurIPS Datasets and Benchmarks 2021 (arXiv:2108.13233).
`CITATION.cff` has both in machine-readable form.

## 📄 License

MIT, see [LICENSE](LICENSE). The Voreen workspace in `voreen/` derives from
[vessel_graph_pipeline](https://github.com/jqmcginnis/vessel_graph_pipeline).
