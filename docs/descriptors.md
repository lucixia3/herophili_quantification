# Descriptor dictionary

Every measure the pipeline produces, with its definition, unit, the part of
the input it depends on, and what makes it fail. Column names match the
output of `scripts/01_extract.py` exactly.

Three things are true of all of them:

- They are computed on the graph that VesselGraphCreator builds from the
  cropped mask, except the three `tda_*` measures, which are computed on the
  mask itself.
- Positions are in millimetres in the cropped volume's own frame, relative to
  the confluence anchor.
- A measure that cannot be computed is `nan`. None of them silently fall back
  to zero, with one exception noted below (`gap_sss_trans`), where zero is a
  real value that happens to dominate.

---

## Geometry (12)

### `ang_transL_transR`
Angle between the two transverse limbs, in degrees. Each limb direction is
the mean unit vector from the confluence to every centreline point inside a
4 to 25 mm shell, which is wide enough to be stable and narrow enough to stay
inside the confluence. How open the confluence is.
Typical range 60 to 110 degrees. Perturbation ICC 0.91.

### `ang_sss_straight`
Angle between the SSS and the straight sinus, same construction. Distinctly
lower in trifurcated confluences.
Typical range 70 to 95 degrees.

### `sss_trans_ang_asym`
`|a_L - a_R| / (a_L + a_R)`, where `a_L` and `a_R` are the angles from the
SSS to each transverse limb. Dimensionless, 0 when the SSS sits symmetrically
between the two, rising as it swings towards one.
Perturbation ICC 0.63.

### `sss_lateral_dev`
Absolute x component of the SSS limb direction, so 0 in the midsagittal plane
and 1 fully lateral. This is the single measure that most cleanly separates
the SSS-divergent phenotype.
Range 0 to 1. Perturbation ICC 0.72.

### `straight_lateral_dev`
The same for the straight sinus. Separates the SS-divergent phenotype from
confluent, though with a small effect.

### `degree`
Number of the four expected limbs (SSS, straight, left transverse, right
transverse) that the graph actually reaches.
**Saturates.** In a well-segmented cohort this is 4 almost everywhere, so it
carries very little information. Kept because it is the natural reading of
"how many limbs reach the node" and because its saturation is itself worth
reporting. Perturbation ICC 0.29.

### `conf_radius`
Mean local radius (`avgDistToSurface`) over every centreline point within
3 mm of the anchor, in millimetres. The calibre of the confluence itself.
Typical range 2 to 3 mm.

### `calib_trans_asym`
`(r_L - r_R) / (r_L + r_R)` on the proximal radii of the two transverse
limbs, each the mean local radius within 8 mm of the confluence. Signed, so
negative means the right transverse is larger.

### `trans_vol_asym`
The same ratio on the summed per-point volumes of each transverse limb.

### `gap_sss_straight`
Geodesic distance along the graph, in millimetres, between the proximal node
of the SSS and the proximal node of the straight sinus. This is the measure
that separates confluent from SS-divergent confluences, and the one with the
largest effect size in the panel.
**Undefined when the graph does not connect the two.** In the paper's cohort
that was 144 of 266 cases. Always report the coverage with the value.
**Floor at about 2.75 mm**, because VesselGraphCreator merges a segment
shorter than `minBulgeSize` (3 mm) into its neighbour, at which point the
separation stops existing rather than becoming imprecise.

### `gap_sss_trans`
Shortest geodesic from the proximal SSS node to either transverse node.
**Zero whenever the two limbs attach to the same graph node**, which is most
cases, so the distribution is a spike at zero with a tail. Informative only
for trifurcated confluences. Treat it as an indicator, not a distance.

### `gap_straight_trans`
The same from the straight sinus. Same caveat.

---

## Topology (6)

### `graph_endpoints`
Nodes of degree 1 in the whole graph. Higher-order branching raises it, but
so does mask roughness, which is why it counts far more than the four limbs
the anatomy has.
Typical range 10 to 20. Perturbation ICC 0.77.

### `graph_branchpoints`
Nodes of degree 3 or more.

### `betti1`
First Betti number of the graph, `E - N + C` on the multigraph, so parallel
edges between the same pair of nodes each count as a cycle. This is the
direct graph-theoretic loop count.
**Does not isolate the circular phenotype.** In the paper's cohort it was
significant on the omnibus test but circular was indistinguishable from every
other phenotype pairwise.

### `tda_H1_n`, `tda_H1_sum`, `tda_H0_mean`
Persistent homology of the sinus union: number of `H1` generators, total `H1`
persistence and mean `H0` persistence. Computed on a cubical complex from the
sub-level filtration of the negative Euclidean distance transform, after
resampling the mask so its longest axis is 48 voxels. The distance transform
is taken on that 48-voxel grid without voxel spacing, so persistence is in
**grid units** (about 0.9 to 1.3 mm each), not millimetres.
Because they are computed on the mask they are independent of the graph
extractor, but for the same reason they respond to the mask's roughness and
extent. They behave as channel-complexity indices: elevated in all the
uncommon configurations, highest in trifurcated, not specific to the
anatomical ring that defines the circular type.
`tda_H1_sum` perturbation ICC 0.36.

---

## Drainage (4)

All four treat the confluence as a circuit with two inflows (SSS, straight
sinus) and two outflows (left and right transverse), using proximal radii `r`
from the graph's own local-radius estimate within 8 mm of the confluence.
Murray's law is an arterial minimum-work principle; it is used here as a
first-order approximation, not as a flow model for the valveless dural
sinuses.

### `dr_outflow_dominance`
`|r_L^3 - r_R^3| / (r_L^3 + r_R^3)`, the Murray-law flow split between the
two transverse sinuses. Dimensionless, 0 for symmetric outflow, 1 for
entirely one-sided.
**Flat across phenotypes in the paper's cohort** and the least reproducible
measure in the panel (ICC 0.27).

### `dr_io_ratio`
`(r_SSS^2 + r_straight^2) / (r_transL^2 + r_transR^2)`, the ratio of inflow
to outflow cross-sectional area. Perturbation ICC 0.68.

### `dr_sss_asym`
Asymmetry of SSS drainage over shortest-resistance paths, with each edge
weighted by Poiseuille resistance `R = L / r^4`. Conductances to the two
transverse sinuses are compared as `|f_L - 0.5| * 2`, so 0 is an even split.
**Undefined when no path exists** on a fragmented graph, which was most cases
in the paper's cohort.

### `dr_mixing_index`
Fraction of nodes shared between the SSS and straight-sinus
shortest-resistance paths to the same transverse sinus: how much the two
inflows funnel through common channel before separating.
**Undefined more often than any other measure.**

---

## Bookkeeping columns

| Column | Meaning |
|---|---|
| `pid` | case identifier, from the label table |
| `label_gt` | reference-standard phenotype code, 1 to 5 |
| `valid` | 1 if the case produced a usable graph |
| `note` | why it did not, when `valid` is 0 |
| `anchor_mode` | 1 SSS occipital apex, 2 straight-sinus fallback, 0 centroid |
| `has_sss`, `has_straight`, `has_trans_L`, `has_trans_R` | which limbs the graph found |
| `calib_sss`, `calib_straight`, `calib_transL`, `calib_transR` | proximal radii, mm |
| `trans_vol_L`, `trans_vol_R` | summed per-point volumes of each transverse limb |
| `graph_n_nodes`, `graph_n_edges`, `graph_betti1`, … | raw counts from the CSV output, for cross-checking |

`anchor_mode` is worth watching. A cohort in which the fallback fires often
has an SSS segmentation problem, not a confluence that is hard to anchor.
