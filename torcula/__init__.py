"""torcula-graph: automated graph-based morphometry of the torcular Herophili.

The pipeline takes a dural venous sinus segmentation of a head CT angiogram
and returns a structured, measurable description of the venous confluence:

    segmentation -> anchor and crop -> vascular graph -> 22 measures -> phenotype

Typical use, one case at a time::

    from torcula import mask, voreen, measures, topology

    crop = mask.crop_from_nifti("case.nii.gz")
    mask.save_crop_nifti(crop, "work/case/vol.nii")
    outputs = voreen.write_workspace("voreen/vesselgraph_workspace.vws",
                                     "work/case", "work/case/vol.nii")
    voreen.run_voreentool("/opt/voreen/voreentool", outputs, "work/case")
    graph = voreen.read_vvg(outputs.vvg)
    panel = measures.panel_from_graph(graph, crop.labels, crop.spacing,
                                      crop.confluence)
    panel.update(topology.persistence_measures(crop.union))

For whole cohorts, use the numbered scripts in ``scripts/`` instead.
"""

__version__ = "1.0.0"

from . import labels, mask, measures, models, phantoms, stats, topology, voreen  # noqa: F401

__all__ = ["labels", "mask", "measures", "models", "phantoms", "stats",
           "topology", "voreen", "__version__"]
