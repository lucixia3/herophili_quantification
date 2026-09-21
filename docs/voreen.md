# Installing and running VesselGraphCreator

VesselGraphCreator is a Voreen processor. Voreen is a C++ volume-rendering
framework, so this is the one dependency that is not a `pip install`. You
need the `voreentool` binary, which runs a workspace headlessly, and nothing
else: the pipeline never opens the Voreen GUI.

The workspace this repository ships, `voreen/vesselgraph_workspace.vws`, is
the one from the
[vessel_graph_pipeline](https://github.com/jqmcginnis/vessel_graph_pipeline)
project, unchanged apart from four placeholder paths that
`torcula.voreen.write_workspace` rewrites for each case:

```
/home/voreen_data/volume.nii      the cropped binary mask to process
/home/voreen_data/nodes.csv       node list out
/home/voreen_data/edges.csv       edge list out
/home/voreen_data/graph.vvg.gz    the full graph out
```

Do not edit these by hand. The pipeline writes a per-case copy of the
workspace into `work/<pid>/ws.vws` and leaves the template alone.

---

## Linux

Prebuilt nightly binaries are the quickest route:

```bash
wget https://www.uni-muenster.de/Voreen/download/voreen-src-unix-nightly.tar.gz
tar -xzf voreen-src-unix-nightly.tar.gz
# voreentool lands in bin/
```

Building from source is documented in the
[vessel_graph_pipeline install notes](https://github.com/jqmcginnis/vessel_graph_pipeline/tree/main/installation),
which cover the Qt and Boost versions Voreen expects.

Headless servers need an OpenGL context. Either run under `xvfb`:

```bash
xvfb-run -a python scripts/01_extract.py
```

or use a machine with a GPU and a working `libGL`. The pipeline passes
`--opengl` to `voreentool`; without a context it exits immediately and you
get "voreen returned 1, no graph" for every case.

## macOS

No official binary. Build from source following the Voreen instructions, or
run the Linux build inside Docker with an `xvfb` entrypoint, which is what we
would suggest if you only need to process a cohort once.

## Windows

Download the Windows release, unpack it, and point `voreentool` in your
`config.yaml` at `voreentool.exe` inside the unpacked folder:

```yaml
voreentool: C:/Users/you/voreen-5.3.0-windows/voreentool.exe
```

**One quirk to know about.** The `VesselGraphSave` processor logs
`Saved graph to ...graph.vvg.gz` and then exits. On the Windows builds we
tested, the gzip stream is never flushed before the process ends, so the file
on disk is zero bytes and the log is lying to you. Writing the graph
uncompressed avoids it entirely, which is why `torcula.voreen` rewrites the
placeholder to a plain `.vvg` path on every platform. If you adapt the
workspace yourself, keep the output uncompressed.

---

## Checking the install

```bash
python examples/run_synthetic_demo.py --config config.yaml
```

Five phantom confluences, one per phenotype, through the whole pipeline. If
the graph comes back, the install is fine. If you see "voreen returned N, no
graph":

| Symptom | Likely cause |
|---|---|
| returns immediately, exit code 1 | no OpenGL context; try `xvfb-run` |
| runs, but `graph.vvg` is 0 bytes | the gzip quirk above; check the output path has no `.gz` |
| runs, but no `nodes.csv` either | wrong `voreentool` path, or the workspace paths were not rewritten |
| times out | raise `voreen_timeout` in the config; large crops on slow disks can exceed 300 s |

`work/<pid>/run.log` holds Voreen's own log for that case and is the first
place to look.

---

## What the processor actually returns

The `.vvg` is JSON. Each edge carries `skeletonVoxels`, the full centreline
polyline, with a position, a local radius (`avgDistToSurface`) and a volume
at every skeleton point, not just the two endpoint nodes.

This detail matters more than it sounds. An earlier version of this pipeline
estimated each limb's direction from the two graph nodes alone, and the
resulting angles had essentially no correlation with a conventional
centreline. Using the full polyline recovers moderate-to-strong agreement.
If you adapt this code to another graph extractor, check that you can get the
polyline, not only the topology.

Two default settings are load-bearing:

- `minBulgeSize = 3 mm`. Segments shorter than this are merged into a
  neighbour. This is the hard floor on junction separation, which is why
  separations below roughly 2.75 mm come back undefined rather than small.
- The graph is built on the binary mask only. Sinus identity is assigned
  afterwards, in `torcula.measures`, by majority vote of the segmentation
  label along each edge's polyline.
