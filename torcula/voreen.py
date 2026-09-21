"""Running VesselGraphCreator (Voreen) on a cropped confluence mask.

Voreen is driven through ``voreentool``, its headless command-line front end,
with the workspace in ``voreen/vesselgraph_workspace.vws``. The workspace
carries four placeholder paths that are rewritten per case before the run.

One Windows-specific detail is worth knowing: the ``VesselGraphSave``
processor reports that it saved a gzipped graph, but on the Windows builds we
tested the gzip stream is never flushed before the process exits, leaving a
zero-byte file. Writing the graph uncompressed (``graph.vvg``) avoids this.
The placeholder in the workspace is therefore rewritten to a plain ``.vvg``
path on every platform, for consistency.
"""
from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

PLACEHOLDERS = {
    "volume": "/home/voreen_data/volume.nii",
    "nodes": "/home/voreen_data/nodes.csv",
    "edges": "/home/voreen_data/edges.csv",
    "graph": "/home/voreen_data/graph.vvg.gz",
}


@dataclass
class VoreenOutputs:
    workspace: Path
    nodes_csv: Path
    edges_csv: Path
    vvg: Path


def write_workspace(template: Path, case_dir: Path, volume: Path) -> VoreenOutputs:
    """Rewrite the workspace template for one case."""
    case_dir = Path(case_dir)
    case_dir.mkdir(parents=True, exist_ok=True)
    out = VoreenOutputs(workspace=case_dir / "ws.vws",
                        nodes_csv=case_dir / "nodes.csv",
                        edges_csv=case_dir / "edges.csv",
                        vvg=case_dir / "graph.vvg")
    text = Path(template).read_text(encoding="utf-8")
    for key, path in (("volume", volume), ("nodes", out.nodes_csv),
                      ("edges", out.edges_csv), ("graph", out.vvg)):
        text = text.replace(PLACEHOLDERS[key], str(Path(path).resolve()).replace("\\", "/"))
    out.workspace.write_text(text, encoding="utf-8")
    return out


def run_voreentool(voreentool: Path, outputs: VoreenOutputs, case_dir: Path,
                   timeout: int = 300) -> int:
    """Run voreentool headlessly on one workspace. Returns its exit code."""
    voreentool = Path(voreentool)
    cmd = [
        str(voreentool), "--workspace", str(outputs.workspace),
        "--trigger-volumesaves", "--trigger-geometrysaves", "--trigger-imagesaves",
        "--trigger-all-actions", "--opengl",
        "--workdir", str(case_dir), "--tempdir", str(case_dir),
        "--cachedir", str(case_dir),
        "--logLevel", "error", "--logFile", str(Path(case_dir) / "run.log"),
    ]
    try:
        result = subprocess.run(cmd, cwd=str(voreentool.parent),
                                capture_output=True, text=True, timeout=timeout)
        return result.returncode
    except subprocess.TimeoutExpired:
        return -1


def read_vvg(path) -> dict | None:
    """Read the ``.vvg`` JSON graph. Returns ``{"nodes": [...], "edges": [...]}``.

    Each edge carries ``skeletonVoxels``, the full centreline polyline with a
    position, a local radius (``avgDistToSurface``) and a volume at every
    skeleton point. Using the polyline rather than the two endpoint nodes is
    what makes the angular measures agree with a conventional centreline.
    """
    path = Path(path)
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())["graph"]
    except Exception:
        return None


def graph_summary(nodes_csv, edges_csv) -> dict | None:
    """Node, edge and cycle counts from the CSV output.

    The first Betti number is ``E - N + C`` on the multigraph, so parallel
    edges between the same pair of nodes count as separate cycles, which is
    what a duplicated channel at the confluence actually is.
    """
    nodes_csv, edges_csv = Path(nodes_csv), Path(edges_csv)
    if not nodes_csv.exists() or not edges_csv.exists():
        return None
    nodes = pd.read_csv(nodes_csv, sep=";")
    edges = pd.read_csv(edges_csv, sep=";")
    if len(nodes) == 0:
        return dict(n_nodes=0, n_edges=0, betti1=0, n_junctions=0,
                    n_endpoints=0, n_border_nodes=0)
    g = nx.MultiGraph()
    g.add_nodes_from(nodes["id"])
    for _, row in edges.iterrows():
        g.add_edge(int(row["node1id"]), int(row["node2id"]))
    n_nodes = g.number_of_nodes()
    n_edges = g.number_of_edges()
    n_components = nx.number_connected_components(g)
    degree = dict(g.degree())
    return dict(
        n_nodes=n_nodes,
        n_edges=n_edges,
        betti1=n_edges - n_nodes + n_components,
        n_junctions=sum(1 for d in degree.values() if d >= 3),
        n_endpoints=sum(1 for d in degree.values() if d == 1),
        n_border_nodes=int(nodes["isAtSampleBorder"].sum())
        if "isAtSampleBorder" in nodes else np.nan,
    )
