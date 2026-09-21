"""The 22-measure panel, computed on the VesselGraphCreator graph.

Every measure here is derived from the graph and from the cropped label map.
The label map is used only to give each graph edge a sinus identity by
majority vote; no in-house centreline is involved at any point.

Families:
  geometry (12) angles, lateral direction cosines, degree, confluence radius,
                three junction separations, two left-right asymmetries
  topology  (6) graph endpoints and branch points, first Betti number, and
                three persistent-homology summaries computed on the mask
  drainage  (4) Murray-law outflow dominance, inflow/outflow area ratio, an
                SSS drainage-asymmetry index and a mixing index, both over
                shortest-resistance paths

See ``docs/descriptors.md`` for the definition, unit and expected range of
each one.
"""
from __future__ import annotations

import numpy as np

try:
    import networkx as nx
except ImportError:  # pragma: no cover
    nx = None

from .labels import L_SSS, L_STRAIGHT, L_TRANS, PROXIMAL_MM, SHELL_MM

MIN_RADIUS_MM = 0.2  # floor for the Poiseuille weighting, avoids 1/0


# --------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------
def _unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-9 else None


def _angle_deg(a, b):
    if a is None or b is None:
        return np.nan
    return float(np.degrees(np.arccos(np.clip(np.dot(a, b), -1.0, 1.0))))


def _label_at(point_mm, labels, spacing):
    idx = np.round(np.asarray(point_mm) / spacing).astype(int)
    idx = np.clip(idx, 0, np.array(labels.shape) - 1)
    return int(labels[idx[0], idx[1], idx[2]])


# --------------------------------------------------------------------------
# main entry point
# --------------------------------------------------------------------------
def panel_from_graph(graph: dict, labels: np.ndarray, spacing, confluence_vox) -> dict:
    """Compute the whole graph-derived panel for one case.

    Parameters
    ----------
    graph
        The ``{"nodes": [...], "edges": [...]}`` dict read from the ``.vvg``.
    labels
        The cropped label map, with the three sinus labels kept separate.
    spacing
        Voxel spacing in millimetres.
    confluence_vox
        Anchor position in cropped voxel coordinates.

    Returns a flat dict of measure name to value. A measure that cannot be
    computed is ``nan`` rather than absent, so the panel has the same keys for
    every case.
    """
    if nx is None:  # pragma: no cover
        raise ImportError("networkx is required for the graph measures")

    spacing = np.asarray(spacing, float)
    conf_mm = np.asarray(confluence_vox, float) * spacing
    nodes, edges = graph["nodes"], graph["edges"]
    if not nodes or not edges:
        return {}

    node_pos = {n["id"]: np.array(n["pos"], float) for n in nodes}

    # -- give every edge a sinus identity, by majority vote along its polyline
    for e in edges:
        polyline = e.get("skeletonVoxels") or []
        votes = [lab for lab in (_label_at(sv["pos"], labels, spacing) for sv in polyline)
                 if lab > 0]
        e["sinus_label"] = int(np.bincount(votes).argmax()) if votes else 0
        mids = np.array([sv["pos"] for sv in polyline]) if polyline else np.zeros((0, 3))
        e["mid_x"] = float(mids[:, 0].mean()) if len(mids) else np.nan
        e["side"] = ("L" if e["mid_x"] < conf_mm[0] else "R") \
            if e["sinus_label"] == L_TRANS else ""

    def edges_of(label, side=None):
        return [e for e in edges
                if e["sinus_label"] == label and (side is None or e["side"] == side)]

    def polyline_points(edge_list):
        pts, rad = [], []
        for e in edge_list:
            for sv in (e.get("skeletonVoxels") or []):
                pts.append(sv["pos"])
                rad.append(sv.get("avgDistToSurface", np.nan))
        return (np.array(pts) if pts else np.zeros((0, 3))), np.array(rad)

    def limb_direction(edge_list):
        """Mean direction from the confluence over a 4 to 25 mm shell."""
        pts, _ = polyline_points(edge_list)
        if len(pts) == 0:
            return None
        offsets = pts - conf_mm
        d = np.linalg.norm(offsets, axis=1)
        sel = (d >= SHELL_MM[0]) & (d <= SHELL_MM[1])
        if sel.sum() < 3:
            sel = d <= (d.min() + 20.0)
        if sel.sum() < 1:
            sel = np.ones(len(d), bool)
        return _unit(offsets[sel].mean(axis=0))

    def proximal_radius(edge_list, within_mm=PROXIMAL_MM):
        pts, rad = polyline_points(edge_list)
        if len(pts) == 0:
            return np.nan
        d = np.linalg.norm(pts - conf_mm, axis=1)
        sel = d <= within_mm
        if sel.sum() < 5:
            nearest = np.argsort(d)[:20]
            sel = np.zeros(len(d), bool)
            sel[nearest] = True
        vals = rad[sel]
        vals = vals[~np.isnan(vals)]
        return float(vals.mean()) if len(vals) else np.nan

    def total_volume(edge_list):
        return float(sum((sv.get("volume") or 0.0)
                         for e in edge_list for sv in (e.get("skeletonVoxels") or [])))

    e_sss = edges_of(L_SSS)
    e_str = edges_of(L_STRAIGHT)
    e_tl = edges_of(L_TRANS, "L")
    e_tr = edges_of(L_TRANS, "R")

    d_sss, d_str = limb_direction(e_sss), limb_direction(e_str)
    d_tl, d_tr = limb_direction(e_tl), limb_direction(e_tr)

    f: dict[str, float] = {}
    f["has_sss"] = len(e_sss) > 0
    f["has_straight"] = len(e_str) > 0
    f["has_trans_L"] = len(e_tl) > 0
    f["has_trans_R"] = len(e_tr) > 0

    # ---------------- geometry -------------------------------------------
    f["ang_transL_transR"] = _angle_deg(d_tl, d_tr)
    f["ang_sss_straight"] = _angle_deg(d_sss, d_str)
    a_l, a_r = _angle_deg(d_sss, d_tl), _angle_deg(d_sss, d_tr)
    f["sss_trans_ang_asym"] = (abs(a_l - a_r) / (a_l + a_r)
                               if not np.isnan(a_l) and not np.isnan(a_r) and (a_l + a_r) > 0
                               else np.nan)
    f["sss_lateral_dev"] = float(abs(d_sss[0])) if d_sss is not None else np.nan
    f["straight_lateral_dev"] = float(abs(d_str[0])) if d_str is not None else np.nan
    f["degree"] = float(sum(len(x) > 0 for x in (e_sss, e_str, e_tl, e_tr)))

    r_sss, r_str = proximal_radius(e_sss), proximal_radius(e_str)
    r_tl, r_tr = proximal_radius(e_tl), proximal_radius(e_tr)
    f["calib_sss"], f["calib_straight"] = r_sss, r_str
    f["calib_transL"], f["calib_transR"] = r_tl, r_tr
    f["calib_trans_asym"] = ((r_tl - r_tr) / (r_tl + r_tr)
                             if not np.isnan(r_tl) and not np.isnan(r_tr) and (r_tl + r_tr) > 0
                             else np.nan)

    vol_l, vol_r = total_volume(e_tl), total_volume(e_tr)
    f["trans_vol_L"], f["trans_vol_R"] = vol_l, vol_r
    f["trans_vol_asym"] = ((vol_l - vol_r) / (vol_l + vol_r)
                           if (vol_l + vol_r) > 0 else np.nan)

    # confluence radius: mean local radius within 3 mm of the anchor
    near = [sv.get("avgDistToSurface") for e in edges
            for sv in (e.get("skeletonVoxels") or [])
            if np.linalg.norm(np.array(sv["pos"]) - conf_mm) <= 3.0
            and sv.get("avgDistToSurface") is not None
            and not np.isnan(sv.get("avgDistToSurface", np.nan))]
    f["conf_radius"] = float(np.mean(near)) if near else np.nan

    # ---------------- junction separations (geodesic on the graph) --------
    g_len = nx.Graph()
    g_len.add_nodes_from(node_pos)
    for e in edges:
        g_len.add_edge(e["node1"], e["node2"], length=float(e["distance"]))

    def proximal_node(edge_list):
        best, best_d = None, np.inf
        for e in edge_list:
            for nid in (e["node1"], e["node2"]):
                d = np.linalg.norm(node_pos[nid] - conf_mm)
                if d < best_d:
                    best_d, best = d, nid
        return best

    def distal_node(edge_list):
        best, best_d = None, -1.0
        for e in edge_list:
            for nid in (e["node1"], e["node2"]):
                d = np.linalg.norm(node_pos[nid] - conf_mm)
                if d > best_d:
                    best_d, best = d, nid
        return best

    p_sss, p_str = proximal_node(e_sss), proximal_node(e_str)
    p_tl, p_tr = proximal_node(e_tl), proximal_node(e_tr)

    def geodesic(a, b):
        if a is None or b is None:
            return np.nan
        try:
            return float(nx.shortest_path_length(g_len, a, b, weight="length"))
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            return np.nan

    f["gap_sss_straight"] = geodesic(p_str, p_sss)

    def nearest_gap(a_nodes, b_nodes):
        cands = [geodesic(a, b) for a in a_nodes for b in b_nodes]
        cands = [c for c in cands if not np.isnan(c)]
        return float(min(cands)) if cands else np.nan

    f["gap_sss_trans"] = nearest_gap([p_sss], [p_tl, p_tr])
    f["gap_straight_trans"] = nearest_gap([p_str], [p_tl, p_tr])

    # ---------------- topology on the graph -------------------------------
    degree_count: dict = {}
    for e in edges:
        degree_count[e["node1"]] = degree_count.get(e["node1"], 0) + 1
        degree_count[e["node2"]] = degree_count.get(e["node2"], 0) + 1
    f["graph_endpoints"] = float(sum(1 for d in degree_count.values() if d == 1))
    f["graph_branchpoints"] = float(sum(1 for d in degree_count.values() if d >= 3))
    n_comp = nx.number_connected_components(g_len)
    f["betti1"] = float(len(edges) - len(nodes) + n_comp)

    # ---------------- drainage --------------------------------------------
    area_in = (r_sss ** 2 if not np.isnan(r_sss) else 0) + \
              (r_str ** 2 if not np.isnan(r_str) else 0)
    area_out = (r_tl ** 2 if not np.isnan(r_tl) else 0) + \
               (r_tr ** 2 if not np.isnan(r_tr) else 0)
    f["dr_io_ratio"] = area_in / area_out if area_out > 0 else np.nan

    q_l = r_tl ** 3 if not np.isnan(r_tl) else np.nan
    q_r = r_tr ** 3 if not np.isnan(r_tr) else np.nan
    f["dr_outflow_dominance"] = (abs(q_l - q_r) / (q_l + q_r)
                                 if not np.isnan(q_l) and not np.isnan(q_r) and (q_l + q_r) > 0
                                 else np.nan)

    # resistance-weighted graph, R = L / r^4
    g_res = nx.Graph()
    g_res.add_nodes_from(node_pos)
    for e in edges:
        radii = [sv.get("avgDistToSurface") for sv in (e.get("skeletonVoxels") or [])]
        radii = [r for r in radii if r is not None and not np.isnan(r)]
        r = max(np.mean(radii) if radii else 0.5, MIN_RADIUS_MM)
        weight = float(e["distance"]) / (r ** 4)
        u, v = e["node1"], e["node2"]
        if g_res.has_edge(u, v):
            g_res[u][v]["R"] = min(g_res[u][v]["R"], weight)
        else:
            g_res.add_edge(u, v, R=weight)

    n_sss_far = distal_node(e_sss) if e_sss else None
    n_str_far = distal_node(e_str) if e_str else None
    n_tl_far = distal_node(e_tl) if e_tl else None
    n_tr_far = distal_node(e_tr) if e_tr else None

    def path_resistance(a, b):
        if a is None or b is None or a == b:
            return np.nan
        try:
            return float(nx.dijkstra_path_length(g_res, a, b, weight="R"))
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            return np.nan

    res_l, res_r = path_resistance(n_sss_far, n_tl_far), path_resistance(n_sss_far, n_tr_far)
    if not np.isnan(res_l) and not np.isnan(res_r):
        cond_l, cond_r = 1.0 / max(res_l, 1e-6), 1.0 / max(res_r, 1e-6)
        f["dr_sss_asym"] = abs(cond_l / (cond_l + cond_r) - 0.5) * 2
    else:
        f["dr_sss_asym"] = np.nan

    try:
        path_sss = (nx.dijkstra_path(g_res, n_sss_far, n_tl_far, weight="R")
                    if n_sss_far is not None and n_tl_far is not None else [])
        path_str = (nx.dijkstra_path(g_res, n_str_far, n_tl_far, weight="R")
                    if n_str_far is not None and n_tl_far is not None else [])
        shared = len(set(path_sss) & set(path_str))
        union_len = max(len(set(path_sss) | set(path_str)), 1)
        f["dr_mixing_index"] = shared / union_len if (path_sss or path_str) else np.nan
    except (nx.NetworkXNoPath, nx.NodeNotFound):
        f["dr_mixing_index"] = np.nan

    return f


# --------------------------------------------------------------------------
# the eight measures the classifiers use
# --------------------------------------------------------------------------
DETECTOR_MEASURES = [
    "ang_transL_transR",     # how open the confluence is
    "sss_trans_ang_asym",    # sagittal-to-transverse angular asymmetry
    "sss_lateral_dev",       # lateral deviation of the SSS
    "graph_endpoints",       # higher-order branching
    "tda_H1_sum",            # closed-channel persistence, from the mask
    "dr_outflow_dominance",  # one-sided drainage
    "degree",                # limbs reaching the node
    "dr_io_ratio",           # inflow/outflow balance
]

FAMILY = {
    "ang_transL_transR": "geometry", "ang_sss_straight": "geometry",
    "sss_trans_ang_asym": "geometry", "sss_lateral_dev": "geometry",
    "straight_lateral_dev": "geometry", "degree": "geometry",
    "conf_radius": "geometry", "calib_trans_asym": "geometry",
    "trans_vol_asym": "geometry", "gap_sss_straight": "geometry",
    "gap_sss_trans": "geometry", "gap_straight_trans": "geometry",
    "graph_endpoints": "topology", "graph_branchpoints": "topology",
    "betti1": "topology", "tda_H1_n": "topology", "tda_H1_sum": "topology",
    "tda_H0_mean": "topology",
    "dr_outflow_dominance": "drainage", "dr_io_ratio": "drainage",
    "dr_sss_asym": "drainage", "dr_mixing_index": "drainage",
}

PANEL = list(FAMILY)
