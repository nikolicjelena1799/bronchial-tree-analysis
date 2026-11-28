import csv
import math
import sys
from itertools import permutations
from pathlib import Path

import networkx as nx
import numpy as np
from scipy import ndimage

VOXEL_MM = 0.5
AIR_VISCOSITY = 1.9e-5
RELIABLE_VOXELS = 3.0
N_SAMPLES = 11


def load_tree(graphml_path):
    g = nx.read_graphml(graphml_path)
    coords, levels = {}, {}
    for node, data in g.nodes(data=True):
        coords[node] = np.array([float(data["x"]), float(data["y"]), float(data["z"])])
        levels[node] = int(float(data.get("level", 0)))
    return g, coords, levels


def load_mask(npz_path):
    with np.load(npz_path) as archive:
        key = "arr_0" if "arr_0" in archive.files else archive.files[0]
        return archive[key] > 0


def choose_axis_order(coords, mask):
    points = np.array(list(coords.values()))
    best, best_fraction = (0, 1, 2), -1.0
    for perm in permutations(range(3)):
        idx = np.rint(points[:, perm]).astype(int)
        inside = np.all((idx >= 0) & (idx < np.array(mask.shape)), axis=1)
        filled = np.zeros(len(idx), dtype=bool)
        valid = idx[inside]
        filled[inside] = mask[valid[:, 0], valid[:, 1], valid[:, 2]]
        if filled.mean() > best_fraction:
            best, best_fraction = perm, float(filled.mean())
    return best, best_fraction


def _values(dist, points):
    return ndimage.map_coordinates(dist, np.asarray(points, dtype=float).T, order=1,
                                   mode="constant", cval=0.0)


def section_centre(dist, p, e1, e2, max_search=6.0):
    v = float(_values(dist, [p])[0])
    if v <= 0:
        for radius in np.arange(1.0, max_search + 0.5, 1.0):
            angles = np.linspace(0, 2 * np.pi, int(8 * radius), endpoint=False)
            candidates = p + radius * (np.cos(angles)[:, None] * e1 + np.sin(angles)[:, None] * e2)
            vals = _values(dist, candidates)
            if vals.max() > 0:
                k = int(np.argmax(vals))
                p, v = candidates[k], float(vals[k])
                break
        else:
            return float("nan")
    directions = np.array([np.cos(a) * e1 + np.sin(a) * e2
                           for a in np.linspace(0, 2 * np.pi, 8, endpoint=False)])
    step = 1.0
    for _ in range(200):
        candidates = p + step * directions
        vals = _values(dist, candidates)
        k = int(np.argmax(vals))
        if vals[k] > v + 1e-6:
            p, v = candidates[k], float(vals[k])
        elif step > 0.125:
            step /= 2
        else:
            break
    c = np.rint(p).astype(int)
    block = dist[tuple(slice(max(ci - 1, 0), ci + 2) for ci in c)]
    return float(block.max()) if block.size else v


def radius_samples(dist, a, b):
    axis = b - a
    length = float(np.linalg.norm(axis))
    if length == 0:
        return []
    d = axis / length
    helper = np.eye(3)[int(np.argmin(np.abs(d)))]
    e1 = np.cross(d, helper)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(d, e1)
    vals = [section_centre(dist, a + t * axis, e1, e2) for t in np.linspace(0.25, 0.75, N_SAMPLES)]
    return [v for v in vals if not math.isnan(v) and v > 0]


def poiseuille(length_mm, radius_mm):
    if not radius_mm or math.isnan(radius_mm) or radius_mm <= 0:
        return float("nan")
    return 8.0 * AIR_VISCOSITY * length_mm * 1e-3 / (math.pi * (radius_mm * 1e-3) ** 4)


def murray_exponent(parent_radius, child_radii):
    q = np.array(child_radii) / parent_radius
    if np.any(q >= 1.0) or np.any(q <= 0):
        return None
    f = lambda n: float(np.sum(q ** n) - 1.0)
    low, high = 0.01, 20.0
    if f(high) > 0:
        return None
    for _ in range(80):
        mid = 0.5 * (low + high)
        low, high = (mid, high) if f(mid) > 0 else (low, mid)
    return 0.5 * (low + high)


def analyse(tree_path, mask_path):
    g, coords, levels = load_tree(tree_path)
    if g.number_of_nodes() < 2:
        raise ValueError("tree with fewer than 2 nodes")
    mask = load_mask(mask_path)
    order, fraction_inside = choose_axis_order(coords, mask)
    dist = ndimage.distance_transform_edt(mask).astype(np.float32)
    labels, n_components = ndimage.label(mask)
    sizes = np.bincount(labels.ravel())[1:]

    root = min(g.nodes, key=lambda n: (levels[n], g.degree(n)))
    tree = nx.bfs_tree(g, root)

    branches = {}
    for parent, child in tree.edges():
        a, b = coords[parent][list(order)], coords[child][list(order)]
        samples = radius_samples(dist, a, b)
        weight = g.edges[parent, child].get("weight")
        length_mm = (float(weight) if weight is not None else float(np.linalg.norm(b - a))) * VOXEL_MM
        radius_vox = float(np.median(samples)) if samples else float("nan")
        s_mm = np.array(samples) * VOXEL_MM
        branches[child] = dict(
            parent=parent, child=child,
            generation=levels[child] - levels[root] - 1,
            length_mm=round(length_mm, 3),
            radius_mm=round(radius_vox * VOXEL_MM, 4) if samples else float("nan"),
            radius_q25_mm=round(float(np.percentile(s_mm, 25)), 4) if samples else float("nan"),
            radius_q75_mm=round(float(np.percentile(s_mm, 75)), 4) if samples else float("nan"),
            radius_min_mm=round(float(s_mm.min()), 4) if samples else float("nan"),
            radius_max_mm=round(float(s_mm.max()), 4) if samples else float("nan"),
            valid_samples=len(samples),
            radius_samples_mm=";".join(f"{v:.3f}" for v in s_mm),
            resistance=poiseuille(length_mm, radius_vox * VOXEL_MM if samples else float("nan")),
            reliable=bool(samples) and radius_vox >= RELIABLE_VOXELS)

    sys.setrecursionlimit(100000)

    def subtree_resistance(n):
        r = branches[n]["resistance"]
        if math.isnan(r):
            return float("nan")
        subs = [subtree_resistance(c) for c in tree.successors(n)]
        subs = [v for v in subs if not math.isnan(v) and v > 0]
        return r if not subs else r + 1.0 / sum(1.0 / v for v in subs)

    first = [subtree_resistance(c) for c in tree.successors(root)]
    first = [v for v in first if not math.isnan(v) and v > 0]
    total_resistance = 1.0 / sum(1.0 / v for v in first) if first else float("nan")

    bifurcations = []
    for node in tree.nodes():
        children = list(tree.successors(node))
        if node == root or len(children) < 2:
            continue
        rp = branches[node]["radius_mm"]
        rc = [branches[c]["radius_mm"] for c in children]
        if math.isnan(rp) or rp <= 0 or any(math.isnan(r) for r in rc):
            continue
        n_exp = murray_exponent(rp, rc)
        bifurcations.append(dict(
            node=node, parent_generation=branches[node]["generation"], n_children=len(children),
            parent_radius_mm=rp, child_radii_mm=";".join(f"{r:.3f}" for r in rc),
            murray_ratio=round(sum(r ** 3 for r in rc) / rp ** 3, 4),
            murray_exponent="" if n_exp is None else round(n_exp, 3),
            reliable=branches[node]["reliable"] and all(branches[c]["reliable"] for c in children)))

    trachea = next(iter(tree.successors(root)))
    m_rel = [b["murray_ratio"] for b in bifurcations if b["reliable"]]
    n_rel = [b["murray_exponent"] for b in bifurcations if b["reliable"] and b["murray_exponent"] != ""]
    summary = dict(
        patient=g.graph.get("patient", ""), status="OK",
        nodes=g.number_of_nodes(), branches=len(branches),
        total_length_mm=round(sum(b["length_mm"] for b in branches.values()), 1),
        max_generation=max(b["generation"] for b in branches.values()),
        reliable_branches=sum(b["reliable"] for b in branches.values()),
        branches_without_radius=sum(b["valid_samples"] == 0 for b in branches.values()),
        trachea_length_mm=branches[trachea]["length_mm"], trachea_radius_mm=branches[trachea]["radius_mm"],
        total_resistance_Pa_s_m3=f"{total_resistance:.4e}",
        reliable_bifurcations=len(m_rel),
        murray_ratio_median_reliable=round(float(np.median(m_rel)), 3) if m_rel else "",
        murray_exponent_median_reliable=round(float(np.median(n_rel)), 3) if n_rel else "",
        nodes_inside_mask_percent=round(100 * fraction_inside, 1),
        mask_components=n_components,
        mask_largest_component_percent=round(100 * sizes.max() / sizes.sum(), 1),
        mask_max_radius_mm=round(float(dist.max()) * VOXEL_MM, 2),
        mask_volume_mL=round(mask.sum() * VOXEL_MM ** 3 / 1000, 1))
    return summary, list(branches.values()), bifurcations


def find_mask(tree_file, root_dir):
    folder = tree_file.parent
    while True:
        candidates = sorted(folder.rglob("reduced_model.npz"))
        if len(candidates) == 1:
            return candidates[0]
        same_name = [c for c in candidates if c.parent.name == tree_file.parent.name]
        if len(same_name) == 1:
            return same_name[0]
        if folder == root_dir or folder.parent == folder:
            return None
        folder = folder.parent


def write_csv(path, rows, first_columns=()):
    columns = list(first_columns)
    for row in rows:
        columns += [k for k in row if k not in columns]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def main():
    root_dir = Path(sys.argv[1]).resolve()
    chosen = {}
    for tree_file in sorted(root_dir.rglob("tree.graphml")):
        key = (find_mask(tree_file, root_dir), tree_file.parent.name)
        if key not in chosen or str(tree_file) > str(chosen[key]):
            chosen[key] = tree_file
    summaries, all_branches, all_bifurcations, seen = [], [], [], set()
    for (mask_file, _), tree_file in sorted(chosen.items(), key=lambda kv: str(kv[1])):
        top = tree_file.relative_to(root_dir).parts[0]
        seen.add(top)
        print("Measuring", top, "...", flush=True)
        try:
            if mask_file is None:
                raise FileNotFoundError("reduced_model.npz not found")
            summary, branches, bifurcations = analyse(tree_file, mask_file)
            summaries.append(dict(folder=top, **summary))
            all_branches += [dict(folder=top, **b) for b in branches]
            all_bifurcations += [dict(folder=top, **b) for b in bifurcations]
        except Exception as error:
            summaries.append(dict(folder=top, status=f"ERROR: {error}"))
    for sub in sorted(p for p in root_dir.iterdir() if p.is_dir()):
        if sub.name not in seen and sub.name != "statistics":
            summaries.append(dict(folder=sub.name, status="FAILED: no tree.graphml"))
    write_csv(root_dir / "patients_summary.csv", summaries, ("folder", "patient", "status"))
    write_csv(root_dir / "branches_all.csv", all_branches, ("folder",))
    write_csv(root_dir / "bifurcations_all.csv", all_bifurcations, ("folder",))
    ok = sum(s["status"] == "OK" for s in summaries)
    print(f"\nDone: {ok} measured, {len(summaries) - ok} failed.")
    print("Results in:", root_dir)


if __name__ == "__main__":
    main()
