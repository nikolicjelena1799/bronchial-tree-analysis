import sys
from pathlib import Path

import networkx as nx
import nibabel as nib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))

from pipeline import compare_trees, convert_to_npz, tree_profile


def binary_tree(depth, length_voxels=20.0):
    g = nx.Graph()
    g.add_node("n0", level=0)
    frontier = ["n0"]
    counter = 1
    for level in range(1, depth + 1):
        new = []
        for parent in frontier:
            for _ in range(2):
                child = f"n{counter}"
                counter += 1
                g.add_node(child, level=level)
                g.add_edge(parent, child, weight=length_voxels)
                new.append(child)
        frontier = new
    return g


def synthetic_mask(path, voxel=(0.6, 0.6, 2.0), shape=(120, 120, 60)):
    data = np.zeros(shape, dtype=np.uint8)
    cx, cy = shape[0] // 2, shape[1] // 2
    for z in range(40, 60):
        data[cx - 2:cx + 3, cy - 2:cy + 3, z] = 1
    for z in range(20, 40):
        off = 2 + (39 - z)
        data[cx - off - 1:cx - off + 2, cy - 1:cy + 2, z] = 1
        data[cx + off - 1:cx + off + 2, cy - 1:cy + 2, z] = 1
    nib.save(nib.Nifti1Image(data, np.diag([*voxel, 1.0])), path)


def sagittal_width(section):
    rows = np.nonzero(section.any(axis=1))[0]
    return int(rows[-1] - rows[0] + 1)


def test_tree_profile(tmp_path):
    path = tmp_path / "deep.graphml"
    nx.write_graphml(binary_tree(5), path)
    profile = tree_profile(path, 0.5)
    expected = sum(2 ** k for k in range(1, 6))
    assert profile["branches"] == expected
    assert profile["max_generation"] == 5
    assert abs(profile["total_length_mm"] - expected * 20.0 * 0.5) < 1e-6
    assert profile["branches_without_level"] == 0
    assert profile["per_level"][3]["branches"] == 8


def test_compare_trees(tmp_path):
    deep, short = tmp_path / "deep.graphml", tmp_path / "short.graphml"
    nx.write_graphml(binary_tree(5), deep)
    nx.write_graphml(binary_tree(3), short)
    output = tmp_path / "comparison.csv"
    profiles = compare_trees([
        {"label": "deep", "tree_path": deep, "spacing_mm": 0.5},
        {"label": "short", "tree_path": short, "spacing_mm": 0.5},
    ], output_name=output)
    assert [p["max_generation"] for p in profiles] == [5, 3]
    assert output.exists()


def test_convert_to_npz(tmp_path):
    mask = tmp_path / "mask.nii.gz"
    synthetic_mask(mask)
    model = np.load(convert_to_npz(mask, tmp_path / "stage-01" / "case"))["arr_0"]
    assert model.dtype == np.int8
    assert set(np.unique(model)) <= {0, 1}
    assert model.shape[0] > model.shape[1] and model.shape[0] > model.shape[2]
    per_slice = model.reshape(model.shape[0], -1).sum(axis=1)
    present = np.nonzero(per_slice)[0]
    assert sagittal_width(model[present[0]]) < sagittal_width(model[present[-1]]) / 3
