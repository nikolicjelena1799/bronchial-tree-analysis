import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D

from measure_trees import VOXEL_MM, choose_axis_order, load_mask, load_tree

CENTRAL_GENERATION = 4
BLUE, ORANGE, MASK, INK, INK_SOFT = "#2a78d6", "#eb6834", "#d9d7d1", "#0b0b0b", "#52514e"
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["cmr10", "CMU Serif", "DejaVu Serif"],
    "mathtext.fontset": "cm", "axes.unicode_minus": False, "font.size": 9,
    "text.color": INK, "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
})


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    folder = Path(sys.argv[1])
    name = sys.argv[2] if len(sys.argv) > 2 else "airway_graph"
    tree_file = next(folder.rglob("tree.graphml"), None)
    mask_file = next(folder.rglob("reduced_model.npz"), None)
    if tree_file is None or mask_file is None:
        sys.exit("tree.graphml or reduced_model.npz not found in " + str(folder))

    g, coords, levels = load_tree(tree_file)
    mask = load_mask(mask_file)
    order, _ = choose_axis_order(coords, mask)
    points = {n: c[list(order)] for n, c in coords.items()}

    extent = [np.ptp(np.nonzero(mask.any(axis=tuple(a for a in range(3) if a != k)))[0]) for k in (1, 2)]
    depth_axis = 1 if extent[0] < extent[1] else 2
    side_axis = 2 if depth_axis == 1 else 1
    silhouette = mask.any(axis=depth_axis)
    if depth_axis == 2:
        pass
    height, width = silhouette.shape[0] * VOXEL_MM, silhouette.shape[1] * VOXEL_MM

    root = min(g.nodes, key=lambda n: (levels[n], g.degree(n)))
    tree = nx.bfs_tree(g, root)
    root_level = levels[root]
    central, peripheral = [], []
    for parent, child in tree.edges():
        segment = [(points[parent][side_axis] * VOXEL_MM, points[parent][0] * VOXEL_MM),
                   (points[child][side_axis] * VOXEL_MM, points[child][0] * VOXEL_MM)]
        generation = levels[child] - root_level - 1
        (central if generation <= CENTRAL_GENERATION else peripheral).append(segment)

    fig, axes = plt.subplots(1, 2, figsize=(5.9, 5.9 * 0.5 * height / width + 0.3), constrained_layout=True)
    for ax, letter in zip(axes, "ab"):
        ax.imshow(silhouette, cmap=matplotlib.colors.ListedColormap(["white", MASK]),
                  extent=(0, width, height, 0), interpolation="nearest")
        ax.set_aspect("equal"); ax.axis("off")
        ax.text(0.0, 1.0, f"({letter})", transform=ax.transAxes, fontweight="bold", va="bottom")
    ax = axes[1]
    ax.add_collection(LineCollection(peripheral, colors=ORANGE, linewidths=0.7, zorder=2))
    ax.add_collection(LineCollection(central, colors=BLUE, linewidths=1.6, zorder=3, capstyle="round"))
    nodes = np.array([(points[n][side_axis] * VOXEL_MM, points[n][0] * VOXEL_MM) for n in tree.nodes
                      if levels[n] - root_level - 1 <= CENTRAL_GENERATION])
    ax.scatter(nodes[:, 0], nodes[:, 1], s=9, color="white", edgecolors=BLUE, linewidths=0.9, zorder=4)
    ax.legend(handles=[Line2D([], [], color=BLUE, lw=1.6, label=f"generations 0-{CENTRAL_GENERATION}"),
                       Line2D([], [], color=ORANGE, lw=0.7, label=f"generation {CENTRAL_GENERATION + 1} and beyond")],
              loc="upper right", frameon=False, fontsize=8, handlelength=1.6, borderaxespad=0.0)
    axes[0].plot([0.04 * width, 0.04 * width + 50], [0.97 * height] * 2, color=INK_SOFT, lw=1.2)
    axes[0].text(0.04 * width + 25, 0.955 * height, "5 cm", ha="center", va="bottom", fontsize=8, color=INK_SOFT)

    out = Path(__file__).resolve().parent
    fig.savefig(out / f"{name}.pdf"); fig.savefig(out / f"{name}.png", dpi=250)
    print("Branches drawn:", len(central) + len(peripheral), "- written:", out / f"{name}.pdf")


if __name__ == "__main__":
    main()
