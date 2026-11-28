import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, BoundaryNorm
from matplotlib.collections import LineCollection
import networkx as nx
import numpy as np
from scipy import ndimage

VOX = 0.5
INK = "#2b2b2b"
MASK_GREY = "#e4e2dd"
BLUES = LinearSegmentedColormap.from_list(
    "blues", ["#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])

plt.rcParams.update({"font.size": 9, "font.family": "serif", "text.color": INK,
                     "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK})


def scale_bar(ax, length_mm, x0, y0):
    n = length_mm / VOX
    ax.plot([x0, x0 + n], [y0, y0], color=INK, lw=2, solid_capstyle="butt")
    ax.text(x0 + n / 2, y0 - 6, f"{length_mm:g} mm", ha="center", va="bottom", fontsize=8)


def save(fig, out, name):
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main(mask_path, graph_path, out):
    out.mkdir(parents=True, exist_ok=True)
    mask = np.load(mask_path)["arr_0"] > 0
    g = nx.read_graphml(graph_path)

    frontal = mask.any(axis=2)[:, ::-1]
    ncol = mask.shape[1]

    axial = mask.any(axis=0)[::-1, ::-1].T
    axial = mask.any(axis=0).T[::-1, ::-1]
    lateral = mask.any(axis=1)[:, ::-1]
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 3.0),
                            gridspec_kw={"width_ratios": [axial.shape[1] / axial.shape[0] * 0.75,
                                                          frontal.shape[1] / frontal.shape[0],
                                                          lateral.shape[1] / lateral.shape[0]]})
    for ax, img, title in zip(axs, [axial, frontal, lateral],
                              ["(a) craniocaudal direction", "(b) antero-posterior direction",
                               "(c) left-right direction"]):
        ax.imshow(img, cmap=LinearSegmentedColormap.from_list("m", ["white", INK]),
                  interpolation="nearest")
        ax.set_title(title, fontsize=9)
        ax.set_axis_off()
    scale_bar(axs[1], 50, 10, frontal.shape[0] - 12)
    save(fig, out, "mask_projections_ctpc")

    level = {n: int(d["level"]) for n, d in g.nodes(data=True)}
    pos = {n: (ncol - 1 - float(d["y"]), float(d["x"])) for n, d in g.nodes(data=True)}
    segs, gens = [], []
    for u, v in g.edges():
        lower = u if level[u] > level[v] else v
        segs.append([pos[u], pos[v]])
        gens.append(level[lower] - 2)
    gens = np.array(gens)
    gmax = gens.max()
    bounds = np.arange(-0.5, gmax + 1.5)
    norm = BoundaryNorm(bounds, BLUES.N)

    fig, ax = plt.subplots(figsize=(5.2, 5.6))
    ax.imshow(frontal, cmap=LinearSegmentedColormap.from_list("m", ["white", MASK_GREY]),
              interpolation="nearest")
    lc = LineCollection(segs, cmap=BLUES, norm=norm, linewidths=2.0, capstyle="round")
    lc.set_array(gens)
    ax.add_collection(lc)
    xy = np.array([pos[n] for n in g.nodes()])
    ax.scatter(xy[:, 0], xy[:, 1], s=6, color=INK, zorder=3, linewidths=0)
    ax.set_axis_off()
    ax.text(8, 10, "R", fontsize=10, fontweight="bold")
    ax.text(frontal.shape[1] - 8, 10, "L", fontsize=10, fontweight="bold", ha="right")
    scale_bar(ax, 50, 10, frontal.shape[0] - 12)
    cb = fig.colorbar(lc, ax=ax, ticks=range(0, gmax + 1), fraction=0.04, pad=0.02)
    cb.set_label("Generation")
    cb.outline.set_visible(False)
    save(fig, out, "airway_graph")

    root = [n for n in g.nodes() if level[n] == 1][0]
    carina = [n for n in g.nodes() if level[n] == 2][0]
    s = int(round((g.nodes[root]["x"] + g.nodes[carina]["x"]) / 2))
    dt = ndimage.distance_transform_edt(mask[s - 20:s + 21])[20] * VOX
    lab, _ = ndimage.label(mask[s])
    cy, cz = int(round(g.nodes[root]["y"])), int(round(g.nodes[root]["z"]))
    comp = lab == lab[np.unravel_index(np.argmax(dt * (lab > 0)), dt.shape)]
    rr, cc = np.nonzero(comp)
    pad = 6
    r0, r1, c0, c1 = rr.min() - pad, rr.max() + pad + 1, cc.min() - pad, cc.max() + pad + 1
    crop = np.where(comp, dt, np.nan)[r0:r1, c0:c1]
    i, j = np.unravel_index(np.nanargmax(crop), crop.shape)
    rad = np.nanmax(crop)

    fig, ax = plt.subplots(figsize=(4.4, 4.0))
    seq = LinearSegmentedColormap.from_list("seq", ["#cde2fb", "#5598e7", "#1c5cab", "#0d366b"])
    seq.set_bad("white")
    im = ax.imshow(crop, cmap=seq, interpolation="nearest")
    ax.set_xticks(np.arange(-0.5, crop.shape[1], 1), minor=True)
    ax.set_yticks(np.arange(-0.5, crop.shape[0], 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=0.3)
    ax.tick_params(which="both", length=0, labelbottom=False, labelleft=False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    circ = plt.Circle((j, i), rad / VOX, fill=False, color="#e8590c", lw=2)
    ax.add_patch(circ)
    ax.plot(j, i, marker="+", color="#e8590c", ms=10, mew=2)
    ax.annotate(f"inscribed radius\n{rad:.1f} mm", xy=(j + rad / VOX * 0.71, i - rad / VOX * 0.71),
                xytext=(crop.shape[1] - 1, 1), ha="right", va="top", fontsize=8,
                arrowprops=dict(arrowstyle="-", color=INK, lw=0.8))
    cb = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.03)
    cb.set_label("Distance from the airway wall (mm)")
    cb.outline.set_visible(False)
    save(fig, out, "distance_transform")
    print(f"slice {s}, inscribed radius {rad:.2f} mm, generations 0-{gmax}")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
