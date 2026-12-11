"""
Figures of Section 3 (section3_clustering.ipynb): clustering with k-means and DBSCAN.
Each function draws one figure of the notebook and shows it; the numbers discussed
in the text are computed in the notebook.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Arc, Patch
from sklearn.metrics.pairwise import cosine_similarity

from src.preprocessing import LABELS
from visualization.common import CLASS_COLORS, ecdf, show_compact as show

PALETTE = plt.get_cmap("tab20")                     # one colour per cluster, from the largest one
UNIT = {"euclidean": "PCA units", "cosine": "chord on unit vectors"}


def model_styles(names):
    """Colour = distance (blue Euclidean, orange cosine), line = algorithm (solid k-means, dashed DBSCAN)."""
    return dict(zip(names, [dict(color="tab:blue", ls="-"), dict(color="tab:orange", ls="-"),
                            dict(color="tab:blue", ls="--"), dict(color="tab:orange", ls="--")]))


def contingency(ct, title, colorbar_label="share of the row cluster", figsize=(11, 6.5), annotate_min=1):
    """§2.5, §3.6, §7.2: contingency table as a heatmap: colour = share of the row, text = number of flows."""
    fig, ax = plt.subplots(figsize=figsize)
    share = ct.div(ct.sum(axis=1), axis=0)
    im = ax.imshow(share, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    for i in range(ct.shape[0]):
        for j in range(ct.shape[1]):
            if ct.iat[i, j] >= annotate_min:
                ax.text(j, i, f"{ct.iat[i, j]:,}", ha="center", va="center", fontsize=7,
                        color="white" if share.iat[i, j] > 0.5 else "black")
    ax.set_xticks(range(ct.shape[1]), ct.columns, rotation=45, ha="right")
    ax.set_yticks(range(ct.shape[0]), ct.index)
    ax.set(xlabel=ct.columns.name, ylabel=ct.index.name, title=title)
    fig.colorbar(im, ax=ax, label=colorbar_label)
    show(fig)


# --- §2: k-means ------------------------------------------------------------------------
def kmeans_sweep(sweep, k_chosen, name, inertia_unit):
    """§2.2, §2.3: inertia (elbow) and mean silhouette for every k, with the chosen k."""
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 3.6))
    a1.plot(sweep.index, sweep["inertia"], "o-")
    a1.set(xlabel="number of clusters k", ylabel=f"inertia ({inertia_unit})",
           title=f"Elbow method – {name}")
    a2.plot(sweep.index, sweep["silhouette"], "o-", color="tab:green")
    a2.set(xlabel="number of clusters k", ylabel="mean silhouette (sample)",
           title=f"Silhouette analysis – {name}")
    for ax in (a1, a2):
        ax.axvline(k_chosen, color="red", ls="--", lw=1, label=f"chosen k = {k_chosen}")
        ax.set_xticks(list(sweep.index)); ax.grid(alpha=0.3); ax.legend()
    show(fig)


def toy_distances():
    """§2.3: four toy points (not data) measured with the Euclidean and the cosine distance."""
    pts = {"A": np.array([2, 1]), "B": np.array([8, 4]),          # far apart, same direction
           "C": np.array([0.5, 0.5]), "D": np.array([0.5, -0.5])}  # close, at 90 degrees
    col = {"A": "tab:blue", "B": "tab:blue", "C": "tab:orange", "D": "tab:orange"}
    pairs = [("A", "B"), ("C", "D")]

    def setup(ax, title):
        """Common look of the two panels: same scale, origin marked, labelled points."""
        for name, p in pts.items():
            ax.plot(*p, "o", color=col[name], markersize=8, zorder=3)
            ax.text(*(p + [0.15, 0.15]), name, fontsize=12, color=col[name], weight="bold")
        ax.plot(0, 0, "ks", markersize=7)
        ax.text(-0.15, 0.3, "origin\n(mean flow)", fontsize=8, ha="right")
        ax.set_aspect("equal")                                   # same scale on both axes: lengths and angles are true
        ax.set(xlim=(-1.5, 9.5), ylim=(-3.2, 5), title=title,
               xlabel="feature 1 (standardised units)", ylabel="feature 2 (standardised units)")
        ax.grid(alpha=0.3)
        ax.axhline(0, color="gray", lw=0.5); ax.axvline(0, color="gray", lw=0.5)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    # left: Euclidean distance = length of the segment between the two points
    setup(ax1, "Euclidean distance: how far apart are the two points?\n(length of the dashed segment)")
    verdict_eucl = []
    for n1, n2 in pairs:
        p1, p2 = pts[n1], pts[n2]
        d = np.linalg.norm(p1 - p2)
        ax1.plot(*zip(p1, p2), ls="--", color=col[n1], lw=2)
        mid = (p1 + p2) / 2
        ax1.text(mid[0] + 0.25, mid[1], f"{d:.2f}", fontsize=11, color=col[n1], weight="bold")
        verdict_eucl.append(f"{n1}-{n2}: distance {d:.2f} -> " + ("far -> different clusters" if d > 3 else "close -> same cluster"))
    ax1.text(3.0, -2.6, "\n".join(verdict_eucl), fontsize=10, bbox=dict(boxstyle="round", facecolor="white", edgecolor="gray"))

    # right: cosine distance = angle between the arrows from the origin
    setup(ax2, "Cosine distance: do they point the same way from the origin?\n(angle between the arrows; their length does not matter)")
    verdict_cos = []
    for n1, n2 in pairs:
        p1, p2 = pts[n1], pts[n2]
        for p in (p1, p2):
            ax2.annotate("", xy=p, xytext=(0, 0), arrowprops=dict(arrowstyle="->", color=col[n1], lw=2))
        cos = cosine_similarity([p1], [p2])[0, 0]                # 1 = same direction, 0 = 90 degrees
        angle = np.degrees(np.arccos(np.clip(cos, -1, 1)))
        a1, a2 = sorted(np.degrees(np.arctan2([p1[1], p2[1]], [p1[0], p2[0]])))
        if angle > 1:
            ax2.add_patch(Arc((0, 0), 0.9, 0.9, theta1=a1, theta2=a2, color=col[n1], lw=2))
        ax2.text(*((p2 * 0.55 + [0.2, 0.35]) if angle <= 1 else np.array([1.0, -1.3])), f"angle = {angle:.0f}°",
                 fontsize=11, color=col[n1], weight="bold")
        verdict_cos.append(f"{n1}-{n2}: angle {angle:.0f}° -> " + ("same direction -> same cluster" if angle < 10
                                                                    else "different directions -> different clusters"))
    ax2.text(2.2, -2.6, "\n".join(verdict_cos), fontsize=10, bbox=dict(boxstyle="round", facecolor="white", edgecolor="gray"))
    fig.tight_layout()
    fig.suptitle("Illustration (toy points, not data): the two distances give opposite answers on the same pairs",
                 fontsize=12, y=1.04)
    show(fig, tight=False)


def centroid_norms(summary, norms, fate, median_norm, k):
    """§2.5: norm of each Euclidean centroid, coloured by what the cosine distance does to the cluster."""
    colours = {"merged": "tab:blue", "split": "tab:orange", "kept": "lightgray"}
    fig, ax = plt.subplots(figsize=(9, 4))
    bars = ax.bar(summary.index, norms, color=[colours[f] for f in fate])
    for b, v in zip(bars, norms):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.3, f"{v:.1f}", ha="center", fontsize=8)
    ax.axhline(median_norm, color="black", ls="--", lw=1)
    ax.text(len(norms) - 0.5, median_norm + 0.4, f"typical flow = {median_norm:.2f}", ha="right", fontsize=8)
    ax.set_xticks(summary.index)
    ax.set(xlabel=f"Euclidean cluster (k={k})", ylabel="centroid norm (PCA units)",
           title="Distance of each centroid from the mean flow, and what the cosine distance does to the cluster")
    ax.legend(handles=[Patch(color=c, label=f"{f} by the cosine distance") for f, c in colours.items()], loc="upper left")
    ax.grid(axis="y", alpha=0.3)
    show(fig)


# --- §3: DBSCAN -------------------------------------------------------------------------
def k_distance(kdist, k, grid_eps):
    """§3.3: sorted k-distance of all flows (left) and zoom on the top 25% (right), per distance."""
    n = len(next(iter(kdist.values())))
    zoom_start = int(0.75 * n)                                  # zoom: flows from the 75th percentile on
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    for row, (space, kd) in enumerate(kdist.items()):
        full, zoom = axes[row]
        full.plot(np.arange(n), kd, lw=1.5)
        full.set(xlabel="flows sorted by k-distance (0 – 63,268)",
                 ylabel=f"distance to the {k}-th neighbour ({UNIT[space]})",
                 title=f"Full k-distance plot – {space} (k = {k})")
        zoom.plot(np.arange(zoom_start, n), kd[zoom_start:], color="tab:orange", lw=1.5, label="k-distance")
        zoom.set_ylim(0, np.percentile(kd, 99.5))               # cut so that a few extreme flows do not flatten the curve
        for p in (90, 98):
            zoom.axvline(p / 100 * n, color="gray", ls=":", lw=1)
            zoom.text(p / 100 * n - 150, 0.97 * zoom.get_ylim()[1], f"P{p}", ha="right", va="top", fontsize=8, color="gray")
        zoom.axhspan(*grid_eps[space], color="tab:green", alpha=0.12, label="eps range of the grid searches")
        zoom.set(xlabel="flows sorted by k-distance (75th–100th percentile)", ylabel=f"candidate eps ({UNIT[space]})",
                 title=f"Top 25% zoom – {space}")
        zoom.legend(loc="upper left", fontsize=8)
        for ax in (full, zoom):
            ax.grid(alpha=0.3)
    show(fig)


def dbscan_sensitivity(res, chosen_params):
    """§3.5: silhouette, largest cluster and ARI with the chosen partition against eps (refinement grid)."""
    fig, axes = plt.subplots(3, 2, figsize=(12, 9.5), sharex="col")
    for col, space in enumerate(res):
        table, chosen = res[space], chosen_params[space]
        for ms, g in table.groupby("min_samples"):
            lw = 2.5 if ms == chosen["min_samples"] else 1.2
            for row, (metric, ylab) in enumerate([("silhouette", "mean silhouette (sample, no noise)"),
                                                  ("largest cluster %", "largest cluster (% of flows)"),
                                                  ("ARI vs chosen", "ARI with the chosen partition")]):
                axes[row, col].plot(g["eps"], g[metric], marker="o", lw=lw, label=f"min_samples = {ms}")
                axes[row, col].set_ylabel(ylab)
        for row in range(3):
            axes[row, col].axvline(chosen["eps"], color="red", ls="--", lw=1, label=f"chosen eps = {chosen['eps']}")
            axes[row, col].grid(alpha=0.3)
        axes[0, col].set_title(f"Sensitivity to eps – {space} DBSCAN")
        axes[0, col].legend(fontsize=8)
        axes[2, col].set_xlabel("eps" + (" (chord distance on unit vectors)" if space == "cosine" else " (PCA units)"))
    show(fig)


# --- §4: evaluation ---------------------------------------------------------------------
def external_measures(evaluation, cols=("purity", "Rand index", "ARI", "AMI")):
    """§4.2: measures between 0 and 1 of the four partitions; left all flows, right DBSCAN noise excluded."""
    cols = list(cols)
    fig, axes = plt.subplots(1, 2, figsize=(16, 4.8), sharey=True)
    for ax, (mode, title) in zip(axes, [("as cluster", "All flows (DBSCAN noise counted as its own cluster)"),
                                        ("excluded", "DBSCAN noise excluded (k-means: all flows, it has no noise)")]):
        sub = evaluation[evaluation["noise"].isin([mode, "none (k-means)"])].set_index("model")
        x = np.arange(len(cols)); wdt = 0.2
        for i, (name, vals) in enumerate(sub[cols].iterrows()):
            b = ax.bar(x + (i - 1.5) * wdt, vals, wdt, label=name, edgecolor="black", linewidth=0.4)
            ax.bar_label(b, fmt="%.2f", fontsize=7)
        cov = ", ".join(f"{n.split(' (')[0]} {c:.2f}%" for n, c in sub["coverage %"].items() if "DBSCAN" in n)
        ax.set_xticks(x, cols); ax.set_ylim(0, 1.08)
        ax.set_title(f"{title}\ncoverage: {cov}", fontsize=10)
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("value (0 = no agreement, 1 = clusters = classes)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.tight_layout()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4, fontsize=9, frameon=False)
    show(fig, tight=False)


def class_composition(compositions):
    """§4.3: class composition of each cluster (rows sum to 100%), one panel per partition.
    compositions: name -> (shares cluster x class, sizes of the clusters)."""
    fig, axes = plt.subplots(2, 2, figsize=(15, 11.5), layout="constrained")
    for ax, (name, (shares, sizes)) in zip(axes.ravel(), compositions.items()):
        im = ax.imshow(shares, cmap="Blues", vmin=0, vmax=1, aspect="auto")
        for i in range(shares.shape[0]):
            for j in range(shares.shape[1]):
                if shares.iat[i, j] >= 0.05:
                    ax.text(j, i, f"{shares.iat[i, j]:.0%}", ha="center", va="center", fontsize=7,
                            color="white" if shares.iat[i, j] > 0.5 else "black")
        ax.set_yticks(range(len(shares)), [f"{c} (n={s:,})" for c, s in sizes.items()], fontsize=8)
        ax.set_xticks(range(len(LABELS)), [c.replace("ddos_", "") for c in LABELS], rotation=45, ha="right")
        ax.set(xlabel="class (ground truth, used only here)", ylabel="cluster", title=f"Class composition of each cluster – {name}")
    fig.colorbar(im, ax=axes, shrink=0.6, label="share of the cluster's flows")
    show(fig, tight=False)


def class_to_cluster(ct_db, class_counts, db_params):
    """§4.4: where the flows of each class go in the two DBSCAN partitions (rows sum to 100%)."""
    fig, axes = plt.subplots(1, 2, figsize=(18.5, 7.2), layout="constrained",
                             gridspec_kw={"width_ratios": [ct.shape[1] for ct in ct_db.values()]})
    for ax, (space, ct) in zip(axes, ct_db.items()):
        pct = 100 * ct.div(ct.sum(axis=1), axis=0)               # each row (class) sums to 100%
        im = ax.imshow(pct, cmap="YlOrRd", vmin=0, vmax=100, aspect="auto")
        for i in range(pct.shape[0]):
            for j in range(pct.shape[1]):
                v = pct.iat[i, j]
                if v >= 0.5:
                    ax.text(j, i, "100" if v >= 99.95 else f"{v:.1f}", ha="center", va="center", fontsize=7.5,
                            color="white" if v >= 55 else "black")
        n_major = sum(not str(c).startswith(("micro", "noise")) for c in pct.columns)
        ax.axvline(n_major - 0.5, color="black", ls="--", lw=1.6)   # left: major clusters; right: micro and noise
        ax.set_xticks(range(pct.shape[1]), pct.columns, rotation=45, ha="right", fontsize=8.5)
        ax.set_yticks(range(pct.shape[0]), [f"{c} ({class_counts[c]:,})" for c in pct.index], fontsize=8.5)
        p = db_params[space]
        ax.set(xlabel="major clusters (>= 1%) | micro (< 1%) | noise", ylabel="true class (number of flows)",
               title=f"DBSCAN {space} (ms={p['min_samples']}, eps={p['eps']}) – where the flows of each class go (row % = 100)")
    fig.colorbar(im, ax=axes, shrink=0.8, label="% of the flows of the class")
    show(fig, tight=False)


# --- §5: visualisation ------------------------------------------------------------------
def scatter_clusters(ax, labels, title, idx_s, coords, min_share=0.01, limits=None, var=None):
    """Sample in a 2D plane (PC1-PC2 if `var` is given, otherwise t-SNE); clusters >= min_share
    coloured (largest first), smaller clusters grey, DBSCAN noise as black crosses."""
    n = len(labels)
    lab = labels[idx_s]
    sizes = np.bincount(labels[labels != -1])
    major = [c for c in np.argsort(-sizes) if sizes[c] >= min_share * n]
    small = (lab != -1) & ~np.isin(lab, major)
    if small.any():
        ax.scatter(*coords[small].T, s=4, c="lightgray", label="micro (<1%)")
    for i, c in enumerate(major):
        m = lab == c
        ax.scatter(*coords[m].T, s=4, color=PALETTE(i % 20), label=f"{c} ({sizes[c] / n:.1%})")
    if (lab == -1).any():
        ax.scatter(*coords[lab == -1].T, s=10, c="black", marker="x", lw=0.6, label=f"noise ({np.mean(labels == -1):.1%})")
    if var is not None:
        ax.set(xlabel=f"PC1 ({var[0]:.1%} of the variance)", ylabel=f"PC2 ({var[1]:.1%})")
        if limits is not None:
            ax.set(xlim=limits[0], ylim=limits[1])
    else:
        ax.set(xlabel="t-SNE 1 (no unit)", ylabel="t-SNE 2 (no unit)")
    ax.set_title(title)
    ax.legend(markerscale=3, fontsize=6.5, ncol=2, loc="upper right", framealpha=0.8)
    ax.grid(alpha=0.3)


def scatter_classes(ax, coords, classes, s=4):
    """Sample in a 2D plane coloured by true class."""
    for cls in LABELS:
        m = classes == cls
        ax.scatter(*coords[m].T, s=s, color=CLASS_COLORS[cls], label=cls)


def pca_plane(models, X_pca, y, idx_s, var):
    """§5.1: evaluation sample in the PC1-PC2 plane, by cluster for the four partitions and by class."""
    pc = X_pca[idx_s, :2]                  # first two PCA components of the sample
    lo, hi = np.percentile(pc, [0.2, 99.8], axis=0); pad = 0.05 * (hi - lo)
    limits = ((lo[0] - pad[0], hi[0] + pad[0]), (lo[1] - pad[1], hi[1] + pad[1]))
    fig = plt.figure(figsize=(16, 10))
    gs = fig.add_gridspec(2, 3)
    for i, (name, (lab, space)) in enumerate(models.items()):
        scatter_clusters(fig.add_subplot(gs[i // 2, i % 2]), lab, name, idx_s, pc,
                         min_share=0.0 if "k-means" in name else 0.01, limits=limits, var=var)
    ax = fig.add_subplot(gs[:, 2])
    scatter_classes(ax, pc, y[idx_s])
    ax.set(xlim=limits[0], ylim=limits[1], xlabel=f"PC1 ({var[0]:.1%} of the variance)", ylabel=f"PC2 ({var[1]:.1%})",
           title="True classes (not used for clustering)")
    ax.legend(markerscale=3, fontsize=8, loc="upper right"); ax.grid(alpha=0.3)
    fig.suptitle(f"Evaluation sample ({len(idx_s):,} flows) in the plane of the first two PCA components "
                 f"({var[:2].sum():.1%} of the variance; axes cut at the 0.2-99.8 percentiles)", fontsize=12)
    show(fig)


def pca_zoom(models, X_pca, y, idx_s, var, zoom, share_in_zoom):
    """§5.1: the same five panels, zoomed on the dense region of the attack families."""
    pc = X_pca[idx_s, :2]
    fig = plt.figure(figsize=(16, 10))
    gs = fig.add_gridspec(2, 3)
    axes = [fig.add_subplot(gs[i // 2, i % 2]) for i in range(4)] + [fig.add_subplot(gs[:, 2])]
    for ax, (name, (lab, space)) in zip(axes, models.items()):
        scatter_clusters(ax, lab, name, idx_s, pc, min_share=0.0 if "k-means" in name else 0.01, var=var)
    scatter_classes(axes[4], pc, y[idx_s], s=6)
    axes[4].set(xlabel=f"PC1 ({var[0]:.1%} of the variance)", ylabel=f"PC2 ({var[1]:.1%})", title="True classes (not used for clustering)")
    axes[4].legend(markerscale=3, fontsize=8, loc="lower right")
    for ax in axes:
        ax.set(xlim=zoom["PC1"], ylim=zoom["PC2"]); ax.grid(alpha=0.3)
    fig.suptitle(f"Zoom on the dense region PC1 in {zoom['PC1']}, PC2 in {zoom['PC2']}: "
                 f"{share_in_zoom:.1%} of all flows lie here", fontsize=12)
    show(fig)


def tsne(tsne_xy, models, y, idx_s):
    """§5.2: t-SNE of the sample, one row per distance: k-means, DBSCAN and true classes."""
    fig, axes = plt.subplots(2, 3, figsize=(18, 11.5))
    for row, space in enumerate(tsne_xy):
        for col, algo in enumerate(["k-means", "DBSCAN"]):
            name = [n for n in models if n.startswith(algo) and models[n][1] == space][0]
            scatter_clusters(axes[row, col], models[name][0], f"{name} – t-SNE of the {space} space", idx_s,
                             tsne_xy[space], min_share=0.0 if algo == "k-means" else 0.01)
        ax = axes[row, 2]
        scatter_classes(ax, tsne_xy[space], y[idx_s])
        ax.set(xlabel="t-SNE 1 (no unit)", ylabel="t-SNE 2 (no unit)",
               title=f"True classes – t-SNE of the {space} space (not used for clustering)")
        ax.legend(markerscale=3, fontsize=7, loc="upper right", ncol=2, framealpha=0.8); ax.grid(alpha=0.3)
    fig.suptitle(f"t-SNE of the evaluation sample ({len(idx_s):,} flows, perplexity 30): top row Euclidean space, "
                 "bottom row cosine space", fontsize=12)
    show(fig)


def silhouette_blades(sil, models):
    """§5.3: one blade per cluster (largest at the top) with the sorted silhouettes of its sampled flows;
    DBSCAN clusters below 1% of the flows drawn together in grey. sil: name -> (silhouettes, cluster labels)."""
    fig, axes = plt.subplots(2, 2, figsize=(13, 11))
    for ax, name in zip(axes.ravel(), models):
        values, lab = sil[name]
        full = models[name][0]
        min_share = 0.01 if "DBSCAN" in name else 0.0
        sizes = np.bincount(full[full != -1])
        y0, ticks, names, small = 0, [], [], []
        for i, c in enumerate(np.argsort(-sizes)):
            vals = np.sort(values[lab == c])
            if len(vals) == 0:
                continue
            if sizes[c] < min_share * len(full):
                small.append(vals); continue
            ax.fill_betweenx(np.arange(y0, y0 + len(vals)), 0, vals, color=PALETTE(i % 20), alpha=0.85)
            ticks.append(y0 + len(vals) / 2); names.append(f"{c} ({sizes[c] / len(full):.1%})")
            y0 += len(vals) + 120
        if small:
            vals = np.sort(np.concatenate(small))
            ax.fill_betweenx(np.arange(y0, y0 + len(vals)), 0, vals, color="lightgray")
            ticks.append(y0 + len(vals) / 2); names.append(f"micro ({len(small)} clusters)")
        ax.axvline(values.mean(), color="red", ls="--", label=f"mean = {values.mean():.3f}")
        ax.axvline(0, color="black", lw=0.8)
        ax.set_yticks(ticks, names, fontsize=7); ax.invert_yaxis()
        ax.set(xlim=(min(-0.3, values.min() - 0.05), 1.02), xlabel=f"silhouette ({models[name][1]} distance)",
               ylabel="sampled flows, grouped by cluster (largest at the top)", title=name)
        ax.legend(loc="lower left"); ax.grid(axis="x", alpha=0.3)
    show(fig)


# --- §6: coarse analysis ----------------------------------------------------------------
def cluster_sizes(sizes, n):
    """§6.1: ECDF of the number of flows per cluster (left) and sizes sorted by rank (right)."""
    style = model_styles(sizes)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 4.6))
    for name, s in sizes.items():
        a1.step(*ecdf(s), where="post", marker="o", ms=3, label=f"{name}: {len(s)} clusters", **style[name])
        a2.plot(np.arange(1, len(s) + 1), np.sort(s)[::-1], marker="o", ms=3, label=name, **style[name])
    for ax in (a1, a2):
        ax.grid(alpha=0.3); ax.legend(fontsize=8)
    a1.axvline(0.01 * n, color="gray", ls=":", lw=1); a1.text(0.01 * n * 1.1, 0.03, "1% of the flows", fontsize=8, color="gray")
    a1.set_xscale("log")
    a1.set(xlabel="number of flows in the cluster (log scale)", ylabel="fraction of clusters with at most x flows",
           title="ECDF of the number of flows per cluster (noise excluded)")
    a2.set_yscale("log")
    a2.set(xlabel="cluster rank (1 = largest)", ylabel="number of flows (log scale)", title="Cluster sizes from the largest to the smallest")
    show(fig)


def silhouette_vs_size(sil_tables):
    """§6.2: mean silhouette of every cluster against its size (filled = k-means, empty = DBSCAN)."""
    style = model_styles(sil_tables)
    fig, ax = plt.subplots(figsize=(10, 5))
    markers = dict(zip(sil_tables, ["o", "s", "^", "D"]))
    for name, t in sil_tables.items():
        ax.scatter(t["flows"], t["mean silhouette"], marker=markers[name], s=40, alpha=0.75,
                   color=style[name]["color"], facecolors="none" if "DBSCAN" in name else style[name]["color"], label=name)
    ax.set_xscale("log"); ax.axhline(0, color="black", lw=0.8)
    ax.set(xlabel="number of flows in the cluster (log scale)", ylabel="mean silhouette of the cluster (sample)",
           title="Mean silhouette per cluster against cluster size (filled = k-means, empty = DBSCAN)")
    ax.grid(alpha=0.3); ax.legend(fontsize=8)
    show(fig)


def noise_vs_eps(res, chosen_params):
    """§6.3: share of noise flows against eps, over all the grid configurations, per distance."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 3.8))
    for ax, space in zip(axes, chosen_params):
        table = pd.concat([res[("exploratory", space)], res[("refinement", space)]]).drop_duplicates(["min_samples", "eps"])
        for ms, g in table.groupby("min_samples"):
            g = g.sort_values("eps")
            ax.plot(g["eps"], g["noise %"], marker="o", ms=3, label=f"min_samples = {ms}")
        ax.axvline(chosen_params[space]["eps"], color="red", ls="--", lw=1, label="chosen eps")
        ax.set(xlabel="eps" + (" (chord on unit vectors)" if space == "cosine" else " (PCA units)"),
               ylabel="noise (% of flows)", title=f"Noise against eps – {space} DBSCAN (all grids)")
        ax.grid(alpha=0.3); ax.legend(fontsize=7)
    show(fig)


# --- §7: k-means vs DBSCAN --------------------------------------------------------------
def ari_matrix(ari):
    """§7.1: ARI between every pair of final partitions."""
    names = list(ari.index)
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    im = ax.imshow(ari, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, f"{ari.iat[i, j]:.3f}", ha="center", va="center", color="white" if ari.iat[i, j] > 0.6 else "black")
    ax.set_xticks(range(len(names)), [n.replace(" (", "\n(") for n in names], fontsize=8)
    ax.set_yticks(range(len(names)), [n.replace(" (", "\n(") for n in names], fontsize=8)
    ax.set_title("ARI between the four final partitions (DBSCAN noise = its own group)")
    fig.colorbar(im, ax=ax, label="ARI")
    show(fig)
