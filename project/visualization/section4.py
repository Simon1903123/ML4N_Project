"""
Figures of Section 4.2 (anomaly_detection.ipynb): anomaly detection on benign traffic only.
Each function draws one figure of the notebook and shows it; the numbers discussed
in the text are computed in the notebook.
"""

import matplotlib
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse, Patch

from visualization.common import CLASS_COLORS, LINESTYLE, TEST_COLOR, TRAIN_COLOR, ecdf, show_compact as show

VAL_COLOR = "#1baf7a"                                  # validation flows: green (training blue, test orange)
ALARM_COLOR, MISSED_COLOR = "#e34948", "#2a78d6"       # test flow with / without an alarm
PALETTE = plt.get_cmap("tab10").colors + ("#000075", "#469990")    # one colour per Gaussian (12 distinct)
WHITE_EDGE = [pe.Stroke(linewidth=5, foreground="white"), pe.Normal()]   # white border: visible on dense points
LINTHRESH = 100                    # symlog axes: linear between -100 and 100, logarithmic beyond (scores to 500,000)
THRESHOLD_STYLE = ["--", ":"]      # 95th percentile threshold dashed, 99th dotted, in every figure
HORIZONTAL = ({"orientation": "horizontal"} if tuple(map(int, matplotlib.__version__.split(".")[:2])) >= (3, 10)
              else {"vert": False})                    # horizontal boxplot: the argument changed name in matplotlib 3.10


def threshold_lines(ax, thresholds, vertical=True, label=True, of_validation=False):
    """The alarm thresholds as black lines, dashed (95th percentile) and dotted (99th).
    of_validation=True: the label recalls that each threshold is a percentile of the validation scores."""
    for (q, t), ls in zip(thresholds.items(), THRESHOLD_STYLE):
        text = (f"threshold = {q}th percentile of validation ({t:.1f})" if of_validation
                else f"{q}th percentile threshold ({t:.1f})")
        line = ax.axvline if vertical else ax.axhline
        line(t, color="black", ls=ls, lw=1.5, label=text if label else None)


# --- §4: the GMM ----------------------------------------------------------------------
def baseline_log_lik(log_lik):
    """§4.2: log p(x) of the benign training and validation flows under the 1-Gaussian baseline."""
    colors = {"train": TRAIN_COLOR, "val": VAL_COLOR}
    names = {"train": "benign training flows", "val": "benign validation flows"}
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.6))
    bins = np.linspace(min(v.min() for v in log_lik.values()), max(v.max() for v in log_lik.values()), 80)
    for p, values in log_lik.items():
        axes[0].hist(values, bins=bins, density=True, histtype="step", lw=2, color=colors[p],
                     label=f"{names[p]} ({len(values):,})")
        axes[0].axvline(values.mean(), color=colors[p], ls="--", lw=1.2, label=f"mean {p} = {values.mean():.2f}")
        axes[0].axvline(np.median(values), color=colors[p], ls=":", lw=1.5,
                        label=f"median {p} = {np.median(values):.2f}")
        axes[1].plot(*ecdf(values), color=colors[p], lw=2, label=names[p])
    axes[0].set_yscale("log")
    axes[0].set_xlabel("log-likelihood log p(x) of each flow (higher = more normal)")
    axes[0].set_ylabel("density (log scale)")
    axes[0].set_title("Distribution of log p(x): the long left tail holds the least likely flows")
    axes[0].legend(fontsize=8, loc="upper left")
    axes[1].set_xlim(np.percentile(np.concatenate(list(log_lik.values())), 1), bins[-1])
    axes[1].set_xlabel("log-likelihood log p(x) of each flow (zoom: from the 1st percentile)")
    axes[1].set_ylabel("share of the flows")
    axes[1].set_title("ECDF of log p(x): training vs validation")
    axes[1].legend(fontsize=8, loc="upper left")
    for ax in axes:
        ax.grid(alpha=0.3)
    fig.suptitle("Baseline GMM (1 component, full covariance): log-likelihood of the benign flows")
    show(fig)


def grid_search(gmm_grid, grid, best, floor=-100):
    """§4.3: training and validation log-likelihood of every combination of the grid.
    Validation values below `floor` (collapsed models) are drawn on the lower edge, with their value."""
    reg_colors = dict(zip(grid["reg_covar"], [TRAIN_COLOR, TEST_COLOR, VAL_COLOR]))
    position = {n: i for i, n in enumerate(grid["n_components"])}   # equally spaced, whatever the values
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.2), sharey=True)
    for ax, cov_type in zip(axes, grid["covariance_type"]):
        for reg, color in reg_colors.items():
            rows = gmm_grid[(gmm_grid["covariance_type"] == cov_type) & (gmm_grid["reg_covar"] == reg)]
            x = rows["n_components"].map(position)
            ax.plot(x, rows["train log-likelihood"], "o--", color=color, alpha=0.5,
                    label=f"reg_covar = {reg:g}, training flows")
            ax.plot(x, rows["validation log-likelihood"].clip(lower=floor), "o-", color=color,
                    lw=2, label=f"reg_covar = {reg:g}, validation flows")
            for xi, v in zip(x, rows["validation log-likelihood"]):
                if v < floor:                                  # collapsed models: value written above the edge
                    ax.annotate(f"↓{v:,.0f}", (xi, floor), xytext=(0, 7), textcoords="offset points", ha="center",
                                fontsize=7.5, color=color, fontweight="bold", rotation=90, va="bottom")
        if best["covariance_type"] == cov_type:
            ax.axvline(position[int(best["n_components"])], color="gray", ls=":", lw=1.5,
                       label=f"best = {int(best['n_components'])} components, reg_covar = {best['reg_covar']:g}")
        ax.set_xticks(range(len(position)), list(position))
        ax.set_ylim(floor - 10, gmm_grid["train log-likelihood"].max() + 20)
        ax.set_xlabel("number of Gaussian components (values of the grid, equally spaced)")
        ax.set_title(f"covariance_type = {cov_type}")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("mean log-likelihood per flow (higher = better)")
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=8, frameon=False)
    fig.suptitle("GMM grid search: training (dashed) vs validation (solid) log-likelihood of the benign flows\n"
                 f"(validation values below {floor} drawn on the lower edge, with their value)")
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    show(fig, tight=False)


def gmm_in_plane(P, models, titles, suptitle, ncols=3):
    """§4.3: GMMs fitted on the first two principal components only, to see what one hyper-parameter changes.
    Background: log p(x) of the model (brighter = more likely); white dots: the benign training flows;
    black ellipses: the Gaussians of the model at 2 standard deviations."""
    nrows = int(np.ceil(len(models) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.2 * ncols, 4.4 * nrows), sharex=True, sharey=True,
                             squeeze=False)
    x_lim, y_lim = np.percentile(P[:, 0], [0.5, 99.5]), np.percentile(P[:, 1], [0.5, 99.5])
    pad = 0.15 * np.array([np.ptp(x_lim), np.ptp(y_lim)])
    gx, gy = np.meshgrid(np.linspace(x_lim[0] - pad[0], x_lim[1] + pad[0], 300),
                         np.linspace(y_lim[0] - pad[1], y_lim[1] + pad[1], 300))
    grid = np.column_stack([gx.ravel(), gy.ravel()])            # 300 x 300 points of the plane
    for ax, model, title in zip(axes.flat, models, titles):
        density = model.score_samples(grid).reshape(gx.shape)
        image = ax.imshow(np.clip(density, -12, 2), extent=(gx.min(), gx.max(), gy.min(), gy.max()), origin="lower",
                          cmap="viridis", vmin=-12, vmax=2, aspect="auto", alpha=0.85)
        ax.scatter(P[:, 0], P[:, 1], s=2, color="white", alpha=0.35, lw=0)
        covs = (model.covariances_ if model.covariance_type == "full"
                else np.array([np.diag(c) for c in model.covariances_]))
        for centre, cov in zip(model.means_, covs):
            draw_ellipse(ax, centre, cov, "black")
        ax.set_title(title, fontsize=10)
        plane_limits(ax, P)
    for ax in axes.flat[len(models):]:
        ax.axis("off")
    for ax in axes[-1]:
        ax.set_xlabel("PC1")
    for ax in axes[:, 0]:
        ax.set_ylabel("PC2")
    fig.colorbar(image, ax=axes, fraction=0.02, pad=0.01, label="log p(x) of the model (higher = more normal)")
    fig.suptitle(suptitle)
    show(fig, tight=False)


def projected_gaussians(model, pca):
    """Centre (2) and covariance (2 x 2) of each Gaussian of the model, seen in the PCA plane."""
    covs = model.covariances_
    if model.covariance_type == "diag":
        covs = np.array([np.diag(c) for c in covs])
    W = pca.components_                                     # 2 x 45: from the 45 columns to the plane
    return [(pca.transform(m[None])[0], W @ c @ W.T) for m, c in zip(model.means_, covs)]


def draw_ellipse(ax, centre, cov, color, n_std=2, **kwargs):
    """Ellipse of a 2-D Gaussian at n_std standard deviations (about 86% of its flows inside for n_std = 2)."""
    values, vectors = np.linalg.eigh(cov)
    angle = np.degrees(np.arctan2(vectors[1, -1], vectors[0, -1]))
    ax.add_patch(Ellipse(centre, 2 * n_std * np.sqrt(values[-1]), 2 * n_std * np.sqrt(values[0]), angle=angle,
                         fill=False, color=color, lw=2.5, zorder=3, path_effects=WHITE_EDGE, **kwargs))


def plane_limits(ax, P):
    """Same axis limits in every PCA figure: 0.5th-99.5th percentile of the training flows, plus a margin."""
    x_lim, y_lim = np.percentile(P[:, 0], [0.5, 99.5]), np.percentile(P[:, 1], [0.5, 99.5])
    pad = 0.15 * np.array([np.ptp(x_lim), np.ptp(y_lim)])
    ax.set_xlim(x_lim[0] - pad[0], x_lim[1] + pad[0])
    ax.set_ylim(y_lim[0] - pad[1], y_lim[1] + pad[1])


def gaussians_in_plane(P, pca, gmm_one, gmm_final, component, gaussians, val_log_lik):
    """§4.4: the benign training flows on the first two principal components, with the ellipses of the
    1-Gaussian baseline (left) and of the final GMM (right). val_log_lik: validation log-likelihood of each model."""
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.5), sharex=True, sharey=True)
    axes[0].scatter(P[:, 0], P[:, 1], s=4, alpha=0.3, color="gray", label="benign training flows")
    for centre, cov in projected_gaussians(gmm_one, pca):
        draw_ellipse(axes[0], centre, cov, "black", label="the single Gaussian (2 std)")
        axes[0].scatter(*centre, marker="x", s=120, color="black", lw=3, zorder=4, path_effects=WHITE_EDGE)
    axes[0].set_title(f"1 Gaussian: validation log-likelihood {val_log_lik[0]:.1f}\n"
                      "one wide ellipse must cover every kind of benign traffic, empty zones included")
    for k, (centre, cov) in enumerate(projected_gaussians(gmm_final, pca)):
        mask = (component == k).to_numpy()
        color = PALETTE[k % len(PALETTE)]
        axes[1].scatter(P[mask, 0], P[mask, 1], s=4, alpha=0.35, color=color)
        draw_ellipse(axes[1], centre, cov, color, label=f"Gaussian {k}: {mask.sum():,} flows - "
                     f"{gaussians.loc[k, 'protocol']}, port {gaussians.loc[k, 'most frequent destination port']}")
        axes[1].scatter(*centre, marker="x", s=120, color=color, lw=3, zorder=4, path_effects=WHITE_EDGE)
    axes[1].set_title(f"{gmm_final.n_components} Gaussians ({gmm_final.covariance_type}): validation log-likelihood "
                      f"{val_log_lik[1]:.1f}\none narrower ellipse per kind of benign traffic")
    for ax in axes:
        plane_limits(ax, P)
        ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.0%} of the variance)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, markerscale=3,
                  frameon=False)
    axes[0].set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.0%} of the variance)")
    fig.suptitle("How the GMM describes the benign training flows, seen on the first two principal components\n"
                 "(each dot is a flow, each ellipse a Gaussian at 2 standard deviations, × its centre)")
    show(fig)


def gaussians_on_pc1(P, pca, gmm_one, gmm_final, val_log_lik):
    """§4.4: the same two models along PC1 only: histogram of the flows and density of the Gaussians
    (a Gaussian of the GMM stays Gaussian on PC1)."""
    x = np.linspace(P[:, 0].min() - 1, P[:, 0].max() + 1, 1000)

    def density_on_pc1(model):
        curves = []
        for w, (centre, cov) in zip(model.weights_, projected_gaussians(model, pca)):
            mean, var = centre[0], cov[0, 0]
            curves.append(w * np.exp(-(x - mean) ** 2 / (2 * var)) / np.sqrt(2 * np.pi * var))
        return np.array(curves)

    fig, axes = plt.subplots(1, 2, figsize=(15, 4.8), sharey=True)
    for ax, model, title, ll in [(axes[0], gmm_one, "1 Gaussian", val_log_lik[0]),
                                 (axes[1], gmm_final, f"{gmm_final.n_components} Gaussians "
                                                      f"({gmm_final.covariance_type})", val_log_lik[1])]:
        ax.hist(P[:, 0], bins=120, density=True, color="lightgray", label="benign training flows (histogram)")
        curves = density_on_pc1(model)
        if len(curves) > 1:
            for k, curve in enumerate(curves):
                ax.plot(x, curve, color=PALETTE[k % len(PALETTE)], lw=1.5, ls="--",
                        label="each Gaussian × its weight (colours as in the previous figure)" if k == 0 else None)
        ax.plot(x, curves.sum(axis=0), color="black", lw=2.5, label="density of the model = sum of the Gaussians")
        ax.set_title(f"{title}: validation log-likelihood {ll:.1f}")
        ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.0%} of the variance)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7.5, loc="upper right")
    axes[0].set_ylabel("density")
    fig.suptitle("The same models along PC1: one bell for everything (left) vs one bell per group of flows (right)")
    show(fig)


def benign_scores(scores, thresholds, params):
    """§4.5: anomaly scores of the benign training and validation flows, with the two alarm thresholds.
    scores: {"train": ..., "val": ...}."""
    colors = {"train": TRAIN_COLOR, "val": VAL_COLOR}
    names = {"train": "benign training flows", "val": "benign validation flows"}
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.6))
    bins = np.linspace(min(v.min() for v in scores.values()), max(v.max() for v in scores.values()), 80)
    for p, values in scores.items():
        axes[0].hist(values, bins=bins, density=True, histtype="step", lw=2, color=colors[p], label=names[p])
        axes[1].plot(*ecdf(values), color=colors[p], lw=2, label=names[p])
    for ax in axes:
        threshold_lines(ax, thresholds, of_validation=True)
    for (q, _), ls in zip(thresholds.items(), THRESHOLD_STYLE):
        axes[1].axhline(q / 100, color="gray", ls=ls, lw=1)
    axes[0].set_yscale("log")
    axes[0].set_xlabel("anomaly score −log p(x) (higher = more suspicious)")
    axes[0].set_ylabel("density (log scale)")
    axes[0].set_title("Anomaly score of the benign flows: everything right of a threshold is an alarm")
    axes[1].set_xlim(np.percentile(scores["val"], 55), np.percentile(scores["val"], 99.8))
    axes[1].set_ylim(0.6, 1.005)
    axes[1].set_xlabel("anomaly score −log p(x) (zoom on the upper part of the ECDF)")
    axes[1].set_ylabel("share of the flows")
    axes[1].set_title("ECDF: each threshold leaves 5% / 1% of the validation flows above it")
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7.5, loc="upper right" if ax is axes[0] else "lower right")
    fig.suptitle(f"Final GMM ({params['n_components']} Gaussians, {params['covariance_type']}): "
                 "anomaly scores of the benign flows and the two alarm thresholds")
    show(fig)


# --- §5: evaluation on the test flows ------------------------------------------------------
def benign_val_vs_test(scores_val, scores_test_benign, thresholds):
    """§5.2: anomaly scores of the benign validation and benign test flows, with the two thresholds."""
    sv, st = scores_val, scores_test_benign
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.6))
    upper = max(np.percentile(np.concatenate([sv, st]), 99), max(thresholds.values()) + 50)
    bins = np.linspace(min(sv.min(), st.min()), upper, 80)          # the few extreme flows are not drawn
    for values, color, name in [(sv, VAL_COLOR, f"benign validation flows ({len(sv):,}, 09:31-09:36)"),
                                (st, TEST_COLOR, f"benign test flows ({len(st):,}, 09:36-13:30)")]:
        axes[0].hist(values, bins=bins, density=True, histtype="step", lw=2, color=color, label=name)
        axes[1].plot(*ecdf(values), color=color, lw=2, label=name)
    for ax in axes:
        threshold_lines(ax, thresholds, of_validation=True)
    for (q, _), ls in zip(thresholds.items(), THRESHOLD_STYLE):
        axes[1].axhline(q / 100, color="gray", ls=ls, lw=1)
    axes[0].set_yscale("log")
    axes[0].set_xlabel("anomaly score −log p(x) (higher = more suspicious; axis cut: the few extreme flows are not drawn)")
    axes[0].set_ylabel("density (log scale)")
    axes[0].set_title("Benign flows: validation vs test")
    axes[1].set_xlim(np.percentile(sv, 55), np.percentile(np.concatenate([sv, st]), 99.5))
    axes[1].set_ylim(0.6, 1.005)
    axes[1].set_xlabel("anomaly score −log p(x) (zoom on the upper part of the ECDF)")
    axes[1].set_ylabel("share of the flows")
    axes[1].set_title("ECDF: the share above each threshold is the false positive rate")
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7.5, loc="upper right" if ax is axes[0] else "lower right")
    fig.suptitle("GMM: anomaly scores of the benign validation and test flows, with the two alarm thresholds")
    show(fig)


def detection_per_class(detection, attacks, percentiles):
    """§5.3: detection rate of every attack class with both thresholds, next to the false positive rate."""
    columns = {q: f"alarms (%), {q}th percentile threshold" for q in percentiles}
    rates = detection.loc[attacks].sort_values(columns[percentiles[-1]])
    fpr_test = detection.loc["benign (false positive rate)"]
    y = np.arange(len(rates))
    style = dict(zip(percentiles, [{"shift": 0.2, "alpha": 0.35, "ls": "--"}, {"shift": -0.2, "alpha": 1.0, "ls": ":"}]))
    fig, ax = plt.subplots(figsize=(13, 6))
    handles = []
    for q, s in style.items():
        ax.barh(y + s["shift"], rates[columns[q]], height=0.38, color=[CLASS_COLORS[c] for c in rates.index],
                alpha=s["alpha"], edgecolor="black", lw=0.6)
        for yi, v in zip(y + s["shift"], rates[columns[q]]):        # value next to the bar, on a white box
            ax.text(max(v, 0) + 0.8, yi, f"{v:.1f}%", va="center", fontsize=8, zorder=4,
                    bbox=dict(facecolor="white", edgecolor="none", pad=0.5))
        ax.axvline(fpr_test[columns[q]], color="black", ls=s["ls"], lw=1.5)
        handles += [Patch(facecolor="gray", alpha=s["alpha"], edgecolor="black",
                          label=f"{q}th percentile threshold ({'light' if s['alpha'] < 1 else 'dark'} bars)"),
                    Line2D([], [], color="black", ls=s["ls"], lw=1.5, label=f"false positive rate on the benign "
                           f"test flows, {q}th threshold ({fpr_test[columns[q]]:.1f}%)")]
    ax.set_yticks(y, [f"{c} ({int(n):,} flows)" for c, n in rates["flows"].items()])
    ax.set_xlim(0, 108)
    ax.set_xlabel("share of the flows of the class raising an alarm (%)")
    ax.set_title(f"GMM: detection rate of every attack class (sorted by the {percentiles[-1]}th percentile threshold)\n"
                 "a bar as long as the black line of its threshold: the attack raises alarms as often as normal traffic")
    ax.legend(handles=handles, fontsize=8, loc="lower right")
    ax.grid(axis="x", alpha=0.3)
    show(fig)


def gaussian_name(gaussians, k):
    """'2 / UDP / 53': number, protocol and most frequent port of the Gaussian (table of §4.4)."""
    port = gaussians.loc[k, "most frequent destination port"].split(" (")[0]
    return f"{k}\n{gaussians.loc[k, 'protocol'].split(' (')[0]}\n{port}"


def landing_heatmaps(share, alarms_shown, flows, gaussians, q, n_components):
    """§5.4: share of the flows of every class assigned to each Gaussian (left) and share of them raising an
    alarm (right). alarms_shown: alarm shares (%) already masked where too few flows; flows: test flows per row."""
    row_names = list(share.index)
    fig, axes = plt.subplots(1, 2, figsize=(18, 6.8), sharey=True)
    panels = [(share, "Blues", "share of the flows of the row assigned to the Gaussian (%)",
               "Where the flows land: most likely Gaussian of each flow"),
              (alarms_shown.reindex(row_names), "Reds", f"alarms among those flows (%), {q}th percentile threshold",
               "Which of them raise an alarm (only cells with at least 20 flows)")]
    for ax, (values, cmap, label, title) in zip(axes, panels):
        array = values.to_numpy(dtype=float)
        image = ax.imshow(np.ma.masked_invalid(array), cmap=cmap, vmin=0, vmax=100, aspect="auto")
        ax.set_facecolor("#f2f2f2")                                   # grey: no value
        for (i, j), v in np.ndenumerate(array):
            if not np.isnan(v) and (v >= 0.5 or ax is axes[1]):
                ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=8,
                        color="white" if v > 60 else "black")
        ax.set_xticks(range(len(share.columns)), [gaussian_name(gaussians, k) for k in share.columns], fontsize=8)
        ax.set_xlabel("Gaussian: number, protocol, most frequent destination port")
        ax.axhline(0.5, color="black", lw=1.5)                       # reference row above, test flows below
        ax.axhline(1.5, color="black", lw=0.8, ls="--")              # benign test flows / attacks
        ax.set_title(title)
        fig.colorbar(image, ax=ax, fraction=0.04, pad=0.02, label=label)
    axes[0].set_yticks(range(len(row_names)), [n if n not in flows.index else f"{n} - test ({flows[n]:,})"
                                               for n in row_names])
    fig.suptitle(f"GMM: the test flows seen through the {n_components} Gaussians of the benign model "
                 "(columns from the largest to the smallest Gaussian)")
    show(fig)


def test_flows_in_plane(P, P_test, pca, labels, alarm, classes, ellipses, q):
    """§5.4: the test flows of every class in the PCA plane of §4.4, over the ellipses of the Gaussians;
    red = alarm, blue = passes as normal traffic."""
    fig, axes = plt.subplots(3, 4, figsize=(17, 11.5), sharex=True, sharey=True)
    for ax, cls in zip(axes.flat, classes):
        ax.scatter(P[:, 0], P[:, 1], s=3, alpha=0.25, color="lightgray", zorder=1)   # benign training flows
        for k, (centre, cov) in enumerate(ellipses):
            draw_ellipse(ax, centre, cov, PALETTE[k % len(PALETTE)])
            ax.annotate(str(k), centre, fontsize=8, fontweight="bold", color=PALETTE[k % len(PALETTE)], zorder=5,
                        ha="center", va="center", path_effects=WHITE_EDGE)
        mask = labels == cls
        for hit, color, z in [(False, MISSED_COLOR, 2), (True, ALARM_COLOR, 4)]:
            sel = mask & (alarm == hit)
            ax.scatter(P_test[sel, 0], P_test[sel, 1], s=10, alpha=0.5, color=color, zorder=z, lw=0)
        n_alarm = int(alarm[mask].sum())
        ax.set_title(f"{cls}: alarm on {n_alarm:,} of {mask.sum():,} flows ({100 * n_alarm / mask.sum():.1f}%)",
                     fontsize=10, color=ALARM_COLOR if n_alarm / mask.sum() > 0.5 else "black")
        plane_limits(ax, P)
        ax.grid(alpha=0.3)
    for ax in axes[-1]:
        ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.0%} of the variance)")
    for ax in axes[:, 0]:
        ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.0%})")
    handles = [Line2D([], [], marker="o", ls="", color=ALARM_COLOR,
                      label=f"test flow with an alarm ({q}th percentile threshold)"),
               Line2D([], [], marker="o", ls="", color=MISSED_COLOR,
                      label="test flow without alarm (passes as normal traffic)"),
               Line2D([], [], marker="o", ls="", color="lightgray", label="benign training flows"),
               Line2D([], [], color="gray", lw=2.5,
                      label="Gaussian k of the GMM (ellipse at 2 std, colours and numbers as in §4.4)")]
    fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=9, frameon=False)
    fig.suptitle("GMM: benign and attack test flows in the PCA plane of the benign training flows, over the "
                 f"{len(ellipses)} Gaussians\n(the plane keeps {pca.explained_variance_ratio_[:2].sum():.0%} of the "
                 f"variance: the score uses all {pca.components_.shape[1]} columns)")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    show(fig, tight=False)


def distance_from_gaussian(distances, contrib, budget, thresholds, centre_score, k):
    """§5.5: distance of the test flows from the centre of Gaussian k (left) and the columns that make it
    (right). distances: {class: distances of its flows}; contrib: median ½ z² per class (rows) and column."""
    classes = list(distances)
    fig, axes = plt.subplots(1, 2, figsize=(17, 6.5), gridspec_kw={"width_ratios": [1, 1.25]})
    box = axes[0].boxplot([np.clip(d, 0.5, None) for d in distances.values()], **HORIZONTAL, whis=(5, 95),
                          showfliers=False, patch_artist=True, widths=0.6)
    for patch, cls in zip(box["boxes"], classes):
        patch.set(facecolor=CLASS_COLORS[cls], alpha=0.6)
    for line in box["medians"]:
        line.set(color="black", lw=2)
    for (q, b), ls in zip(budget.items(), THRESHOLD_STYLE):
        axes[0].axvline(b, color="black", ls=ls, lw=1.5, label=f"alarm above {b:.0f} = {q}th percentile threshold "
                        f"({thresholds[q]:.1f}) - score at the centre ({centre_score:.1f})")
    axes[0].set_xscale("log")
    axes[0].set_yticks(range(1, len(classes) + 1), [f"{c} ({len(d):,})" for c, d in distances.items()])
    axes[0].invert_yaxis()
    axes[0].set_xlabel(f"distance from the centre of Gaussian {k} = sum over the columns of ½ z² (log scale)")
    axes[0].set_title(f"How far from Gaussian {k} the flows assigned to it are\n"
                      "(box: 25th-75th percentile, whiskers: 5th-95th)")
    axes[0].legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.13), frameon=False)
    axes[0].grid(axis="x", alpha=0.3)

    image = axes[1].imshow(contrib.clip(lower=0.1), cmap="magma_r", norm=LogNorm(0.1, 1e6), aspect="auto")
    for (i, j), v in np.ndenumerate(contrib.to_numpy()):
        if v >= 1:
            axes[1].text(j, i, f"{v:,.0f}", ha="center", va="center", fontsize=7.5,
                         color="white" if v > 1e3 else "black")
    axes[1].set_xticks(range(len(contrib.columns)), contrib.columns, rotation=40, ha="right", fontsize=8)
    axes[1].set_yticks(range(len(contrib.index)), contrib.index)
    axes[1].set_title("Which columns make the distance: median ½ z² of each column\n"
                      f"(z = how many standard deviations of Gaussian {k} the flow is from its centre)")
    fig.colorbar(image, ax=axes[1], fraction=0.03, pad=0.02, label="median ½ z² (log scale)")
    fig.suptitle(f"GMM: why some attacks pass as normal traffic - distance of the test flows from the centre "
                 f"of Gaussian {k}")
    show(fig)


def score_distributions(by_class, thresholds):
    """§5.6: anomaly scores of the test flows of every class: box plots (left) and ECDFs (right), symlog x axis."""
    classes = list(by_class)
    fig, axes = plt.subplots(1, 2, figsize=(17, 6.5), gridspec_kw={"width_ratios": [1, 1.1]})
    box = axes[0].boxplot(list(by_class.values()), **HORIZONTAL, whis=(5, 95), showfliers=False, patch_artist=True,
                          widths=0.6)
    for patch, cls in zip(box["boxes"], classes):
        patch.set(facecolor=CLASS_COLORS[cls], alpha=0.6)
    for line in box["medians"]:
        line.set(color="black", lw=2)
    axes[0].set_yticks(range(1, len(classes) + 1), [f"{c} ({len(s):,})" for c, s in by_class.items()])
    axes[0].invert_yaxis()
    axes[0].set_title("Anomaly score of the test flows of every class\n(box: 25th-75th percentile, whiskers: 5th-95th)")
    for cls, values in by_class.items():
        axes[1].plot(*ecdf(values), color=CLASS_COLORS[cls], ls=LINESTYLE[cls], lw=3 if cls == "benign" else 1.8,
                     label=cls)
    axes[1].set_ylabel("share of the flows of the class with a score up to x")
    axes[1].set_title("ECDF of the anomaly score of every class\n(curve far to the right = class easy to tell from benign)")
    axes[1].legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=4, frameon=False)
    for ax in axes:
        threshold_lines(ax, thresholds, label=ax is axes[0])
        ax.set_xscale("symlog", linthresh=LINTHRESH, linscale=2)
        ax.set_xlim(-250, 1e6)
        ax.set_xlabel(f"anomaly score −log p(x) (linear between −{LINTHRESH} and {LINTHRESH}, logarithmic beyond)")
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8, loc="lower right")
    fig.suptitle("GMM: anomaly scores of the benign and attack test flows (classes from the most to the least detected)")
    show(fig)


def roc_curves(roc, operating):
    """§5.7: ROC curves of the benign test flows against all the attacks and against each class, with the
    operating points of the thresholds. roc: {name: (fpr, tpr, auc)}; operating: {q: (fpr %, detection %)}."""
    fig, axes = plt.subplots(1, 2, figsize=(16, 6.8))
    for ax in axes:
        ax.plot([0, 100], [0, 100], color="gray", ls="--", lw=1, label="random score (AUC = 0.5)")
        for cls, (fpr, tpr, auc) in roc.items():
            if cls == "all attacks":
                ax.plot(100 * fpr, 100 * tpr, color="black", lw=3.5, label=f"all attacks (AUC = {auc:.3f})")
            else:
                ax.plot(100 * fpr, 100 * tpr, color=CLASS_COLORS[cls], ls=LINESTYLE[cls], lw=1.6,
                        label=f"{cls} (AUC = {auc:.3f})")
        for (q, (x, y)), marker in zip(operating.items(), ["o", "s"]):
            ax.scatter(x, y, s=110, marker=marker, color="white", edgecolor="black", lw=2, zorder=5,
                       label=f"{q}th percentile threshold: {x:.1f}% false positives, {y:.1f}% detected")
        ax.set_xlabel("false positive rate on the benign test flows (%)")
        ax.set_ylabel("detection rate (%)")
        ax.grid(alpha=0.3)
    axes[0].set_title("ROC curves: every possible threshold, from the strictest (bottom left) to the loosest (top right)")
    axes[0].legend(fontsize=7.5, loc="lower right")
    axes[1].set_xlim(0, 30)
    axes[1].set_ylim(-2, 102)
    axes[1].set_title("Zoom on the first 30% of false positives: the region where a detector is usable")
    fig.suptitle("GMM: ROC curves of the benign test flows against all the attacks and against each class")
    show(fig)


def false_alarms(benign, period, by_period, thresholds):
    """§5.8: score of every benign test flow in time order (left) and false positive rate by recording period
    (right). benign: one row per benign test flow with 'time', 'score' and an 'alarm <q>th' column per threshold."""
    q_low, q_high = thresholds
    fig, axes = plt.subplots(1, 2, figsize=(17, 5.5), gridspec_kw={"width_ratios": [1.6, 1]})
    order = benign["time"].argsort().to_numpy()
    ordered = benign.iloc[order].reset_index(drop=True)              # x axis: the flows in time order
    groups = [("no alarm", ~ordered[f"alarm {q_low}th"]),
              (f"alarm with the {q_low}th percentile threshold only",
               ordered[f"alarm {q_low}th"] & ~ordered[f"alarm {q_high}th"]),
              ("alarm with both thresholds", ordered[f"alarm {q_high}th"])]
    for (label, rows), color in zip(groups, ["gray", "#eda100", ALARM_COLOR]):
        axes[0].scatter(ordered.index[rows], ordered["score"][rows], s=12, alpha=0.7, color=color,
                        label=f"{label} ({rows.sum():,})")
    threshold_lines(axes[0], thresholds, vertical=False)
    periods = period.iloc[order].to_numpy()
    for name in dict.fromkeys(periods):                               # one vertical line where each period begins
        start = int(np.argmax(periods == name))
        axes[0].axvline(start, color="black", lw=0.8)
        axes[0].annotate(name, (start, 1), xycoords=("data", "axes fraction"), xytext=(4, -14),
                         textcoords="offset points", fontsize=9, fontweight="bold")
    axes[0].set_yscale("symlog", linthresh=LINTHRESH, linscale=2)
    axes[0].set_ylim(-250, 2e6)
    axes[0].set_xlabel("benign test flows in time order (the recording periods are separated by gaps)")
    axes[0].set_ylabel("anomaly score (symlog)")
    axes[0].set_title("Every benign test flow: its score over time")
    axes[0].legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3, frameon=False)

    shown = by_period.drop(columns="flows")
    x = np.arange(len(shown))
    colors = [VAL_COLOR if "reference" in p else TEST_COLOR for p in shown.index]     # validation in green
    for i, column in enumerate(shown.columns):
        bars = axes[1].bar(x + (i - 0.5) * 0.38, shown[column], width=0.38, color=colors, alpha=0.4 if i == 0 else 1,
                           edgecolor="black", label=column)
        axes[1].bar_label(bars, fmt="%.1f%%", fontsize=8)
    for q, ls in zip(thresholds, THRESHOLD_STYLE):
        axes[1].axhline(100 - q, color="black", ls=ls, lw=1.2, label=f"expected with the {q}th percentile threshold "
                        f"({100 - q}%)")
    axes[1].set_xticks(x, [f"{p}\n{int(n):,} flows".replace(" (reference)", "\n(reference)")
                           for p, n in by_period["flows"].items()], fontsize=8)
    axes[1].set_ylim(0, 1.5 * shown.to_numpy().max())
    axes[1].set_ylabel("false positive rate (%)")
    axes[1].set_title("False positive rate by recording period")
    axes[1].legend(fontsize=7.5, loc="upper left")
    axes[1].grid(axis="y", alpha=0.3)
    fig.suptitle("GMM: where the false alarms on the benign test flows come from")
    show(fig)
