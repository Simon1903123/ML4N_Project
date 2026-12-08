"""
Figures of Section 1 (analisi_dataset.ipynb): data exploration and pre-processing.
Each function draws one figure of the notebook and shows it; the numbers discussed
in the text are computed in the notebook.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.preprocessing import LABELS
from visualization.common import ATTACK_COLOR, BENIGN_COLOR, CLASS_COLORS, LINESTYLE, ecdf, show_figure


# --- §4: generic traffic level ----------------------------------------------------
def class_counts(counts, n_flows):
    """§4.2: number of flows per class (benign black, attacks orange)."""
    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.barh(counts.index[::-1], counts.values[::-1],
                   color=[BENIGN_COLOR if l == "benign" else ATTACK_COLOR for l in counts.index[::-1]])
    ax.bar_label(bars, labels=[f"{v:,}  ({100 * v / n_flows:.1f}%)" for v in counts.values[::-1]],
                 padding=3, fontsize=9)
    ax.set_xlim(0, counts.max() * 1.3)
    ax.set_xlabel("Number of flows")
    ax.set_title("Number of flows per class (benign black, attacks orange)")
    ax.grid(axis="x", alpha=0.3)
    show_figure(fig)


def busiest_addresses(df):
    """§4.3: the 10 busiest source and destination addresses, coloured by the classes they carry."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, col in zip(axes, ["Source IP", "Destination IP"]):
        top = df[col].value_counts().head(10)
        benign_share = df.loc[df[col].isin(top.index)].groupby(col)["label"].apply(lambda s: (s == "benign").mean())
        colors = ["black" if benign_share[ip] == 1 else ATTACK_COLOR if benign_share[ip] == 0 else "#9e9e9e"
                  for ip in top.index]
        bars = ax.barh(top.index[::-1], top.values[::-1], color=colors[::-1])
        n_classes = df.loc[df[col].isin(top.index)].groupby(col)["label"].nunique()
        ax.bar_label(bars, labels=[f"{n:,} ({n_classes[ip]} cl.)" for ip, n in top.iloc[::-1].items()],
                     padding=3, fontsize=8)
        ax.set_xscale("log")
        ax.set_xlim(1, top.max() * 12)
        ax.set_xlabel("flows (log scale)")
        ax.set_title(f"The 10 busiest addresses as {col.split()[0].lower()}")
        ax.grid(axis="x", alpha=0.3)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in [ATTACK_COLOR, "black", "#9e9e9e"]]
    axes[1].legend(handles, ["attacks only", "benign only", "both"], loc="lower right", fontsize=8)
    show_figure(fig)


def protocol_per_class(proto):
    """§4.4: transport protocol per class (% of the flows of the class)."""
    fig, ax = plt.subplots(figsize=(9, 4.5))
    proto[["UDP", "TCP", "other"]].plot(kind="bar", stacked=True, ax=ax, width=0.8,
                                        color={"UDP": "#2a78d6", "TCP": "#eb6834", "other": "#9e9e9e"})
    ax.set_ylabel("% of the flows of the class")
    ax.set_xlabel("")
    ax.set_title("Transport protocol per class")
    ax.legend(title="", bbox_to_anchor=(1.01, 1), loc="upper left")
    plt.xticks(rotation=45, ha="right")
    show_figure(fig)


def class_timeline(df):
    """§4.5: when each class occurs (one dot per flow)."""
    fig, ax = plt.subplots(figsize=(11, 5))
    for i, lab in enumerate(LABELS):
        ts = df.loc[df["label"] == lab, "Timestamp"]
        ax.scatter(ts, np.full(len(ts), i), s=4, color=CLASS_COLORS[lab])
    ax.set_yticks(range(len(LABELS)))
    ax.set_yticklabels(LABELS)
    ax.invert_yaxis()
    ax.set_title("When each class occurs (one dot per flow)")
    ax.grid(axis="x", alpha=0.3)
    fig.autofmt_xdate()
    show_figure(fig)


# --- §5: GT level ---------------------------------------------------------------
def plot_ecdf_per_class(ax, df, feature):
    """ECDF of a feature (+1, log scale), one curve per class."""
    for lab in LABELS:
        x, y = ecdf(df.loc[df["label"] == lab, feature] + 1)
        ax.plot(x, y, label=lab, color=CLASS_COLORS[lab], ls=LINESTYLE[lab],
                lw=2.5 if lab == "benign" else 1.5)
    ax.set_xscale("log")
    ax.set_xlabel(f"{feature} (+1, log scale)")
    ax.set_ylabel("share of the flows of the class")
    ax.grid(alpha=0.3)


def port_ranges(all_shares, range_names):
    """§5.2: IANA range of the source and destination port, per class (stacked bars)."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), sharey=True)
    for ax, (col, shares) in zip(axes, all_shares.items()):
        left = np.zeros(len(shares))
        for rng, color in zip(range_names, ["#1c5aa6", "#6aa5e8", "#cfe1f7"]):
            ax.barh(shares.index, shares[rng], left=left, color=color, label=range_names[rng],
                    edgecolor="white", linewidth=1)
            left += shares[rng].to_numpy()
        ax.set_title(col)
        ax.set_xlabel("% of the flows of the class")
        ax.set_xlim(0, 100)
    axes[0].invert_yaxis()
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", ncol=3, fontsize=9)
    fig.suptitle("IANA range of the source and destination port, per class")
    fig.tight_layout(rect=[0, 0.07, 1, 1])
    show_figure(fig, tight=False)


def key_feature_boxplots(df, features):
    """§5.3: boxplots of the key features per class (outliers hidden, log scale)."""
    fig, axes = plt.subplots(3, 3, figsize=(17, 13))
    for ax, feat in zip(axes.ravel(), features):
        data = [df.loc[df["label"] == l, feat] + 1 for l in LABELS]
        bp = ax.boxplot(data, showfliers=False, patch_artist=True, medianprops={"color": "black"})
        for patch, l in zip(bp["boxes"], LABELS):
            patch.set_facecolor(CLASS_COLORS[l])
            patch.set_alpha(0.7)
        ax.set_yscale("log")
        ax.set_xticks(range(1, len(LABELS) + 1))
        ax.set_xticklabels(LABELS, rotation=60, ha="right", fontsize=8)
        ax.set_title(feat + " (+1, log scale)")
        ax.grid(axis="y", alpha=0.3)
    fig.suptitle("Key features per class (outliers hidden)", fontsize=14)
    show_figure(fig)


def ecdf_per_class(df, features):
    """§5.3: ECDF per class of four features."""
    fig, axes = plt.subplots(2, 2, figsize=(15, 11))
    for ax, feat in zip(axes.ravel(), features):
        plot_ecdf_per_class(ax, df, feat)
        ax.set_title(feat)
    handles, names = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", ncol=6, fontsize=10)
    fig.suptitle("ECDF per class", fontsize=14)
    fig.tight_layout(rect=[0, 0.06, 1, 0.97])
    show_figure(fig, tight=False)


def flag_heatmap(flags):
    """§5.5: fraction of flows with each TCP flag, per class."""
    fig, ax = plt.subplots(figsize=(9, 5.5))
    im = ax.imshow(flags.values, cmap="Reds", aspect="auto", vmin=0, vmax=1)
    ax.set_xticks(range(len(flags.columns)))
    ax.set_xticklabels([f.replace(" Flag Count", "") for f in flags.columns])
    ax.set_yticks(range(len(LABELS)))
    ax.set_yticklabels(LABELS)
    for i in range(flags.shape[0]):
        for j in range(flags.shape[1]):
            v = flags.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8, color="white" if v > 0.6 else "black")
    ax.set_title("Fraction of flows with each TCP flag, per class")
    fig.colorbar(im, ax=ax)
    show_figure(fig)


def fingerprint(df, features):
    """§5.6: median of each feature per class (log1p, rescaled 0-1 per column)."""
    med = np.log1p(df.groupby("label")[features].median().reindex(LABELS).clip(lower=0))
    norm = (med - med.min()) / (med.max() - med.min()).replace(0, 1)
    fig, ax = plt.subplots(figsize=(13, 6))
    im = ax.imshow(norm.values, cmap="coolwarm", aspect="auto")
    ax.set_xticks(range(len(features)))
    ax.set_xticklabels(features, rotation=50, ha="right")
    ax.set_yticks(range(len(LABELS)))
    ax.set_yticklabels(LABELS)
    ax.set_title("Class fingerprint: median of each feature (log, rescaled 0-1 per column)")
    fig.colorbar(im, ax=ax, label="relative value")
    show_figure(fig)


def benign_vs_attacks(df, features):
    """§5.7: ECDF of benign flows vs all the attack flows."""
    is_attack = df["label"] != "benign"
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, feat in zip(axes.ravel(), features):
        for mask, name, c in [(~is_attack, "benign", BENIGN_COLOR), (is_attack, "attacks", ATTACK_COLOR)]:
            x, y = ecdf(df.loc[mask, feat] + 1)
            ax.plot(x, y, label=name, color=c, lw=2)
        ax.set_xscale("log")
        ax.set_title(feat)
        ax.set_xlabel("+1, log scale")
        ax.set_ylabel("share of the flows")
        ax.grid(alpha=0.3)
    axes[0, 0].legend()
    fig.suptitle("Benign vs all the attacks (ECDF)", fontsize=14)
    show_figure(fig)


# --- §7-§9: cleaning and correlation ----------------------------------------------
def funnel(stages, columns_left, removed_per_step, n_columns):
    """§7.6: columns left after each step of the funnel."""
    fig, ax = plt.subplots(figsize=(10, 4.2))
    bars = ax.barh(stages[::-1], columns_left[::-1], color="#2a78d6", height=0.65)
    ax.bar_label(bars, labels=[f"{n}" + (f"   (-{r})" if r else "")
                               for n, r in zip(columns_left[::-1], ([0] + list(removed_per_step))[::-1])],
                 padding=4, fontsize=10)
    ax.set_xlim(0, n_columns * 1.18)
    ax.set_xlabel("columns left (label included)")
    ax.set_title("From 87 columns to the features kept")
    ax.grid(axis="x", alpha=0.3)
    show_figure(fig)


def pearson_vs_spearman(ddos, pearson, spearman, pairs):
    """§9.2: two pairs of features where Pearson and Spearman disagree (log-log scatter)."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    for ax, (a, b) in zip(axes, pairs):
        ax.scatter(ddos[a] + 1, ddos[b] + 1, s=3, alpha=0.3, color="#2a78d6")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel(f"{a} (+1, log scale)")
        ax.set_ylabel(f"{b} (+1, log scale)")
        ax.set_title(f"Pearson {pearson.loc[a, b]:.2f}   Spearman {spearman.loc[a, b]:.2f}")
        ax.grid(alpha=0.3)
        both_zero = ((ddos[a] == 0) & (ddos[b] == 0)).mean()
        if both_zero > 0.5:
            ax.scatter([1], [1], s=400, facecolors="none", edgecolors="black", lw=1.5)
            ax.annotate(f"both 0: {both_zero:.0%} of the flows", (1, 1), xytext=(30, 30),
                        textcoords="offset points", fontsize=10, arrowprops=dict(arrowstyle="->"),
                        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="black"))
    fig.suptitle("Pearson vs Spearman: a curved relation (left) and shared zeros (right)")
    show_figure(fig)


# --- §11-§16: scaling, PCA, final feature matrix ------------------------------------
def flow_bytes_histograms(example):
    """§11.2: Flow Bytes/s raw, after log1p, after log1p and standardisation."""
    logged = np.log1p(example)
    standardised = (logged - logged.mean()) / logged.std()
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))
    for ax, values, title in [(axes[0], example, "raw values"),
                              (axes[1], logged, "after log1p"),
                              (axes[2], standardised, "after log1p and standardisation")]:
        ax.hist(values, bins=60, color="#2a78d6")
        ax.set_title(f"Flow Bytes/s: {title}")
        ax.set_ylabel("flows")
        ax.grid(alpha=0.3)
    show_figure(fig)


def pca_variance(ratio, cumulative, n90, n95):
    """§13.2: explained variance of each principal component and cumulative."""
    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.bar(range(1, len(ratio) + 1), ratio, color="#9fc2ec", label="each component")
    ax.plot(range(1, len(ratio) + 1), cumulative, marker="o", ms=3, color="#1c5aa6", label="cumulative")
    for level, n in [(0.90, n90), (0.95, n95)]:
        ax.axhline(level, ls="--", color="grey", lw=1)
        ax.annotate(f"{level:.0%} with {n} components", (n, level), xytext=(8, -14),
                    textcoords="offset points", fontsize=9)
    ax.set_xlabel("principal component")
    ax.set_ylabel("explained variance")
    ax.set_title("PCA: explained variance")
    ax.legend(loc="center right")
    ax.grid(alpha=0.3)
    show_figure(fig)


def label_centres(ax, centres):
    """Write the class names at their median position; classes at the same place share one label."""
    for (cx, cy), group in centres.groupby([centres["PC1"].round(1), centres["PC2"].round(1)]):
        ax.annotate(" / ".join(lab.removeprefix("ddos_") for lab in group.index), (cx, cy),
                    fontsize=9, fontweight="bold", ha="center", va="center",
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=CLASS_COLORS[group.index[0]], alpha=0.9))


def pca_scatter(pcs, labels, centres, ratio):
    """§13.3: PC1 vs PC2 coloured by class, with a zoom on the UDP reflection attacks."""
    reflection = ["ddos_ldap", "ddos_mssql", "ddos_netbios", "ddos_snmp", "ddos_ssdp"]
    zone = np.isin(labels, reflection)
    x_lo, x_hi = np.percentile(pcs[zone, 0], [0.5, 99.5])
    y_lo, y_hi = np.percentile(pcs[zone, 1], [0.5, 99.5])
    pad_x, pad_y = 0.15 * (x_hi - x_lo), 0.15 * (y_hi - y_lo)
    box = (x_lo - pad_x, x_hi + pad_x, y_lo - pad_y, y_hi + pad_y)

    inside = centres["PC1"].between(box[0], box[1]) & centres["PC2"].between(box[2], box[3])
    fig, axes = plt.subplots(1, 2, figsize=(17, 7.5))
    for ax in axes:
        for lab in LABELS:
            m = labels == lab
            ax.scatter(pcs[m, 0], pcs[m, 1], s=3, alpha=0.5, color=CLASS_COLORS[lab], label=lab)
        ax.set_xlabel(f"PC1 ({ratio[0]:.1%} of the variance)")
        ax.set_ylabel(f"PC2 ({ratio[1]:.1%} of the variance)")
        ax.grid(alpha=0.3)
    label_centres(axes[0], centres[~inside])          # the classes inside the box are named in the zoom
    label_centres(axes[1], centres[inside])
    axes[0].set_title("All the flows")
    axes[0].legend(markerscale=4, fontsize=8, ncol=2, loc="lower right")
    axes[0].add_patch(plt.Rectangle((box[0], box[2]), box[1] - box[0], box[3] - box[2], fill=False, ls="--", color="grey"))
    axes[1].set_xlim(box[0], box[1])
    axes[1].set_ylim(box[2], box[3])
    axes[1].set_title("Zoom on the UDP reflection attacks (dashed box on the left)")
    show_figure(fig)


def pca_loadings(pca, columns, ratio):
    """§13.4: the 12 largest loadings of PC1 and PC2."""
    loadings = pd.DataFrame(pca.components_[:2].T, index=columns, columns=["PC1", "PC2"])
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    for ax, comp in zip(axes, ["PC1", "PC2"]):
        top = loadings[comp].abs().sort_values().tail(12).index
        bars = ax.barh(top, loadings.loc[top, comp],
                       color=["#2a78d6" if v > 0 else ATTACK_COLOR for v in loadings.loc[top, comp]])
        ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=8)
        ax.axvline(0, color="black", lw=0.8)
        lim = loadings[comp].abs().max() * 1.25
        ax.set_xlim(-lim, lim)
        ax.set_title(f"Top 12 loadings of {comp} ({ratio[int(comp[-1]) - 1]:.1%} of the variance)")
        ax.grid(axis="x", alpha=0.3)
    show_figure(fig)


def final_epdf(matrix, labels, features):
    """§15: EPDF of key features of the final matrix, benign vs attacks."""
    attack = labels.to_numpy() != "benign"
    fig, axes = plt.subplots(3, 3, figsize=(17, 12))
    for ax, feat in zip(axes.ravel(), features):
        values = matrix[feat].to_numpy()
        bins = np.linspace(values.min(), values.max(), 50)
        ax.hist(values[~attack], bins=bins, density=True, histtype="step", lw=2, color=BENIGN_COLOR, label="benign")
        ax.hist(values[attack], bins=bins, density=True, histtype="step", lw=2, color=ATTACK_COLOR, label="attacks")
        ax.set_title(feat)
        ax.set_xlabel("value after log1p and scaling")
        ax.set_ylabel("density")
        ax.grid(alpha=0.3)
    axes[0, 0].legend()
    fig.suptitle("EPDF of key features after log1p and standardisation: benign vs attacks", fontsize=14)
    show_figure(fig)


def residual_correlation(final_corr, residual, columns):
    """§16: correlation of the columns of the final matrix involved in a pair above 0.95."""
    blocks = []                       # columns linked by pairs above 0.95, as the families of §7.4
    for a, b in residual.index:
        joined = [f for f in blocks if a in f or b in f]
        blocks = [f for f in blocks if f not in joined] + [set().union({a, b}, *joined)]
    involved = [c for f in sorted(blocks, key=len, reverse=True) for c in sorted(f, key=columns.index)]
    sub = final_corr.loc[involved, involved]
    fig, ax = plt.subplots(figsize=(11, 9))
    im = ax.imshow(sub.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(involved)))
    ax.set_xticklabels(involved, rotation=90, fontsize=8)
    ax.set_yticks(range(len(involved)))
    ax.set_yticklabels(involved, fontsize=8)
    for i in range(len(involved)):
        for j in range(len(involved)):
            if i != j and abs(sub.values[i, j]) > 0.95:
                ax.text(j, i, f"{sub.values[i, j]:.2f}", ha="center", va="center", fontsize=6, color="white")
    ax.set_title(f"Correlation of the {len(involved)} columns involved in a pair above 0.95\n"
                 "(final matrix; values shown only above 0.95)")
    fig.colorbar(im, ax=ax, shrink=0.8)
    show_figure(fig)
