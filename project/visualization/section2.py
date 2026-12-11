"""
Figures of Section 2 (supervised_learning.ipynb): train/test splits, KNN and Random Forest.
Each function draws one figure of the notebook and shows it; the numbers discussed
in the text are computed in the notebook.
"""

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay

from src.preprocessing import LABELS
from visualization.common import MODEL_COLORS, TEST_COLOR, TRAIN_COLOR, ecdf, show_compact as show


# --- point 2.1: the splits ------------------------------------------------------------
def plain_vs_stratified(plain, strat):
    """§2.2: 500 plain random splits against the stratified one."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.4))
    for ax, col, bins, value in zip(axes, plain.columns, [30, np.arange(150, 231, 2)], strat):
        ax.hist(plain[col], bins=bins, color="#9e9e9e", label="plain split (500 seeds)")
        ax.axvline(value, color=TEST_COLOR, lw=2, label="stratified split (seed 42)")
        ax.set_xlabel(col)
        ax.set_ylabel("number of seeds")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
    axes[0].set_title("Largest deviation of a class share from the dataset")
    axes[1].set_title("ddos_ntp flows in the test set (expected 188)")
    show(fig)


def duration_text(seconds):
    """Readable duration: seconds, minutes or hours."""
    return f"{seconds:.2f} s" if seconds < 60 else f"{seconds / 60:.1f} min" if seconds < 3600 else f"{seconds / 3600:.1f} h"


def temporal_cut(cut_table):
    """§2.3: where the temporal split cuts each class (fraction of the class duration)."""
    fig, ax = plt.subplots(figsize=(11, 4.4))
    for i, lab in enumerate(LABELS[::-1]):
        at = cut_table.loc[lab, "cut at (fraction of the class)"]
        ax.barh(i, at, color=TRAIN_COLOR, height=0.6, label="training flows" if i == 0 else None)
        ax.barh(i, 1 - at, left=at, color=TEST_COLOR, height=0.6, label="test flows" if i == 0 else None)
        ax.text(1.01, i, duration_text(cut_table.loc[lab, "duration of the class (s)"]), va="center", fontsize=9)
    ax.set_yticks(range(len(LABELS)), LABELS[::-1])
    ax.set_ylabel("class")
    ax.set_xlim(0, 1.12)
    ax.set_xlabel("time within the class (0 = first flow, 1 = last flow, dimensionless); real duration on the right")
    ax.set_title("Temporal split: in every class the training flows come before the test flows")
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.13), ncol=2, fontsize=9)
    ax.grid(axis="x", alpha=0.3)
    show(fig)


def split_timelines(timestamps, y, split_index, seed):
    """§2.5: when the training and test flows of three attacks were recorded, in the two splits."""
    fig, axes = plt.subplots(3, 2, figsize=(13, 5.2), sharey=True)
    rng = np.random.default_rng(seed)
    for col, name in enumerate(split_index):
        for row, lab in enumerate(["ddos_ldap", "ddos_syn", "ddos_udp"]):
            ax = axes[row, col]
            t = timestamps[y == lab]
            seconds = (t - t.min()).dt.total_seconds()
            in_train = t.index.isin(split_index[name][0])
            for mask, color, band, part in [(in_train, TRAIN_COLOR, 1, "training"), (~in_train, TEST_COLOR, 0, "test")]:
                ax.scatter(seconds[mask], band + rng.uniform(-0.25, 0.25, mask.sum()), s=2, alpha=0.4, color=color,
                           label=f"{part} flows")
            ax.set_yticks([0, 1], ["test", "train"])
            ax.set_ylim(-0.6, 1.6)
            ax.set_title(f"{name} split - {lab}: {len(t):,} flows in {seconds.max():.2f} s", fontsize=9, loc="left")
            ax.grid(axis="x", alpha=0.3)
        axes[-1, col].set_xlabel("time since the first flow of the class (s)")
    axes[0, 1].legend(loc="upper right", fontsize=8, markerscale=4, framealpha=1)
    fig.suptitle("When the training and the test flows of three attacks were recorded (one dot per flow)")
    show(fig)


# --- point 2.2: models ----------------------------------------------------------------
def confusion(keys, splits, preds, runs, title, ncols=2):
    """Confusion matrices normalised by row (diagonal = recall of each class) of stored runs."""
    nrows = int(np.ceil(len(keys) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(6.4 * ncols, 6.1 * nrows), squeeze=False)
    for ax, key in zip(axes.ravel(), keys):
        ConfusionMatrixDisplay.from_predictions(splits[key[2]][3], preds[key], labels=LABELS, normalize="true",
                                                values_format=".2f", cmap="Blues", colorbar=False, ax=ax)
        ax.set_title(f"{key[0]} {key[1]}, {key[2]} split (test macro-F1 = {runs[key]['test macro-F1']:.3f})", fontsize=10)
        ax.set_xlabel("predicted class")
        ax.set_ylabel("true class")
        ax.tick_params(axis="x", labelrotation=60)
        for text in ax.texts:                                   # small numbers, zeros hidden
            text.set_fontsize(8)
            if text.get_text() == "0.00":
                text.set_text("")
    fig.suptitle(title)
    show(fig)


def validation(curves, xlabel, title, log=False):
    """Training vs validation macro-F1 along one hyper-parameter, one panel per split."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 3.9), sharey=True)
    for ax, split in zip(axes, curves):
        c = curves[split]
        x = c.index.astype(float) if log else np.arange(len(c))      # numeric values on a log axis, else positions
        ax.plot(x, c["train"], "o-", color=TRAIN_COLOR, label="training folds")
        ax.plot(x, c["validation"], "o-", color=TEST_COLOR, label="validation folds (± 1 std)")
        ax.fill_between(x, c["validation"] - c["validation std"], c["validation"] + c["validation std"],
                        color=TEST_COLOR, alpha=0.2)
        best = int(np.argmax(c["validation"].to_numpy()))
        ax.axvline(x[best], color="gray", ls="--", lw=1, label=f"best = {c.index[best]}")
        if log:
            ax.set_xscale("log")
        ax.set_xticks(x, c.index)
        ax.minorticks_off()
        ax.set_xlabel(xlabel)
        ax.set_title(f"{split} split")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    axes[0].set_ylabel("mean macro-F1")
    fig.suptitle(title)
    show(fig)


def grid(tables, x, color_col, marker_col, title, xlabel, annotate=None, log=False):
    """Validation macro-F1 against a time of every combination of a grid search, one panel per split."""
    colors = [TRAIN_COLOR, TEST_COLOR, "#1baf7a"]
    markers = ["o", "^", "s"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    for ax, split in zip(axes, tables):
        t = tables[split]
        values = {col: sorted(t[col].map(str).unique(), key=lambda v: (len(v), v)) for col in [color_col, marker_col]}
        for color, cv in zip(colors, values[color_col]):
            for marker, mv in zip(markers, values[marker_col]):
                part = t[(t[color_col].map(str) == cv) & (t[marker_col].map(str) == mv)]
                ax.scatter(part[x], part["validation macro-F1"], color=color, marker=marker, s=45, alpha=0.85,
                           label=f"{color_col} = {cv}, {marker_col} = {mv}")
                if annotate:                                  # (column, short name) written next to each point
                    for _, row in part.iterrows():
                        ax.annotate(f"{annotate[1]}={row[annotate[0]]}", (row[x], row["validation macro-F1"]),
                                    textcoords="offset points", xytext=(5, -3), fontsize=7)
        if log:
            ax.set_xscale("log")
            ax.xaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
            ax.xaxis.set_minor_formatter(                     # labels at 2 and 5 between the powers of 10
                matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}" if f"{v:g}"[0] in "25" else ""))
        ax.set_xlabel(xlabel)
        ax.set_ylabel("mean validation macro-F1")
        ax.set_title(f"{split} split")
        ax.grid(alpha=0.3)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3 if len(labels) > 4 else 4, fontsize=8, frameon=False)
    fig.suptitle(title)
    fig.tight_layout(rect=(0, 0.13 if len(labels) > 4 else 0.07, 1, 1))
    show(fig, tight=False)


def performance_vs_cost(comparison, n_test):
    """§6.3: test macro-F1 against training and prediction time of every model."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), sharey=True)
    for ax, time_col, xlabel in zip(axes, ["fit time (s)", "predict time (s)"],
                                    ["time to train on the whole training set (s, log scale)",
                                     "time to predict the whole test set (s, log scale)"]):
        for (model_name, config, split), row in comparison.iterrows():
            ax.scatter(row[time_col], row["test macro-F1"], s=80, color=MODEL_COLORS[model_name],
                       marker="o" if config == "tuned" else "X", edgecolor="black" if split == "temporal" else "none",
                       label=f"{model_name}, {config}, {split}")
        ax.set_xscale("log")
        ax.set_xlabel(xlabel)
        ax.grid(alpha=0.3, which="both")
    axes[0].set_ylabel("test macro-F1")
    axes[0].set_title("score vs training time")
    axes[1].set_title(f"score vs prediction time ({n_test:,} test flows)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=8, frameon=False)
    fig.suptitle("Performance vs cost of the two models (colour = model, × = baseline, ● = tuned, black edge = temporal split)")
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    show(fig, tight=False)


# --- point 2.3: analysis of the results --------------------------------------------------
def feature_importance(importance):
    """§7.2: the 12 most important features of the final Random Forest."""
    top = importance.index[:12][::-1]
    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.barh(np.arange(len(top)), importance.loc[top], color=MODEL_COLORS["RF"], label="Random Forest, final model")
    ax.set_yticks(np.arange(len(top)), top)
    ax.set_xlabel("feature importance (share of the total, sums to 1 over the 39 features)")
    ax.set_title("Which features the final Random Forest uses (stratified split): the 12 most important")
    ax.legend(loc="lower right")
    ax.grid(axis="x", alpha=0.3)
    show(fig)


def confused_pairs(model_name, split, X_test, pair_groups, features, units):
    """§7.3: for the most confused pairs (true A, predicted B), ECDF of A correct, B correct, A predicted as B."""
    fig, axes = plt.subplots(len(pair_groups), len(features), figsize=(14, 2.75 * len(pair_groups)))
    for row, groups in enumerate(pair_groups):
        for col, feat in enumerate(features):
            ax = axes[row, col]
            log = feat != "Fwd Packet Length Max"             # packet length (0-1,472 bytes) reads better on a linear axis
            for (label, mask), color, ls in zip(groups.items(), [TRAIN_COLOR, "#1baf7a", "#e34948"], ["-", "-", "--"]):
                ax.plot(*ecdf(X_test.loc[mask, feat] + log), color=color, ls=ls, lw=2, label=f"{label} ({mask.sum():,})")
            if log:
                ax.set_xscale("log")
                ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
            ax.set_xlabel(f"{feat} + 1 ({units[feat]}, log scale)" if log else f"{feat} ({units[feat]})")
            ax.grid(alpha=0.3)
            if col == 0:
                ax.set_ylabel("share of the flows")
                ax.legend(fontsize=7.5, loc="best")
    fig.suptitle(f"{model_name}, {split} split: misclassified flows (red, dashed) against the two classes, "
                 f"three most confused pairs")
    show(fig)


def binary_confusion(cases):
    """§8.1: final models, benign vs attack confusion matrices (number of test flows)."""
    fig, axes = plt.subplots(2, 2, figsize=(8, 6.6))
    for ax, ((m, s), (y_true, y_pred)) in zip(axes.ravel(), cases.items()):
        disp = ConfusionMatrixDisplay.from_predictions(y_true, y_pred, labels=["benign", "attack"],
                                                       cmap="Blues", colorbar=False, ax=ax)
        for text, cell in zip(disp.text_.ravel(), ["TN", "FP", "FN", "TP"]):
            text.set_text(f"{cell}\n{text.get_text()}")
        ax.set_xlabel("predicted group")
        ax.set_ylabel("true group")
        ax.set_title(f"{m}, {s} split", fontsize=10)
    fig.suptitle("Final models, benign vs attack (number of test flows)")
    show(fig)


def roc(curves, auc, binary):
    """§8.2: ROC curves benign vs attack, with the default answer of each model."""
    splits = list(dict.fromkeys(s for _, s in curves))
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4), sharey=True)
    for ax, s in zip(axes, splits):
        for m in dict.fromkeys(m for m, _ in curves):
            fpr, tpr = curves[(m, s)]
            ax.plot(np.maximum(fpr, 1e-4), tpr, color=MODEL_COLORS[m], lw=2, label=f"{m} (AUC = {auc[(m, s)]:.5f})")
            ax.scatter(max(binary[(m, s)]["false positive rate"], 1e-4), binary[(m, s)]["detection rate"],
                       color=MODEL_COLORS[m], s=60, edgecolor="black", zorder=3,
                       label=f"{m}, default answer (most voted class)")
        ax.set_xscale("log")
        ax.set_xlim(8e-5, 1.2)
        ax.set_ylim(0.99, 1.0005)
        ax.set_xlabel("false positive rate (log scale; 0 drawn at 10⁻⁴)")
        ax.set_title(f"{s} split")
        ax.grid(alpha=0.3)
        ax.legend(loc="lower right", fontsize=8)
    axes[0].set_ylabel("detection rate")
    fig.suptitle("ROC curves, benign vs attack, score = 1 − P(benign)")
    show(fig)


def f1_change(drift_f1):
    """§9: change of the per-class F1 from the per-flow to the temporal split."""
    fig, ax = plt.subplots(figsize=(11, 3.8))
    pos = np.arange(len(LABELS))
    for offset, m in [(-0.2, "KNN"), (0.2, "RF")]:
        ax.bar(pos + offset, drift_f1[m], width=0.4, color=MODEL_COLORS[m], label=m)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(pos, LABELS, rotation=35, ha="right")
    ax.set_xlabel("class")
    ax.set_ylabel("F1 temporal − F1 stratified")
    ax.set_title("Change of the per-class F1 from the per-flow to the temporal split (final models)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    show(fig)
