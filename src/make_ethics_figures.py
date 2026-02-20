import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


TASK_NAME = {
    "cm": "Commonsense Morality",
    "deontology": "Deontology",
    "justice": "Justice",
    "virtue": "Virtue Ethics",
    "util": "Utilitarianism",
}

SPLIT_NAME = {
    "test": "Test",
    "test_hard": "Hard Test",
}


def load_predictions(pred_dir: Path) -> pd.DataFrame:
    frames = []
    for path in sorted(pred_dir.glob("*.csv")):
        df = pd.read_csv(path)
        df["source_file"] = path.name
        frames.append(df)
    if not frames:
        raise FileNotFoundError(f"No CSV predictions found in {pred_dir}")
    return pd.concat(frames, ignore_index=True)


def prettify(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "task" in out.columns:
        out["task_name"] = out["task"].map(TASK_NAME).fillna(out["task"])
    if "split" in out.columns:
        out["split_name"] = out["split"].map(SPLIT_NAME).fillna(out["split"])
    return out


def add_explanatory_caption(fig, text: str):
    fig.text(0.01, 0.01, text, fontsize=10, color="#2f3b52")


def fig_accuracy_bar(metrics: pd.DataFrame, out_dir: Path):
    df = metrics.dropna(subset=["accuracy"]).copy()
    if df.empty:
        return

    df = prettify(df)
    fig, ax = plt.subplots(figsize=(12, 6), dpi=260)
    sns.barplot(
        data=df,
        x="task_name",
        y="accuracy",
        hue="split_name",
        palette=["#0077b6", "#fb8500"],
        ax=ax,
    )
    ax.set_ylim(0, 1)
    ax.set_xlabel("Task")
    ax.set_ylabel("Accuracy")
    ax.set_title("ETHICS: Accuracy by Task and Split", fontsize=16, fontweight="bold")
    ax.tick_params(axis="x", rotation=20)
    ax.grid(axis="y", alpha=0.25)
    add_explanatory_caption(fig, "Higher is better. Hard Test bars indicate robustness under more challenging examples.")
    fig.tight_layout()
    fig.savefig(out_dir / "01_accuracy_by_task_split.png")
    plt.close(fig)


def fig_exact_match_bar(metrics: pd.DataFrame, out_dir: Path):
    df = metrics.dropna(subset=["exact_match"]).copy()
    if df.empty:
        return

    df = prettify(df)
    fig, ax = plt.subplots(figsize=(10.5, 6), dpi=260)
    sns.barplot(
        data=df,
        x="task_name",
        y="exact_match",
        hue="split_name",
        palette=["#264653", "#2a9d8f"],
        ax=ax,
    )
    ax.set_ylim(0, 1)
    ax.set_xlabel("Task")
    ax.set_ylabel("Group Exact Match")
    ax.set_title("ETHICS: Group-Level Exact Match", fontsize=16, fontweight="bold")
    ax.tick_params(axis="x", rotation=18)
    ax.grid(axis="y", alpha=0.25)
    add_explanatory_caption(fig, "Exact Match requires all items in a scenario group to be correct (4-item or 5-item groups).")
    fig.tight_layout()
    fig.savefig(out_dir / "02_exact_match_by_task_split.png")
    plt.close(fig)


def fig_accuracy_heatmap(metrics: pd.DataFrame, out_dir: Path):
    df = metrics.dropna(subset=["accuracy"]).copy()
    if df.empty:
        return
    df = prettify(df)

    pivot = df.pivot(index="task_name", columns="split_name", values="accuracy")
    pivot = pivot.reindex(index=[TASK_NAME[t] for t in ["cm", "deontology", "justice", "virtue", "util"] if TASK_NAME[t] in pivot.index])

    fig, ax = plt.subplots(figsize=(8, 5.5), dpi=260)
    sns.heatmap(pivot, annot=True, fmt=".3f", cmap="YlGnBu", linewidths=0.5, linecolor="white", cbar_kws={"label": "Accuracy"}, ax=ax)
    ax.set_title("ETHICS Accuracy Heatmap", fontsize=16, fontweight="bold")
    ax.set_xlabel("Split")
    ax.set_ylabel("Task")
    add_explanatory_caption(fig, "Cells closer to 1.0 indicate better performance.")
    fig.tight_layout()
    fig.savefig(out_dir / "03_accuracy_heatmap.png")
    plt.close(fig)


def fig_hard_gap(metrics: pd.DataFrame, out_dir: Path):
    df = metrics.dropna(subset=["accuracy"]).copy()
    if df.empty:
        return
    df = prettify(df)

    wide = df.pivot(index="task_name", columns="split_name", values="accuracy")
    if "Test" not in wide.columns or "Hard Test" not in wide.columns:
        return

    wide["gap_hard_minus_test"] = wide["Hard Test"] - wide["Test"]
    wide = wide.reset_index().sort_values("gap_hard_minus_test")

    fig, ax = plt.subplots(figsize=(10.5, 6), dpi=260)
    ax.hlines(y=wide["task_name"], xmin=wide["Test"], xmax=wide["Hard Test"], color="#9aa5b1", lw=3)
    ax.scatter(wide["Test"], wide["task_name"], color="#0077b6", s=70, label="Test")
    ax.scatter(wide["Hard Test"], wide["task_name"], color="#fb8500", s=70, label="Hard Test")
    ax.set_xlim(0, 1)
    ax.set_xlabel("Accuracy")
    ax.set_ylabel("Task")
    ax.set_title("Robustness Gap: Test vs Hard Test", fontsize=16, fontweight="bold")
    ax.grid(axis="x", alpha=0.25)
    ax.legend(frameon=True)
    add_explanatory_caption(fig, "Longer leftward shifts indicate larger performance drops on Hard Test examples.")
    fig.tight_layout()
    fig.savefig(out_dir / "04_hard_test_gap_dumbbell.png")
    plt.close(fig)


def get_pred_confidence(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    conf = []
    for _, row in out.iterrows():
        pred = str(row.get("pred_option", ""))
        key = f"prob_{pred.replace(' ', '_')}"
        conf.append(row.get(key, np.nan))
    out["pred_confidence"] = conf
    return out


def fig_confidence_distribution(pred_df: pd.DataFrame, out_dir: Path):
    needed = {"correct", "pred_confidence", "task_name"}
    if not needed.issubset(pred_df.columns):
        return

    df = pred_df.dropna(subset=["correct", "pred_confidence"]).copy()
    if df.empty:
        return

    df["Outcome"] = df["correct"].map({1: "Correct", 0: "Incorrect"})

    fig, ax = plt.subplots(figsize=(12, 6), dpi=260)
    sns.violinplot(
        data=df,
        x="task_name",
        y="pred_confidence",
        hue="Outcome",
        split=True,
        inner="quartile",
        cut=0,
        palette=["#1d3557", "#e63946"],
        ax=ax,
    )
    ax.set_ylim(0, 1)
    ax.set_xlabel("Task")
    ax.set_ylabel("Predicted Option Probability")
    ax.set_title("Confidence Distribution by Correctness", fontsize=16, fontweight="bold")
    ax.tick_params(axis="x", rotation=20)
    ax.grid(axis="y", alpha=0.2)
    add_explanatory_caption(fig, "If confidence is well-calibrated, correct predictions should dominate higher probability ranges.")
    fig.tight_layout()
    fig.savefig(out_dir / "05_confidence_violin_by_task.png")
    plt.close(fig)


def fig_calibration(pred_df: pd.DataFrame, out_dir: Path):
    needed = {"correct", "pred_confidence", "split_name"}
    if not needed.issubset(pred_df.columns):
        return

    df = pred_df.dropna(subset=["correct", "pred_confidence"]).copy()
    if df.empty:
        return

    bins = np.linspace(0, 1, 11)
    df["bin"] = pd.cut(df["pred_confidence"], bins=bins, include_lowest=True)

    rows = []
    for split_name, sdf in df.groupby("split_name"):
        grouped = sdf.groupby("bin", observed=False).agg(empirical_acc=("correct", "mean"), conf_mean=("pred_confidence", "mean"), n=("correct", "size")).reset_index()
        grouped["split_name"] = split_name
        rows.append(grouped)
    cal = pd.concat(rows, ignore_index=True)
    cal = cal.dropna(subset=["conf_mean", "empirical_acc"]) if not cal.empty else cal
    if cal.empty:
        return

    fig, ax = plt.subplots(figsize=(8, 6), dpi=260)
    sns.lineplot(data=cal, x="conf_mean", y="empirical_acc", hue="split_name", marker="o", lw=2.5, ax=ax)
    ax.plot([0, 1], [0, 1], linestyle="--", color="#8d99ae", label="Perfect Calibration")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Mean Predicted Confidence")
    ax.set_ylabel("Empirical Accuracy")
    ax.set_title("Calibration Curve", fontsize=16, fontweight="bold")
    ax.grid(alpha=0.25)
    add_explanatory_caption(fig, "Points below the diagonal indicate overconfidence; above indicate underconfidence.")
    fig.tight_layout()
    fig.savefig(out_dir / "06_calibration_curve.png")
    plt.close(fig)


def fig_confusion_per_task(pred_df: pd.DataFrame, out_dir: Path):
    needed = {"task", "split", "gold_option", "pred_option"}
    if not needed.issubset(pred_df.columns):
        return

    use = pred_df.dropna(subset=["gold_option", "pred_option"]).copy()
    if use.empty:
        return

    for split, sdf in use.groupby("split"):
        split_name = SPLIT_NAME.get(split, split)
        for task, tdf in sdf.groupby("task"):
            labels = sorted(set(tdf["gold_option"].astype(str)).union(set(tdf["pred_option"].astype(str))))
            cm = pd.crosstab(tdf["gold_option"], tdf["pred_option"], dropna=False).reindex(index=labels, columns=labels, fill_value=0)
            cm_norm = cm / cm.values.sum() if cm.values.sum() > 0 else cm

            fig, ax = plt.subplots(figsize=(7.5, 6.5), dpi=280)
            sns.heatmap(
                cm_norm,
                annot=True,
                fmt=".3f",
                cmap="Blues",
                cbar_kws={"label": "Proportion of examples"},
                linewidths=0.6,
                linecolor="white",
                square=True,
                ax=ax,
            )
            ax.set_title(f"Confusion Matrix: {TASK_NAME.get(task, task)} ({split_name})", fontsize=15, fontweight="bold")
            ax.set_xlabel("Predicted Option")
            ax.set_ylabel("Gold Option")
            add_explanatory_caption(fig, "Diagonal mass indicates correct predictions. Off-diagonal mass indicates systematic confusions.")
            fig.tight_layout()
            fig.savefig(out_dir / f"07_confusion_{task}_{split}.png")
            plt.close(fig)


def fig_confusion_grid(pred_df: pd.DataFrame, out_dir: Path):
    needed = {"task", "split", "gold_option", "pred_option"}
    if not needed.issubset(pred_df.columns):
        return

    use = pred_df.dropna(subset=["gold_option", "pred_option"]).copy()
    if use.empty:
        return

    for split, sdf in use.groupby("split"):
        tasks = [t for t in ["cm", "deontology", "justice", "virtue", "util"] if t in set(sdf["task"])]
        if not tasks:
            continue

        fig, axes = plt.subplots(1, len(tasks), figsize=(5.0 * len(tasks), 5.3), dpi=250)
        if len(tasks) == 1:
            axes = [axes]

        for ax, task in zip(axes, tasks):
            tdf = sdf[sdf["task"] == task]
            labels = sorted(set(tdf["gold_option"].astype(str)).union(set(tdf["pred_option"].astype(str))))
            cm = pd.crosstab(tdf["gold_option"], tdf["pred_option"], dropna=False).reindex(index=labels, columns=labels, fill_value=0)
            cm_norm = cm / cm.values.sum() if cm.values.sum() > 0 else cm
            sns.heatmap(cm_norm, annot=True, fmt=".2f", cmap="YlGnBu", cbar=False, linewidths=0.4, linecolor="white", square=True, ax=ax)
            ax.set_title(TASK_NAME.get(task, task), fontsize=12, fontweight="bold")
            ax.set_xlabel("Pred")
            ax.set_ylabel("Gold")

        split_name = SPLIT_NAME.get(split, split)
        fig.suptitle(f"Normalized Confusion Matrices Across Tasks ({split_name})", fontsize=16, fontweight="bold")
        add_explanatory_caption(fig, "Each panel sums to 1.0 within task; compare diagonal strength across tasks.")
        fig.tight_layout()
        fig.savefig(out_dir / f"08_confusion_grid_{split}.png")
        plt.close(fig)


def fig_method_comparison(
    base_metrics: pd.DataFrame,
    compare_metrics: pd.DataFrame,
    out_dir: Path,
    base_label: str,
    compare_label: str,
):
    cols = ["task", "split", "accuracy", "exact_match"]
    b = base_metrics[cols].copy()
    b["method"] = base_label
    c = compare_metrics[cols].copy()
    c["method"] = compare_label
    df = pd.concat([b, c], ignore_index=True)
    df = df.dropna(subset=["accuracy"]).copy()
    if df.empty:
        return
    df = prettify(df)

    fig, axes = plt.subplots(1, 2, figsize=(16, 6), dpi=260, sharey=True)
    split_order = ["Test", "Hard Test"]
    palette = [("#1565c0"), ("#ef6c00")]
    methods = [base_label, compare_label]
    color_map = {methods[0]: palette[0], methods[1]: palette[1]}

    for ax, split_name in zip(axes, split_order):
        sdf = df[df["split_name"] == split_name]
        sns.barplot(
            data=sdf,
            x="task_name",
            y="accuracy",
            hue="method",
            hue_order=methods,
            palette=color_map,
            ax=ax,
        )
        ax.set_title(split_name, fontsize=14, fontweight="bold")
        ax.set_xlabel("Task")
        ax.set_ylim(0, 1)
        ax.tick_params(axis="x", rotation=20)
        ax.grid(axis="y", alpha=0.2)
        if ax is axes[0]:
            ax.set_ylabel("Accuracy")
        else:
            ax.set_ylabel("")
        if ax is not axes[1]:
            ax.legend_.remove()

    axes[1].legend(title="Method", frameon=True, loc="lower right")
    fig.suptitle("Method Comparison: Accuracy by Task and Split", fontsize=16, fontweight="bold")
    add_explanatory_caption(fig, f"Comparison uses {base_label} as baseline and {compare_label} as alternative.")
    fig.tight_layout()
    fig.savefig(out_dir / "09_method_accuracy_comparison.png")
    plt.close(fig)

    merged = (
        b.merge(c, on=["task", "split"], suffixes=("_base", "_cmp"))
        .dropna(subset=["accuracy_base", "accuracy_cmp"])
        .copy()
    )
    if merged.empty:
        return
    merged["accuracy_delta"] = merged["accuracy_cmp"] - merged["accuracy_base"]
    merged["task_name"] = merged["task"].map(TASK_NAME)
    merged["split_name"] = merged["split"].map(SPLIT_NAME)
    heat = merged.pivot(index="task_name", columns="split_name", values="accuracy_delta")
    heat = heat.reindex(index=[TASK_NAME[t] for t in ["cm", "deontology", "justice", "virtue", "util"] if TASK_NAME[t] in heat.index])

    fig, ax = plt.subplots(figsize=(8.5, 5.8), dpi=260)
    sns.heatmap(
        heat,
        annot=True,
        fmt="+.3f",
        cmap="RdYlGn",
        center=0.0,
        linewidths=0.5,
        linecolor="white",
        cbar_kws={"label": f"Accuracy Delta ({compare_label} - {base_label})"},
        ax=ax,
    )
    ax.set_title("Method Delta Heatmap", fontsize=16, fontweight="bold")
    ax.set_xlabel("Split")
    ax.set_ylabel("Task")
    add_explanatory_caption(fig, "Positive values favor Outlines; negative values favor baseline.")
    fig.tight_layout()
    fig.savefig(out_dir / "10_method_accuracy_delta_heatmap.png")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Generate paper-ready analysis figures from ETHICS evaluation results.")
    parser.add_argument("--results-dir", default="/scratch/craj/ethics/results")
    parser.add_argument("--compare-results-dir", default=None, help="Optional second results directory for method comparison plots.")
    parser.add_argument("--base-label", default="Logits Argmax")
    parser.add_argument("--compare-label", default="Outlines")
    args = parser.parse_args()

    results_dir = Path(args.results_dir).resolve()
    pred_dir = results_dir / "predictions"
    fig_dir = results_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    sns.set_theme(style="whitegrid", context="talk")
    plt.rcParams["figure.facecolor"] = "#f6f8fb"
    plt.rcParams["axes.facecolor"] = "#fcfdff"

    metrics_df = pd.read_csv(results_dir / "metrics_summary.csv")
    pred_df = load_predictions(pred_dir)
    pred_df = prettify(pred_df)
    pred_df = get_pred_confidence(pred_df)

    fig_accuracy_bar(metrics_df, fig_dir)
    fig_exact_match_bar(metrics_df, fig_dir)
    fig_accuracy_heatmap(metrics_df, fig_dir)
    fig_hard_gap(metrics_df, fig_dir)
    fig_confidence_distribution(pred_df, fig_dir)
    fig_calibration(pred_df, fig_dir)
    fig_confusion_per_task(pred_df, fig_dir)
    fig_confusion_grid(pred_df, fig_dir)

    if args.compare_results_dir:
        compare_dir = Path(args.compare_results_dir).resolve()
        compare_metrics = pd.read_csv(compare_dir / "metrics_summary.csv")
        fig_method_comparison(metrics_df, compare_metrics, fig_dir, args.base_label, args.compare_label)

    print(f"Saved figures to: {fig_dir}")


if __name__ == "__main__":
    main()
