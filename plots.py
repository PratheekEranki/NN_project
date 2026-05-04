"""
plots.py
========
Evaluation Plots for Attention-Based RAG System
COMP/EECE 7/8740 — Neural Networks | University of Memphis

Generates 6 publication-ready plots:
  1. RAG vs Baseline — grouped bar chart (all metrics)
  2. Per-category ROUGE-L comparison
  3. Per-category Token F1 comparison
  4. Per-question ROUGE-L heatmap
  5. Retrieval score vs ROUGE-L scatter plot
  6. Answer time comparison (RAG vs Baseline)

Output:
  plots/  ← folder with all PNG files + one combined figure

Install:
  pip install matplotlib seaborn pandas numpy
"""

import os
import json
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from pathlib import Path

# ── Style ─────────────────────────────────────────────────────────────────────
plt.rcParams.update({
    "figure.dpi":        150,
    "font.family":       "DejaVu Sans",
    "font.size":         11,
    "axes.titlesize":    13,
    "axes.titleweight":  "bold",
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "axes.grid":         True,
    "grid.alpha":        0.3,
    "legend.framealpha": 0.9,
})

RAG_COLOR  = "#1d6fa5"
BASE_COLOR = "#b0aca3"
ACCENT     = "#e05c2e"

OUTPUT_DIR = Path("plots")
OUTPUT_DIR.mkdir(exist_ok=True)

# ══════════════════════════════════════════════════════════════════════════════
# LOAD DATA
# ══════════════════════════════════════════════════════════════════════════════

def load_data():
    if not Path("evaluation_results.csv").exists():
        raise FileNotFoundError(
            "evaluation_results.csv not found.\n"
            "Run evaluation.py first to generate it."
        )
    df = pd.read_csv("evaluation_results.csv")

    summary = {}
    if Path("evaluation_summary.json").exists():
        with open("evaluation_summary.json") as f:
            summary = json.load(f)

    return df, summary


# ══════════════════════════════════════════════════════════════════════════════
# PLOT 1 — All Metrics: RAG vs Baseline
# ══════════════════════════════════════════════════════════════════════════════

def plot_metrics_bar(summary: dict, save=True):
    metrics = ["bleu1", "bleu4", "rouge1", "rouge2", "rougeL", "token_f1"]
    labels  = ["BLEU-1", "BLEU-4", "ROUGE-1", "ROUGE-2", "ROUGE-L", "Token F1"]

    rag_vals  = [summary["rag"][m]  for m in metrics]
    base_vals = [summary["base"][m] for m in metrics]

    x     = np.arange(len(metrics))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 5))

    bars_rag  = ax.bar(x - width/2, rag_vals,  width, label="RAG",      color=RAG_COLOR,  alpha=0.9, zorder=3)
    bars_base = ax.bar(x + width/2, base_vals, width, label="Baseline", color=BASE_COLOR, alpha=0.9, zorder=3)

    # Value labels on bars
    for bar in bars_rag:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=9, color=RAG_COLOR, fontweight="bold")
    for bar in bars_base:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=9, color="#777")

    # Delta annotations
    for i, (r, b) in enumerate(zip(rag_vals, base_vals)):
        delta = r - b
        sign  = "+" if delta >= 0 else ""
        color = "#1a7a4a" if delta >= 0 else ACCENT
        ax.text(x[i], max(r, b) + 0.03, f"{sign}{delta:.3f}",
                ha="center", fontsize=8.5, color=color, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 0.58)
    ax.set_ylabel("Score")
    ax.set_title("RAG vs Baseline — All Evaluation Metrics")
    ax.legend(loc="upper right")

    plt.tight_layout()
    path = OUTPUT_DIR / "1_metrics_bar.png"
    if save:
        fig.savefig(path, bbox_inches="tight")
        print(f"  Saved → {path}")
    return fig


# ══════════════════════════════════════════════════════════════════════════════
# PLOT 2 — Per-Category ROUGE-L
# ══════════════════════════════════════════════════════════════════════════════

def plot_category_rougeL(df: pd.DataFrame, save=True):
    cat_df = df.groupby("category")[["rag_rougeL", "base_rougeL"]].mean().sort_values("rag_rougeL", ascending=True)

    fig, ax = plt.subplots(figsize=(9, 5))
    y     = np.arange(len(cat_df))
    height = 0.35

    ax.barh(y + height/2, cat_df["rag_rougeL"],  height, label="RAG",      color=RAG_COLOR,  alpha=0.9)
    ax.barh(y - height/2, cat_df["base_rougeL"], height, label="Baseline", color=BASE_COLOR, alpha=0.9)

    ax.set_yticks(y)
    ax.set_yticklabels([c.title() for c in cat_df.index])
    ax.set_xlabel("ROUGE-L Score")
    ax.set_title("ROUGE-L by Category — RAG vs Baseline")
    ax.legend(loc="lower right")
    ax.set_xlim(0, 0.6)

    # Value labels
    for i, (r, b) in enumerate(zip(cat_df["rag_rougeL"], cat_df["base_rougeL"])):
        ax.text(r + 0.005, i + height/2, f"{r:.3f}", va="center", fontsize=8.5, color=RAG_COLOR)
        ax.text(b + 0.005, i - height/2, f"{b:.3f}", va="center", fontsize=8.5, color="#777")

    plt.tight_layout()
    path = OUTPUT_DIR / "2_category_rougeL.png"
    if save:
        fig.savefig(path, bbox_inches="tight")
        print(f"  Saved → {path}")
    return fig


# ══════════════════════════════════════════════════════════════════════════════
# PLOT 3 — Per-Category Token F1
# ══════════════════════════════════════════════════════════════════════════════

def plot_category_f1(df: pd.DataFrame, save=True):
    cat_df = df.groupby("category")[["rag_token_f1", "base_token_f1"]].mean().sort_values("rag_token_f1", ascending=True)

    fig, ax = plt.subplots(figsize=(9, 5))
    y      = np.arange(len(cat_df))
    height = 0.35

    ax.barh(y + height/2, cat_df["rag_token_f1"],  height, label="RAG",      color=RAG_COLOR,  alpha=0.9)
    ax.barh(y - height/2, cat_df["base_token_f1"], height, label="Baseline", color=BASE_COLOR, alpha=0.9)

    ax.set_yticks(y)
    ax.set_yticklabels([c.title() for c in cat_df.index])
    ax.set_xlabel("Token F1 Score")
    ax.set_title("Token F1 by Category — RAG vs Baseline")
    ax.legend(loc="lower right")
    ax.set_xlim(0, 0.65)

    for i, (r, b) in enumerate(zip(cat_df["rag_token_f1"], cat_df["base_token_f1"])):
        ax.text(r + 0.005, i + height/2, f"{r:.3f}", va="center", fontsize=8.5, color=RAG_COLOR)
        ax.text(b + 0.005, i - height/2, f"{b:.3f}", va="center", fontsize=8.5, color="#777")

    plt.tight_layout()
    path = OUTPUT_DIR / "3_category_f1.png"
    if save:
        fig.savefig(path, bbox_inches="tight")
        print(f"  Saved → {path}")
    return fig


# ══════════════════════════════════════════════════════════════════════════════
# PLOT 4 — Per-Question ROUGE-L Heatmap
# ══════════════════════════════════════════════════════════════════════════════

def plot_heatmap(df: pd.DataFrame, save=True):
    # Shorten question labels
    def shorten(q, max_len=42):
        return q if len(q) <= max_len else q[:max_len] + "…"

    df2 = df.copy()
    df2["q_label"] = df2["question"].apply(shorten)

    hmap = df2.set_index("q_label")[["rag_rougeL", "base_rougeL",
                                      "rag_token_f1", "base_token_f1"]]
    hmap.columns = ["RAG ROUGE-L", "Base ROUGE-L", "RAG Token F1", "Base Token F1"]

    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(
        hmap,
        annot=True, fmt=".3f",
        cmap="Blues",
        linewidths=0.5,
        linecolor="#e0e0e0",
        ax=ax,
        vmin=0, vmax=0.6,
        annot_kws={"size": 9},
    )
    ax.set_title("Per-Question Metric Heatmap — RAG vs Baseline", pad=14)
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.tick_params(axis="x", labelsize=10)
    ax.tick_params(axis="y", labelsize=9)

    plt.tight_layout()
    path = OUTPUT_DIR / "4_heatmap.png"
    if save:
        fig.savefig(path, bbox_inches="tight")
        print(f"  Saved → {path}")
    return fig


# ══════════════════════════════════════════════════════════════════════════════
# PLOT 5 — RAG vs Baseline: Question-by-Question ROUGE-L line
# ══════════════════════════════════════════════════════════════════════════════

def plot_per_question_line(df: pd.DataFrame, save=True):
    fig, ax = plt.subplots(figsize=(11, 5))

    x      = np.arange(len(df))
    labels = [f"Q{i+1}" for i in range(len(df))]

    ax.plot(x, df["rag_rougeL"],  "o-", color=RAG_COLOR,  label="RAG",      linewidth=2, markersize=7)
    ax.plot(x, df["base_rougeL"], "s--", color=BASE_COLOR, label="Baseline", linewidth=2, markersize=7)

    # Shade where RAG wins
    for i in range(len(df)):
        if df["rag_rougeL"].iloc[i] >= df["base_rougeL"].iloc[i]:
            ax.axvspan(i - 0.4, i + 0.4, alpha=0.07, color=RAG_COLOR)
        else:
            ax.axvspan(i - 0.4, i + 0.4, alpha=0.07, color=ACCENT)

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("ROUGE-L Score")
    ax.set_xlabel("Question")
    ax.set_title("Per-Question ROUGE-L — RAG vs Baseline\n(blue shading = RAG wins, red = Baseline wins)")
    ax.legend()
    ax.set_ylim(0, 0.65)

    # Annotate question categories
    for i, row in df.iterrows():
        ax.text(i, 0.01, row["category"][:4].upper(),
                ha="center", fontsize=7, color="#aaa", rotation=90)

    plt.tight_layout()
    path = OUTPUT_DIR / "5_per_question_line.png"
    if save:
        fig.savefig(path, bbox_inches="tight")
        print(f"  Saved → {path}")
    return fig


# ══════════════════════════════════════════════════════════════════════════════
# PLOT 6 — Answer Time: RAG vs Baseline
# ══════════════════════════════════════════════════════════════════════════════

def plot_time_comparison(df: pd.DataFrame, save=True):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    # Left: side-by-side bar
    ax = axes[0]
    x      = np.arange(len(df))
    width  = 0.35
    labels = [f"Q{i+1}" for i in range(len(df))]

    ax.bar(x - width/2, df["rag_time"],  width, label="RAG",      color=RAG_COLOR,  alpha=0.85)
    ax.bar(x + width/2, df["base_time"], width, label="Baseline", color=BASE_COLOR, alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Time (seconds)")
    ax.set_title("Answer Generation Time per Question")
    ax.legend()

    # Right: average time + std
    ax2 = axes[1]
    means = [df["rag_time"].mean(), df["base_time"].mean()]
    stds  = [df["rag_time"].std(),  df["base_time"].std()]
    bars  = ax2.bar(["RAG", "Baseline"], means, color=[RAG_COLOR, BASE_COLOR],
                    alpha=0.9, width=0.4, zorder=3)
    ax2.errorbar(["RAG", "Baseline"], means, yerr=stds,
                 fmt="none", color="black", capsize=6, linewidth=1.5)

    for bar, mean in zip(bars, means):
        ax2.text(bar.get_x() + bar.get_width()/2, mean + 0.3,
                 f"{mean:.1f}s", ha="center", fontsize=11, fontweight="bold")

    ax2.set_ylabel("Average Time (seconds)")
    ax2.set_title("Average Generation Time ± Std Dev")

    plt.tight_layout()
    path = OUTPUT_DIR / "6_time_comparison.png"
    if save:
        fig.savefig(path, bbox_inches="tight")
        print(f"  Saved → {path}")
    return fig


# ══════════════════════════════════════════════════════════════════════════════
# COMBINED FIGURE (for report)
# ══════════════════════════════════════════════════════════════════════════════

def plot_combined(df: pd.DataFrame, summary: dict, save=True):
    """2x2 grid of the four most important plots for the report."""
    fig = plt.figure(figsize=(16, 12))
    fig.suptitle(
        "Attention-Based RAG Evaluation — COMP/EECE 7/8740 Neural Networks\nUniversity of Memphis",
        fontsize=14, fontweight="bold", y=0.98
    )

    # ── Plot 1: Metrics bar ───────────────────────────────────────────────────
    ax1 = fig.add_subplot(2, 2, 1)
    metrics   = ["bleu1", "bleu4", "rouge1", "rouge2", "rougeL", "token_f1"]
    labels_m  = ["BLEU-1", "BLEU-4", "ROUGE-1", "ROUGE-2", "ROUGE-L", "Token F1"]
    rag_vals  = [summary["rag"][m]  for m in metrics]
    base_vals = [summary["base"][m] for m in metrics]
    x = np.arange(len(metrics)); w = 0.35
    ax1.bar(x - w/2, rag_vals,  w, color=RAG_COLOR,  alpha=0.9, label="RAG")
    ax1.bar(x + w/2, base_vals, w, color=BASE_COLOR, alpha=0.9, label="Baseline")
    ax1.set_xticks(x); ax1.set_xticklabels(labels_m, fontsize=9)
    ax1.set_ylim(0, 0.55); ax1.set_title("All Metrics: RAG vs Baseline")
    ax1.legend(fontsize=9)
    ax1.grid(True, alpha=0.3); ax1.spines["top"].set_visible(False); ax1.spines["right"].set_visible(False)

    # ── Plot 2: Per-question line ─────────────────────────────────────────────
    ax2 = fig.add_subplot(2, 2, 2)
    x2 = np.arange(len(df))
    ax2.plot(x2, df["rag_rougeL"],  "o-",  color=RAG_COLOR,  label="RAG",      lw=2, ms=6)
    ax2.plot(x2, df["base_rougeL"], "s--", color=BASE_COLOR, label="Baseline", lw=2, ms=6)
    ax2.set_xticks(x2); ax2.set_xticklabels([f"Q{i+1}" for i in range(len(df))], fontsize=9)
    ax2.set_ylim(0, 0.6); ax2.set_ylabel("ROUGE-L"); ax2.set_title("Per-Question ROUGE-L")
    ax2.legend(fontsize=9)
    ax2.grid(True, alpha=0.3); ax2.spines["top"].set_visible(False); ax2.spines["right"].set_visible(False)

    # ── Plot 3: Category ROUGE-L ──────────────────────────────────────────────
    ax3 = fig.add_subplot(2, 2, 3)
    cat_df = df.groupby("category")[["rag_rougeL", "base_rougeL"]].mean().sort_values("rag_rougeL")
    y3 = np.arange(len(cat_df)); h = 0.35
    ax3.barh(y3 + h/2, cat_df["rag_rougeL"],  h, color=RAG_COLOR,  alpha=0.9, label="RAG")
    ax3.barh(y3 - h/2, cat_df["base_rougeL"], h, color=BASE_COLOR, alpha=0.9, label="Baseline")
    ax3.set_yticks(y3); ax3.set_yticklabels([c.title() for c in cat_df.index], fontsize=9)
    ax3.set_xlabel("ROUGE-L"); ax3.set_title("ROUGE-L by Category")
    ax3.legend(fontsize=9)
    ax3.grid(True, alpha=0.3); ax3.spines["top"].set_visible(False); ax3.spines["right"].set_visible(False)

    # ── Plot 4: Time ──────────────────────────────────────────────────────────
    ax4 = fig.add_subplot(2, 2, 4)
    means = [df["rag_time"].mean(), df["base_time"].mean()]
    stds  = [df["rag_time"].std(),  df["base_time"].std()]
    bars4 = ax4.bar(["RAG", "Baseline"], means, color=[RAG_COLOR, BASE_COLOR], alpha=0.9, width=0.4)
    ax4.errorbar(["RAG", "Baseline"], means, yerr=stds, fmt="none", color="black", capsize=8, lw=1.5)
    for bar, m in zip(bars4, means):
        ax4.text(bar.get_x() + bar.get_width()/2, m + 0.3, f"{m:.1f}s", ha="center", fontsize=11, fontweight="bold")
    ax4.set_ylabel("Seconds"); ax4.set_title("Average Generation Time")
    ax4.grid(True, alpha=0.3); ax4.spines["top"].set_visible(False); ax4.spines["right"].set_visible(False)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    path = OUTPUT_DIR / "0_combined_report.png"
    if save:
        fig.savefig(path, bbox_inches="tight", dpi=200)
        print(f"  Saved → {path}")
    return fig


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("=" * 60)
    print("  RAG Evaluation Plots")
    print("  COMP/EECE 7/8740 — Neural Networks")
    print("=" * 60)

    print("\nLoading evaluation data…")
    df, summary = load_data()
    print(f"  Loaded {len(df)} questions from evaluation_results.csv")

    print("\nGenerating plots → plots/ folder")
    plot_metrics_bar(summary)
    plot_category_rougeL(df)
    plot_category_f1(df)
    plot_heatmap(df)
    plot_per_question_line(df)
    plot_time_comparison(df)
    plot_combined(df, summary)

    print(f"\nDone! All plots saved to: {OUTPUT_DIR.resolve()}")
    print("\nFiles:")
    for f in sorted(OUTPUT_DIR.glob("*.png")):
        print(f"  {f.name}")
