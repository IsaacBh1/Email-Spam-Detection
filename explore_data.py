#!/usr/bin/env python3
"""Exploratory Data Analysis (EDA) for the email dataset.

Produces printed statistics plus figures used in the report:

    reports/class_distribution.png
    reports/email_length_by_class.png
    reports/top_words_by_class.png
    reports/eda_summary.txt

Usage:
    python explore_data.py
"""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no display needed when saving figures

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

ROOT = Path(__file__).resolve().parent
DATA_CSV = ROOT / "data" / "emails.csv"
REPORTS_DIR = ROOT / "reports"

COLORS = {"ham": "#2ca02c", "spam": "#d62728"}
TOKEN_RE = re.compile(r"[a-zA-Z]{2,}")


def top_words(series: pd.Series, n: int = 15) -> list[tuple[str, int]]:
    """Count the most frequent meaningful words in a text column."""
    counter: Counter[str] = Counter()
    for text in series:
        for word in TOKEN_RE.findall(str(text).lower()):
            if word not in ENGLISH_STOP_WORDS:
                counter[word] += 1
    return counter.most_common(n)


def main() -> int:
    if not DATA_CSV.exists():
        print("ERROR: data/emails.csv not found. Run `python prepare_data.py` first.")
        return 1

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", palette="deep")
    plt.rcParams["figure.dpi"] = 130

    df = pd.read_csv(DATA_CSV)
    df = df.dropna(subset=["text", "label"])
    df["text"] = df["text"].astype(str)
    df["label"] = df["label"].astype(str)

    df["word_count"] = df["text"].str.split().str.len()
    df["char_count"] = df["text"].str.len()
    df["subject_len"] = df["subject"].fillna("").str.len()

    lines: list[str] = []

    def show(title: str, value: str = "") -> None:
        print(title)
        if value:
            print(value)
        lines.append(title)
        if value:
            lines.append(value)
        print()

    show("Email Spam Detection - EDA summary")
    show(f"Dataset shape: {df.shape[0]} rows x {df.shape[1]} columns")
    show("First 5 records:", df[["label", "subject"]].head().to_string(index=False))

    counts = df["label"].value_counts().reindex(["ham", "spam"]).fillna(0).astype(int)
    dist = pd.DataFrame(
        {"label": counts.index, "count": counts.values, "percent": (counts.values / len(df) * 100).round(1)}
    )
    show("Class distribution:", dist.to_string(index=False))
    show(
        "Missing values:",
        df[["subject", "body", "text", "label"]].isna().sum().to_string(),
    )
    show(f"Duplicate text rows: {int(df['text'].duplicated().sum())}")

    stats = (
        df.groupby("label")[["word_count", "char_count"]]
        .agg(["mean", "median", "min", "max"])
        .round(1)
    )
    show("Email length statistics:", stats.to_string())

    avg_words = df.groupby("label")["word_count"].mean().round(1)
    show("Average words per class:", avg_words.to_string())

    # ---------------------------------------------------------------- figure 1
    fig, ax = plt.subplots(figsize=(6, 4.5))
    bars = ax.bar(
        counts.index,
        counts.values,
        color=[COLORS["ham"], COLORS["spam"]],
        width=0.6,
    )
    for bar, value in zip(bars, counts.values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{value}\n({value / len(df) * 100:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=10,
        )
    ax.set_title("Class distribution of the SpamAssassin dataset")
    ax.set_xlabel("Class")
    ax.set_ylabel("Number of emails")
    ax.set_ylim(0, counts.max() * 1.18)
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "class_distribution.png", bbox_inches="tight")
    plt.close(fig)

    # ---------------------------------------------------------------- figure 2
    cap = max(1, int(df["word_count"].quantile(0.99)))
    plot_df = df[df["word_count"] <= cap]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    sns.histplot(
        data=plot_df,
        x="word_count",
        hue="label",
        bins=40,
        element="step",
        stat="density",
        common_norm=False,
        palette=COLORS,
        ax=axes[0],
    )
    axes[0].set_title(f"Word-count distribution (capped at 99th percentile = {cap})")
    axes[0].set_xlabel("Words per email")
    axes[0].set_ylabel("Density")

    sns.boxplot(
        data=plot_df,
        x="label",
        y="word_count",
        hue="label",
        palette=COLORS,
        legend=False,
        showfliers=False,
        ax=axes[1],
    )
    axes[1].set_title("Word count by class (outliers hidden)")
    axes[1].set_xlabel("Class")
    axes[1].set_ylabel("Words per email")
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "email_length_by_class.png", bbox_inches="tight")
    plt.close(fig)

    # ---------------------------------------------------------------- figure 3
    ham_words = top_words(df.loc[df["label"] == "ham", "text"], 15)
    spam_words = top_words(df.loc[df["label"] == "spam", "text"], 15)
    show("Top 15 ham words:", ", ".join(f"{w} ({c})" for w, c in ham_words))
    show("Top 15 spam words:", ", ".join(f"{w} ({c})" for w, c in spam_words))

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, words, title, color in (
        (axes[0], ham_words, "Most frequent words in HAM emails", COLORS["ham"]),
        (axes[1], spam_words, "Most frequent words in SPAM emails", COLORS["spam"]),
    ):
        labels = [w for w, _ in words][::-1]
        values = [c for _, c in words][::-1]
        ax.barh(labels, values, color=color, alpha=0.85)
        ax.set_title(title)
        ax.set_xlabel("Occurrences")
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "top_words_by_class.png", bbox_inches="tight")
    plt.close(fig)

    lines.append("")
    lines.append("Figures written to reports/: class_distribution.png, "
                 "email_length_by_class.png, top_words_by_class.png")
    (REPORTS_DIR / "eda_summary.txt").write_text("\n".join(lines), encoding="utf-8")

    print("Saved figures and reports/eda_summary.txt")
    print("Next step: python train_models.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
