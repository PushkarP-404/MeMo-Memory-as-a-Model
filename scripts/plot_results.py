"""Generate detailed observation charts from MeMo vs. RAG evaluation JSONs."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
OUT_DIR = ROOT / "docs" / "figures"


def _load(dataset: str, noise: str, method: str) -> dict | None:
    p = RESULTS / dataset / noise / f"{method}.json"
    if not p.exists():
        return None
    with p.open("r", encoding="utf-8") as f:
        return json.load(f)


def plot_accuracy_across_corpora() -> None:
    """Grouped bar chart of accuracy across MuSiQue (1x) and NarrativeQA (1-doc, 3-doc)."""
    suites = [
        ("MuSiQue\n(1x Noise, 15 qns)", "musique", "noise_1x"),
        ("NarrativeQA\n(1 Doc, 20 qns)", "narrativeqa", "noise_0x"),
        ("NarrativeQA\n(3 Docs, 24 qns)", "narrativeqa_3docs", "noise_0x"),
    ]
    methods = [
        ("no_context", "No Context (Floor)", "#94a3b8"),
        ("bm25_rag", "BM25 RAG", "#f59e0b"),
        ("dense_rag", "Dense RAG (raw)", "#3b82f6"),
        ("dense_rag_subchunked", "Dense RAG (<=400w)", "#0ea5e9"),
        ("memo", "MeMo (1.5B QLoRA)", "#10b981"),
    ]

    x = np.arange(len(suites))
    width = 0.15
    fig, ax = plt.subplots(figsize=(10.5, 5.2), dpi=160)

    for idx, (m_key, m_label, color) in enumerate(methods):
        vals = []
        for _, ds, noise in suites:
            d = _load(ds, noise, m_key)
            vals.append(d["accuracy_pct"] if d else np.nan)
        offset = (idx - (len(methods) - 1) / 2) * width
        bars = ax.bar(x + offset, vals, width, label=m_label, color=color, edgecolor="#1e293b", linewidth=0.5)
        for bar, v in zip(bars, vals):
            if not np.isnan(v):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 1.2,
                    f"{v:.1f}%",
                    ha="center",
                    va="bottom",
                    fontsize=7.5,
                    fontweight="bold",
                )

    ax.set_ylabel("Accuracy (%)", fontsize=11, fontweight="bold")
    ax.set_title("MeMo (1.5B QLoRA) vs. RAG Accuracy Across Corpus Types & Scales", fontsize=12.5, fontweight="bold", pad=12)
    ax.set_xticks(x)
    ax.set_xticklabels([s[0] for s in suites], fontsize=10)
    ax.set_ylim(0, 82)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, ncol=3, loc="upper right", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "accuracy_across_corpora.png", dpi=160)
    plt.close(fig)


def plot_noise_and_size_scaling() -> None:
    """Two-panel figure: (Left) MuSiQue 0x->1x noise drop; (Right) NarrativeQA 1->3 doc scaling."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=160)

    # Panel 1: Noise sensitivity on MuSiQue (0x -> 1x)
    noise_levels = ["0x Distractors", "1x Distractors"]
    for m_key, label, color, marker in [
        ("dense_rag", "Dense RAG", "#3b82f6", "o"),
        ("bm25_rag", "BM25 RAG", "#f59e0b", "s"),
        ("no_context", "No Context", "#94a3b8", "^"),
    ]:
        y0 = _load("musique", "noise_0x", m_key)["accuracy_pct"]
        y1 = _load("musique", "noise_1x", m_key)["accuracy_pct"]
        ax1.plot(noise_levels, [y0, y1], marker=marker, linewidth=2.4, markersize=7, color=color, label=label)
        ax1.annotate(f"{y0:.1f}%", (0, y0), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.5, fontweight="bold")
        ax1.annotate(f"{y1:.1f}%", (1, y1), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.5, fontweight="bold")

    memo_1x = _load("musique", "noise_1x", "memo")["accuracy_pct"]
    ax1.scatter([1], [memo_1x], color="#10b981", s=80, zorder=5, label="MeMo (1.5B QLoRA, 1x)")
    ax1.annotate(f"{memo_1x:.1f}%", (1, memo_1x), textcoords="offset points", xytext=(0, -14), ha="center", fontsize=8.5, fontweight="bold", color="#047857")

    ax1.set_title("Retrieval Noise Impact (MuSiQue: 0x → 1x)", fontsize=11, fontweight="bold")
    ax1.set_ylabel("Accuracy (%)", fontsize=10, fontweight="bold")
    ax1.set_ylim(15, 85)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(frameon=False, fontsize=8, loc="lower left")

    # Panel 2: Corpus size scaling on NarrativeQA (1 doc -> 3 docs)
    sizes = ["1 Doc\n(10 chunks)", "3 Docs\n(19 chunks)"]
    for m_key, label, color, marker in [
        ("dense_rag_subchunked", "Dense RAG (<=400w)", "#0ea5e9", "o"),
        ("bm25_rag", "BM25 RAG", "#f59e0b", "s"),
        ("dense_rag", "Dense RAG (6,400w)", "#93c5fd", "d"),
        ("memo", "MeMo (1.5B QLoRA)", "#10b981", "^"),
    ]:
        y_1 = _load("narrativeqa", "noise_0x", m_key)["accuracy_pct"]
        y_3 = _load("narrativeqa_3docs", "noise_0x", m_key)["accuracy_pct"]
        ax2.plot(sizes, [y_1, y_3], marker=marker, linewidth=2.4, markersize=7, color=color, label=label)
        ax2.annotate(f"{y_1:.1f}%", (0, y_1), textcoords="offset points", xytext=(-14, 6), ha="center", fontsize=8, fontweight="bold")
        ax2.annotate(f"{y_3:.1f}%", (1, y_3), textcoords="offset points", xytext=(14, 6), ha="center", fontsize=8, fontweight="bold")

    ax2.set_title("Corpus Size Scaling (NarrativeQA: 1 → 3 Docs)", fontsize=11, fontweight="bold")
    ax2.set_ylabel("Accuracy (%)", fontsize=10, fontweight="bold")
    ax2.set_ylim(0, 50)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(frameon=False, fontsize=8, loc="upper right")

    fig.tight_layout()
    fig.savefig(OUT_DIR / "noise_and_size_scaling.png", dpi=160)
    plt.close(fig)


def plot_tokens_vs_accuracy() -> None:
    """Executive token consumption vs. accuracy across long-doc and short-doc benchmarks."""
    fig, ax = plt.subplots(figsize=(9.2, 4.8), dpi=160)

    points = [
        ("MuSiQue 1x", "musique", "noise_1x", "dense_rag", "Dense RAG (MuSiQue 1x)", "#3b82f6", "o"),
        ("MuSiQue 1x", "musique", "noise_1x", "bm25_rag", "BM25 RAG (MuSiQue 1x)", "#f59e0b", "o"),
        ("MuSiQue 1x", "musique", "noise_1x", "memo", "MeMo (MuSiQue 1x)", "#10b981", "o"),
        ("NQA 1-doc", "narrativeqa", "noise_0x", "dense_rag_subchunked", "Dense RAG <=400w (NQA 1-doc)", "#0ea5e9", "s"),
        ("NQA 1-doc", "narrativeqa", "noise_0x", "bm25_rag", "BM25 RAG (NQA 1-doc)", "#d97706", "s"),
        ("NQA 1-doc", "narrativeqa", "noise_0x", "memo", "MeMo (NQA 1-doc)", "#059669", "s"),
        ("NQA 3-doc", "narrativeqa_3docs", "noise_0x", "dense_rag_subchunked", "Dense RAG <=400w (NQA 3-doc)", "#0284c7", "^"),
        ("NQA 3-doc", "narrativeqa_3docs", "noise_0x", "bm25_rag", "BM25 RAG (NQA 3-doc)", "#b45309", "^"),
        ("NQA 3-doc", "narrativeqa_3docs", "noise_0x", "memo", "MeMo (NQA 3-doc)", "#047857", "^"),
    ]

    for _, ds, noise, m_key, label, color, marker in points:
        d = _load(ds, noise, m_key)
        toks_k = d["usage"]["total_tokens"] / 1000.0
        acc = d["accuracy_pct"]
        ax.scatter(toks_k, acc, color=color, marker=marker, s=110, edgecolor="#1e293b", linewidth=0.7, label=label)
        ax.annotate(
            f"{m_key.replace('_subchunked','*').replace('_rag','').upper()}\n({toks_k:.0f}k, {acc:.1f}%)",
            (toks_k, acc),
            textcoords="offset points",
            xytext=(6, 4),
            fontsize=7.2,
        )

    ax.axvspan(10, 32, color="#10b981", alpha=0.08, label="MeMo Low-Token Zone (13k–26k)")
    ax.set_xlabel("Total Executive Tokens (Thousands)", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("Accuracy (%)", fontsize=10.5, fontweight="bold")
    ax.set_title("Executive Token Cost vs. Accuracy (MeMo Uses 5x–7x Fewer Tokens on Long Docs)", fontsize=11.5, fontweight="bold", pad=10)
    ax.set_xlim(0, 205)
    ax.set_ylim(5, 78)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "tokens_vs_accuracy.png", dpi=160)
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    plot_accuracy_across_corpora()
    plot_noise_and_size_scaling()
    plot_tokens_vs_accuracy()
    print(f"Saved charts to {OUT_DIR}")


if __name__ == "__main__":
    main()
