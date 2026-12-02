"""Evaluation & RAG vs. MeMo Comparison Reporting.

Computes binary LLM-as-Judge accuracy (matching Section 5 of the paper),
breaks down accuracy by hop count, and aggregates token/latency costs.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

from tqdm import tqdm

from src.data_loader import EvalQuestion
from src.llm_client import LLMClient


def judge_answer(
    question: str,
    gold_answer: str,
    aliases: Sequence[str],
    predicted_answer: str,
    judge: LLMClient,
) -> bool:
    """Binary correctness judgment using an LLM judge."""
    valid_answers = [gold_answer, *[a for a in aliases if a]]
    prompt = (
        "Determine if the Predicted Answer is factually equivalent to any of the Acceptable "
        "Ground Truth Answers for the given Question.\n"
        'Return JSON only: {"correct": true} or {"correct": false}.\n\n'
        f"Question: {question}\n"
        f"Acceptable Ground Truth Answers: {valid_answers}\n"
        f"Predicted Answer: {predicted_answer}"
    )
    try:
        res = judge.generate_json(prompt, temperature=0.0, max_tokens=64)
        return bool(res.get("correct", False))
    except Exception:  # noqa: BLE001
        pred_low = predicted_answer.lower()
        return any(ans.lower() in pred_low for ans in valid_answers)


def score_predictions(
    questions: Sequence[EvalQuestion],
    predictions: Sequence[dict[str, Any]],
    judge: LLMClient,
    method_name: str,
    usage_stats: dict[str, Any],
    out_path: Path,
) -> dict[str, Any]:
    """Judge a list of predictions, compute overall & per-hop accuracy, and save JSON."""
    q_map = {q.qid: q for q in questions}
    scored_rows: list[dict[str, Any]] = []
    hop_correct: dict[int, list[int]] = defaultdict(list)

    for pred in tqdm(predictions, desc=f"Judging {method_name}"):
        q = q_map[pred["qid"]]
        is_correct = judge_answer(
            q.question, q.answer, q.aliases, pred["answer"], judge
        )
        hop_correct[q.num_hops].append(int(is_correct))
        scored_rows.append({**pred, "gold": q.answer, "num_hops": q.num_hops, "correct": is_correct})

    total = len(scored_rows)
    correct_cnt = sum(int(r["correct"]) for r in scored_rows)
    overall_acc = round(100.0 * correct_cnt / total, 2) if total else 0.0

    by_hop = {
        f"{h}-hop": round(100.0 * sum(vals) / len(vals), 2)
        for h, vals in sorted(hop_correct.items())
    }

    summary = {
        "method": method_name,
        "num_questions": total,
        "accuracy_pct": overall_acc,
        "accuracy_by_hop": by_hop,
        "usage": usage_stats,
        "details": scored_rows,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    return summary


def build_comparison_report(results_dir: Path, dataset: str) -> Path:
    """Aggregate all result JSONs for a dataset into a Markdown comparison table."""
    target_dir = results_dir / dataset
    result_files = sorted(target_dir.glob("*/*.json"))

    lines = [
        f"# MeMo vs. RAG Comparison Report ({dataset})",
        "",
        "| Noise Ratio | Method | Accuracy (%) | By Hop | Exec Tokens | Exec Latency (s) |",
        "| :--- | :--- | :---: | :--- | :---: | :---: |",
    ]

    for rf in result_files:
        noise_label = rf.parent.name
        with rf.open("r", encoding="utf-8") as f:
            data = json.load(f)
        usage = data.get("usage", {})
        hop_str = ", ".join(f"{k}: {v}%" for k, v in data.get("accuracy_by_hop", {}).items())
        lines.append(
            f"| {noise_label} | {data['method']} | **{data['accuracy_pct']}%** | "
            f"{hop_str or '-'} | {usage.get('total_tokens', 0):,} | "
            f"{usage.get('total_latency_s', 0)}s |"
        )

    report_path = target_dir / "comparison_report.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report_path
