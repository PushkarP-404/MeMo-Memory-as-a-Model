"""Dataset loader & controlled corpus builder for MeMo vs. RAG experiments.

Supports:
- MuSiQue (multi-hop Wikipedia paragraphs, configurable size & 0x/1x/2x distractor ratio)
- NarrativeQA (long-form documents with 6,400-word sliding window + 640-word overlap)
- Custom JSONL corpora for arbitrary domain/size comparisons
"""

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass
class CorpusChunk:
    doc_id: str
    chunk_id: str
    group_id: str
    title: str
    text: str
    is_evidence: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class EvalQuestion:
    qid: str
    question: str
    answer: str
    aliases: list[str]
    num_hops: int
    evidence_doc_ids: list[str]
    group_id: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def sliding_window_chunk(text: str, window_words: int = 6400, overlap_words: int = 640) -> list[str]:
    """Split long text into overlapping word-based chunks (Appendix D)."""
    if window_words <= 0:
        return [text]
    words = text.split()
    if len(words) <= window_words:
        return [text]
    step = max(1, window_words - overlap_words)
    chunks: list[str] = []
    for start in range(0, len(words), step):
        end = start + window_words
        chunks.append(" ".join(words[start:end]))
        if end >= len(words):
            break
    return chunks


def _infer_musique_hops(qid: str) -> int:
    if qid.startswith("2hop"):
        return 2
    if qid.startswith("3hop"):
        return 3
    if qid.startswith("4hop"):
        return 4
    return 1


def prepare_musique(
    out_dir: Path,
    num_questions: int = 50,
    noise_ratio: int = 1,
    split: str = "validation",
    seed: int = 42,
) -> tuple[list[CorpusChunk], list[EvalQuestion]]:
    """Build a controlled MuSiQue slice with configurable size and distractor noise."""
    from datasets import load_dataset

    rng = random.Random(seed)
    ds = load_dataset("dgslibisey/MuSiQue", split=split)
    indices = list(range(len(ds)))
    rng.shuffle(indices)
    selected = [ds[i] for i in indices[:num_questions]]

    seen_chunks: dict[str, CorpusChunk] = {}
    questions: list[EvalQuestion] = []

    for idx, row in enumerate(selected):
        qid = str(row.get("id", f"musique_{idx}"))
        group_id = f"group_{qid}"
        paragraphs = row.get("paragraphs", [])

        ev_paras = [p for p in paragraphs if p.get("is_supporting")]
        neg_paras = [p for p in paragraphs if not p.get("is_supporting")]

        # Pair each question's evidence docs with `noise_ratio * len(ev_paras)` distractors
        target_negs = min(len(neg_paras), len(ev_paras) * noise_ratio)
        chosen_negs = rng.sample(neg_paras, target_negs) if target_negs > 0 else []

        ev_doc_ids: list[str] = []
        for p in ev_paras + chosen_negs:
            title = p.get("title", "Untitled").strip()
            text = p.get("paragraph_text", "").strip()
            is_ev = bool(p.get("is_supporting"))
            doc_key = f"{title}::{hash(text)}"
            if doc_key not in seen_chunks:
                doc_id = f"doc_{len(seen_chunks)}"
                seen_chunks[doc_key] = CorpusChunk(
                    doc_id=doc_id,
                    chunk_id=f"{doc_id}_c0",
                    group_id=group_id,
                    title=title,
                    text=f"{title}\n{text}",
                    is_evidence=is_ev,
                )
            if is_ev:
                ev_doc_ids.append(seen_chunks[doc_key].doc_id)

        questions.append(
            EvalQuestion(
                qid=qid,
                question=row["question"],
                answer=row["answer"],
                aliases=list(row.get("answer_aliases", [])),
                num_hops=_infer_musique_hops(qid),
                evidence_doc_ids=ev_doc_ids,
                group_id=group_id,
            )
        )

    chunks = list(seen_chunks.values())
    save_slice(out_dir, chunks, questions)
    return chunks, questions


def prepare_narrativeqa(
    out_dir: Path,
    num_docs: int = 3,
    chunk_words: int = 6400,
    overlap_words: int = 640,
    split: str = "validation",
    seed: int = 42,
) -> tuple[list[CorpusChunk], list[EvalQuestion]]:
    """Build a NarrativeQA slice with 6,400-word sliding window chunking (Appendix D)."""
    from datasets import load_dataset

    ds = load_dataset("deepmind/narrativeqa", split=split, streaming=True)

    # Stream until we collect `num_docs` complete documents (avoids downloading all 24 shards)
    docs_map: dict[str, dict[str, Any]] = {}
    for row in ds:
        doc = row["document"]
        doc_id = str(doc["id"])
        if doc_id not in docs_map:
            if len(docs_map) >= num_docs:
                continue
            docs_map[doc_id] = {
                "title": doc.get("summary", {}).get("title", doc_id),
                "text": doc.get("text", ""),
                "questions": [],
            }
        ans_list = [a["text"] for a in row.get("answers", []) if a.get("text")]
        if ans_list:
            docs_map[doc_id]["questions"].append(
                {
                    "text": row["question"]["text"],
                    "answer": ans_list[0],
                    "aliases": ans_list[1:],
                }
            )
        # Stop early once we have enough documents and at least 20 questions per doc
        if len(docs_map) >= num_docs and all(len(v["questions"]) >= 20 for v in docs_map.values()):
            break

    chosen_ids = list(docs_map.keys())[:num_docs]

    chunks: list[CorpusChunk] = []
    questions: list[EvalQuestion] = []

    for doc_id in chosen_ids:
        entry = docs_map[doc_id]
        group_id = f"group_{doc_id}"
        raw_chunks = sliding_window_chunk(entry["text"], chunk_words, overlap_words)
        doc_chunk_ids: list[str] = []

        for c_idx, c_text in enumerate(raw_chunks):
            chunk_id = f"{doc_id}_c{c_idx}"
            doc_chunk_ids.append(chunk_id)
            chunks.append(
                CorpusChunk(
                    doc_id=doc_id,
                    chunk_id=chunk_id,
                    group_id=group_id,
                    title=entry["title"],
                    text=c_text,
                    is_evidence=True,
                )
            )

        for q_idx, q in enumerate(entry["questions"]):
            questions.append(
                EvalQuestion(
                    qid=f"{doc_id}_q{q_idx}",
                    question=q["text"],
                    answer=q["answer"],
                    aliases=q["aliases"],
                    num_hops=2,
                    evidence_doc_ids=doc_chunk_ids,
                    group_id=group_id,
                )
            )

    save_slice(out_dir, chunks, questions)
    return chunks, questions


def save_slice(out_dir: Path, chunks: list[CorpusChunk], questions: list[EvalQuestion]) -> None:
    """Persist corpus chunks and evaluation questions as JSONL."""
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "corpus.jsonl").open("w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c.to_dict(), ensure_ascii=False) + "\n")
    with (out_dir / "questions.jsonl").open("w", encoding="utf-8") as f:
        for q in questions:
            f.write(json.dumps(q.to_dict(), ensure_ascii=False) + "\n")


def load_slice(data_dir: Path) -> tuple[list[CorpusChunk], list[EvalQuestion]]:
    """Load previously prepared corpus chunks and questions from JSONL."""
    chunks: list[CorpusChunk] = []
    questions: list[EvalQuestion] = []

    with (data_dir / "corpus.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                chunks.append(CorpusChunk(**json.loads(line)))
    with (data_dir / "questions.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                questions.append(EvalQuestion(**json.loads(line)))
    return chunks, questions
