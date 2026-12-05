"""5-Step Reflection QA Data Synthesis Pipeline (Algorithm 1 of MeMo).

Transforms a raw corpus into Q_final = Q_ver ∪ Q_ent ∪ Q_cross without embedding
document identifiers or watermarks.
"""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

from tqdm import tqdm

from src.data_loader import CorpusChunk
from src.llm_client import LLMClient


@dataclass
class ReflectionQA:
    question: str
    answer: str
    step: str  # "ver" | "ent" | "cross"

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


def _normalize_qa_list(raw: object, step: str) -> list[ReflectionQA]:
    if not isinstance(raw, list):
        return []
    out: list[ReflectionQA] = []
    for item in raw:
        if isinstance(item, dict) and item.get("question") and item.get("answer"):
            out.append(
                ReflectionQA(
                    question=str(item["question"]).strip(),
                    answer=str(item["answer"]).strip(),
                    step=step,
                )
            )
    return out


def step1_extract_facts(
    chunk: CorpusChunk,
    generator: LLMClient,
    temperature: float = 0.2,
) -> tuple[list[ReflectionQA], list[ReflectionQA]]:
    """Step 1: Parallel direct (Q_dir) and indirect (Q_indir) fact extraction."""
    direct_prompt = (
        "Extract all explicit, directly stated facts from the text below as self-contained "
        "question-answer pairs. Do NOT mention document numbers, titles like 'the passage', "
        "or unresolved pronouns.\n"
        'Return a JSON array of objects: [{"question": "...", "answer": "..."}].\n\n'
        f"Text:\n{chunk.text}"
    )
    indirect_prompt = (
        "Extract implicit, inferred, or synthesized facts (e.g., cause-effect, implicit roles, "
        "comparisons, or temporal relationships) from the text below as question-answer pairs. "
        "Avoid referencing 'the text' or 'the passage'.\n"
        'Return a JSON array of objects: [{"question": "...", "answer": "..."}].\n\n'
        f"Text:\n{chunk.text}"
    )
    q_dir = _normalize_qa_list(
        generator.generate_json(direct_prompt, temperature=temperature), "dir"
    )
    q_indir = _normalize_qa_list(
        generator.generate_json(indirect_prompt, temperature=temperature), "indir"
    )
    return q_dir, q_indir


def step2_consolidate(
    qa_pairs: Sequence[ReflectionQA],
    generator: LLMClient,
    temperature: float = 0.2,
) -> list[ReflectionQA]:
    """Step 2: Consolidate related QA pairs sharing entities, time, or relationships."""
    if len(qa_pairs) < 2:
        return []
    serialized = json.dumps([{"question": p.question, "answer": p.answer} for p in qa_pairs])
    prompt = (
        "Identify QA pairs below that share a common entity, time period, or relationship, "
        "and combine them into multi-fact QA pairs requiring integration of multiple facts.\n"
        'Return a JSON array of objects: [{"question": "...", "answer": "..."}].\n\n'
        f"QA Pairs:\n{serialized}"
    )
    return _normalize_qa_list(generator.generate_json(prompt, temperature=temperature), "mrg")


def step3_verify_and_rewrite(
    qa_pairs: Sequence[ReflectionQA],
    chunk: CorpusChunk,
    generator: LLMClient,
    temperature: float = 0.2,
) -> list[ReflectionQA]:
    """Step 3: Check self-containment; rewrite ambiguous pairs using source chunk or discard."""
    if not qa_pairs:
        return []
    serialized = json.dumps([{"question": p.question, "answer": p.answer} for p in qa_pairs])
    prompt = (
        "Evaluate each QA pair for self-containment: can it be understood and answered in isolation "
        "without seeing the source text? Fix unresolved pronouns ('they', 'he', 'it') or implicit "
        "references ('in the table above') using the source text. Discard any pair that remains ambiguous.\n"
        'Return a JSON array of verified objects: [{"question": "...", "answer": "..."}].\n\n'
        f"Source Text:\n{chunk.text}\n\n"
        f"Candidate QA Pairs:\n{serialized}"
    )
    return _normalize_qa_list(generator.generate_json(prompt, temperature=temperature), "ver")


def step4_entity_surfacing(
    qa_pairs: Sequence[ReflectionQA],
    generator: LLMClient,
    temperature: float = 0.2,
) -> list[ReflectionQA]:
    """Step 4: Generate entity-surfacing QA pairs (attributes/relations -> entity identity)."""
    if not qa_pairs:
        return []
    serialized = json.dumps([{"question": p.question, "answer": p.answer} for p in qa_pairs])
    prompt = (
        "From the QA pairs below, aggregate all facts about each named entity (person, place, "
        "organization, work, etc.) and generate entity-surfacing QA pairs where the question "
        "describes the entity's attributes or relationships WITHOUT naming it, and the answer "
        "is the entity's exact name. Vary complexity from single-fact to multi-fact clues.\n"
        'Return a JSON array of objects: [{"question": "...", "answer": "..."}].\n\n'
        f"Verified QA Pairs:\n{serialized}"
    )
    return _normalize_qa_list(generator.generate_json(prompt, temperature=temperature), "ent")


def step5_cross_document_synthesis(
    group_qas: Sequence[ReflectionQA],
    generator: LLMClient,
    temperature: float = 0.2,
) -> list[ReflectionQA]:
    """Step 5: Synthesize converging-clue and parallel-property QA pairs across chunks."""
    if len(group_qas) < 2:
        return []
    # Cap input size to keep context manageable
    trimmed = [{"question": p.question, "answer": p.answer} for p in group_qas[:80]]
    serialized = json.dumps(trimmed)
    prompt = (
        "Using the collection of QA pairs from related documents below, synthesize NEW "
        "cross-document QA pairs of two types:\n"
        "1. Converging clues: combine complementary facts from different pairs about the same entity.\n"
        "2. Parallel properties: compare or connect different entities sharing a common attribute/role.\n"
        "Ensure every generated question is completely self-contained.\n"
        'Return a JSON array of objects: [{"question": "...", "answer": "..."}].\n\n'
        f"Group QA Pairs:\n{serialized}"
    )
    return _normalize_qa_list(generator.generate_json(prompt, temperature=temperature), "cross")


def synthesize_reflections(
    chunks: Sequence[CorpusChunk],
    generator: LLMClient,
    out_path: Path,
    enable_step2: bool = True,
    enable_step3: bool = True,
    max_group_size: int = 12,
    temperature: float = 0.2,
) -> list[ReflectionQA]:
    """Run Algorithm 1 end-to-end with per-chunk checkpointing and save Q_final to JSONL."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_path.with_suffix(".ckpt.json")
    done_chunks: set[str] = set()
    q_final: list[ReflectionQA] = []
    groups: dict[str, list[ReflectionQA]] = defaultdict(list)

    if ckpt_path.exists():
        with ckpt_path.open("r", encoding="utf-8") as f:
            state = json.load(f)
        done_chunks = set(state.get("done_chunks", []))
        for item in state.get("per_chunk_qas", []):
            qa = ReflectionQA(item["question"], item["answer"], item["step"])
            q_final.append(qa)
            groups[item["group_id"]].append(qa)

    per_chunk_records: list[dict[str, str]] = [
        {"question": qa.question, "answer": qa.answer, "step": qa.step, "group_id": gid}
        for gid, qas in groups.items()
        for qa in qas
    ]

    for chunk in tqdm(chunks, desc="Synthesizing per-chunk reflections"):
        if chunk.chunk_id in done_chunks:
            continue
        try:
            q_dir, q_indir = step1_extract_facts(chunk, generator, temperature)
        except Exception as exc:  # noqa: BLE001
            tqdm.write(f"[warn] Step 1 failed for {chunk.chunk_id}: {exc}")
            continue

        q_raw = q_dir + q_indir
        if enable_step2 and q_raw:
            try:
                q_mrg = step2_consolidate(q_raw, generator, temperature)
            except Exception:  # noqa: BLE001
                q_mrg = []
            q_con = q_raw + q_mrg
        else:
            q_con = q_raw

        if enable_step3 and q_con:
            try:
                q_ver = step3_verify_and_rewrite(q_con, chunk, generator, temperature)
            except Exception:  # noqa: BLE001
                q_ver = [ReflectionQA(p.question, p.answer, "ver") for p in q_con]
        else:
            q_ver = [ReflectionQA(p.question, p.answer, "ver") for p in q_con]

        try:
            q_ent = step4_entity_surfacing(q_ver, generator, temperature)
        except Exception:  # noqa: BLE001
            q_ent = []

        chunk_all = q_ver + q_ent
        q_final.extend(chunk_all)
        groups[chunk.group_id].extend(chunk_all)
        done_chunks.add(chunk.chunk_id)
        for qa in chunk_all:
            per_chunk_records.append(
                {"question": qa.question, "answer": qa.answer, "step": qa.step, "group_id": chunk.group_id}
            )
        with ckpt_path.open("w", encoding="utf-8") as f:
            json.dump({"done_chunks": sorted(done_chunks), "per_chunk_qas": per_chunk_records}, f)

    for group_id, group_qas in tqdm(groups.items(), desc="Step 5 cross-document synthesis"):
        # Sub-batch if group is large to bound O(k * C^2 * Q^2) cost
        step_size = max(2, max_group_size * 8)
        for i in range(0, len(group_qas), step_size):
            batch = group_qas[i : i + step_size]
            try:
                q_cross = step5_cross_document_synthesis(batch, generator, temperature)
                q_final.extend(q_cross)
            except Exception as exc:  # noqa: BLE001
                tqdm.write(f"[warn] Step 5 failed for {group_id}: {exc}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for qa in q_final:
            f.write(json.dumps(qa.to_dict(), ensure_ascii=False) + "\n")

    return q_final
