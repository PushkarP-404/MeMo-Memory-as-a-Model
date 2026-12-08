"""MeMo 3-Stage Structured Multi-Turn Inference Protocol + Floor/Ceiling Baselines.

Implements Section 4.4 & Appendix J:
- Stage 1: Grounding (budget=1)
- Stage 2: Entity Identification (budget=7) with uncertain-streak tracker & fallback
- Stage 3: Answer Seeking & Synthesis (budget=8) with entity pivot correction
"""

from __future__ import annotations

import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

import torch
from peft import PeftConfig, PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.data_loader import CorpusChunk
from src.llm_client import LLMClient


class LocalMemoryModel:
    """Wrapper around the trained HuggingFace MEMORY model (LoRA or Full SFT)."""

    def __init__(self, model_dir: Path) -> None:
        self.tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        adapter_cfg_path = model_dir / "adapter_config.json"
        use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        dtype = torch.bfloat16 if use_bf16 else torch.float16

        if adapter_cfg_path.exists():
            peft_cfg = PeftConfig.from_pretrained(str(model_dir))
            base = AutoModelForCausalLM.from_pretrained(
                peft_cfg.base_model_name_or_path,
                torch_dtype=dtype,
                device_map="auto",
            )
            self.model = PeftModel.from_pretrained(base, str(model_dir))
        else:
            self.model = AutoModelForCausalLM.from_pretrained(
                str(model_dir),
                torch_dtype=dtype,
                device_map="auto",
            )
        self.model.eval()
        self.calls = 0
        self.total_latency_s = 0.0

    @torch.inference_mode()
    def query(self, sub_question: str, temperature: float = 0.1, max_new_tokens: int = 128) -> str:
        t0 = time.perf_counter()
        msgs = [{"role": "user", "content": sub_question}]
        if hasattr(self.tokenizer, "apply_chat_template") and self.tokenizer.chat_template:
            prompt_text = self.tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True
            )
        else:
            prompt_text = f"Question: {sub_question}\nAnswer:"

        inputs = self.tokenizer(prompt_text, return_tensors="pt").to(self.model.device)
        do_sample = temperature > 0.0
        gen_ids = self.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            temperature=temperature if do_sample else None,
            pad_token_id=self.tokenizer.pad_token_id,
        )
        new_tokens = gen_ids[0][inputs["input_ids"].shape[1] :]
        answer = self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        self.calls += 1
        self.total_latency_s += time.perf_counter() - t0
        return answer


def _is_uncertain(response: str) -> bool:
    low = response.lower()
    markers = ("don't know", "do not know", "not sure", "uncertain", "no information", "cannot determine")
    return len(response.strip()) < 2 or any(m in low for m in markers)


def run_memo_inference(
    question: str,
    executive: LLMClient,
    memory: LocalMemoryModel,
    stage2_budget: int = 7,
    stage3_budget: int = 8,
    temps: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Execute MeMo's 3-stage structured multi-turn protocol."""
    t = temps or {
        "stage1_exec": 0.4,
        "stage1_mem": 0.1,
        "stage2_exec": 0.4,
        "stage2_mem": 0.1,
        "stage3_exec": 1.0,
        "stage3_mem": 0.3,
        "final_synth": 0.3,
    }

    # --- Stage 1: Grounding ---
    s1_prompt = (
        f"Decompose the following question into atomic, clue-probing sub-questions, each "
        f"targeting a single identifying constraint.\n"
        f'Return a JSON array of strings: ["sub_q1", "sub_q2", ...].\n\nQuestion: {question}'
    )
    try:
        sub_qs = executive.generate_json(s1_prompt, temperature=t["stage1_exec"])
        if not isinstance(sub_qs, list) or not sub_qs:
            sub_qs = [question]
    except Exception:  # noqa: BLE001
        sub_qs = [question]

    grounding: list[dict[str, str]] = []
    for sq in sub_qs[:5]:
        ans = memory.query(str(sq), temperature=t["stage1_mem"])
        grounding.append({"sub_question": str(sq), "memory_response": ans})

    # --- Stage 2: Entity Identification ---
    uncertain_streaks: dict[str, int] = defaultdict(int)
    candidates_order: list[str] = []
    confirmed_entity: str | None = None
    entity_confirmed = False

    s2_queries = 0
    for _ in range(stage2_budget):
        confirm_rule = (
            " (ONLY allowed after at least 1 'query' verification turn)"
            if s2_queries == 0
            else ""
        )
        s2_prompt = (
            f"Original Question: {question}\n"
            f"Grounding Responses: {grounding}\n"
            f"Uncertain Answer Streaks per Candidate: {dict(uncertain_streaks)}\n\n"
            "Based on the grounding, either:\n"
            f'1) Confirm a single target entity{confirm_rule}: {{"status": "confirmed", "entity": "Name"}}\n'
            '2) Propose a follow-up entity-pinning question for a candidate: '
            '{"status": "query", "candidate": "Name", "sub_question": "...", "ranked_candidates": ["..."]}\n'
            '3) Give up if no entity applies: {"status": "none", "ranked_candidates": ["..."]}\n'
            "Return JSON only."
        )
        try:
            decision = executive.generate_json(s2_prompt, temperature=t["stage2_exec"])
        except Exception:  # noqa: BLE001
            break

        status = decision.get("status")
        for c in decision.get("ranked_candidates", []):
            if c and c not in candidates_order:
                candidates_order.append(c)

        if status == "confirmed" and decision.get("entity"):
            cand = str(decision["entity"])
            if cand not in candidates_order:
                candidates_order.append(cand)
            if s2_queries == 0:
                # Enforce at least one verification query against MEMORY before confirming
                verify_q = f"What key facts identify {cand} in relation to: {question}"
                mem_ans = memory.query(verify_q, temperature=t["stage2_mem"])
                grounding.append({"sub_question": verify_q, "memory_response": mem_ans})
                s2_queries += 1
                if _is_uncertain(mem_ans):
                    uncertain_streaks[cand] += 1
                    continue
            confirmed_entity = cand
            entity_confirmed = True
            break
        if status == "none":
            break
        if status == "query" and decision.get("sub_question"):
            cand = str(decision.get("candidate", "unknown"))
            if cand not in candidates_order:
                candidates_order.append(cand)
            mem_ans = memory.query(str(decision["sub_question"]), temperature=t["stage2_mem"])
            grounding.append({"sub_question": str(decision["sub_question"]), "memory_response": mem_ans})
            s2_queries += 1
            if _is_uncertain(mem_ans):
                uncertain_streaks[cand] += 1
            else:
                uncertain_streaks[cand] = 0

    # Fallback bridge: select_best_candidate
    if not confirmed_entity and candidates_order:
        confirmed_entity = min(candidates_order, key=lambda c: uncertain_streaks.get(c, 0))

    # --- Stage 3: Answer Seeking & Synthesis ---
    seek_history: list[dict[str, str]] = []
    if confirmed_entity:
        for _ in range(stage3_budget):
            done_rule = (
                " (ONLY allowed after at least 1 'query' turn)"
                if len(seek_history) == 0
                else ""
            )
            s3_prompt = (
                f"Original Question: {question}\n"
                f"Target Entity: {confirmed_entity} (confirmed={entity_confirmed})\n"
                f"Grounding: {grounding}\n"
                f"Supporting Facts Gathered: {seek_history}\n\n"
                "Decide next action:\n"
                '- Ask for more supporting facts: {"action": "query", "sub_question": "..."}\n'
                '- Pivot if entity is wrong: {"action": "pivot", "new_entity": "..."}\n'
                f'- Ready to answer{done_rule}: {{"action": "done"}}\n'
                "Return JSON only."
            )
            try:
                step = executive.generate_json(s3_prompt, temperature=t["stage3_exec"])
            except Exception:  # noqa: BLE001
                break

            act = step.get("action")
            if act == "done":
                if len(seek_history) == 0:
                    fallback_q = f"What specific details or events connect {confirmed_entity} to: {question}"
                    mem_ans = memory.query(fallback_q, temperature=t["stage3_mem"])
                    seek_history.append({"sub_question": fallback_q, "memory_response": mem_ans})
                break
            if act == "pivot" and step.get("new_entity"):
                confirmed_entity = str(step["new_entity"])
                entity_confirmed = False
                continue
            if act == "query" and step.get("sub_question"):
                mem_ans = memory.query(str(step["sub_question"]), temperature=t["stage3_mem"])
                seek_history.append({"sub_question": str(step["sub_question"]), "memory_response": mem_ans})

    # --- Final Synthesis ---
    synth_prompt = (
        f"Question: {question}\n"
        f"Identified Entity: {confirmed_entity} (confirmed={entity_confirmed})\n"
        f"Grounding Evidence: {grounding}\n"
        f"Additional Supporting Facts: {seek_history}\n\n"
        "Synthesize a concise, direct final answer to the original question."
    )
    final_answer = executive.generate(synth_prompt, temperature=t["final_synth"])
    return {
        "answer": final_answer,
        "confirmed_entity": confirmed_entity,
        "entity_confirmed": entity_confirmed,
        "grounding_turns": len(grounding),
        "seek_turns": len(seek_history),
    }


def run_no_context(question: str, executive: LLMClient) -> str:
    """Floor baseline: query EXECUTIVE model with no external context."""
    return executive.generate(
        f"Answer the following question concisely and directly:\n{question}",
        temperature=0.3,
    )


def run_perfect_retrieval(
    question: str,
    evidence_chunks: Sequence[CorpusChunk],
    executive: LLMClient,
    max_context_chars: int = 28000,
) -> str:
    """Ceiling baseline: pass only ground-truth evidence chunks to EXECUTIVE model."""
    context = "\n\n---\n\n".join(f"[{c.title}]\n{c.text}" for c in evidence_chunks)
    if len(context) > max_context_chars:
        context = context[:max_context_chars]
    prompt = (
        f"Evidence Passages:\n{context}\n\n"
        f"Question: {question}\n"
        "Provide a concise, direct final answer."
    )
    return executive.generate(prompt, temperature=0.3)
