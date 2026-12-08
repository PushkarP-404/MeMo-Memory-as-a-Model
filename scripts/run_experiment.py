"""CLI entrypoint for running MeMo vs. RAG experiments."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import yaml
from dotenv import load_dotenv
from tqdm import tqdm

# Ensure project root is on sys.path
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_loader import load_slice, prepare_musique, prepare_narrativeqa
from src.evaluate import build_comparison_report, score_predictions
from src.inference_protocol import (
    LocalMemoryModel,
    run_memo_inference,
    run_no_context,
    run_perfect_retrieval,
)
from src.llm_client import LLMClient
from src.rag_baseline import BM25Retriever, DenseRetriever, answer_with_rag, subchunk_for_rag
from src.reflection_pipeline import synthesize_reflections
from src.train_memory import train_memory_model


def load_config(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def dataset_key(args: argparse.Namespace) -> str:
    tag = getattr(args, "tag", "") or ""
    return f"{args.dataset}_{tag}" if tag else args.dataset


def slice_dir(cfg: dict, dataset: str, noise_ratio: int) -> Path:
    return ROOT / cfg["paths"]["data_dir"] / dataset / f"noise_{noise_ratio}x"


def cmd_prepare(args: argparse.Namespace, cfg: dict) -> None:
    dkey = dataset_key(args)
    for nr in args.noise_ratios:
        out = slice_dir(cfg, dkey, nr)
        if args.dataset == "musique":
            chunks, qs = prepare_musique(
                out, num_questions=args.num_questions, noise_ratio=nr
            )
        elif args.dataset == "narrativeqa":
            ds_cfg = cfg["datasets"]["narrativeqa"]
            chunks, qs = prepare_narrativeqa(
                out,
                num_docs=args.num_docs,
                chunk_words=ds_cfg["chunk_words"],
                overlap_words=ds_cfg["chunk_overlap_words"],
            )
        else:
            raise ValueError(f"Unknown dataset: {args.dataset}")
        print(f"[prepare] {args.dataset} noise={nr}x -> {len(chunks)} chunks, {len(qs)} questions in {out}")


def cmd_eval_baselines(args: argparse.Namespace, cfg: dict) -> None:
    dkey = dataset_key(args)
    sdir = slice_dir(cfg, dkey, args.noise_ratio)
    chunks, questions = load_slice(sdir)
    chunk_by_doc = {c.doc_id: c for c in chunks}
    exec_model_name = os.getenv("EXECUTIVE_MODEL", "gemini-3.5-flash-lite")
    judge_model_name = os.getenv("JUDGE_MODEL", "gemini-3.5-flash-lite")

    rag_cfg = cfg["rag"]
    methods = args.methods or ["no_context", "perfect_retrieval", "bm25_rag", "dense_rag"]
    bm25 = BM25Retriever(chunks) if "bm25_rag" in methods else None
    dense = DenseRetriever(chunks, model_name=rag_cfg["embedding_model"]) if "dense_rag" in methods else None
    dense_sub = None
    if "dense_rag_subchunked" in methods:
        sub_chunks = subchunk_for_rag(
            chunks,
            max_words=rag_cfg.get("subchunk_words", 400),
            overlap_words=rag_cfg.get("subchunk_overlap_words", 50),
        )
        dense_sub = DenseRetriever(sub_chunks, model_name=rag_cfg["embedding_model"])

    res_dir = ROOT / cfg["paths"]["results_dir"] / dkey / f"noise_{args.noise_ratio}x"
    judge = LLMClient(model=judge_model_name)

    for method in methods:
        out_file = res_dir / f"{method}.json"
        if out_file.exists():
            print(f"[{method}] Skipping (already exists at {out_file})")
            continue
        exec_client = LLMClient(model=exec_model_name)
        preds = []
        for q in tqdm(questions, desc=f"Running {method}"):
            if method == "no_context":
                ans = run_no_context(q.question, exec_client)
                preds.append({"qid": q.qid, "answer": ans})
            elif method == "perfect_retrieval":
                ev = [chunk_by_doc[d] for d in q.evidence_doc_ids if d in chunk_by_doc]
                if not ev:
                    ev = [c for c in chunks if c.group_id == q.group_id]
                ans = run_perfect_retrieval(q.question, ev, exec_client, rag_cfg["max_context_chars"])
                preds.append({"qid": q.qid, "answer": ans})
            elif method == "bm25_rag":
                out = answer_with_rag(
                    q.question, bm25, exec_client, rag_cfg["top_k"], rag_cfg["max_context_chars"]
                )
                preds.append({"qid": q.qid, **out})
            elif method == "dense_rag":
                out = answer_with_rag(
                    q.question, dense, exec_client, rag_cfg["top_k"], rag_cfg["max_context_chars"]
                )
                preds.append({"qid": q.qid, **out})
            elif method == "dense_rag_subchunked":
                out = answer_with_rag(
                    q.question, dense_sub, exec_client, rag_cfg["top_k"], rag_cfg["max_context_chars"]
                )
                preds.append({"qid": q.qid, **out})

        summary = score_predictions(
            questions,
            preds,
            judge,
            method_name=method,
            usage_stats=exec_client.stats.to_dict(),
            out_path=res_dir / f"{method}.json",
        )
        print(f"[{method}] Accuracy: {summary['accuracy_pct']}% | By hop: {summary['accuracy_by_hop']}")


def cmd_synthesize(args: argparse.Namespace, cfg: dict) -> None:
    dkey = dataset_key(args)
    sdir = slice_dir(cfg, dkey, args.noise_ratio)
    chunks, _ = load_slice(sdir)
    gen_model = os.getenv("GENERATOR_MODEL", "gemini-3.5-flash-lite")
    generator = LLMClient(model=gen_model)
    syn_cfg = cfg["synthesis"]

    out_path = (
        ROOT
        / cfg["paths"]["artifacts_dir"]
        / dkey
        / f"noise_{args.noise_ratio}x"
        / "reflections.jsonl"
    )
    qas = synthesize_reflections(
        chunks=chunks,
        generator=generator,
        out_path=out_path,
        enable_step2=syn_cfg["enable_step2_consolidation"],
        enable_step3=syn_cfg["enable_step3_verification"],
        max_group_size=syn_cfg["max_group_size"],
        temperature=syn_cfg["temperature"],
    )
    print(f"[synthesize] Generated {len(qas)} reflection QA pairs -> {out_path}")
    print(f"[synthesize] Generator usage: {generator.stats.to_dict()}")


def cmd_train(args: argparse.Namespace, cfg: dict) -> None:
    dkey = dataset_key(args)
    art_dir = ROOT / cfg["paths"]["artifacts_dir"] / dkey / f"noise_{args.noise_ratio}x"
    reflections_path = art_dir / "reflections.jsonl"
    ckpt_dir = art_dir / "memory_ckpt"
    t_cfg = cfg["training"]
    base_model = os.getenv("MEMORY_BASE_MODEL", t_cfg["base_model"])
    use_qlora = args.use_qlora or t_cfg["use_qlora"]

    final_dir = train_memory_model(
        reflections_path=reflections_path,
        output_dir=ckpt_dir,
        base_model=base_model,
        use_qlora=use_qlora,
        lora_r=t_cfg["lora_r"],
        lora_alpha=t_cfg["lora_alpha"],
        lora_dropout=t_cfg["lora_dropout"],
        learning_rate=t_cfg["learning_rate"],
        num_epochs=t_cfg["num_epochs"],
        batch_size=t_cfg["batch_size"],
        grad_accum_steps=t_cfg["grad_accum_steps"],
        max_seq_length=t_cfg["max_seq_length"],
    )
    print(f"[train] Saved MEMORY model to {final_dir}")


def cmd_eval_memo(args: argparse.Namespace, cfg: dict) -> None:
    dkey = dataset_key(args)
    sdir = slice_dir(cfg, dkey, args.noise_ratio)
    _, questions = load_slice(sdir)
    ckpt_dir = (
        ROOT
        / cfg["paths"]["artifacts_dir"]
        / dkey
        / f"noise_{args.noise_ratio}x"
        / "memory_ckpt"
        / "final"
    )
    memory = LocalMemoryModel(ckpt_dir)
    exec_client = LLMClient(model=os.getenv("EXECUTIVE_MODEL", "gemini-3.5-flash-lite"))
    judge = LLMClient(model=os.getenv("JUDGE_MODEL", "gemini-3.5-flash-lite"))
    inf_cfg = cfg["inference"]

    preds = []
    for q in tqdm(questions, desc="Running MeMo"):
        out = run_memo_inference(
            question=q.question,
            executive=exec_client,
            memory=memory,
            stage2_budget=inf_cfg["stage2_budget"],
            stage3_budget=inf_cfg["stage3_budget"],
            temps=inf_cfg["temps"],
        )
        preds.append({"qid": q.qid, **out})

    usage = exec_client.stats.to_dict()
    usage["memory_calls"] = memory.calls
    usage["memory_latency_s"] = round(memory.total_latency_s, 3)

    res_path = (
        ROOT
        / cfg["paths"]["results_dir"]
        / dkey
        / f"noise_{args.noise_ratio}x"
        / "memo.json"
    )
    summary = score_predictions(questions, preds, judge, "memo", usage, res_path)
    print(f"[memo] Accuracy: {summary['accuracy_pct']}% | By hop: {summary['accuracy_by_hop']}")


def cmd_compare(args: argparse.Namespace, cfg: dict) -> None:
    dkey = dataset_key(args)
    report = build_comparison_report(ROOT / cfg["paths"]["results_dir"], dkey)
    print(f"[compare] Report written to {report}")


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description="MeMo vs. RAG Experiment Runner")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "experiment.yaml")
    sub = parser.add_subparsers(dest="command", required=True)

    p_prep = sub.add_parser("prepare")
    p_prep.add_argument("--dataset", choices=["musique", "narrativeqa"], required=True)
    p_prep.add_argument("--num-questions", type=int, default=50)
    p_prep.add_argument("--num-docs", type=int, default=3)
    p_prep.add_argument("--noise-ratios", type=int, nargs="+", default=[0, 1])
    p_prep.add_argument("--tag", type=str, default="")

    for name in ["eval-baselines", "synthesize", "eval-memo"]:
        p = sub.add_parser(name)
        p.add_argument("--dataset", choices=["musique", "narrativeqa"], required=True)
        p.add_argument("--noise-ratio", type=int, default=1)
        p.add_argument("--tag", type=str, default="")
        if name == "eval-baselines":
            p.add_argument(
                "--methods",
                nargs="+",
                choices=["no_context", "perfect_retrieval", "bm25_rag", "dense_rag", "dense_rag_subchunked"],
                default=None,
            )

    p_train = sub.add_parser("train")
    p_train.add_argument("--dataset", choices=["musique", "narrativeqa"], required=True)
    p_train.add_argument("--noise-ratio", type=int, default=1)
    p_train.add_argument("--use-qlora", action="store_true")
    p_train.add_argument("--tag", type=str, default="")

    p_cmp = sub.add_parser("compare")
    p_cmp.add_argument("--dataset", choices=["musique", "narrativeqa"], required=True)
    p_cmp.add_argument("--tag", type=str, default="")

    args = parser.parse_args()
    cfg = load_config(args.config)

    dispatch = {
        "prepare": cmd_prepare,
        "eval-baselines": cmd_eval_baselines,
        "synthesize": cmd_synthesize,
        "train": cmd_train,
        "eval-memo": cmd_eval_memo,
        "compare": cmd_compare,
    }
    dispatch[args.command](args, cfg)


if __name__ == "__main__":
    main()
