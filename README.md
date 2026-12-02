# MeMo vs. RAG: Empirical Comparison Across Corpus Types & Scales

This repository replicates **MeMo (Memory as a Model)** ([arXiv:2605.15156v2](2605.15156v2.pdf)) and benchmarks it against equivalent **RAG pipelines** (BM25 + Dense Retrieval) under controlled variations of **corpus type, corpus size, retrieval noise (distractors), and reasoning complexity**.

---

## 1. Experiment Objective

The goal is to answer three practical questions:
1. **Is MeMo a good alternative to RAG?** When does parametric "compiled" memory beat non-parametric "just-in-time" retrieval?
2. **How do they compare across corpus dimensions?**
   - **Corpus Type**: Short factual multi-hop paragraphs (**MuSiQue**) vs. long-form narrative/discourse documents (**NarrativeQA**).
   - **Corpus Size ($N$)**: Scaling from small slices (50–100 docs) to larger corpora to observe MeMo's capacity ceiling vs. RAG's retrieval degradation.
   - **Retrieval Noise ($0\times, 1\times, 2\times$ distractors)**: Measuring how distractor documents affect RAG precision vs. MeMo's internalized memory.
   - **Reasoning Complexity**: Single-hop vs. 2–4 hop questions.
3. **What is the cost–accuracy trade-off?** Comparing upfront ingestion/training cost (Reflection QA synthesis + SFT) vs. per-query inference latency/tokens and break-even query volume.

---

## 2. Architecture Overview

| Component | MeMo Pipeline | Equivalent RAG Pipeline |
| :--- | :--- | :--- |
| **Knowledge Store** | Fine-tuned `MEMORY` model (`Qwen2.5-0.5B/1.5B/14B`) trained on Reflection QA pairs | Chunked corpus indexed via **BM25** and **Dense Embeddings** (`FAISS`) |
| **Ingestion** | 5-step Reflection Synthesis (`Q_ver ∪ Q_ent ∪ Q_cross`) + Answer-only SFT | Sliding-window / document chunking + embedding |
| **Reasoning (`EXECUTIVE`)** | Frozen black-box LLM (`Gemini` / `OpenAI` / `Qwen`) | **Identical** frozen black-box LLM |
| **Inference Protocol** | 3-stage multi-turn protocol (Grounding → Entity ID → Answer Seeking) | `top-k = 9` retrieval with adaptive context backoff |
| **Baselines & Judge** | `No Context` (floor), `Perfect Retrieval` (ceiling), LLM-as-Judge accuracy | Same floor, ceiling, and judge |

---

## 3. Project Structure

```text
├── 2605.15156v2.pdf            # Original MeMo paper
├── requirements.txt            # Python dependencies
├── .env.example                # API key & model configuration template
├── configs/
│   └── experiment.yaml         # Corpus slices, noise ratios, model & training configs
├── src/
│   ├── llm_client.py           # Unified LLM client (OpenAI-compatible / Gemini / Ollama)
│   ├── data_loader.py          # MuSiQue, NarrativeQA, & controlled size/noise corpus builder
│   ├── rag_baseline.py         # BM25 & Dense FAISS RAG (top-k=9 + adaptive backoff)
│   ├── reflection_pipeline.py  # 5-step Reflection QA Data Synthesis (Algorithm 1)
│   ├── train_memory.py         # Answer-only SFT / QLoRA training for MEMORY model
│   ├── inference_protocol.py   # 3-stage MeMo multi-turn protocol + No-Context / Perfect-Retrieval
│   └── evaluate.py             # End-to-end evals & RAG vs. MeMo comparison reports
└── scripts/
    └── run_experiment.py       # CLI entrypoint for running baselines, MeMo, and comparisons
```

---

## 4. Quick Start

### 4.1 Setup Environment
```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
cp .env.example .env
```
Edit `.env` to add your API key (e.g., `GEMINI_API_KEY` or `OPENAI_API_KEY`) for the `GENERATOR`, `EXECUTIVE`, and `JUDGE` models.

### 4.2 Run on a Small Controlled Slice (Recommended First Step)
1. **Build dataset slice** (e.g., 50 MuSiQue questions with `0x` and `1x` distractor noise):
   ```bash
   python scripts/run_experiment.py prepare --dataset musique --num-questions 50 --noise-ratios 0 1
   ```
2. **Run Baselines (`No Context`, `Perfect Retrieval`, `BM25`, `Dense RAG`)**:
   ```bash
   python scripts/run_experiment.py eval-baselines --dataset musique --noise-ratio 1
   ```
3. **Synthesize Reflections (5-Step Pipeline)**:
   ```bash
   python scripts/run_experiment.py synthesize --dataset musique --noise-ratio 1
   ```
4. **Train `MEMORY` Model (QLoRA for 6 GB VRAM local GPU, or Full SFT on cloud)**:
   ```bash
   python scripts/run_experiment.py train --dataset musique --noise-ratio 1 --use-qlora
   ```
5. **Evaluate MeMo & Generate Comparison Report**:
   ```bash
   python scripts/run_experiment.py eval-memo --dataset musique --noise-ratio 1
   python scripts/run_experiment.py compare --dataset musique
   ```

---

## 5. Key Hypotheses to Validate
- **NarrativeQA / Long-Doc**: MeMo should significantly outperform Dense RAG and BM25 by pre-synthesizing cross-chunk relationships.
- **Noise Robustness ($0\times \to 1\times \to 2\times$)**: RAG accuracy should drop sharply as distractors are added, while MeMo remains stable.
- **Corpus Size Scaling**: As $N$ increases, a small `MEMORY` model (`0.5B`–`1.5B`) will hit a parametric capacity ceiling earlier than a `14B` model, whereas RAG scales in storage but suffers retrieval dilution.
