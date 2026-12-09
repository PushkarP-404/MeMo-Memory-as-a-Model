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

---

## 6. Empirical Results & Findings (Local RTX 4050 Pilot)

Setup: `EXECUTIVE` / `GENERATOR` / `JUDGE` = `gemini-3.5-flash-lite`; `MEMORY` = `Qwen/Qwen2.5-1.5B-Instruct` (4-bit QLoRA, `r=16`); `Dense RAG` = `BAAI/bge-small-en-v1.5` + FAISS (`top-k=9`).

### 6.1 Short Multi-Hop Corpus (MuSiQue, 15 Questions, `0x` vs `1x` Noise)
| Noise | Method | Accuracy | 2-Hop | 3-Hop | Exec Tokens |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `0x` | `perfect_retrieval` *(ceiling)* | **86.67%** | 100.0% | 71.43% | 6,598 |
| `0x` | `dense_rag` | **73.33%** | 62.50% | 85.71% | 20,793 |
| `0x` | `bm25_rag` | **53.33%** | 50.00% | 57.14% | 24,404 |
| `0x` | `no_context` *(floor)* | **40.00%** | 62.50% | 14.29% | 1,301 |
| `1x` | `dense_rag` | **66.67%** *(−6.66 pp)* | 62.50% | 71.43% | 20,360 |
| `1x` | `bm25_rag` | **33.33%** *(−20.00 pp)* | 37.50% | 28.57% | 22,676 |
| `1x` | `memo` (`1.5B` QLoRA, 4 ep) | **26.67%** | 37.50% | 14.29% | 16,727 |

### 6.2 Long-Document Corpus & Size Scaling (NarrativeQA, `1 doc` → `3 docs`)
| Corpus Size | Method | Accuracy | Exec Tokens | Exec Latency |
| :--- | :--- | :---: | :---: | :---: |
| `1 doc` *(10 chunks, 20 qns)* | `bm25_rag` | **40.00%** | 142,069 | 36.38s |
| `1 doc` | `no_context` *(floor)* | **30.00%** | 1,350 | 43.64s |
| `1 doc` | `dense_rag_subchunked` *(<=400w)* | **20.00%** | 105,975 | 25.50s |
| `1 doc` | `memo` (`1.5B` QLoRA, 4 ep) | **20.00%** | 19,439 | 200.47s |
| `1 doc` | `dense_rag` *(6,400w truncated)* | **10.00%** | 144,623 | 48.91s |
| `3 docs` *(19 chunks, 24 qns)* | `dense_rag_subchunked` *(<=400w)* | **33.33%** | 135,202 | 47.30s |
| `3 docs` | `no_context` *(floor)* | **33.33%** | 1,605 | 60.15s |
| `3 docs` | `bm25_rag` | **29.17%** *(−10.83 pp)* | 181,361 | 50.42s |
| `3 docs` | `dense_rag` *(6,400w truncated)* | **20.83%** | 170,122 | 51.93s |
| `3 docs` | `memo` (`1.5B` QLoRA, 2 ep) | **12.50%** *(−7.50 pp)* | 26,100 | 214.16s |

### 6.3 Observation Charts
![Accuracy Across Corpora](docs/figures/accuracy_across_corpora.png)
![Noise Impact and Corpus Size Scaling](docs/figures/noise_and_size_scaling.png)
![Executive Token Cost vs. Accuracy](docs/figures/tokens_vs_accuracy.png)

### 6.4 Verdict: When Is MeMo Actually Better Than RAG?
- **Executive Token Cost**: MeMo consistently uses **5×–7× fewer `EXECUTIVE` tokens** on long-document corpora (`19k–26k` vs. `106k–181k`) because `MEMORY` returns compact natural-language snippets rather than raw passages.
- **RAG Wins on Short-Chunk / Exact-Fact Corpora & Dynamic Scaling**: With proper chunking (`<=400` words on NarrativeQA, `<512` tokens on MuSiQue), `dense_rag` (`66.67%–73.33%` on MuSiQue, `33.33%` on 3-doc NarrativeQA) strongly outperforms a **4-bit QLoRA `1.5B` `MEMORY` model** (`12.50%–26.67%`).
- **Why Full SFT & Model Scale Matter**: As shown in Table 20 of the paper, `1.5B` LoRA loses substantial factual capacity compared to `14B` Full SFT (`31.53%` vs. `50.07%` on MuSiQue). MeMo only becomes competitive with—or superior to—well-chunked RAG when (1) you have compute for **Full SFT on a larger `MEMORY` model (`7B–14B`)**, (2) the corpus is **static and noisy**, and (3) queries require **high-volume inference** where 5×–7× `EXECUTIVE` token savings amortize upfront training cost.
