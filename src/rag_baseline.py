"""Equivalent RAG baselines (BM25 and Dense FAISS) using the same EXECUTIVE model.

Implements top-k=9 retrieval with adaptive context backoff (Section 5 of the paper).
"""

from __future__ import annotations

import re
import time
from typing import Sequence

import faiss
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from src.data_loader import CorpusChunk, sliding_window_chunk
from src.llm_client import LLMClient

RAG_SYSTEM_PROMPT = (
    "You are a precise question-answering assistant. Answer the user's question "
    "using ONLY the provided retrieved context passages. Be concise and direct."
)


def subchunk_for_rag(
    chunks: Sequence[CorpusChunk],
    max_words: int = 400,
    overlap_words: int = 50,
) -> list[CorpusChunk]:
    """Split oversized chunks into ~400-word passages so 512-token embedders don't truncate."""
    if max_words <= 0:
        return list(chunks)
    out: list[CorpusChunk] = []
    for c in chunks:
        if len(c.text.split()) <= max_words:
            out.append(c)
            continue
        for idx, sub_text in enumerate(sliding_window_chunk(c.text, max_words, overlap_words)):
            out.append(
                CorpusChunk(
                    doc_id=c.doc_id,
                    chunk_id=f"{c.chunk_id}_sub{idx}",
                    group_id=c.group_id,
                    title=c.title,
                    text=sub_text,
                    is_evidence=c.is_evidence,
                )
            )
    return out


def _tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


class BM25Retriever:
    """Lexical BM25 retriever over corpus chunks."""

    def __init__(self, chunks: Sequence[CorpusChunk]) -> None:
        self.chunks = list(chunks)
        tokenized = [_tokenize(c.text) for c in self.chunks]
        self._bm25 = BM25Okapi(tokenized)

    def retrieve(self, query: str, top_k: int = 9) -> list[CorpusChunk]:
        scores = self._bm25.get_scores(_tokenize(query))
        top_indices = np.argsort(scores)[::-1][:top_k]
        return [self.chunks[i] for i in top_indices]


class DenseRetriever:
    """Dense vector retriever using SentenceTransformers + FAISS inner product."""

    def __init__(
        self,
        chunks: Sequence[CorpusChunk],
        model_name: str = "BAAI/bge-small-en-v1.5",
    ) -> None:
        self.chunks = list(chunks)
        self.encoder = SentenceTransformer(model_name)
        texts = [c.text for c in self.chunks]
        embeddings = self.encoder.encode(
            texts,
            batch_size=32,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        emb_np = np.asarray(embeddings, dtype=np.float32)
        self.index = faiss.IndexFlatIP(emb_np.shape[1])
        self.index.add(emb_np)

    def retrieve(self, query: str, top_k: int = 9) -> list[CorpusChunk]:
        q_emb = self.encoder.encode(
            [query],
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        q_np = np.asarray(q_emb, dtype=np.float32)
        k = min(top_k, len(self.chunks))
        _, indices = self.index.search(q_np, k)
        return [self.chunks[i] for i in indices[0] if i >= 0]


def format_context_with_backoff(
    chunks: Sequence[CorpusChunk],
    max_context_chars: int = 28000,
) -> tuple[str, int]:
    """Join retrieved chunks with adaptive k-backoff if context exceeds max_context_chars."""
    k = len(chunks)
    while k > 1:
        selected = chunks[:k]
        joined = "\n\n---\n\n".join(
            f"[Document {i + 1}: {c.title}]\n{c.text}" for i, c in enumerate(selected)
        )
        if len(joined) <= max_context_chars:
            return joined, k
        k -= 1
    first = chunks[0]
    return f"[Document 1: {first.title}]\n{first.text[:max_context_chars]}", 1


def answer_with_rag(
    question: str,
    retriever: BM25Retriever | DenseRetriever,
    executive: LLMClient,
    top_k: int = 9,
    max_context_chars: int = 28000,
    temperature: float = 0.3,
) -> dict[str, object]:
    """Retrieve chunks and generate an answer via the EXECUTIVE model."""
    t0 = time.perf_counter()
    retrieved = retriever.retrieve(question, top_k=top_k)
    retrieval_time_s = time.perf_counter() - t0

    context, used_k = format_context_with_backoff(retrieved, max_context_chars)
    prompt = (
        f"Retrieved Passages:\n{context}\n\n"
        f"Question: {question}\n"
        "Provide a concise, direct final answer."
    )
    answer = executive.generate(
        prompt=prompt,
        system_prompt=RAG_SYSTEM_PROMPT,
        temperature=temperature,
    )
    return {
        "answer": answer,
        "used_k": used_k,
        "retrieved_doc_ids": [c.doc_id for c in retrieved[:used_k]],
        "retrieval_latency_s": round(retrieval_time_s, 4),
    }
