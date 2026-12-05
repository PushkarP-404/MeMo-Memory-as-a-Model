"""Supervised Fine-Tuning (Full SFT or QLoRA) for the MeMo MEMORY model.

Implements Section 4.2: next-token prediction loss computed over answer tokens only,
conditioning solely on the question and preceding answer tokens (never source docs).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from torch.utils.data import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    DataCollatorForSeq2Seq,
    Trainer,
    TrainingArguments,
)


class ReflectionDataset(Dataset):
    """Tokenizes (question, answer) pairs with -100 masking on prompt tokens."""

    def __init__(self, jsonl_path: Path, tokenizer: Any, max_length: int = 1024) -> None:
        self.samples: list[dict[str, list[int]]] = []
        with jsonl_path.open("r", encoding="utf-8") as f:
            rows = [json.loads(line) for line in f if line.strip()]

        for row in rows:
            q = row["question"]
            a = row["answer"]

            prompt_msgs = [{"role": "user", "content": q}]
            full_msgs = [
                {"role": "user", "content": q},
                {"role": "assistant", "content": a},
            ]

            if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template:
                prompt_txt = tokenizer.apply_chat_template(
                    prompt_msgs, tokenize=False, add_generation_prompt=True
                )
                full_txt = tokenizer.apply_chat_template(
                    full_msgs, tokenize=False, add_generation_prompt=False
                )
                prompt_ids = tokenizer.encode(prompt_txt, add_special_tokens=False)
                full_ids = tokenizer.encode(full_txt, add_special_tokens=False)
            else:
                prompt_ids = tokenizer.encode(f"Question: {q}\nAnswer:", add_special_tokens=True)
                full_ids = prompt_ids + tokenizer.encode(f" {a}", add_special_tokens=False)
                if tokenizer.eos_token_id is not None:
                    full_ids = full_ids + [tokenizer.eos_token_id]

            full_ids = full_ids[:max_length]
            prompt_len = min(len(prompt_ids), len(full_ids))
            labels = ([-100] * prompt_len) + full_ids[prompt_len:]

            self.samples.append(
                {
                    "input_ids": full_ids,
                    "attention_mask": [1] * len(full_ids),
                    "labels": labels,
                }
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, list[int]]:
        return self.samples[idx]


def train_memory_model(
    reflections_path: Path,
    output_dir: Path,
    base_model: str = "Qwen/Qwen2.5-1.5B-Instruct",
    use_qlora: bool = True,
    lora_r: int = 8,
    lora_alpha: int = 16,
    lora_dropout: float = 0.05,
    learning_rate: float = 2e-4,
    num_epochs: int = 2,
    batch_size: int = 1,
    grad_accum_steps: int = 16,
    max_seq_length: int = 1024,
) -> Path:
    """Train the MEMORY model on reflection QA pairs and save to output_dir."""
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dataset = ReflectionDataset(reflections_path, tokenizer, max_length=max_seq_length)
    if len(dataset) == 0:
        raise ValueError(f"No training examples found in {reflections_path}")

    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()

    if use_qlora:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16 if use_bf16 else torch.float16,
            bnb_4bit_use_double_quant=True,
        )
        model = AutoModelForCausalLM.from_pretrained(
            base_model,
            quantization_config=bnb_config,
            device_map="auto",
        )
        model = prepare_model_for_kbit_training(model)
        lora_cfg = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=[
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ],
        )
        model = get_peft_model(model, lora_cfg)
    else:
        model = AutoModelForCausalLM.from_pretrained(
            base_model,
            torch_dtype=torch.bfloat16 if use_bf16 else torch.float16,
            device_map="auto",
        )
        model.gradient_checkpointing_enable()

    output_dir.mkdir(parents=True, exist_ok=True)
    args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=num_epochs,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=grad_accum_steps,
        learning_rate=learning_rate,
        warmup_steps=10,
        weight_decay=0.01,
        max_grad_norm=1.0,
        logging_steps=10,
        save_strategy="epoch",
        bf16=use_bf16,
        fp16=not use_bf16 and torch.cuda.is_available(),
        report_to="none",
    )

    collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, pad_to_multiple_of=8)
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=dataset,
        data_collator=collator,
    )
    trainer.train()

    final_dir = output_dir / "final"
    trainer.save_model(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))
    return final_dir
