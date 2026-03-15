"""
Training script for the multilingual transliteration model (mT5-small).

Model  : google/mt5-small  (~300 M params, fp16 fine-tuning fits in 4 GB VRAM)
Task   : Roman/Latin  ->  Indic script (Hindi, Bengali, Telugu)
Dataset: ai4bharat/Aksharantar

Usage
-----
  # Full training (RTX 3050 / 4 GB GPU)
  python train.py

  # Quick smoke-test on CPU
  python train.py --no_fp16 --max_train_samples 2000 --num_train_epochs 1 --batch_size 8
"""

import argparse
import logging
import os

import numpy as np
import torch
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
)

from src.data_utils import load_combined_dataset, tokenize_dataset

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


# ── Argument parsing ──────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fine-tune mT5-small for multilingual transliteration"
    )
    parser.add_argument(
        "--model_name", default="google/mt5-small",
        help="HuggingFace model identifier (default: google/mt5-small)",
    )
    parser.add_argument(
        "--output_dir", default="./models/mt5-transliteration",
        help="Directory to save the final model and tokenizer",
    )
    parser.add_argument("--num_train_epochs",           type=int,   default=5)
    parser.add_argument("--batch_size",                 type=int,   default=16,
                        help="Per-device batch size for train and eval")
    parser.add_argument("--gradient_accumulation_steps", type=int,  default=4,
                        help="Effective batch = batch_size × accumulation_steps")
    parser.add_argument("--learning_rate",              type=float, default=5e-4)
    parser.add_argument("--warmup_steps",               type=int,   default=500)
    parser.add_argument("--max_input_len",              type=int,   default=32)
    parser.add_argument("--max_target_len",             type=int,   default=32)
    parser.add_argument("--max_train_samples",          type=int,   default=None,
                        help="Limit training examples (handy for quick tests)")
    parser.add_argument("--resume_from_checkpoint",     type=str,   default=None,
                        help="Path to a checkpoint folder to resume training from")
    parser.add_argument("--save_steps",                  type=int,   default=300,
                        help="Save (and eval) a checkpoint every N steps. "
                             "Keeps the 3 most recent. Default: 300.")
    parser.add_argument(
        "--bf16", action=argparse.BooleanOptionalAction, default=True,
        help="Enable bf16 mixed-precision training (default: True, Ampere+ GPUs). "
             "Pass --no-bf16 to disable.",
    )
    return parser.parse_args()


# ── Metrics ───────────────────────────────────────────────────────────────────

def _edit_distance(s1: str, s2: str) -> int:
    """Levenshtein distance – used for Character Error Rate."""
    m, n = len(s1), len(s2)
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev, dp[0] = dp[0], i
        for j in range(1, n + 1):
            temp = dp[j]
            dp[j] = prev if s1[i - 1] == s2[j - 1] else 1 + min(prev, dp[j], dp[j - 1])
            prev = temp
    return dp[n]


def make_compute_metrics(tokenizer):
    """Return a compute_metrics closure capturing the tokenizer."""

    def compute_metrics(eval_preds):
        preds, labels = eval_preds

        # Generated token ids may contain -100 (padding placeholder)
        preds   = np.where(preds   != -100, preds,   tokenizer.pad_token_id)
        labels  = np.where(labels  != -100, labels,  tokenizer.pad_token_id)

        decoded_preds  = tokenizer.batch_decode(preds,  skip_special_tokens=True)
        decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)

        decoded_preds  = [p.strip() for p in decoded_preds]
        decoded_labels = [l.strip() for l in decoded_labels]

        n = len(decoded_labels)

        # Exact-match accuracy (word-level)
        exact_match = sum(p == l for p, l in zip(decoded_preds, decoded_labels)) / n

        # Character Error Rate
        total_chars  = sum(len(l) for l in decoded_labels)
        total_edits  = sum(
            _edit_distance(p, l) for p, l in zip(decoded_preds, decoded_labels)
        )
        cer = total_edits / max(total_chars, 1)

        return {
            "exact_match": round(exact_match * 100, 2),
            "cer":         round(cer         * 100, 2),
        }

    return compute_metrics


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    args = parse_args()

    # Prevent CUDA memory fragmentation that causes mid-training OOM
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    cuda_ok = torch.cuda.is_available()
    use_bf16 = args.bf16 and cuda_ok and torch.cuda.is_bf16_supported()
    device_info = (
        f"GPU: {torch.cuda.get_device_name(0)} "
        f"({torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB)"
        if cuda_ok
        else "CPU only"
    )
    logger.info("Device       : %s", device_info)
    logger.info("Model        : %s", args.model_name)
    logger.info("Output dir   : %s", args.output_dir)
    logger.info("bf16 training: %s", use_bf16)

    # ── Tokenizer & model ────────────────────────────────────────────────────
    logger.info("Loading tokenizer …")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)

    logger.info("Loading model …")
    model = AutoModelForSeq2SeqLM.from_pretrained(args.model_name)
    # Gradient checkpointing trades recomputation for lower activation memory.
    # Highly recommended for 4 GB VRAM.
    model.gradient_checkpointing_enable()
    logger.info("Parameters   : %.1f M", model.num_parameters() / 1e6)

    # ── Dataset ──────────────────────────────────────────────────────────────
    logger.info("Loading Aksharantar dataset …")
    raw = load_combined_dataset(max_train_samples=args.max_train_samples)

    logger.info("Tokenizing …")
    tokenized = tokenize_dataset(raw, tokenizer, args.max_input_len, args.max_target_len)

    # ── Data collator ────────────────────────────────────────────────────────
    collator = DataCollatorForSeq2Seq(
        tokenizer,
        model=model,
        label_pad_token_id=-100,
        pad_to_multiple_of=8 if use_bf16 else None,
    )

    # ── Training arguments ───────────────────────────────────────────────────
    training_args = Seq2SeqTrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.num_train_epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        warmup_steps=args.warmup_steps,
        max_grad_norm=1.0,
        weight_decay=0.01,
        bf16=use_bf16,
        predict_with_generate=True,
        generation_max_length=args.max_target_len,
        eval_strategy="steps",
        eval_steps=args.save_steps,
        save_strategy="steps",
        save_steps=args.save_steps,
        load_best_model_at_end=True,
        metric_for_best_model="exact_match",
        greater_is_better=True,
        logging_steps=100,
        save_total_limit=3,
        dataloader_num_workers=0,
        report_to="none",
        optim="adamw_torch",
    )

    # ── Trainer ──────────────────────────────────────────────────────────────
    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized.get("validation"),
        processing_class=tokenizer,
        data_collator=collator,
        compute_metrics=make_compute_metrics(tokenizer),
    )

    logger.info("Starting training …")
    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)

    logger.info("Saving model to %s …", args.output_dir)
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    logger.info("Training complete!")


if __name__ == "__main__":
    main()
