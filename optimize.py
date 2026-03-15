"""
Model optimization with CTranslate2.

Steps
-----
1. Convert the fine-tuned mT5-small checkpoint to CTranslate2 format (int8).
2. Benchmark latency  : HuggingFace model  vs  CTranslate2 model.
3. Compare model size : before vs after quantization.
4. Compare quality    : exact-match and CER on a small reference set.
5. Save a JSON report.

Usage
-----
  python optimize.py
  python optimize.py --model_dir ./models/mt5-transliteration \\
                     --ct2_dir   ./models/ct2-transliteration \\
                     --quantization int8 --device cuda
"""

import argparse
import json
import logging
import subprocess
import sys
import time
from pathlib import Path
from typing import List, Tuple

import ctranslate2
import numpy as np
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# ── Reference inputs used for both benchmarking and quality checks ────────────

BENCH_INPUTS: List[str] = [
    "transliterate Hindi: namaste",
    "transliterate Hindi: bharat",
    "transliterate Hindi: pyaar",
    "transliterate Hindi: paani",
    "transliterate Bengali: sundor",
    "transliterate Bengali: dhonnobad",
    "transliterate Telugu: nenu",
    "transliterate Telugu: meeru",
]

# Small hand-crafted reference set for quality reporting
QUALITY_PAIRS: List[Tuple[str, str]] = [
    ("transliterate Hindi: namaste",    "नमस्ते"),
    ("transliterate Hindi: pyaar",      "प्यार"),
    ("transliterate Hindi: paani",      "पानी"),
    ("transliterate Bengali: sundor",   "সুন্দর"),
    ("transliterate Bengali: amar",     "আমার"),
    ("transliterate Telugu: nenu",      "నేను"),
    ("transliterate Telugu: meeru",     "మీరు"),
]


# ── Conversion ────────────────────────────────────────────────────────────────

def convert_to_ctranslate2(model_dir: str, ct2_dir: str, quantization: str) -> None:
    """Call the ct2-transformers-converter CLI to convert the HF model."""
    logger.info("Converting  %s  ->  %s  [%s]", model_dir, ct2_dir, quantization)
    # Resolve converter from the same Python install so venv Scripts are found
    scripts_dir = Path(sys.executable).parent
    converter = scripts_dir / ("ct2-transformers-converter.exe" if sys.platform == "win32" else "ct2-transformers-converter")
    cmd = [
        str(converter),
        "--model",        model_dir,
        "--output_dir",   ct2_dir,
        "--quantization", quantization,
        "--force",
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.stdout.strip():
        logger.info(result.stdout.strip())
    if result.returncode != 0:
        logger.error("Converter stdout:\n%s", result.stdout)
        logger.error("Converter stderr:\n%s", result.stderr)
        raise subprocess.CalledProcessError(result.returncode, cmd, result.stdout, result.stderr)
    logger.info("Conversion complete.")


def get_dir_size_mb(path: str) -> float:
    """Return total size of a directory tree in MB."""
    return sum(
        f.stat().st_size for f in Path(path).rglob("*") if f.is_file()
    ) / (1024 * 1024)


# ── Benchmarking helpers ──────────────────────────────────────────────────────

def _sync(device: str) -> None:
    if device == "cuda":
        torch.cuda.synchronize()


def benchmark_hf(
    model, tokenizer, inputs: List[str], device: str, n_runs: int = 50
) -> Tuple[float, float]:
    """Return (mean_ms, std_ms) latency per batch for the HF model."""
    model.eval()

    # Warm-up
    with torch.no_grad():
        for _ in range(5):
            enc = tokenizer(inputs, return_tensors="pt", padding=True,
                            truncation=True, max_length=64).to(device)
            model.generate(**enc, max_new_tokens=64, num_beams=4)

    latencies: List[float] = []
    with torch.no_grad():
        for _ in range(n_runs):
            enc = tokenizer(inputs, return_tensors="pt", padding=True,
                            truncation=True, max_length=64).to(device)
            _sync(device)
            t0 = time.perf_counter()
            model.generate(**enc, max_new_tokens=64, num_beams=4)
            _sync(device)
            latencies.append((time.perf_counter() - t0) * 1000)

    return float(np.mean(latencies)), float(np.std(latencies))


def benchmark_ct2(
    translator, tokenizer, inputs: List[str], n_runs: int = 50
) -> Tuple[float, float]:
    """Return (mean_ms, std_ms) latency per batch for the CT2 model."""
    token_batches = [
        tokenizer.convert_ids_to_tokens(tokenizer.encode(inp))
        for inp in inputs
    ]

    # Warm-up
    for _ in range(5):
        translator.translate_batch(token_batches, beam_size=4, max_decoding_length=64)

    latencies: List[float] = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        translator.translate_batch(token_batches, beam_size=4, max_decoding_length=64)
        latencies.append((time.perf_counter() - t0) * 1000)

    return float(np.mean(latencies)), float(np.std(latencies))


# ── Quality helpers ───────────────────────────────────────────────────────────

def _levenshtein(s1: str, s2: str) -> int:
    m, n = len(s1), len(s2)
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev, dp[0] = dp[0], i
        for j in range(1, n + 1):
            temp = dp[j]
            dp[j] = prev if s1[i - 1] == s2[j - 1] else 1 + min(prev, dp[j], dp[j - 1])
            prev = temp
    return dp[n]


def quality_hf(model, tokenizer, pairs: List[Tuple[str, str]], device: str) -> dict:
    model.eval()
    preds = []
    with torch.no_grad():
        for inp, _ in pairs:
            enc = tokenizer(inp, return_tensors="pt").to(device)
            out = model.generate(**enc, max_new_tokens=64, num_beams=4)
            preds.append(tokenizer.decode(out[0], skip_special_tokens=True).strip())
    return _quality_scores(preds, [t for _, t in pairs])


def quality_ct2(translator, tokenizer, pairs: List[Tuple[str, str]]) -> dict:
    preds = []
    for inp, _ in pairs:
        tokens = tokenizer.convert_ids_to_tokens(tokenizer.encode(inp))
        result = translator.translate_batch([tokens], beam_size=4, max_decoding_length=64)
        ids = tokenizer.convert_tokens_to_ids(result[0].hypotheses[0])
        preds.append(tokenizer.decode(ids, skip_special_tokens=True).strip())
    return _quality_scores(preds, [t for _, t in pairs])


def _quality_scores(preds: List[str], refs: List[str]) -> dict:
    n = len(refs)
    exact = sum(p == r for p, r in zip(preds, refs)) / n
    total_chars  = sum(len(r) for r in refs)
    total_edits  = sum(_levenshtein(p, r) for p, r in zip(preds, refs))
    cer = total_edits / max(total_chars, 1)
    return {
        "exact_match_pct": round(exact * 100, 2),
        "cer_pct":         round(cer   * 100, 2),
    }


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Optimize and benchmark the transliteration model")
    parser.add_argument("--model_dir",    default="./models/mt5-transliteration/checkpoint-23440")
    parser.add_argument("--ct2_dir",      default="./models")
    parser.add_argument("--quantization", default="int8",
                        choices=["int8", "float16", "int8_float16"])
    parser.add_argument("--device",       default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--n_runs",       type=int, default=50,
                        help="Number of timed runs per benchmark")
    args = parser.parse_args()

    logger.info("Device: %s", args.device.upper())

    # ── 1. Convert ────────────────────────────────────────────────────────────
    if not Path(args.ct2_dir).exists():
        convert_to_ctranslate2(args.model_dir, args.ct2_dir, args.quantization)
    else:
        logger.info("CT2 model already exists at %s — skipping conversion.", args.ct2_dir)

    # ── 2. Load models ────────────────────────────────────────────────────────
    logger.info("Loading tokenizer …")
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)

    logger.info("Loading HuggingFace model …")
    hf_model = AutoModelForSeq2SeqLM.from_pretrained(args.model_dir).to(args.device)
    if args.device == "cuda":
        hf_model = hf_model.half()   # fp16 for fair GPU comparison

    logger.info("Loading CTranslate2 model …")
    ct2_device = "cuda" if args.device == "cuda" else "cpu"
    translator = ctranslate2.Translator(
        args.ct2_dir,
        device=ct2_device,
        inter_threads=1,
    )

    # ── 3. Benchmark latency ──────────────────────────────────────────────────
    logger.info("Benchmarking HF model  (%d runs) …", args.n_runs)
    hf_mean,  hf_std  = benchmark_hf(hf_model, tokenizer, BENCH_INPUTS, args.device, args.n_runs)

    logger.info("Benchmarking CT2 model (%d runs) …", args.n_runs)
    ct2_mean, ct2_std = benchmark_ct2(translator, tokenizer, BENCH_INPUTS, args.n_runs)

    speedup = hf_mean / ct2_mean

    # ── 4. Model sizes ────────────────────────────────────────────────────────
    hf_mb   = get_dir_size_mb(args.model_dir)
    ct2_mb  = get_dir_size_mb(args.ct2_dir)
    size_pct = (1 - ct2_mb / hf_mb) * 100

    # ── 5. Quality ────────────────────────────────────────────────────────────
    logger.info("Evaluating quality on %d reference pairs …", len(QUALITY_PAIRS))
    hf_q  = quality_hf( hf_model,   tokenizer, QUALITY_PAIRS, args.device)
    ct2_q = quality_ct2(translator, tokenizer, QUALITY_PAIRS)

    # ── Print report ──────────────────────────────────────────────────────────
    sep = "=" * 62
    print(f"\n{sep}")
    print("  OPTIMIZATION BENCHMARK REPORT")
    print(sep)
    print(f"  Device              : {args.device.upper()}")
    print(f"  Quantization        : {args.quantization}")
    print(f"  Batch size          : {len(BENCH_INPUTS)} inputs")
    print(f"  Runs per benchmark  : {args.n_runs}")
    print(sep)
    print(f"  {'':30s}  {'HF (fp16)':>10}  {'CT2':>10}")
    print(f"  {'Latency (ms)':30s}  {hf_mean:>8.1f}    {ct2_mean:>8.1f}")
    print(f"  {'Latency std (ms)':30s}  {hf_std:>8.1f}    {ct2_std:>8.1f}")
    print(f"  {'Model size (MB)':30s}  {hf_mb:>8.1f}    {ct2_mb:>8.1f}")
    print(f"  {'Exact-match (%)':30s}  {hf_q['exact_match_pct']:>8}    {ct2_q['exact_match_pct']:>8}")
    print(f"  {'CER (%)':30s}  {hf_q['cer_pct']:>8}    {ct2_q['cer_pct']:>8}")
    print(sep)
    print(f"  Speed-up            : {speedup:.2f}x")
    print(f"  Size reduction      : {size_pct:.1f}%")
    print(f"{sep}\n")

    # ── Save JSON report ──────────────────────────────────────────────────────
    report = {
        "device":         args.device,
        "quantization":   args.quantization,
        "hf_latency_ms":  {"mean": round(hf_mean, 2),  "std": round(hf_std, 2)},
        "ct2_latency_ms": {"mean": round(ct2_mean, 2), "std": round(ct2_std, 2)},
        "speedup_x":      round(speedup, 2),
        "hf_size_mb":     round(hf_mb, 1),
        "ct2_size_mb":    round(ct2_mb, 1),
        "size_reduction_pct": round(size_pct, 1),
        "hf_quality":     hf_q,
        "ct2_quality":    ct2_q,
    }
    report_path = Path(args.ct2_dir) / "benchmark_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    logger.info("Report saved to %s", report_path)


if __name__ == "__main__":
    main()
