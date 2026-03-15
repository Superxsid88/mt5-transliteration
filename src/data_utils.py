"""
Data loading and preprocessing utilities for the Aksharantar transliteration dataset.

Uses hf_hub_download to fetch ONLY the 3 language zip files we need
(hin.zip, ben.zip, tel.zip) instead of loading the full 21-language default config.

Each zip contains JSON-lines files for train / valid / test splits.
Column names are auto-detected from the first record encountered.
"""

import json
import logging
import zipfile
from pathlib import Path
from typing import Dict, List, Optional

from datasets import Dataset, DatasetDict
from huggingface_hub import hf_hub_download

logger = logging.getLogger(__name__)

# Only these three language zips will be downloaded
LANGUAGE_CONFIGS: Dict[str, Dict[str, str]] = {
    "hi": {"name": "Hindi",   "zip": "hin.zip"},
    "bn": {"name": "Bengali", "zip": "ben.zip"},
    "te": {"name": "Telugu",  "zip": "tel.zip"},
}

# Candidate column names — checked in priority order
# (Aksharantar uses space-separated names like 'english word' / 'native word')
_INPUT_CANDIDATES  = ["romanized", "roman", "english word", "en_word", "input", "src"]
_TARGET_CANDIDATES = ["native_word", "native word", "native", "indic_word", "output", "tgt"]

# Which file stems map to which DatasetDict split key
_SPLIT_STEMS: Dict[str, List[str]] = {
    "train":      ["train"],
    "validation": ["valid", "validation", "dev"],
    "test":       ["test"],
}


# ── helpers ───────────────────────────────────────────────────────────────────

def _detect_cols(record: dict):
    inp = next((k for k in _INPUT_CANDIDATES  if k in record), None)
    tgt = next((k for k in _TARGET_CANDIDATES if k in record), None)
    return inp, tgt


def _read_jsonl(path: Path, lang_name: str,
                input_col: str, target_col: str) -> List[Dict]:
    """Parse a JSON-lines file into {input_text, target_text} dicts."""
    rows: List[Dict] = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            inp = str(obj.get(input_col,  "")).strip()
            tgt = str(obj.get(target_col, "")).strip()
            if inp and tgt:
                rows.append({
                    "input_text":  f"transliterate {lang_name}: {inp}",
                    "target_text": tgt,
                })
    return rows


def _extract_zip(zip_path: str) -> Path:
    """
    Extract a language zip and return the directory that contains the data files.

    Handles two common zip layouts:
      A) zip contains a top-level folder  →  parent/stem/train.json …
      B) zip contains flat files          →  we put them in parent/stem/
    """
    zip_p  = Path(zip_path)
    parent = zip_p.parent
    stem   = zip_p.stem   # e.g. "hin"

    with zipfile.ZipFile(zip_path, "r") as zf:
        names = zf.namelist()

    logger.info("%s zip members: %s", stem, names[:10])

    # Does the zip use a top-level subdirectory?
    has_subdir = any(
        n.startswith(stem + "/") or n.startswith(stem + "\\")
        for n in names
    )

    extract_dir = parent / stem

    # Re-extract whenever the target directory is missing OR empty
    if not extract_dir.exists() or not any(
        f for f in extract_dir.rglob("*") if f.is_file()
    ):
        extract_dir.mkdir(exist_ok=True)
        logger.info("Extracting %s …", zip_p.name)
        with zipfile.ZipFile(zip_path, "r") as zf:
            if has_subdir:
                # Files already land under parent/stem/ naturally
                zf.extractall(parent)
            else:
                # Flat zip: extract each file into stem/ by filename only
                for member in zf.infolist():
                    if member.is_dir():
                        continue
                    dest = extract_dir / Path(member.filename).name
                    with zf.open(member) as src, open(dest, "wb") as dst:
                        dst.write(src.read())

    return extract_dir


# ── per-language loader ───────────────────────────────────────────────────────

def _load_language(lang_code: str) -> Dict[str, List[Dict]]:
    """
    Download the language zip, extract it, detect column names, and return
    a dict mapping split name -> list of {input_text, target_text} dicts.
    """
    cfg       = LANGUAGE_CONFIGS[lang_code]
    lang_name = cfg["name"]
    zip_name  = cfg["zip"]

    logger.info("Downloading %s (%s) …", lang_name, zip_name)
    local_zip = hf_hub_download(
        repo_id="ai4bharat/Aksharantar",
        filename=zip_name,
        repo_type="dataset",
    )

    extract_dir = _extract_zip(local_zip)

    all_files  = [f for f in extract_dir.rglob("*") if f.is_file()]
    json_files = [f for f in all_files
                  if f.suffix.lower() in {".json", ".jsonl", ""}]
    logger.info(
        "%s: %d files → %s",
        lang_name, len(all_files),
        [f.relative_to(extract_dir).as_posix() for f in all_files[:20]],
    )

    # ── Auto-detect column names from first readable record ───────────────────
    input_col = target_col = None
    for jf in json_files:
        try:
            with open(jf, encoding="utf-8") as fh:
                first = fh.readline().strip()
            if first:
                sample = json.loads(first)
                input_col, target_col = _detect_cols(sample)
                if input_col and target_col:
                    logger.info(
                        "Columns from %s  →  input=%s  target=%s",
                        jf.name, input_col, target_col,
                    )
                    break
        except Exception:
            continue

    if not input_col or not target_col:
        raise ValueError(
            f"Cannot detect input/target columns in {extract_dir}.\n"
            f"Files found: {[f.name for f in all_files[:15]]}"
        )

    # ── Map files to split keys by stem name ──────────────────────────────────
    splits: Dict[str, List[Dict]] = {}
    for split_key, candidates in _SPLIT_STEMS.items():
        matched = [
            f for f in json_files
            if any(c in f.stem.lower() for c in candidates)
        ]
        if not matched:
            continue
        rows: List[Dict] = []
        for f in matched:
            rows.extend(_read_jsonl(f, lang_name, input_col, target_col))
        if rows:
            splits[split_key] = rows
            logger.info(
                "  %-8s / %-12s : %s rows", lang_name, split_key, f"{len(rows):,}"
            )

    return splits


# ── public API ────────────────────────────────────────────────────────────────

def load_combined_dataset(max_train_samples: Optional[int] = None) -> DatasetDict:
    """
    Download only hin.zip, ben.zip, tel.zip and merge into a single DatasetDict.

    Parameters
    ----------
    max_train_samples : int, optional
        Cap training split after merging (useful for smoke-tests).

    Returns
    -------
    DatasetDict with splits 'train', 'validation' (and optionally 'test'),
    each containing string columns 'input_text' and 'target_text'.
    """
    buckets: Dict[str, List[Dict]] = {"train": [], "validation": [], "test": []}

    for lang_code in LANGUAGE_CONFIGS:
        for split_key, rows in _load_language(lang_code).items():
            if split_key in buckets:
                buckets[split_key].extend(rows)

    combined: Dict[str, Dataset] = {}
    for split_name, rows in buckets.items():
        if not rows:
            continue
        ds = Dataset.from_list(rows).shuffle(seed=42)
        if split_name == "train" and max_train_samples:
            ds = ds.select(range(min(max_train_samples, len(ds))))
        combined[split_name] = ds

    out = DatasetDict(combined)
    logger.info("Combined dataset sizes:")
    for sname, sdata in out.items():
        logger.info("  %-12s : %s examples", sname, f"{len(sdata):,}")
    return out


def tokenize_dataset(
    dataset: DatasetDict,
    tokenizer,
    max_input_len: int = 64,
    max_target_len: int = 64,
) -> DatasetDict:
    """
    Tokenize 'input_text' and 'target_text' columns for seq2seq training.

    Labels are stored under the key 'labels'; DataCollatorForSeq2Seq will
    replace padding tokens with -100 during batching.
    """

    def _tokenize(examples: dict) -> dict:
        model_inputs = tokenizer(
            examples["input_text"],
            max_length=max_input_len,
            truncation=True,
            padding=False,
        )
        labels = tokenizer(
            text_target=examples["target_text"],
            max_length=max_target_len,
            truncation=True,
            padding=False,
        )
        model_inputs["labels"] = labels["input_ids"]
        return model_inputs

    return dataset.map(
        _tokenize,
        batched=True,
        remove_columns=["input_text", "target_text"],
        desc="Tokenizing",
    )
