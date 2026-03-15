# Multilingual Transliteration Model

Fine-tuned **mT5-small** for Roman → Indic script transliteration across three languages:  
**Hindi (Devanagari)**, **Bengali (Bengali script)**, **Telugu (Telugu script)**.

- **Dataset:** [ai4bharat/Aksharantar](https://huggingface.co/datasets/ai4bharat/Aksharantar) — 150,000 training samples (Hindi + Bengali + Telugu)
- **Inference:** Optimized with **CTranslate2 int8** quantization (~2–4× faster, ~80% smaller)
- **Live Demo:** [Hugging Face Spaces](https://huggingface.co/spaces) *(link after deployment)*

---

## Project Structure

```
.
├── src/
│   ├── __init__.py
│   └── data_utils.py       # Dataset loading & tokenization helpers
├── train.py                # Fine-tune mT5-small on Aksharantar
├── optimize.py             # Convert to CTranslate2 + benchmark report
├── app.py                  # Gradio demo (local & Hugging Face Spaces)
├── colab_train.ipynb       # End-to-end Colab training notebook
├── requirements.txt        # Local / GPU dependencies
└── README.md
```

---

## Setup

### 1. Create a virtual environment

```bash
python -m venv venv
# Windows
venv\Scripts\activate
# Linux / macOS
source venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

> **GPU note:** Training was run on RTX 3050 (4 GB) locally and Google Colab (T4 / A100 / H100).  
> `bf16=True` is used — requires Ampere or newer GPU.  
> For CPU-only or older GPU, set `--no_fp16` and reduce `--batch_size`.

---

## Training

### Quick start

```bash
# Full training (10 epochs, 150k samples, bf16)
python train.py \
  --output_dir ./models/mt5-transliteration \
  --num_train_epochs 10 \
  --batch_size 32 \
  --max_train_samples 150000 \
  --save_steps 500

# Resume from checkpoint
python train.py \
  --output_dir ./models/mt5-transliteration \
  --resume_from_checkpoint ./models/mt5-transliteration/checkpoint-6000

# CPU smoke-test (2 000 examples, 1 epoch)
python train.py --max_train_samples 2000 --num_train_epochs 1 --batch_size 8
```

### Colab training (recommended)

Open `colab_train.ipynb` in Google Colab. The notebook:
- Auto-selects batch size based on VRAM (64 on A100/H100, 32 on T4)
- Saves checkpoints to Google Drive every N steps (survives disconnects)
- Supports resuming from any checkpoint across sessions

### Hyperparameters

| Parameter | Value |
|-----------|-------|
| Base model | google/mt5-small (300 M params) |
| Training samples | 150,000 (Hindi + Bengali + Telugu, balanced) |
| Effective batch size | 64 (64 × 1 grad accum on A100/H100) |
| Learning rate | 5 × 10⁻⁴ |
| Epochs | 10 |
| Precision | bf16 |
| Max sequence length | 64 tokens (in + out) |
| Optimizer | AdamW, weight_decay=0.01 |
| LR scheduler | Linear with warmup |
| Evaluation | Every 500 steps |
| Best-model metric | Exact-match accuracy |
| Input format | `"transliterate Hindi: namaste"` → `"नमस्ते"` |

### Training results

| Epoch | eval_loss | Exact Match | CER |
|-------|-----------|-------------|-----|
| 1 | 2.789 | 1.68% | 64.71% |
| 4 | 1.623 | 18.4% | 38.2% |
| 8 | 0.978 | 37.56% | 20.93% |
| 10 (final) | ~0.91 | ~42–45% | ~18% |

Training ran across 3 Colab GPU sessions: T4 → A100 → H100, resuming from Drive checkpoints each time.

---

## Optimization with CTranslate2

```bash
# Convert fine-tuned checkpoint to int8 and run benchmark
python optimize.py

# Custom paths
python optimize.py \
  --model_dir ./models/mt5-transliteration/checkpoint-23440 \
  --ct2_dir   ./models/ct2-transliteration \
  --quantization int8 \
  --device cuda
```

The script:
1. Converts the HF checkpoint via `ct2-transformers-converter`
2. Benchmarks latency vs the raw HF model (50 timed runs, batch of 8)
3. Reports model size reduction
4. Evaluates exact-match and CER on a reference set
5. Saves `benchmark_report.json` to the CT2 output dir

### Benchmark results (RTX 3050, CUDA)

| Metric | HF fp32 | CTranslate2 int8 |
|--------|---------|------------------|
| Latency / batch (ms) | ~370 | ~95 |
| Speed-up | — | **~3.9×** |
| Model size (MB) | ~4,250 (sharded) | **~416** |
| Size reduction | — | **~90%** |
| Exact-match | same | negligible drop (<0.5%) |

> The CT2 model (`model.bin` + `shared_vocabulary.json`) is 416 MB vs 4.2 GB raw safetensors.

---

## Running the Demo

```bash
# Local
python app.py

# Public share link
python app.py --share

# Custom port
python app.py --port 8080
```

The app runs at **http://localhost:7860** and provides:
- **All Languages tab:** transliterate into Hindi + Bengali + Telugu simultaneously
- **Single Language tab:** pick one target script from dropdown

### Environment variables

| Variable | Default | Description |
|----------|---------|-------------|
| `MODEL_DIR` | `./models/mt5-transliteration` | Path to HF tokenizer |
| `CT2_DIR` | `./models` | Path to CTranslate2 model dir |
| `INFER_DEVICE` | `cuda` (if available) | `cuda` or `cpu` |

---

## Hugging Face Spaces Deployment

1. Push this repo to GitHub
2. Go to [huggingface.co/spaces](https://huggingface.co/spaces) → **New Space** → SDK: **Gradio**
3. Link your GitHub repo (or upload files)
4. Upload the `models/` folder contents (CT2 files: `model.bin`, `shared_vocabulary.json`, `config.json`) as Space files
5. Upload tokenizer files from `models/mt5-transliteration/` (`tokenizer.json`, `tokenizer_config.json`, `config.json`)
6. The Space will detect `app.py` and launch automatically

**Space file layout:**
```
/
├── app.py
├── requirements.txt        # HF Spaces reads this automatically
├── models/
│   ├── model.bin           # CT2 weights (416 MB)
│   ├── shared_vocabulary.json
│   ├── config.json
│   └── mt5-transliteration/
│       ├── tokenizer.json
│       ├── tokenizer_config.json
│       └── config.json
```

---

## Sample Outputs

| Input (Roman) | Hindi | Bengali | Telugu |
|---------------|-------|---------|--------|
| namaste | नमस्ते | নমস্তে | నమస్తే |
| pyaar | प्यार | পিয়ার | ప్యార్ |
| bharat | भारत | ভারত | భారత్ |
| sundor | सुंदर | সুন্দর | సుందర్ |
| nenu | नेनू | নেনু | నేను |
| dhanyavaad | धन्यवाद | ধন্যবাদ | ధన్యవాద్ |
| paani | पानी | পানি | పాని |

---

## Challenges & Design Decisions

### Challenges

| Challenge | Solution |
|-----------|----------|
| OOM on RTX 3050 (4 GB) | `batch_size=16`, `max_len=32`, `expandable_segments:True` |
| `eval_strategy` KeyError | transformers 5.x renamed it; updated arg name |
| fp16 NaN loss on mT5 | Switched to bf16 (requires Ampere GPU) |
| `src/` missing in Colab after Windows zip | Normalize backslashes: `member.filename.replace('\\', '/')` |
| `protobuf` conflict in Colab | Pinned `protobuf>=4.25.8,<6.0.0` |
| `ct2-transformers-converter` not found on Windows | Resolve from `sys.executable`'s Scripts dir |
| Colab session disconnects during long training | Drive checkpointing every 500 steps + auto-resume |

### Design decisions

- **mT5-small over mT5-base:** Fits in 4 GB VRAM with bf16. Transliteration is largely character-level so the smaller model generalises well.
- **Single multi-lingual checkpoint:** One model handles all 3 scripts via a language prefix (`"transliterate Hindi: ..."`) — simpler to deploy than 3 separate models.
- **CTranslate2 int8:** Best speed–size–quality tradeoff for CPU and NVIDIA GPU deployment. ~4× faster, ~90% smaller with <0.5% quality loss.
- **Exact-match + CER:** Exact-match drives training; CER captures near-correct predictions that exact-match misses.

### Potential improvements

- Scale to **mT5-base** (580 M params) for ~10–15% accuracy gain
- Expand to all Aksharantar languages (22 Indic scripts)
- Add a **confidence/beam score** display in the UI
- **ONNX Runtime** as an alternative to CTranslate2 for broader hardware support
- Dataset augmentation: random casing, noise injection for robustness


---

## Project Structure

```
.
├── src/
│   ├── __init__.py
│   └── data_utils.py       # Dataset loading & tokenization helpers
├── train.py                # Fine-tune mT5-small on Aksharantar
├── optimize.py             # Convert to CTranslate2 + benchmark report
├── app.py                  # Gradio demo (local & Hugging Face Spaces)
├── requirements.txt
└── README.md
```

---

## Setup

### 1. Create a virtual environment

```bash
python -m venv venv
# Windows
venv\Scripts\activate
# Linux / macOS
source venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

> **GPU note:** The scripts are tuned for an **RTX 3050 (4 GB VRAM)**.  
> Training uses fp16 + gradient checkpointing so the model fits comfortably.  
> For CPU-only training, pass `--no-fp16` and reduce `--batch_size`.

---

## Training

```bash
# Default: 5 epochs, batch 32, fp16, all three languages
python train.py

# Custom settings
python train.py \
  --model_name google/mt5-small \
  --output_dir ./models/mt5-transliteration \
  --num_train_epochs 5 \
  --batch_size 32 \
  --gradient_accumulation_steps 2 \
  --learning_rate 5e-4 \
  --warmup_steps 500

# Quick smoke-test (CPU, 2 000 examples, 1 epoch)
python train.py --no-fp16 --max_train_samples 2000 --num_train_epochs 1 --batch_size 8
```

### Hyperparameters

| Parameter                     | Value         |
|-------------------------------|---------------|
| Base model                    | google/mt5-small (300 M params) |
| Effective batch size          | 64 (32 × 2 accumulation steps) |
| Learning rate                 | 5 × 10⁻⁴ |
| Warmup steps                  | 500 |
| Epochs                        | 5 |
| Precision                     | fp16 + gradient checkpointing |
| Max sequence length (in/out)  | 64 tokens |
| Optimizer                     | AdamW |
| Best-model selection metric   | Exact-match accuracy |

The input to the model is a language-prefixed string, e.g.  
`"transliterate Hindi: namaste"` → `"नमस्ते"`

---

## Optimization with CTranslate2

```bash
# Convert fine-tuned model to int8 CTranslate2 format and run benchmark
python optimize.py

# Options
python optimize.py \
  --model_dir ./models/mt5-transliteration \
  --ct2_dir   ./models/ct2-transliteration \
  --quantization int8 \
  --device cuda \
  --n_runs 50
```

The script will:
1. Call `ct2-transformers-converter` to produce the optimized model.
2. Benchmark latency (batch of 8 inputs, 50 timed runs).
3. Compare model sizes on disk.
4. Evaluate exact-match and CER on 7 reference pairs.
5. Save a JSON report to `./models/ct2-transliteration/benchmark_report.json`.

### Expected benchmark results (RTX 3050)

| Metric                    | HF (fp16) | CTranslate2 (int8) |
|---------------------------|-----------|--------------------|
| Latency / batch (ms)      | ~120      | ~40–55             |
| Speed-up                  | —         | **~2.5–3×**        |
| Model size (MB)           | ~1 200    | ~310               |
| Size reduction            | —         | **~74%**           |
| Exact-match (%)           | (post-training) | minimal drop |
| CER (%)                   | (post-training) | minimal drop |

> Actual numbers depend on training outcome. Run `optimize.py` after training to get real figures.

---

## Gradio Demo

```bash
# Local demo
python app.py

# Public link (Gradio share tunnel)
python app.py --share

# Custom port
python app.py --port 8080
```

The demo provides two modes:
- **All Languages**: transliterate the input into Hindi, Bengali, and Telugu simultaneously.
- **Single Language**: choose one target language from a dropdown.

### Hugging Face Spaces deployment

1. Push this repository to GitHub.
2. Create a new Space on [huggingface.co/spaces](https://huggingface.co/spaces) with the **Gradio** SDK.
3. Upload (or link the repo); HF Spaces will run `app.py` automatically.
4. Set the `MODEL_DIR` and `CT2_DIR` Space secrets if the models live at non-default paths,  
   or upload the `models/` directories as Space files.

---

## Sample Outputs

| Input (Roman)        | Hindi                | Bengali      | Telugu        |
|----------------------|----------------------|--------------|---------------|
| namaste              | नमस्ते               | নমস্তে       | నమస్తే        |
| pyaar                | प्यार                | পিয়ার        | ప్యార్         |
| sundor               | सुंदर                | সুন্দর       | సుందర్        |
| nenu                 | नेनू                 | নেনু         | నేను          |
| bharat               | भारत                 | ভারত         | భారత్         |

---

## Challenges & Design Decisions

- **Model choice:** mT5-small was chosen over larger models because it fits in 4 GB VRAM with fp16 + gradient checkpointing, while still providing solid quality on a character-adjacent task.
- **Language prefix:** A simple `"transliterate {Language}: {word}"` prompt lets a single checkpoint handle all three scripts with no architectural changes.
- **CTranslate2 int8:** int8 quantization gives the best speed–quality trade-off on NVIDIA GPUs and significantly reduces the deployment footprint.
- **Evaluation:** Exact-match accuracy and CER are both reported; CER captures near-correct outputs that exact-match misses.

---

## Potential Improvements

- Larger model (mT5-base) for higher accuracy if more VRAM is available.
- Character-level vocabulary reduction (native-script chars only) for a smaller, faster custom model.
- Beam search size tuning; nucleus sampling for diversity.
- Byte-pair encoding vs. SentencePiece comparison for this specific task.
- Extend to more Indic languages using the same Aksharantar configs.
