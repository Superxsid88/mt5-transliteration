"""
Gradio demo for the multilingual transliteration model.

Supports Hindi, Bengali, and Telugu.
Uses the CTranslate2-optimized model for fast inference.

Usage
-----
  python app.py                          # local demo
  python app.py --share                  # public HuggingFace Spaces URL

Environment variables (optional overrides):
  MODEL_DIR    path to the saved HF tokenizer  (default: ./models/mt5-transliteration)
  CT2_DIR      path to the CT2 model directory  (default: ./models/ct2-transliteration)
  INFER_DEVICE cuda | cpu                        (default: cuda if available)
"""

import argparse
import logging
import os
from typing import Tuple

import ctranslate2
import gradio as gr
from transformers import AutoTokenizer

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s")
logger = logging.getLogger(__name__)

# ── Config ────────────────────────────────────────────────────────────────────
MODEL_DIR = os.getenv("MODEL_DIR", "./models/mt5-transliteration")
CT2_DIR   = os.getenv("CT2_DIR",   "./models")
DEVICE    = os.getenv("INFER_DEVICE", "cuda" if __import__("torch").cuda.is_available() else "cpu")

LANGUAGES = ["Hindi", "Bengali", "Telugu"]

# ── Load model at startup ─────────────────────────────────────────────────────
logger.info("Loading tokenizer from %s …", MODEL_DIR)
tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)

logger.info("Loading CTranslate2 model from %s (device=%s) …", CT2_DIR, DEVICE)
try:
    translator = ctranslate2.Translator(CT2_DIR, device=DEVICE, inter_threads=2)
    logger.info("Model ready on %s.", DEVICE.upper())
except Exception as exc:
    logger.warning("Could not load on %s (%s). Falling back to CPU.", DEVICE, exc)
    translator = ctranslate2.Translator(CT2_DIR, device="cpu", inter_threads=4)


# ── Inference ─────────────────────────────────────────────────────────────────

def transliterate(text: str, language: str) -> str:
    """Transliterate Roman-script text into the chosen Indic script.
    Handles multi-word input by transliterating each word separately."""
    text = text.strip()
    if not text:
        return ""
    # Model was trained on single words — split and rejoin for phrases
    words = text.split()
    output_words = []
    for word in words:
        input_text   = f"transliterate {language}: {word}"
        input_tokens = tokenizer.convert_ids_to_tokens(tokenizer.encode(input_text))
        results      = translator.translate_batch(
            [input_tokens],
            beam_size=4,
            max_decoding_length=64,
        )
        output_ids = tokenizer.convert_tokens_to_ids(results[0].hypotheses[0])
        output_words.append(tokenizer.decode(output_ids, skip_special_tokens=True).strip())
    return " ".join(output_words)


def transliterate_all(text: str) -> Tuple[str, str, str]:
    """Return transliterations in all three languages at once."""
    if not text.strip():
        return "", "", ""
    return (
        transliterate(text, "Hindi"),
        transliterate(text, "Bengali"),
        transliterate(text, "Telugu"),
    )


# ── Gradio UI ─────────────────────────────────────────────────────────────────

_CSS = """
#title    { text-align: center; }
#subtitle { text-align: center; color: #555; }
"""

with gr.Blocks(title="Multilingual Transliteration") as demo:

    gr.Markdown("# 🔤 Multilingual Transliteration", elem_id="title")
    gr.Markdown(
        "Type Roman/English text to get the transliteration in **Hindi**, **Bengali**, and **Telugu** "
        "simultaneously. Powered by **mT5-small** fine-tuned on Aksharantar + **CTranslate2** (int8).",
        elem_id="subtitle",
    )

    # ── All-languages mode ────────────────────────────────────────────────────
    with gr.Tab("All Languages"):
        with gr.Row():
            with gr.Column():
                all_input = gr.Textbox(
                    label="Roman / English Input",
                    placeholder="e.g.  namaste  |  sundor  |  nenu meeru",
                    lines=3,
                )
                all_btn = gr.Button("Transliterate All ▶", variant="primary")

            with gr.Column():
                out_hi = gr.Textbox(label="🇮🇳  Hindi  (Devanagari)",       interactive=False)
                out_bn = gr.Textbox(label="🇧🇩  Bengali  (Bengali script)",  interactive=False)
                out_te = gr.Textbox(label="🔵  Telugu  (Telugu script)",     interactive=False)

        all_btn.click(fn=transliterate_all, inputs=[all_input],
                      outputs=[out_hi, out_bn, out_te])
        all_input.submit(fn=transliterate_all, inputs=[all_input],
                         outputs=[out_hi, out_bn, out_te])

        gr.Examples(
            label="Try these examples",
            examples=[
                ["namaste"],
                ["bharat maata ki jai"],
                ["sundor"],
                ["amar sonar bangla"],
                ["nenu meeru"],
                ["telugu lo maatladadam"],
                ["pyaar mohabbat"],
            ],
            inputs=all_input,
        )

    # ── Single-language mode ──────────────────────────────────────────────────
    with gr.Tab("Single Language"):
        with gr.Row():
            single_input  = gr.Textbox(label="Input (Roman script)",
                                       placeholder="Type here…")
            lang_dropdown = gr.Dropdown(choices=LANGUAGES, value="Hindi",
                                        label="Target Language")
        single_output = gr.Textbox(label="Output (Indic script)", interactive=False)

        with gr.Row():
            single_btn = gr.Button("Transliterate ▶", variant="primary")

        single_btn.click(fn=transliterate,
                         inputs=[single_input, lang_dropdown],
                         outputs=[single_output])
        single_input.submit(fn=transliterate,
                            inputs=[single_input, lang_dropdown],
                            outputs=[single_output])

        gr.Examples(
            label="Examples",
            examples=[
                ["namaste",          "Hindi"],
                ["pyaar",            "Hindi"],
                ["dhonnobad",        "Bengali"],
                ["sundor",           "Bengali"],
                ["nenu",             "Telugu"],
                ["oka pani cheyyandi", "Telugu"],
            ],
            inputs=[single_input, lang_dropdown],
        )

    gr.Markdown(
        "---\n"
        "**Model:** google/mt5-small fine-tuned on [Aksharantar](https://huggingface.co/datasets/ai4bharat/Aksharantar)  ·  "
        "**Inference:** CTranslate2 int8 quantization"
    )


# ── Entry point ───────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--share",  action="store_true", help="Create a public Gradio link")
    p.add_argument("--port",   type=int, default=7860)
    p.add_argument("--server", default="0.0.0.0")
    return p.parse_args()


# Launch: works both locally (CLI args) and on Hugging Face Spaces (no args)
if __name__ == "__main__":
    args = parse_args()
    demo.launch(server_name=args.server, server_port=args.port, share=args.share,
                theme=gr.themes.Soft(), css=_CSS)
else:
    # HF Spaces imports app.py as a module and calls demo.launch() itself
    demo.launch(theme=gr.themes.Soft(), css=_CSS)
