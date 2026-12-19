"""
Simple TTS app using Kokoro (runs on CPU).
Supports English (US/UK) and Hindi.

Run:  python tts_app.py
Then open the link shown in the terminal (usually http://127.0.0.1:7860)
"""

import numpy as np
import soundfile as sf
import gradio as gr
from kokoro import KPipeline

SAMPLE_RATE = 24000

# language label -> (kokoro lang_code, available voices)
LANGUAGES = {
    "English (US)": ("a", ["af_heart", "af_bella", "af_nicole", "am_adam", "am_michael"]),
    "English (UK)": ("b", ["bf_emma", "bm_george"]),
    "Hindi / Hinglish (use Devanagari)": ("h", ["hf_alpha", "hf_beta", "hm_omega", "hm_psi"]),
}

# Load each pipeline only once, when first needed
_pipelines = {}


def get_pipeline(lang_code):
    if lang_code not in _pipelines:
        _pipelines[lang_code] = KPipeline(lang_code=lang_code)
    return _pipelines[lang_code]


def update_voices(language):
    voices = LANGUAGES[language][1]
    return gr.Dropdown(choices=voices, value=voices[0])


def generate(text, language, voice, speed):
    if not text or not text.strip():
        raise gr.Error("Please type some text first.")

    lang_code = LANGUAGES[language][0]
    pipeline = get_pipeline(lang_code)

    chunks = []
    for _, _, audio in pipeline(text, voice=voice, speed=speed):
        chunks.append(audio)

    if not chunks:
        raise gr.Error("No audio was generated. Try different text.")

    full_audio = np.concatenate(chunks)
    out_path = "output.wav"
    sf.write(out_path, full_audio, SAMPLE_RATE)
    return out_path


with gr.Blocks(title="My TTS") as app:
    gr.Markdown("# My Text-to-Speech\nPowered by Kokoro, running on your CPU.")

    text = gr.Textbox(label="Text", lines=6, placeholder="Type or paste your text here...")

    with gr.Row():
        language = gr.Dropdown(list(LANGUAGES.keys()), value="English (US)", label="Language")
        voice = gr.Dropdown(LANGUAGES["English (US)"][1], value="af_heart", label="Voice")
        speed = gr.Slider(0.6, 1.4, value=1.0, step=0.05, label="Speed")

    language.change(update_voices, inputs=language, outputs=voice)

    btn = gr.Button("Generate speech", variant="primary")
    audio_out = gr.Audio(label="Result", type="filepath")

    btn.click(generate, inputs=[text, language, voice, speed], outputs=audio_out)

if __name__ == "__main__":
    app.launch() 