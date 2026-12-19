"""
DM TTS API using Kokoro (CPU friendly).

Run locally:  uvicorn api:app --host 0.0.0.0 --port 7860
Docs page:    http://127.0.0.1:7860/docs

Optional protection: set an environment variable API_KEY and clients must
send the header  X-API-Key: <your key>
"""

import io
import os
from typing import Optional

import numpy as np
import soundfile as sf
from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import Response
from kokoro import KPipeline
from pydantic import BaseModel, Field

SAMPLE_RATE = 24000
MAX_CHARS = 3000
API_KEY = os.environ.get("API_KEY")  # leave unset for an open API

LANGUAGES = {
    "en-us": ("a", ["af_heart", "af_bella", "af_nicole", "am_adam", "am_michael"]),
    "en-gb": ("b", ["bf_emma", "bm_george"]),
    "hi": ("h", ["hf_alpha", "hf_beta", "hm_omega", "hm_psi"]),
}

app = FastAPI(title="DM TTS", version="1.0")

_pipelines = {}


def get_pipeline(lang_code: str) -> KPipeline:
    if lang_code not in _pipelines:
        _pipelines[lang_code] = KPipeline(lang_code=lang_code)
    return _pipelines[lang_code]


def check_key(x_api_key: Optional[str] = Header(default=None)):
    if API_KEY and x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid or missing API key")


class SpeakRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=MAX_CHARS)
    language: str = "en-us"
    voice: Optional[str] = None
    speed: float = Field(1.0, ge=0.5, le=1.5)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/voices", dependencies=[Depends(check_key)])
def voices():
    return {lang: v[1] for lang, v in LANGUAGES.items()}


@app.post("/speak", dependencies=[Depends(check_key)])
def speak(req: SpeakRequest):
    if req.language not in LANGUAGES:
        raise HTTPException(400, f"language must be one of {list(LANGUAGES)}")

    lang_code, allowed = LANGUAGES[req.language]
    voice = req.voice or allowed[0]
    if voice not in allowed:
        raise HTTPException(400, f"voice for {req.language} must be one of {allowed}")

    pipeline = get_pipeline(lang_code)
    chunks = [audio for _, _, audio in pipeline(req.text, voice=voice, speed=req.speed)]
    if not chunks:
        raise HTTPException(422, "No audio could be generated from this text")

    buf = io.BytesIO()
    sf.write(buf, np.concatenate(chunks), SAMPLE_RATE, format="WAV")
    return Response(content=buf.getvalue(), media_type="audio/wav")
