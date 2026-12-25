import logging
import os
import tempfile
import threading
from pathlib import Path

import gigaam
import torch
from flask import Flask, jsonify, request

app = Flask(__name__)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)

log = logging.getLogger(__name__)

MODEL_NAME = os.getenv("GIGAAM_MODEL", "v3_e2e_rnnt")
DEVICE = os.getenv(
    "GIGAAM_DEVICE",
    "cuda" if torch.cuda.is_available() else "cpu",
)

_model = None
_model_lock = threading.Lock()
_inference_lock = threading.Lock()


def get_model():
    global _model

    if _model is not None:
        return _model

    with _model_lock:
        if _model is None:
            log.info(
                "Loading GigaAM model=%s device=%s",
                MODEL_NAME,
                DEVICE,
            )

            _model = gigaam.load_model(
                MODEL_NAME,
                device=DEVICE,
                fp16_encoder=(DEVICE == "cuda"),
            )

            log.info("GigaAM model loaded")

    return _model


@app.get("/health")
def health():
    return jsonify({
        "status": "ok",
        "model": MODEL_NAME,
        "device": DEVICE,
        "loaded": _model is not None,
        "cuda_available": torch.cuda.is_available(),
    })


@app.get("/ready")
def ready():
    try:
        get_model()

        return jsonify({
            "status": "ready",
            "model": MODEL_NAME,
            "device": DEVICE,
        })

    except Exception as exc:
        log.exception("Failed to load GigaAM")

        return jsonify({
            "status": "error",
            "error": str(exc),
        }), 500


@app.post("/transcribe")
def transcribe():
    if "file" not in request.files:
        return jsonify({
            "error": "Поле file не передано",
        }), 400

    uploaded_file = request.files["file"]

    if not uploaded_file.filename:
        return jsonify({
            "error": "Имя файла отсутствует",
        }), 400

    suffix = Path(uploaded_file.filename).suffix or ".wav"
    temp_path = None

    try:
        with tempfile.NamedTemporaryFile(
            suffix=suffix,
            delete=False,
        ) as temp_file:
            temp_path = temp_file.name

        uploaded_file.save(temp_path)

        model = get_model()

        with _inference_lock:
            result = model.transcribe(
                temp_path,
                word_timestamps=True,
            )

        result_text = getattr(result, "text", None)

        if result_text is None:
            result_text = str(result)

        result_text = str(result_text).strip()

        words = []

        for word in getattr(result, "words", []) or []:
            word_text = str(getattr(word, "text", "")).strip()

            if not word_text:
                continue

            words.append({
                "start": float(getattr(word, "start", 0.0)),
                "end": float(getattr(word, "end", 0.0)),
                "text": word_text,
            })

        return jsonify({
            "text": result_text,
            "words": words,
            "model": MODEL_NAME,
            "device": DEVICE,
        })

    except Exception as exc:
        log.exception("GigaAM transcription failed")

        return jsonify({
            "error": str(exc),
        }), 500

    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)


if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=8000,
        debug=False,
    )
