import os
import tempfile
import threading
import uuid
from io import BytesIO

from flask import Flask, jsonify, render_template, request, send_file

from app.auto_enhance import recommend
from app.pipeline import process_audio, set_progress_callback
from app.utils.cleanup import cleanup_paths

app = Flask(__name__, template_folder="templates", static_folder="static")

BASE_DIR = "/workspace"
UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")

GIGAAM_URL = os.getenv(
    "GIGAAM_URL",
    "http://gigaam:8000",
)

os.makedirs(UPLOAD_DIR, exist_ok=True)

jobs = {}
# Silero state and the pipeline progress callback are shared within this process.
_pipeline_lock = threading.Lock()


def make_job():
    return {
        "status": "queued",
        "stage": "Ожидание",
        "progress": 0,
        "eta_sec": None,
        "enhancement": None,
        "result": None,
        "result_text": None,
        "error": None,
        "input_path": None,
        "download_name": None,
    }


def update_job(job_id: str, stage: str, progress: int, eta_sec, status: str):
    job = jobs.get(job_id)
    if not job:
        return

    job["stage"] = stage
    job["progress"] = progress
    job["eta_sec"] = eta_sec
    job["status"] = status


def run_job(job_id, input_path, asr_enhance_mode, diarization_enhance_mode, asr_engine):
    with _pipeline_lock:
        job = jobs.get(job_id)
        if job is None:  # /api/delete already released this queued upload.
            return
        try:
            _run_job(job, job_id, input_path, asr_enhance_mode, diarization_enhance_mode, asr_engine)
        finally:
            set_progress_callback(None)
            cleanup_paths([job.pop("input_path", None)])


def _run_job(
    job: dict,
    job_id: str,
    input_path: str,
    asr_enhance_mode: str,
    diarization_enhance_mode: str,
    asr_engine: str,
):
    def progress_cb(stage, progress, eta_sec, status):
        # Publish terminal states only after the result or error is available.
        if status not in {"done", "error"}:
            update_job(job_id, stage, progress, eta_sec, status)

    try:
        job["status"] = "processing"
        if job["policy"] == "auto":
            update_job(job_id, "Анализ речи и фона", 2, None, "processing")
            choice = recommend(input_path)
            job["enhancement"] = choice
            if choice["state"] == "review":
                job.update(stage="Нужна ручная настройка", progress=100,
                           eta_sec=None, status="review")
                return
            asr_enhance_mode = choice["asr"]
            diarization_enhance_mode = choice["diarization"]

        if job_id not in jobs:
            return
        set_progress_callback(progress_cb)

        segments, result_text = process_audio(
            input_path=input_path,
            asr_enhance_mode=asr_enhance_mode,
            diarization_enhance_mode=diarization_enhance_mode,
            asr_engine=asr_engine,
            gigaam_url=GIGAAM_URL,
            asr_model="large",
            device="cuda",
        )

        base_name = os.path.splitext(os.path.basename(input_path))[0]
        job.update(
            result={"segments": segments}, result_text=result_text,
            download_name=f"{base_name}.txt", stage="Готово",
            progress=100, eta_sec=0, status="done",
        )
    except Exception as exc:
        job.update(stage="Ошибка", progress=100, eta_sec=0,
                   error=str(exc), status="error")


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/upload", methods=["POST"])
def upload():
    if "file" not in request.files:
        return jsonify({"error": "Файл не передан"}), 400

    file = request.files["file"]
    if not file or not file.filename:
        return jsonify({"error": "Файл не выбран"}), 400

    asr_enhance_mode = request.form.get("asr_enhance_mode", "none")
    diarization_enhance_mode = request.form.get("diarization_enhance_mode", "medium")

    policy = request.form.get("enhancement_policy", "manual")
    if policy not in {"manual", "auto"}:
        return jsonify({"error": "Неизвестный способ выбора улучшения"}), 400

    allowed_modes = {"none", "medium", "strong"}
    if asr_enhance_mode not in allowed_modes:
        return jsonify({"error": "Некорректный режим улучшения для текста"}), 400

    if diarization_enhance_mode not in allowed_modes:
        return jsonify({"error": "Некорректный режим улучшения для спикеров"}), 400

    asr_engine = request.form.get("asr_engine", "whisper")

    if asr_engine not in {"whisper", "gigaam"}:
        return jsonify({
            "error": "Некорректная модель транскрибации"
        }), 400

    suffix = os.path.splitext(file.filename)[1].lower()
    if suffix not in {".mp3", ".wav", ".m4a", ".flac", ".ogg"}:
        return jsonify({"error": "Неподдерживаемый формат файла"}), 400

    job_id = uuid.uuid4().hex

    fd, temp_path = tempfile.mkstemp(prefix=f"{job_id}_", suffix=suffix, dir=UPLOAD_DIR)
    os.close(fd)
    try:
        file.save(temp_path)
    except Exception:
        cleanup_paths([temp_path])
        raise
    jobs[job_id] = dict(make_job(), policy=policy, input_path=temp_path)

    worker = threading.Thread(
      target=run_job,
      args=(
          job_id,
          temp_path,
          asr_enhance_mode,
          diarization_enhance_mode,
          asr_engine,
      ),
      daemon=True,
    )
    try:
        worker.start()
    except Exception:
        jobs.pop(job_id, None)
        cleanup_paths([temp_path])
        raise

    return jsonify({"job_id": job_id})


@app.route("/api/status/<job_id>", methods=["GET"])
def status(job_id):
    job = jobs.get(job_id)
    if not job:
        return jsonify({"error": "Задача не найдена"}), 404

    return jsonify({
        "status": job["status"],
        "stage": job["stage"],
        "progress": job["progress"],
        "eta_sec": job["eta_sec"],
        "enhancement": job["enhancement"],
        "result": job["result"],
        "error": job["error"],
    })


@app.route("/api/download/<job_id>", methods=["GET"])
def download(job_id):
    job = jobs.get(job_id)
    if not job:
        return jsonify({"error": "Задача не найдена"}), 404

    if job["status"] != "done":
        return jsonify({"error": "Результат еще не готов"}), 400

    if not job["result_text"]:
        return jsonify({"error": "Текст результата пуст"}), 400

    content = job["result_text"].encode("utf-8")
    filename = job.get("download_name") or "result.txt"

    response = send_file(
        BytesIO(content),
        mimetype="text/plain; charset=utf-8",
        as_attachment=True,
        download_name=filename,
    )

    jobs.pop(job_id, None)
    cleanup_paths([job.pop("input_path", None)])

    return response


@app.route("/api/delete/<job_id>", methods=["POST"])
def delete_job(job_id):
    job = jobs.get(job_id)
    if not job:
        return jsonify({"error": "Задача не найдена"}), 404

    jobs.pop(job_id, None)
    cleanup_paths([job.pop("input_path", None)])

    return jsonify({"message": "Все данные удалены"})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
