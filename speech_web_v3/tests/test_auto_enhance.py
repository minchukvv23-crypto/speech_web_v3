"""Regression cases for frame alignment, decision boundaries and web integration."""
import json
import sys
import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from app.auto_enhance import analyze, choose, recommend


class DecisionTests(unittest.TestCase):
    def test_six_reference_signals(self):
        time = np.arange(128000) / 16000
        intervals = [{"start": s, "end": s + 1} for s in (1, 3, 5, 7)]
        for seed, (amp, sigma, expected, modes) in enumerate([
            (.2, .001, 43.03, ("none", "none", "auto")),
            (.2, .025, 15.19, ("none", "medium", "auto")),
            (.2, .08, 6.18, ("medium", "strong", "auto")),
            (.02, .0003, 33.49, ("medium", "medium", "auto")),
            (1.2, .001, 57.89, ("none", "none", "review")),
            (0, .001, None, ("none", "none", "review")),
        ], 231):
            with self.subTest(seed=seed):
                tone = amp * np.sin(2 * np.pi * 440 * time) * (time % 2 >= 1)
                audio = tone + np.random.default_rng(seed).normal(0, sigma, len(time))
                result = analyze(np.clip(audio, -1, 1), intervals if amp else [])
                self.assertEqual((result["asr"], result["diarization"], result["state"]), modes)
                self.assertAlmostEqual(result["contrast_db"], expected, places=2)
                json.dumps(result, allow_nan=False)

    def test_thresholds(self):
        for args, reason in [
            ((9.99, -20, 0, 50, 25), "low_contrast"),
            ((10, -20, 0, 50, 25), "medium_contrast"),
            ((20, -32, 0, 50, 25), "clear"),
            ((20, -32.01, 0, 50, 25), "quiet"),
            ((30, -20, .01, 50, 25), "clipping"),
            ((30, -20, 0, 49, 25), "short_speech"),
            ((30, -20, 0, 50, 24), "short_pause"),
        ]:
            with self.subTest(args=args):
                self.assertEqual(choose(*args)[2], reason)

    def test_half_open_midpoints_overlap_and_tail(self):
        audio = np.zeros(320 * 80 + 120)
        audio[-120:] = 1
        result = analyze(audio, [{"start": .01, "end": 1.01}, {"start": .5, "end": .9}])
        self.assertEqual((result["active_frames"], result["pause_frames"]), (50, 30))
        self.assertAlmostEqual(result["clip_ratio"], 120 / len(audio))

    def test_missing_data(self):
        for x in ([], [np.nan], [np.inf], [[0, 0]]):
            with self.assertRaises(ValueError):
                analyze(x, [])
        self.assertEqual(analyze(np.zeros(20), [])["reason"], "no_speech")
        result = analyze(np.zeros(16000), [{"start": 0, "end": 1}])
        self.assertEqual(result["reason"], "short_pause")
        self.assertIsNone(result["contrast_db"])

    def test_temp_removed_on_vad_error(self):
        pipeline = Mock()
        pipeline.load_wav_16k.return_value = np.zeros(24000)
        pipeline.run_vad.side_effect = RuntimeError("VAD unavailable")
        with patch.dict(sys.modules, {"app.pipeline": pipeline}):
            with self.assertRaises(RuntimeError):
                recommend("example.wav")
        self.assertFalse(Path(pipeline.ensure_mono_16k.call_args.args[1]).parent.exists())


class WebTests(unittest.TestCase):
    def setUp(self):
        # Replace GPU-dependent imports only. Exercise the real Flask routes.
        self.pipeline = Mock()
        self.pipeline.process_audio.return_value = ([], "result")
        with patch.dict(sys.modules, {"app.pipeline": self.pipeline}), patch("os.makedirs"):
            sys.modules.pop("app.web", None)
            from app.web import app, jobs
            self.jobs = jobs
            self.web = sys.modules["app.web"]
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.web.UPLOAD_DIR = self.folder.name
        self.client = app.test_client()
        self.web.threading = Mock()
        self.web.threading.Thread.side_effect = self.inline_thread

    @staticmethod
    def inline_thread(target, args, daemon):
        return Mock(start=lambda: target(*args))

    def upload(self, **fields):
        fields["file"] = (BytesIO(b"fake"), "test.wav")
        return self.client.post("/api/upload", data=fields)

    def status(self, response):
        self.assertEqual(response.status_code, 200)
        self.assertEqual(list(Path(self.folder.name).iterdir()), [])
        return self.client.get("/api/status/" + response.json["job_id"]).json

    def test_legacy_defaults_and_manual(self):
        for fields, modes in [({}, ("none", "medium")),
                              (dict(asr_enhance_mode="strong", diarization_enhance_mode="none"),
                               ("strong", "none"))]:
            result = self.status(self.upload(**fields))
            self.assertEqual(result["status"], "done")
            self.assertIsNone(result["enhancement"])
            args = self.pipeline.process_audio.call_args.kwargs
            self.assertEqual((args["asr_enhance_mode"], args["diarization_enhance_mode"]), modes)
        self.pipeline.run_vad.assert_not_called()

    def test_auto_and_download(self):
        choice = dict(asr="medium", diarization="strong", state="auto", reason="low_contrast")
        self.web.recommend = Mock(return_value=choice)
        response = self.upload(enhancement_policy="auto", asr_engine="gigaam")
        self.assertEqual(self.status(response)["enhancement"], choice)
        args = self.pipeline.process_audio.call_args.kwargs
        self.assertEqual((args["asr_enhance_mode"], args["diarization_enhance_mode"]),
                         ("medium", "strong"))
        self.assertEqual(args["asr_engine"], "gigaam")
        download = self.client.get("/api/download/" + response.json["job_id"])
        self.assertEqual(download.data, b"result")
        self.assertFalse(self.jobs)

    def test_review_and_error_skip_pipeline(self):
        self.web.recommend = Mock(return_value={"state": "review"})
        review = self.upload(enhancement_policy="auto")
        self.assertEqual(self.status(review)["status"], "review")
        self.client.post("/api/delete/" + review.json["job_id"])
        self.assertFalse(self.jobs)
        self.web.recommend.side_effect = ValueError("bad audio")
        self.assertEqual(self.status(self.upload(enhancement_policy="auto"))["status"], "error")
        self.pipeline.process_audio.assert_not_called()

    def test_deleted_queued_job(self):
        self.web.threading.Thread.side_effect = None
        response = self.upload(enhancement_policy="auto")
        worker = self.web.threading.Thread.call_args.kwargs
        self.assertEqual(self.client.post("/api/delete/" + response.json["job_id"]).status_code, 200)
        worker["target"](*worker["args"])
        self.assertFalse(self.jobs)
        self.assertFalse(list(Path(self.folder.name).iterdir()))
        self.pipeline.process_audio.assert_not_called()

    def test_auto_whisper_and_empty_result(self):
        choice = dict(asr="none", diarization="none", state="auto", reason="clear")
        self.web.recommend = Mock(return_value=choice)
        self.pipeline.process_audio.return_value = ([], "")
        response = self.upload(enhancement_policy="auto", asr_enhance_mode="strong")
        self.assertEqual(self.status(response)["status"], "done")
        args = self.pipeline.process_audio.call_args.kwargs
        self.assertEqual(args["asr_engine"], "whisper")
        self.assertEqual(args["asr_enhance_mode"], "none")
        self.assertEqual(self.client.get("/api/download/" + response.json["job_id"]).status_code, 400)

    def test_invalid_inputs(self):
        for fields in (dict(enhancement_policy="bad"), dict(asr_enhance_mode="auto"),
                       dict(diarization_enhance_mode="other")):
            self.assertEqual(self.upload(**fields).status_code, 400)
        self.assertFalse(self.jobs)


if __name__ == "__main__":
    unittest.main()
