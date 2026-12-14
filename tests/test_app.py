import json
from pathlib import Path
from tempfile import TemporaryDirectory
import os
import unittest
from unittest import mock

try:
    from fastapi.testclient import TestClient

    import app
except ImportError:  # The web stack and torch are installed in Colab and the Space, not everywhere.
    app = None


def events(response):
    return [json.loads(line) for line in response.text.splitlines() if line]


@unittest.skipIf(app is None, "web dependencies are not installed")
class AppTests(unittest.TestCase):
    def setUp(self):
        self.bundle = TemporaryDirectory()
        self.uploads = TemporaryDirectory()
        self.addCleanup(self.bundle.cleanup)
        self.addCleanup(self.uploads.cleanup)
        patcher = mock.patch.dict(os.environ, {"DEEPFAKE_DEMO_BUNDLE": self.bundle.name})
        patcher.start()
        self.addCleanup(patcher.stop)
        self.client = TestClient(app.create_app(self.uploads.name))

    def write_bundle(self, **overrides):
        models = [
            {"model": "xception", "run": "X1-full", "main": False, "threshold": 0.6349,
             "checkpoint": "X1-full/best-epoch-3.pt", "file": "X1-full.pt"},
            {"model": "gend_clip", "run": "G1-full", "main": True, "threshold": 0.447,
             "checkpoint": "G1-full/best-epoch-1.pt", "file": "G1-full.pt"},
        ]
        config = {"models": models, "gend_base": f"{app.GEND_REPO}@{app.GEND_REVISION}"} | overrides
        Path(self.bundle.name, "demo.json").write_text(json.dumps(config))

    def post(self, name="clip.mp4"):
        return self.client.post("/assess-video", content=b"video bytes", headers={"x-video-filename": name})

    def test_page_and_assets_are_served(self):
        page = self.client.get("/")
        self.assertEqual(page.status_code, 200)
        self.assertIn("faceswap --scan", page.text)
        for asset in ("static/app.css", "static/app.js", "static/fonts/IBMPlexMono-Regular.woff2"):
            self.assertEqual(self.client.get("/" + asset).status_code, 200, asset)

    def test_model_info_lists_main_model_first(self):
        self.assertEqual(self.client.get("/model-info").json(), {"ready": False})
        self.write_bundle()
        self.assertEqual(self.client.get("/model-info").json(), {"ready": True, "models": [
            {"name": "GenD-CLIP", "run": "G1-full", "threshold": 0.447, "main": True},
            {"name": "Xception", "run": "X1-full", "threshold": 0.6349, "main": False}]})

    def test_bundle_without_trained_checkpoint_is_refused(self):
        self.write_bundle(models=[{"model": "gend_clip", "run": "G0", "main": True, "threshold": 0.5,
                                   "checkpoint": None, "file": None}])
        app.runtime.cache_clear()
        with self.assertRaisesRegex(ValueError, "trained checkpoint"):
            app.runtime()
        self.assertFalse(self.client.get("/model-info").json()["ready"])

    def test_bundle_needs_exactly_one_main_model(self):
        self.write_bundle()
        config = json.loads(Path(self.bundle.name, "demo.json").read_text())
        for entry in config["models"]:
            entry["main"] = True
        Path(self.bundle.name, "demo.json").write_text(json.dumps(config))
        with self.assertRaisesRegex(ValueError, "exactly one main"):
            app.read_bundle()

    def test_rejects_other_extensions_and_missing_bundle(self):
        self.write_bundle()
        self.assertEqual(self.post("clip.txt").status_code, 400)
        Path(self.bundle.name, "demo.json").unlink()
        self.assertEqual(self.post().status_code, 503)

    def test_invalid_video_is_rejected_and_removed(self):
        self.write_bundle()
        response = self.post()
        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json()["detail"], "Choose a valid MP4 video.")
        self.assertFalse(any(Path(self.uploads.name).iterdir()))

    def test_streams_stages_then_result_and_removes_upload(self):
        self.write_bundle()

        def fake_assess(path, emit):
            self.assertTrue(path.is_file())
            emit({"stage": "faces", "done": 1, "total": 2, "found": 1})
            emit({"stage": "scoring", "faces": 8})
            return {"result": "Likely face-swapped", "score": 0.9, "frame_scores": [0.9] * 8}

        with mock.patch.object(app, "validate_video", return_value={"seconds": 12.0, "fps": 30.0}), \
                mock.patch.object(app, "assess", side_effect=fake_assess):
            response = self.post()
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["content-type"], "application/x-ndjson")
        stages = [event["stage"] for event in events(response)]
        self.assertEqual(stages, ["received", "checked", "faces", "scoring", "result"])
        self.assertEqual(events(response)[1], {"stage": "checked", "seconds": 12.0, "fps": 30.0})
        self.assertEqual(events(response)[-1]["result"], "Likely face-swapped")
        self.assertFalse(any(Path(self.uploads.name).iterdir()))

    def test_processing_failure_ends_with_error_and_removes_upload(self):
        self.write_bundle()
        with mock.patch.object(app, "validate_video", return_value={"seconds": 3.0, "fps": None}), \
                mock.patch.object(app, "assess", side_effect=RuntimeError("boom")), \
                self.assertLogs("app", "ERROR"):
            response = self.post()
        final = events(response)[-1]
        self.assertEqual(final, {"stage": "error", "detail": app.PROCESSING_ERROR})
        self.assertFalse(any(Path(self.uploads.name).iterdir()))

    def test_progress_cropper_reports_each_frame(self):
        seen = []
        faces = iter(["face", None, "face"])
        cropper = app.ProgressCropper(mock.Mock(crop=lambda bgr: next(faces)), 3, seen.append)
        for _ in range(3):
            cropper.crop(None)
        self.assertEqual(seen[-1], {"stage": "faces", "done": 3, "total": 3, "found": 2})


if __name__ == "__main__":
    unittest.main()
