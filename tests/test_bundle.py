import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from deepfake.bundle import bundle_runs, stage_space
from deepfake.files import file_sha256
from deepfake.names import GEND_REPO, GEND_REVISION


class BundleTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.runs = {}
        for run, model, epoch, threshold in (("G1-full", "gend_clip", 1, 0.447), ("X1-full", "xception", 3, 0.6349),
                                             ("E1-full", "efficientnet_b0", 3, 0.3396)):
            folder = self.root / "runs" / run
            folder.mkdir(parents=True)
            checkpoint = folder / f"best-epoch-{epoch}.pt"
            checkpoint.write_bytes(f"weights of {run}".encode())
            (folder / "result.json").write_text(json.dumps({
                "model": model, "run": run, "best_epoch": epoch, "val_auc": 0.99, "threshold": threshold,
                "checkpoint": f"{run}/{checkpoint.name}", "checkpoint_sha256": file_sha256(checkpoint)}))
            self.runs[run] = folder

    def bundle_all(self, main=None):
        folders = [self.runs["E1-full"], self.runs["X1-full"], self.runs["G1-full"]]
        return bundle_runs(folders, self.root / "deployment", main)

    def test_bundle_copies_every_checkpoint_with_gend_as_main(self):
        demo = self.bundle_all()
        bundle = self.root / "deployment"
        self.assertEqual(json.loads((bundle / "demo.json").read_text()), demo)
        self.assertEqual([entry["run"] for entry in demo["models"]], ["G1-full", "E1-full", "X1-full"])
        self.assertEqual([entry["main"] for entry in demo["models"]], [True, False, False])
        for entry in demo["models"]:
            self.assertEqual((bundle / entry["file"]).read_bytes(), f"weights of {entry['run']}".encode())
            self.assertEqual(file_sha256(bundle / entry["file"]), entry["checkpoint_sha256"])
        self.assertEqual(demo["models"][2]["threshold"], 0.6349)
        self.assertEqual(demo["gend_base"], f"{GEND_REPO}@{GEND_REVISION}")

    def test_main_run_can_be_chosen(self):
        demo = self.bundle_all(main="X1-full")
        self.assertEqual(demo["models"][0]["run"], "X1-full")
        with self.assertRaisesRegex(ValueError, "not among"):
            self.bundle_all(main="Z9")

    def test_rebundling_removes_old_checkpoints(self):
        self.bundle_all()
        bundle_runs([self.runs["G1-full"]], self.root / "deployment")
        self.assertEqual(sorted(path.name for path in (self.root / "deployment").glob("*.pt")), ["G1-full.pt"])

    def test_bundle_refuses_changed_checkpoint(self):
        (self.runs["X1-full"] / "best-epoch-3.pt").write_bytes(b"something else")
        with self.assertRaisesRegex(ValueError, "checksum"):
            self.bundle_all()

    def test_bundle_refuses_other_run_folder(self):
        other = self.root / "runs" / "renamed"
        self.runs["G1-full"].rename(other)
        with self.assertRaisesRegex(ValueError, "does not hold run"):
            bundle_runs([other], self.root / "deployment")

    def test_stage_space_copies_only_the_app(self):
        project = self.root / "project"
        for name in ("app.py", "requirements.txt", "Dockerfile", ".dockerignore", "Final_Project.ipynb",
                     "deepfake/__init__.py", "deepfake/__pycache__/x.pyc", "web/index.html", "data/video.mp4"):
            (project / name).parent.mkdir(parents=True, exist_ok=True)
            (project / name).write_text(name)
        self.bundle_all()
        (self.root / "deployment" / "notes.txt").write_text("not for the Space")
        files = stage_space(project, self.root / "deployment", self.root / "space")
        self.assertEqual(files, [".dockerignore", "Dockerfile", "README.md", "app.py", "deepfake/__init__.py",
                                 "deployment/E1-full.pt", "deployment/G1-full.pt", "deployment/X1-full.pt",
                                 "deployment/demo.json", "requirements.txt", "web/index.html"])
        readme = (self.root / "space" / "README.md").read_text()
        self.assertTrue(readme.startswith("---\n"))
        self.assertIn("sdk: docker", readme)
        self.assertIn("app_port: 7860", readme)
        self.assertIn("GenD-CLIP, training run G1-full", readme)
        self.assertIn("The verdict comes from GenD-CLIP", readme)
        with self.assertRaisesRegex(ValueError, "not empty"):
            stage_space(project, self.root / "deployment", self.root / "space")


if __name__ == "__main__":
    unittest.main()
