"""Fast checks for the published artifacts. No CUDA or network required."""
import json
from pathlib import Path
import re
import unittest
from xml.etree import ElementTree

import imageio_ffmpeg as ff
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "checkpoints"


class BundleTests(unittest.TestCase):
    def test_motion(self):
        with np.load(DATA / "oj_motion.npz", allow_pickle=False) as motion:
            self.assertEqual(motion["q"].shape, (189, 29))
            self.assertAlmostEqual(len(motion["q"]) / float(motion["fps"]), 6.3)
            self.assertTrue(np.isfinite(motion["q"]).all())
            np.testing.assert_allclose(np.linalg.norm(motion["root_rot"], axis=1), 1., atol=1e-5)

    def test_checkpoints_and_results(self):
        results = json.loads((ROOT / "docs/results.json").read_text())
        self.assertEqual([r["iteration"] for r in results], [100, 250, 500, 750, 1100])
        for trial in results:
            n = trial["iteration"]
            with self.subTest(iteration=n), np.load(DATA / f"iteration{n}.npz", allow_pickle=False) as ck:
                self.assertEqual(int(ck["iteration"]), n)
                self.assertEqual(ck["mean"].shape, (103,))
                self.assertEqual(ck["actor.0.weight"].shape, (512, 103))
                self.assertEqual(ck["actor.6.weight"].shape, (29, 128))
                self.assertTrue(all(np.isfinite(ck[key]).all() for key in ck.files))
                self.assertLessEqual(trial["random_survivors"], trial["random_starts"])
                self.assertLessEqual(trial["random_mean_s"], trial["period"])

    def test_demo(self):
        frames, duration = ff.count_frames_and_secs(str(ROOT / "media/demo.mp4"))
        self.assertEqual(frames, 998)
        self.assertAlmostEqual(duration, 39.92, places=1)
        with Image.open(ROOT / "media/preview.gif") as preview:
            self.assertGreater(preview.n_frames, 1)
        ElementTree.parse(ROOT / "media/progress.svg")

    def test_local_links(self):
        for doc in ["README.md", "CREDITS.md", "g1/README.md"]:
            path = ROOT / doc
            for link in re.findall(r"\]\(([^)]+)\)", path.read_text(encoding="utf-8")):
                if not link.startswith("https://"):
                    self.assertTrue((path.parent / link.split("#")[0]).exists(), link)


if __name__ == "__main__":
    unittest.main()
