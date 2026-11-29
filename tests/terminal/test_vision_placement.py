"""Server adapter contract; native policy tests live in vision_placement.rs."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from subprocess import CompletedProcess

from strata_control import vision_placement as vp


class VisionPlacementTests(unittest.TestCase):
    def test_manual_and_pinned_config_are_not_probed(self):
        for vision in ({"placement": "manual"}, {"placement": "auto", "cuda_device": 2},
                       {"placement": "auto", "elastic": False}):
            cfg = {"vision": vision}
            with patch.object(vp.subprocess, "run") as run:
                self.assertIs(vp.select(cfg, {}, "unused.json", None, []), cfg)
                run.assert_not_called()

    def test_native_selection_and_flags(self):
        with tempfile.TemporaryDirectory() as d:
            cfg = {"cwd": d, "backend": "cuda", "gpu_roles": {"0": "main", "2": "off"},
                   "args": ["--max-context", "262144"], "parallel": 4,
                   "vision": {"placement": "auto", "exe": "strata-vision", "mmproj": "mmproj.gguf",
                              "model": "model.gguf", "max_tokens": 300, "gpu": False}}
            with patch.object(vp.subprocess, "run", return_value=CompletedProcess([], 0, "PLACEMENT cuda:1\n")) as run:
                selected = vp.select(cfg, {}, Path(d) / "model.json", None, [0])
                self.assertEqual(selected["vision"]["cuda_device"], 1)
                self.assertFalse(selected["vision"]["elastic"])
                self.assertTrue(selected["vision"]["gpu"])
                self.assertFalse(cfg["vision"]["gpu"])
                args = run.call_args.args[0]
                self.assertIn("--calibrate-placement", args)
                self.assertEqual(args[args.index("--used") + 1], "0")
                self.assertEqual(args[args.index("--off") + 1], "2")

    def test_legacy_reader_keeps_configured_mode(self):
        cfg = {"vision": {"placement": "auto", "exe": "strata-vision",
                          "mmproj": "mmproj.gguf", "model": "model.gguf"}}
        with patch.object(vp.subprocess, "run", return_value=CompletedProcess([], 2, "")):
            self.assertIs(vp.select(cfg, {}, "model.json", None, [], log=lambda _: None), cfg)


if __name__ == "__main__":
    unittest.main()
