"""Unit coverage for the automatic vision policy; no real model or GPU needed."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from strata_control import vision_placement as vp


class VisionPlacementTests(unittest.TestCase):
    def test_spare_gpu_does_not_displace_experts(self):
        card = {"index": 1, "free": 12000}
        result = {"seconds": 1.0, "vram_mib": 1800}
        self.assertEqual(vp.score(result, card, {0}, 2048, 120, 1), 1.0)
        self.assertGreater(vp.score(result, card, {1}, 2048, 120, 1), 20)

    def test_measured_footprint_increases_cost(self):
        card = {"index": 0, "free": 16000}
        small = vp.score({"seconds": 1, "vram_mib": 1200}, card, {0}, 2048, 120, 1)
        large = vp.score({"seconds": 1, "vram_mib": 3500}, card, {0}, 2048, 120, 1)
        self.assertGreater(large, small)

    def test_manual_and_pinned_config_are_not_probed(self):
        for vision in ({"placement": "manual"}, {"placement": "auto", "cuda_device": 2},
                       {"placement": "auto", "elastic": False}):
            cfg = {"vision": vision}
            with patch.object(vp, "_select") as select:
                self.assertIs(vp.select(cfg, {}, "unused.json", None, []), cfg)
                select.assert_not_called()

    def test_cache_key_and_expiry(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "cache.json"
            vp._cache_write(p, "a", {"cpu": {"seconds": 2, "tokens": 100}})
            self.assertEqual(vp._cache_read(p, "b"), {})
            self.assertEqual(vp._cache_read(p, "a")["cpu"]["tokens"], 100)
            with patch.object(vp.time, "time", return_value=vp.time.time() + vp.TTL + 1):
                self.assertEqual(vp._cache_read(p, "a"), {})


if __name__ == "__main__":
    unittest.main()
