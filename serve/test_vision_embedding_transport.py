import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from serve.server import linked_embeddings, release_embeddings, write_temporary


class EmbeddingTransportTests(unittest.TestCase):
    def test_request_links_survive_cache_eviction(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            a = root / "a.sve"
            b = root / "b.sve"
            a.write_bytes(b"first")
            b.write_bytes(b"second")
            bundle = linked_embeddings(root, [a, b, a])
            if bundle is None:
                self.skipTest("filesystem lacks hardlinks")
            a.unlink()
            b.unlink()
            self.assertEqual((bundle / "manifest").read_bytes(), b"SVM1\n3")
            self.assertEqual((bundle / "0.sve").read_bytes(), b"first")
            self.assertEqual((bundle / "1.sve").read_bytes(), b"second")
            self.assertEqual((bundle / "2.sve").read_bytes(), b"first")
            release_embeddings(bundle)
            self.assertFalse(bundle.exists())

    def test_fallback_and_partial_bundle_cleanup(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            a = root / "a.sve"
            a.write_bytes(b"first")
            with patch("serve.server.os.link", side_effect=OSError("unsupported")):
                self.assertIsNone(linked_embeddings(root, [a]))
            self.assertEqual(list(root.iterdir()), [a])
            combined = root / "combined.sve"
            write_temporary(combined, [a, a])
            self.assertEqual(combined.read_bytes(), b"firstfirst")
            release_embeddings(combined)


if __name__ == "__main__":
    unittest.main()
