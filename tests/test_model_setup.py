import hashlib
import tempfile
import unittest
from pathlib import Path

from download_models import fetch_model


class ModelSetupTests(unittest.TestCase):
    def test_download_and_reuse_verified_file(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "source"
            destination = Path(directory) / "model"
            source.write_bytes(b"fixture model")
            digest = hashlib.sha256(source.read_bytes()).hexdigest()
            destination.write_bytes(b"incomplete")
            fetch_model(destination, source.as_uri(), digest)
            source.unlink()
            fetch_model(destination, source.as_uri(), digest)
            self.assertEqual(destination.read_bytes(), b"fixture model")

    def test_bad_download_is_discarded(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "source"
            destination = Path(directory) / "model"
            source.write_bytes(b"bad data")
            with self.assertRaisesRegex(ValueError, "Checksum mismatch"):
                fetch_model(destination, source.as_uri(), "0" * 64)
            self.assertEqual(list(Path(directory).iterdir()), [source])
