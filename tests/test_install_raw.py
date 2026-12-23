"""Exercise first use without network access or an existing RAW checkout."""
import hashlib
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import install_raw


class RawInstallTest(unittest.TestCase):
    def test_failed_download_retry_and_reuse(self):
        sequence = b"""def cache(): pass
def develop(): pass
def wb_values(): pass
"""
        plan = b"""from sequence import cache
def measure(): pass
def grade(): pass
def response(): pass
"""
        hashes = {"sequence.py": hashlib.sha256(sequence).hexdigest(),
                  "plan.py": hashlib.sha256(plan).hexdigest()}
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "_raw_engine"
            with patch.object(install_raw, "TARGET", target), patch.object(
                install_raw, "HASHES", hashes
            ), patch.object(install_raw, "urlopen") as download:
                download.side_effect = [TimeoutError(), TimeoutError(), io.BytesIO(sequence), io.BytesIO(b"bad"),
                                        TimeoutError(), io.BytesIO(sequence), io.BytesIO(plan)]
                with self.assertRaises(SystemExit):
                    install_raw.ensure_installed()
                with self.assertRaisesRegex(SystemExit, "SHA-256"):
                    install_raw.ensure_installed()
                self.assertFalse(target.exists())
                install_raw.ensure_installed()
                self.assertIn(b"from .sequence import", (target / "plan.py").read_bytes())
                download.reset_mock()
                install_raw.ensure_installed()
                download.assert_not_called()


if __name__ == "__main__":
    unittest.main()
