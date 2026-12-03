"""The built-in handbooks come from the public GIS-co-scientist-catalog repo.

Main's DataRetriever_Handbooks/Handbooks folder had been empty since the
handbooks moved to the catalog repo; only the desktop app downloaded them.
The web app now runs the same sync at startup. A server keeps its own key
values in Keys/, so the web app's sync must never blank or delete them.
"""
import io
import os
import shutil
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import importlib.util  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "catalog_sync_under_test", ROOT / "agents" / "data_agent" / "catalog_sync.py")
catalog_sync = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(catalog_sync)

HANDBOOK = b'data_source_name = "Example"\nbrief_description = "An example."\nhandbook = "Use the API."\n'
KEYS = b"[API_Key]\nEXAMPLE_KEY =\n\n[Links]\nEXAMPLE_KEY = https://example.org/signup\n"


def catalog_zip(files):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for name, body in files.items():
            z.writestr(f"GIS-co-scientist-catalog-main/{name}", body)
    return buf.getvalue()


class CatalogSync(unittest.TestCase):

    def setUp(self):
        self.root = tempfile.mkdtemp()
        self.handbooks = os.path.join(self.root, "Handbooks")
        self.keys = os.path.join(self.root, "Keys")
        patches = {"HANDBOOKS_ROOT": self.root, "GLOBAL_DIR": self.handbooks,
                   "KEYS_DIR": self.keys, "STATE_FILE": os.path.join(self.root, ".catalog_sync.json")}
        self.patchers = [mock.patch.object(catalog_sync, k, v) for k, v in patches.items()]
        for p in self.patchers:
            p.start()
        self.served = None
        self.patchers.append(mock.patch.object(catalog_sync, "_download",
                                               lambda etag: (self.served, "etag-1")))
        self.patchers[-1].start()

    def tearDown(self):
        for p in self.patchers:
            p.stop()
        shutil.rmtree(self.root, ignore_errors=True)

    def write(self, folder, name, body):
        os.makedirs(folder, exist_ok=True)
        with open(os.path.join(folder, name), "wb") as f:
            f.write(body)

    def read(self, folder, name):
        with open(os.path.join(folder, name), "rb") as f:
            return f.read()

    def test_catalog_handbooks_are_installed(self):
        self.served = catalog_zip({"handbooks/Example.toml": HANDBOOK, "keys/Example.keys": KEYS,
                                   "README.md": b"not part of the catalog"})
        status = catalog_sync.sync(keep_existing_keys=True)
        self.assertIn("1 sources", status)
        self.assertEqual(self.read(self.handbooks, "Example.toml"), HANDBOOK)
        self.assertTrue(os.path.isfile(os.path.join(self.keys, "Example.keys")))

    def test_web_sync_keeps_the_servers_key_values(self):
        real = b"[API_Key]\nEXAMPLE_KEY = server-secret-value\n"
        self.write(self.keys, "Example.keys", real)
        self.write(self.keys, "Local_only.keys", b"[API_Key]\nLOCAL = another-value\n")
        self.served = catalog_zip({"handbooks/Example.toml": HANDBOOK, "keys/Example.keys": KEYS})
        catalog_sync.sync(keep_existing_keys=True)
        self.assertEqual(self.read(self.keys, "Example.keys"), real)
        self.assertTrue(os.path.isfile(os.path.join(self.keys, "Local_only.keys")))

    def test_desktop_sync_still_blanks_and_prunes_keys(self):
        self.write(self.keys, "Example.keys", b"[API_Key]\nEXAMPLE_KEY = value\n")
        self.write(self.keys, "Gone.keys", b"[API_Key]\nGONE =\n")
        self.served = catalog_zip({"handbooks/Example.toml": HANDBOOK, "keys/Example.keys": KEYS})
        catalog_sync.sync()
        self.assertNotIn(b"value\n", self.read(self.keys, "Example.keys").split(b"[Links]")[0])
        self.assertFalse(os.path.exists(os.path.join(self.keys, "Gone.keys")))

    def test_handbooks_removed_from_the_catalog_are_removed_but_template_stays(self):
        self.write(self.handbooks, "Old.toml", HANDBOOK)
        self.write(self.handbooks, "template.toml", b"# local pattern")
        self.served = catalog_zip({"handbooks/Example.toml": HANDBOOK})
        catalog_sync.sync(keep_existing_keys=True)
        self.assertEqual(sorted(os.listdir(self.handbooks)), ["Example.toml", "template.toml"])

    def test_an_invalid_catalog_changes_nothing(self):
        self.write(self.handbooks, "Old.toml", HANDBOOK)
        self.served = catalog_zip({"handbooks/Example.toml": b'data_source_name = "No other fields"\n'})
        status = catalog_sync.sync(keep_existing_keys=True)
        self.assertIn("skipped", status)
        self.assertEqual(os.listdir(self.handbooks), ["Old.toml"])

    def test_offline_keeps_the_local_catalog(self):
        self.write(self.handbooks, "Old.toml", HANDBOOK)
        with mock.patch.object(catalog_sync, "_download", side_effect=OSError("offline")):
            status = catalog_sync.sync(keep_existing_keys=True)
        self.assertIn("skipped", status)
        self.assertEqual(os.listdir(self.handbooks), ["Old.toml"])


if __name__ == "__main__":
    unittest.main()
