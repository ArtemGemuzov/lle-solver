"""Локальная проверка обмена без SSH из корня проекта.

.venv/Scripts/python .agents/skills/lpml/scripts/test_transfer.py
"""

import io
import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import transfer

RUN = "2026-12-27_16-18-24_406387"


class TransferTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        base = Path(tmp.name)
        self.server = base / "server"
        self.client = base / "client"
        self.local = self.client / RUN
        self.remote = self.server / "runs" / RUN
        (self.remote / "checkpoints").mkdir(parents=True)
        self.fill(self.remote)
        root = patch.object(transfer, "ROOT", self.client)
        root.start()
        self.addCleanup(root.stop)

    def fill(self, run):
        (run / "metadata.json").write_text('{"status":"complete"}')
        (run / "parameters.yaml").write_text("a: 1")
        (run / "probes.csv").write_bytes(b"step\n")
        (run / "checkpoint.pt").write_bytes(os.urandom(1200000))
        (run / "checkpoints" / "step_001000000.pt").write_bytes(
            (run / "checkpoint.pt").read_bytes()
        )

    def call(self, action, *flags):
        opts = vars(transfer.options([action, RUN, *flags]))
        opts["run"] = opts.pop("runs")[0]
        # Второй процесс запускает тот же обработчик протокола, что и на сервере.
        code = (
            f"import os;os.chdir({str(self.server)!r});"
            + transfer.REMOTE.split("-c '")[1][:-1]
        )
        return transfer.sync(opts, [sys.executable, "-B", "-c", code])

    def test_parallel_cli(self):
        second = RUN[:-1] + "8"
        shutil.copytree(self.remote, self.remote.parent / second)
        code = (
            f"import os;os.chdir({str(self.server)!r});"
            + transfer.REMOTE.split("-c '")[1][:-1]
        )
        sync = transfer.sync

        def local(req):
            return sync(req, [sys.executable, "-B", "-c", code])

        with (
            patch.object(transfer, "sync", local),
            patch.object(
                sys,
                "argv",
                [
                    "transfer.py",
                    "download",
                    RUN,
                    second,
                    "--jobs",
                    "2",
                    "--scope",
                    "logs",
                ],
            ),
            patch.object(sys, "stdout", io.StringIO()) as out,
        ):
            transfer.main()
            results = [json.loads(line) for line in out.getvalue().splitlines()]
        self.assertEqual([r["run"] for r in results], [RUN, second])
        self.assertEqual([r["copied"] for r in results], [3, 3])

    def test_partial(self):
        self.assertGreater(self.call("download", "--dry-run")["pending_bytes"], 2400000)
        self.assertFalse(self.local.exists())
        self.call("download", "--scope", "logs")
        self.assertEqual(len(list(self.local.iterdir())), 3)
        with self.assertRaises(ValueError):
            self.call("archive", "--group", "example")
        self.assertTrue(self.remote.exists())
        self.assertEqual(self.call("download", "--compression", "none")["copied"], 2)
        self.assertEqual(self.call("download")["matched"], 5)
        self.call("verify")
        (self.local / "checkpoint.pt").write_bytes(b"keep")
        for action in ["verify", "download"]:
            with self.assertRaises(ValueError):
                self.call(action)
        self.assertEqual((self.local / "checkpoint.pt").read_bytes(), b"keep")

    @unittest.skipUnless(shutil.which("zstd"), "zstd required")
    def test_archive_upload(self):
        self.call("download", "--compression", "zstd")
        self.call("archive", "--group", "test", "--dry-run")
        self.assertTrue(self.remote.exists())
        self.call("archive", "--group", "test")
        self.assertTrue(
            (
                self.remote.parent / ".to-delete" / "test" / RUN / "checkpoint.pt"
            ).exists()
        )
        self.assertFalse(self.remote.exists())
        self.call("upload", "--step", "1000000", "--compression", "zstd")
        self.assertFalse((self.remote / "checkpoint.pt").exists())
        self.call("verify", "--uploaded", "--step", "1000000")
        self.call("upload", "--compression", "none")
        self.call("verify", "--uploaded")
        with self.assertRaisesRegex(RuntimeError, "FileExistsError"):
            self.call("archive", "--group", "test", "--dry-run")

    def test_reject(self):
        for name in ["../other", "C:/tmp", "a/../b", "x:stream", "CON"]:
            with self.assertRaises(ValueError):
                transfer.safe(self.client, name)
        for func in [transfer.group_name, transfer.check_id]:
            with self.assertRaises(ValueError):
                func("../run")
        (self.remote / "metadata.json").write_text('{"status":"running"}')
        with self.assertRaises(ValueError):
            transfer.inventory(self.remote, "all", [])
        for data, exc in [(b"x", EOFError), (b"xx", ValueError)]:
            with self.assertRaises(exc):
                transfer.receive(
                    self.local, {"x": [2, "invalid"]}, ["x"], io.BytesIO(data), False
                )
            self.assertEqual(list(self.local.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
