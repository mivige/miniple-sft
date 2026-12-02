"""CPU check for sft/make_train_variant.py (owner: P2)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sft import make_train_variant  # noqa: E402

MSG = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]


class TrainVariant(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.src = Path(self.tmp.name) / "sft"
        self.src.mkdir()
        rows = {"train": ["magpie:orig_train:1", "smol-contraints:orig_train:2", "magpie:orig_test:3",
                          "smol-contraints:orig_test:4", "openhermes:orig_train:5"],
                "dev": ["smol-contraints:orig_train:6", "magpie:orig_train:7"],
                "test": ["magpie:orig_train:8"]}
        files = {}
        for split, ids in rows.items():
            path = self.src / f"{split}.jsonl"
            path.write_text("".join(json.dumps({"id": i, "source": "x", "messages": MSG}) + "\n" for i in ids))
            files[path.name] = {"sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        (self.src / "manifest.json").write_text(json.dumps({"files": files}))

    def tearDown(self):
        self.tmp.cleanup()

    def test_train_filtered_dev_test_identical(self):
        out = Path(self.tmp.name) / "variant"
        make_train_variant.main(["--src", str(self.src), "--out", str(out),
                                 "--exclude-source", "smol-contraints"])
        train_ids = [json.loads(line)["id"] for line in (out / "train.jsonl").read_text().splitlines()]
        self.assertEqual(train_ids, ["magpie:orig_train:1", "magpie:orig_test:3", "openhermes:orig_train:5"])
        for name in ("dev.jsonl", "test.jsonl"):  # untouched, including smol-contraints in dev
            self.assertEqual((out / name).read_bytes(), (self.src / name).read_bytes())
        manifest = json.loads((out / "manifest.json").read_text())
        self.assertEqual(manifest["variant"]["train_removed_by_source"], {"smol-contraints": 2})
        for name in ("train.jsonl", "dev.jsonl", "test.jsonl"):
            self.assertEqual(manifest["files"][name]["sha256"],
                             hashlib.sha256((out / name).read_bytes()).hexdigest())

    def test_misspelled_source_fails(self):
        out = Path(self.tmp.name) / "variant2"
        with self.assertRaises(SystemExit):
            make_train_variant.main(["--src", str(self.src), "--out", str(out),
                                     "--exclude-source", "smol-constraints"])
        self.assertFalse((out / "train.jsonl").exists())


if __name__ == "__main__":
    unittest.main()
