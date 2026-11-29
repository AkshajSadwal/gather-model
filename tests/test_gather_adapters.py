"""Adapter tests use synthetic feature fixtures only; they are not model training data."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
from scripts.prepare_gather_dataset import invalid_label_rows, write_model_arrays

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = json.loads((ROOT / "configs" / "gather_recommendation_schema_v1.json").read_text(encoding="utf-8"))
PAYLOAD = dict(MANIFEST); PAYLOAD.pop("fingerprint")
FINGERPRINT = hashlib.sha256(json.dumps(PAYLOAD, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()


def row(viewer, reel, category="known", label=True):
    user_cat = {name: category for name in MANIFEST["categoricalFeatures"] if name.startswith("user:")}
    reel_cat = {name: category for name in MANIFEST["categoricalFeatures"] if name.startswith("video:")}
    user_cat.update({"user_id": viewer, "tab": "REELS"})
    reel_cat["reel_id"] = reel
    user_num = {name: 0.5 for name in MANIFEST["numericFeatures"] if name.startswith("hour_") or name.startswith("log1p_user_")}
    reel_num = {name: 0.5 for name in MANIFEST["numericFeatures"] if name.startswith("log1p_reel_") or name.startswith("log1p_creator_")}
    labels = {name: (int(label) if name == "is_like" else 0) for name in MANIFEST["ranking"]["binaryTargets"]}
    return {"viewerKey": viewer, "reelKey": reel, "creatorKey": "creator-hash", "requestId": "req", "servedAt": "2026-01-01T00:00:00Z", "userFeatures": {"categorical": user_cat, "numeric": user_num}, "reelFeatures": {"categorical": reel_cat, "numeric": reel_num}, "labels": labels, "labelsAvailable": {name: name == "is_like" for name in labels}, "watchLogSeconds": 0.7, "watchLabelAvailable": True}


class GatherAdapterTests(unittest.TestCase):
    def test_invalid_watch_labels_are_rejected(self):
        invalid = row("viewer-a", "reel-a")
        invalid["watchLogSeconds"] = -1
        self.assertEqual(invalid_label_rows([invalid], MANIFEST["ranking"]["binaryTargets"]), 1)

    def test_train_only_vocab_oov_masks_and_model_shapes(self):
        splits = {"train": [row("viewer-a", "reel-a"), row("viewer-b", "reel-b")], "validation": [row("viewer-a", "reel-c", "validation-only")], "test": [row("viewer-b", "reel-d")]}
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            metadata = write_model_arrays(splits, out, MANIFEST, FINGERPRINT, "source-fingerprint")
            with np.load(out / "validation.npz", allow_pickle=False) as validation:
                self.assertEqual(validation["categorical"].shape, (1, 36))
                self.assertEqual(validation["numeric"].shape, (1, 10))
                self.assertEqual(int(validation["categorical"][0, 3]), 0)
                self.assertEqual(int(validation["label_mask"][0, 1]), 1)
                self.assertEqual(int(validation["label_mask"][0, 0]), 0)
            maps = json.loads((out / "feature_mappings.json").read_text(encoding="utf-8"))
            self.assertEqual(set(maps["userIdToIndex"]), {"viewer-a", "viewer-b"})
            self.assertEqual(metadata["schema_fingerprint"], FINGERPRINT)
            self.assertEqual(len(metadata["categorical_sizes"]), 36)
            self.assertEqual(metadata["numeric_std"][0], 1.0)

if __name__ == "__main__": unittest.main()

def prepared_rows(version, *, mismatch=False, invalid_mask=False):
    from datetime import datetime, timedelta, timezone

    for i in range(20):
        viewer, reel, creator = (f"{namespace * 20 + i:032x}" for namespace in range(1, 4))
        record = row(viewer, reel, label=True)
        record.update({
            "schemaVersion": "gather-reco-v1",
            "labelSchemaVersion": "gather-labels-v2" if version == 2 else "gather-labels-v1",
            "requestKey": f"{80 + (19-i):032x}",
            "impressionKey": f"{100 + i:032x}",
            "creatorKey": creator,
            "servedAt": (datetime(2026, 1, 1, tzinfo=timezone.utc) + timedelta(seconds=i if i != 16 else 15)).isoformat(),
            "actions": ["LIKE"],
            "watchLabelAvailable": False,
            "watchLogSeconds": "unavailable",
        })
        record["reelFeatures"]["categorical"]["video:creator_id"] = creator
        if version == 2:
            record["idSchemaVersion"] = "gather-export-v2"
        if i == 0 and mismatch:
            record["userFeatures"]["categorical"]["user_id"] = "wrong"
        if i == 0 and invalid_mask:
            record["labelsAvailable"]["is_like"] = "false"
        yield record


def run_reader(tmp_path, rows):
    import subprocess
    import sys

    source = tmp_path / "source.jsonl"
    source.write_text("".join(json.dumps(value) + "\n" for value in rows), encoding="utf-8")
    return subprocess.run([
        sys.executable, "-B", str(ROOT / "scripts" / "prepare_gather_dataset.py"), str(source),
        "--output-dir", str(tmp_path / "prepared"), "--min-users", "1", "--min-impressions", "1",
        "--min-positive-rows", "1", "--min-reels", "1", "--min-creators", "1", "--min-coverage-days", "0",
    ], text=True, capture_output=True, check=False)


def test_real_reader_accepts_legacy_and_scoped_versions(tmp_path):
    for version in (1, 2):
        from model2_ranking.train_v2 import SplitArrays
        import pytest

        case = tmp_path / str(version)
        case.mkdir()
        completed = run_reader(case, prepared_rows(version))
        assert completed.returncode == 0, completed.stdout + completed.stderr
        report = json.loads(completed.stdout)
        assert report["id_schema_version"] == ("gather-export-v2" if version == 2 else None)
        assert report["split_rows"]["train"] == 15
        validation = case / "prepared" / "validation"
        rows = [json.loads(line) for line in validation.with_suffix(".jsonl").read_text().splitlines()]
        assert rows[0]["servedAt"] == rows[1]["servedAt"]
        assert rows[0]["requestKey"] < rows[1]["requestKey"]
        with np.load(validation.with_suffix(".npz"), allow_pickle=False) as data:
            assert data["label_mask"][:, 0].sum() == 0
            assert data["label_mask"][:, 1].sum() == len(rows)
            assert data["watch_mask"].sum() == 0 and data["watch_log_seconds"].sum() == 0
        with pytest.raises(ValueError, match="fully observed"):
            SplitArrays(validation.with_suffix(".npz"))


def test_reader_rejects_mixed_versions_inconsistent_ids_and_invalid_flags(tmp_path):
    for name, rows, check in (
        ("mixed", [next(prepared_rows(1)), *prepared_rows(2)], "schema"),
        ("mismatch", prepared_rows(2, mismatch=True), "scoped_ids"),
        ("invalid-mask", prepared_rows(2, invalid_mask=True), "label_values"),
    ):
        case = tmp_path / name
        case.mkdir()
        completed = run_reader(case, rows)
        assert completed.returncode == 2, completed.stderr
        report = json.loads(completed.stdout)
        assert not report["checks"][check]
        assert not (case / "prepared").exists()
