import json

import pytest

from eval import splits


def test_dev_and_holdout_partition_the_samples():
    data = splits.build()
    dev = [d["case_id"] for d in data["dev"]]
    assert len(dev) == 9 and len(data["holdout"]) == 28
    assert not set(dev) & set(data["holdout"])
    req = splits.pd.read_csv(splits.DATASET_DIR / "sample_marketing_requests.csv")
    assert set(dev) | set(data["holdout"]) == set(req.case_id)


def test_written_file_matches_build():
    on_disk = json.loads(splits.SPLITS_PATH.read_text())
    assert on_disk["holdout"] == splits.build()["holdout"]


def test_holdout_is_locked(monkeypatch):
    monkeypatch.delenv("HOLDOUT_UNLOCK", raising=False)
    with pytest.raises(PermissionError):
        splits.load_split("holdout")
    monkeypatch.setenv("HOLDOUT_UNLOCK", "1")
    assert len(splits.load_split("holdout")) == 28


def test_tampered_holdout_is_rejected(tmp_path, monkeypatch):
    data = json.loads(splits.SPLITS_PATH.read_text())
    data["holdout"] = data["holdout"][1:]
    p = tmp_path / "splits.json"
    p.write_text(json.dumps(data))
    monkeypatch.setenv("HOLDOUT_UNLOCK", "1")
    with pytest.raises(RuntimeError):
        splits.load_split("holdout", p)
