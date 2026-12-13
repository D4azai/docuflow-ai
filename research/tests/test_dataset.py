import io
import tarfile

import numpy as np
from PIL import Image
import pytest

from research.dataset.acquire import extract_labeled, safe_name
from research.dataset.audit import duplicate_groups, image_stats
from research.dataset.split import partition, validate


def test_safe_paths():
    assert safe_name("./Memo/a.jpg") == "Memo/a.jpg"
    for name in ("../a.jpg", "/a.jpg", "a/../../b", "a\\b"):
        with pytest.raises(ValueError):
            safe_name(name)


def test_extract_only_labeled(tmp_path):
    archive = tmp_path / "test.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        for name in ("Memo/a.jpg", "other.txt"):
            info = tarfile.TarInfo(name)
            info.size = 3
            tar.addfile(info, io.BytesIO(b"abc"))
    target = tmp_path / "images"
    extract_labeled(archive, target, {"Memo/a.jpg": {}})
    assert (target / "Memo/a.jpg").read_bytes() == b"abc"
    assert not (target / "other.txt").exists()


def test_image_stats(tmp_path):
    path = tmp_path / "page.png"
    Image.fromarray(np.arange(100, dtype=np.uint8).reshape(10, 10)).save(path)
    stats = image_stats(path)
    assert stats["width"] == 10 and stats["height"] == 10
    assert len(stats["sha256"]) == 64 and len(stats["dhash"]) == 16


def test_duplicate_groups():
    rows = [{"sha256": str(i), "pixel_sha256": str(i), "dhash": f"{v:016x}"}
            for i, v in enumerate((0, 1, 2**64 - 1))]
    g = duplicate_groups(rows)
    assert g[0] == g[1] and g[0] != g[2]


def test_reproducible_group_split():
    rows = [{"path": f"{label}/{i}/{j}", "label": label, "group_id": f"{label}-{i}"}
            for label in ("Memo", "Letter") for i in range(30) for j in range(2)]
    a = partition(rows)
    assert a == partition(list(reversed(rows)))
    validate(a)
    assert {r["split"] for r in a} == {"train", "validation", "test"}
    assert len(a) == len(rows)


def test_reject_group_leakage():
    with pytest.raises(ValueError, match="Group leakage"):
        validate([{"label": "Memo", "group_id": "a", "split": "train"},
                  {"label": "Memo", "group_id": "a", "split": "test"}])
