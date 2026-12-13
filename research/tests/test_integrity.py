import csv

import pytest

from research.dataset.integrity import candidates, exact_clean, read_decisions, resolve


def row(i, label="Memo", dhash=0, exact=None):
    return {"path": f"{i}.png", "label": label, "sha256": str(i if exact is None else exact),
            "pixel_sha256": str(i if exact is None else exact), "dhash": f"{dhash:016x}"}


def test_exact_clean_quarantines_conflict_and_keeps_one_same_label():
    rows = [row(0), row(1, exact=0), row(2, exact=8), row(3, "News", exact=8), row(4)]
    kept, excluded = exact_clean(rows)
    assert [r["path"] for r in kept] == ["0.png", "4.png"]
    assert sorted(r["reason"] for r in excluded) == [
        "exact_label_conflict", "exact_label_conflict", "redundant_exact_copy"]


def test_pixel_hash_alone_detects_duplicate():
    a, b = row(0), row(1)
    b["pixel_sha256"] = a["pixel_sha256"]
    kept, excluded = exact_clean([a, b])
    assert len(kept) == len(excluded) == 1


def test_distinct_pairs_do_not_chain():
    rows = [row(0, dhash=0), row(1, dhash=1), row(2, dhash=3)]
    pairs = candidates(rows)
    assert len(pairs) == 2
    kept, excluded = resolve(rows, pairs, {p["pair_id"]: "distinct" for p in pairs})
    assert not excluded
    assert len({r["group_id"] for r in kept}) == 3


def test_reviewed_duplicate_group_keeps_pages_together():
    rows = [row(0, dhash=0), row(1, dhash=1), row(2, dhash=15)]
    pairs = candidates(rows)
    kept, excluded = resolve(rows, pairs, {p["pair_id"]: "duplicate" for p in pairs})
    assert not excluded
    assert kept[0]["group_id"] == kept[1]["group_id"] != kept[2]["group_id"]


def test_uncertain_and_conflicting_labels_are_quarantined():
    rows = [row(0, dhash=0), row(1, "News", dhash=1), row(2, dhash=15), row(3, dhash=14)]
    pairs = candidates(rows)
    decisions = {p["pair_id"]: "duplicate" if p["i"] == 0 else "uncertain" for p in pairs}
    kept, excluded = resolve(rows, pairs, decisions)
    assert not kept
    assert {r["reason"] for r in excluded} == {
        "near_duplicate_label_conflict", "uncertain_near_duplicate"}


def test_transitive_conflicting_review_is_quarantined():
    rows = [row(i, dhash=0) for i in range(3)]
    pairs = candidates(rows)
    decisions = {p["pair_id"]: "distinct" if (p["i"], p["j"]) == (0, 2)
                 else "duplicate" for p in pairs}
    kept, excluded = resolve(rows, pairs, decisions)
    assert not kept
    assert all(r["reason"] == "contradictory_review" for r in excluded)


def test_incomplete_decisions_fail():
    rows = [row(0), row(1)]
    with pytest.raises(ValueError, match="Every candidate"):
        resolve(rows, candidates(rows), {})


def test_stale_review_rejected(tmp_path):
    pairs = candidates([row(0), row(1)])
    path = tmp_path / "review.csv"
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["audit_sha256", "pair_id", "decision"])
        w.writeheader()
        w.writerow({"audit_sha256": "old", "pair_id": pairs[0]["pair_id"], "decision": "distinct"})
    with pytest.raises(ValueError, match="Stale"):
        read_decisions(path, pairs, "new")


def test_missing_review_rows_rejected(tmp_path):
    path = tmp_path / "review.csv"
    path.write_text("audit_sha256,pair_id,decision\n")
    with pytest.raises(ValueError, match="Review incomplete"):
        read_decisions(path, candidates([row(0), row(1)]), "current")
