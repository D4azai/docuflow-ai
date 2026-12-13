"""Conservative duplicate review and non-destructive dataset cleaning."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
from html import escape
import json
from pathlib import Path
from urllib.parse import quote

import numpy as np
from PIL import Image, ImageOps

from research.dataset.acquire import digest, safe_name
from research.dataset.audit import write_csv

DISTANCE = 1
DECISIONS = {"duplicate", "distinct", "uncertain"}
FIELDS = ["audit_sha256", "pair_id", "decision"]


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def csv_out(path, rows, fields):
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def components(n, edges):
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, j in edges:
        a, b = find(i), find(j)
        parent[max(a, b)] = min(a, b)
    groups = defaultdict(list)
    for i in range(n):
        groups[find(i)].append(i)
    return list(groups.values())


def exact_clean(rows):
    rows = sorted(rows, key=lambda r: r["path"])
    if len({r["path"] for r in rows}) != len(rows):
        raise ValueError("Duplicate paths in audit")
    seen, edges = {}, []
    for i, r in enumerate(rows):
        for key in ("sha256", "pixel_sha256"):
            k = (key, r[key])
            if k in seen:
                edges.append((i, seen[k]))
            else:
                seen[k] = i
    kept, excluded = [], []
    for group in components(len(rows), edges):
        members = [rows[i] for i in group]
        conflict = len({r["label"] for r in members}) > 1
        if not conflict:
            kept.append(members[0])
        for r in members if conflict else members[1:]:
            excluded.append({**r, "reason": "exact_label_conflict" if conflict
                             else "redundant_exact_copy"})
    return sorted(kept, key=lambda r: r["path"]), excluded


def candidates(rows):
    hashes = [int(r["dhash"], 16) for r in rows]
    pairs = []
    for i in range(len(rows)):
        for j in range(i):
            distance = (hashes[i] ^ hashes[j]).bit_count()
            if distance <= DISTANCE:
                key = json.dumps([rows[j]["path"], rows[i]["path"],
                                  rows[j]["sha256"], rows[i]["sha256"]])
                pairs.append({"pair_id": hashlib.sha256(key.encode()).hexdigest(),
                              "i": j, "j": i, "distance": distance})
    return pairs


def read_decisions(path, pairs, audit_hash):
    expected = {p["pair_id"] for p in pairs}
    result = {}
    for row in read_csv(path):
        key = row.get("pair_id")
        decision = row.get("decision")
        if (row.get("audit_sha256") != audit_hash or key not in expected
                or key in result or decision not in DECISIONS):
            raise ValueError("Stale, repeated, invalid or incomplete review decision")
        result[key] = decision
    if set(result) != expected:
        raise ValueError(f"Review incomplete: {len(expected - set(result))} pairs missing")
    return result


def resolve(rows, pairs, decisions):
    if set(decisions) != {p["pair_id"] for p in pairs} or any(
        d not in DECISIONS for d in decisions.values()
    ):
        raise ValueError("Every candidate needs a valid decision")
    edges = [(p["i"], p["j"]) for p in pairs
             if decisions[p["pair_id"]] == "duplicate"]
    groups = components(len(rows), edges)
    membership = {i: g for g, members in enumerate(groups) for i in members}
    blocked = {}
    for p in pairs:
        a, b = membership[p["i"]], membership[p["j"]]
        decision = decisions[p["pair_id"]]
        if decision == "uncertain":
            blocked[a] = blocked[b] = "uncertain_near_duplicate"
        elif decision == "distinct" and a == b:
            blocked[a] = "contradictory_review"
    kept, excluded = [], []
    for g, members in enumerate(groups):
        if len({rows[i]["label"] for i in members}) > 1:
            blocked[g] = "near_duplicate_label_conflict"
        group_id = f"verified-{min(members):05d}"
        for i in members:
            r = rows[i]
            if g in blocked:
                excluded.append({**r, "reason": blocked[g]})
            else:
                kept.append({**r, "group_id": group_id})
    return sorted(kept, key=lambda r: r["path"]), excluded


def automatic_quarantine(rows, pairs):
    """Exclude every unresolved candidate endpoint; never invent human decisions."""
    blocked = {p[k] for p in pairs for k in ("i", "j")}
    kept = [{**r, "group_id": f"auto-{i:05d}"}
            for i, r in enumerate(rows) if i not in blocked]
    excluded = [{**r, "reason": "automatic_unresolved_candidate"}
                for i, r in enumerate(rows) if i in blocked]
    return kept, excluded


def thumbnail(root, row, out):
    image_path = root / "images" / safe_name(row["path"])
    if not image_path.resolve().is_relative_to((root / "images").resolve()):
        raise ValueError("Unsafe image path")
    if digest(image_path) != row["sha256"]:
        raise ValueError("Image differs from audit; rerun audit")
    name = row["sha256"] + ".jpg"
    with Image.open(image_path) as source:
        img = ImageOps.exif_transpose(source).convert("L")
        # Higher-resolution pixel comparison is a review aid, not an automatic label.
        vector = np.asarray(img.resize((256, 256)), dtype=np.float32)
        img.thumbnail((700, 900))
        img.save(out / "thumbs" / name, quality=85)
    return name, vector


def prepare(root, rows, pairs, excluded, audit_hash, out):
    (out / "thumbs").mkdir(exist_ok=True)
    thumbs = {}
    sections = []
    for p in pairs:
        a, b = rows[p["i"]], rows[p["j"]]
        for r in (a, b):
            if r["path"] not in thumbs:
                thumbs[r["path"]] = thumbnail(root, r, out)
        an, av = thumbs[a["path"]]
        bn, bv = thumbs[b["path"]]
        mae = float(np.abs(av - bv).mean())
        key = p["pair_id"]
        cards = []
        for r, name in ((a, an), (b, bn)):
            cards.append(f'<div><p>{escape(r["label"])} / {escape(r["source_split"])}'
                         f'<br>{escape(r["path"])}</p>'
                         f'<img loading="lazy" src="thumbs/{quote(name)}"></div>')
        options = "".join(f'<label><input type="radio" name="{key}" value="{d}"> {d}</label> '
                          for d in ("duplicate", "distinct", "uncertain"))
        sections.append(f'<section data-pair="{key}"><h2>Pair {len(sections)+1}</h2>'
                        f'<p>dHash distance {p["distance"]}; thumbnail MAE {mae:.2f}/255 '
                        '(lower is more similar; not proof)</p>'
                        f'<div class="pair">{"".join(cards)}</div>{options}</section>')
    template = [{"audit_sha256": audit_hash, "pair_id": p["pair_id"], "decision": ""}
                for p in pairs]
    csv_out(out / "review-template.csv", template, FIELDS)
    if excluded:
        csv_out(out / "exact-excluded.csv", excluded, list(excluded[0]))
    script = r"""
<script>
const sections = [...document.querySelectorAll('section[data-pair]')];
const key = 'docuflow-review-' + document.body.dataset.audit;
let saved = {};
try { saved = JSON.parse(localStorage.getItem(key) || '{}'); } catch {}
for (const s of sections) {
  for (const r of s.querySelectorAll('input')) {
    r.checked = saved[s.dataset.pair] === r.value;
    r.addEventListener('change', () => {
      saved[s.dataset.pair] = r.value;
      try { localStorage.setItem(key, JSON.stringify(saved)); } catch {}
      progress();
    });
  }
}
function progress() {
  document.getElementById('progress').textContent =
    sections.filter(s => s.querySelector('input:checked')).length + '/' + sections.length;
}
progress();
document.getElementById('export').onclick = () => {
  const lines = ['audit_sha256,pair_id,decision'];
  for (const s of sections) {
    const r = s.querySelector('input:checked');
    if (!r) { alert('Review every pair before exporting.'); s.scrollIntoView(); return; }
    lines.push([document.body.dataset.audit, s.dataset.pair, r.value].join(','));
  }
  const url = URL.createObjectURL(new Blob([lines.join('\n') + '\n'], {type:'text/csv'}));
  const a = document.createElement('a'); a.href = url; a.download = 'review-decisions.csv';
  a.click(); URL.revokeObjectURL(url);
};
</script>
"""
    html = ('<!doctype html><html lang="en"><meta charset="utf-8">'
            '<title>DocuFlow local duplicate review</title><style>'
            'body{font:16px system-ui;max-width:1150px;margin:auto;padding:20px}'
            'header{position:sticky;top:0;background:white;padding:12px;border-bottom:1px solid #ccc}'
            'section{border-bottom:1px solid #ccc;padding:16px 0}.pair{display:grid;'
            'grid-template-columns:1fr 1fr;gap:12px}.pair div{min-width:0;overflow-wrap:anywhere}'
            'img{max-width:100%;max-height:700px}label{display:inline-block;padding:10px}'
            '</style><body data-audit="' + audit_hash + '"><header><h1>Local duplicate review</h1>'
            '<p>Duplicate = same underlying page, not merely same layout. Distinct = different '
            'content. Uncertain = quarantine conservatively. Review all pairs; keep this report private.</p>'
            '<p>Reviewed <strong id="progress"></strong> <button id="export">Export decisions CSV</button></p>'
            '</header>' + "".join(sections) + script + '</body></html>')
    (out / "review.html").write_text(html, encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("prepare", "finalize", "auto"))
    p.add_argument("--root", type=Path, default=Path("data/tobacco3482"))
    p.add_argument("--decisions", type=Path)
    args = p.parse_args()
    root = args.root
    source = root / "audit/images.csv"
    audit_hash = digest(source)
    original = read_csv(source)
    kept, exact_excluded = exact_clean(original)
    pairs = candidates(kept)
    out = root / "integrity"
    out.mkdir(exist_ok=True)
    summary = {"audit_sha256": audit_hash, "input_pages": len(original),
               "exact_excluded": dict(Counter(r["reason"] for r in exact_excluded)),
               "pages_after_exact_clean": len(kept), "candidate_pairs": len(pairs),
               "dhash_distance": DISTANCE}
    if args.stage == "prepare":
        prepare(root, kept, pairs, exact_excluded, audit_hash, out)
        (out / "prepare-summary.json").write_text(json.dumps(summary, indent=2))
        print(json.dumps(summary, indent=2))
        print(f"Open {out / 'review.html'} locally and export all decisions.")
        return
    if args.stage == "auto":
        if args.decisions is not None:
            p.error("--decisions is only used in finalize mode")
        clean, near_excluded = automatic_quarantine(kept, pairs)
        policy = {"policy": "quarantine_all_candidate_endpoints_v1",
                  "audit_sha256": audit_hash, "dhash_distance": DISTANCE,
                  "candidate_pair_ids": [r["pair_id"] for r in pairs]}
        policy_path = out / "automatic-policy.json"
        policy_path.write_text(json.dumps(policy, indent=2, sort_keys=True))
        provenance = {"status": "automatic_quarantine",
                      "policy": policy["policy"],
                      "policy_sha256": digest(policy_path),
                      "human_review_performed": False}
    else:
        decisions_path = args.decisions or out / "review-decisions.csv"
        decisions = read_decisions(decisions_path, pairs, audit_hash)
        clean, near_excluded = resolve(kept, pairs, decisions)
        canonical = out / "review-decisions.csv"
        if decisions_path.resolve() != canonical.resolve():
            canonical.write_bytes(decisions_path.read_bytes())
        provenance = {"status": "reviewed",
                      "review_decisions": dict(Counter(decisions.values())),
                      "review_sha256": digest(canonical),
                      "human_review_performed": True}
    if {r["label"] for r in clean} != {r["label"] for r in original}:
        raise ValueError("Cleaning removed an entire class; investigate")
    excluded = exact_excluded + near_excluded
    if len(clean) + len(excluded) != len(original):
        raise ValueError("Page accounting mismatch")
    manifest = out / "clean_manifest.csv"
    write_csv(manifest, clean)
    csv_out(out / "excluded.csv", excluded, list(original[0]) + ["reason"])
    summary.update({**provenance, "clean_manifest_sha256": digest(manifest),
                    "excluded_sha256": digest(out / "excluded.csv"),
                    "near_excluded": dict(Counter(r["reason"] for r in near_excluded)),
                    "clean_pages": len(clean), "classes": dict(Counter(r["label"] for r in clean)),
                    "excluded_classes": dict(Counter(r["label"] for r in excluded)),
                    "groups": len({r["group_id"] for r in clean})})
    (out / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
