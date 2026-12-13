"""Audit image statistics and group exact/perceptual duplicates."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from research.dataset.acquire import digest, safe_name


def image_stats(path):
    with Image.open(path) as source:
        source.load()
        width, height = source.size
        gray = ImageOps.exif_transpose(source).convert("L")
        thumb = np.asarray(gray.resize((256, 256)), dtype=np.float32)
        small = np.asarray(gray.resize((9, 8)), dtype=np.int16)
        bits = small[:, 1:] > small[:, :-1]
        dhash = int("".join(str(int(b)) for b in bits.ravel()), 2)
        # Sharpness proxy on standardized thumbnails, not ground-truth blur.
        lap = (thumb[1:-1, :-2] + thumb[1:-1, 2:] + thumb[:-2, 1:-1]
               + thumb[2:, 1:-1] - 4 * thumb[1:-1, 1:-1])
        pixel_hash = hashlib.sha256(
            str(gray.size).encode() + gray.tobytes()).hexdigest()
        return {"width": width, "height": height, "mode": source.mode,
                "bytes": path.stat().st_size, "sha256": digest(path),
                "pixel_sha256": pixel_hash, "dhash": f"{dhash:016x}",
                "mean_gray": float(thumb.mean()), "contrast": float(thumb.std()),
                "sharpness_proxy": float(lap.var())}


def duplicate_groups(rows, distance=3):
    if not 0 <= distance <= 64:
        raise ValueError("Invalid Hamming distance")
    parent = list(range(len(rows)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        a, b = find(a), find(b)
        if a != b:
            parent[max(a, b)] = min(a, b)

    seen = {}
    hashes = [int(r["dhash"], 16) for r in rows]
    for i, row in enumerate(rows):
        for key in ("sha256", "pixel_sha256"):
            k = (key, row[key])
            if k in seen:
                union(i, seen[k])
            else:
                seen[k] = i
        for j in range(i):
            if (hashes[i] ^ hashes[j]).bit_count() <= distance:
                union(i, j)
    return [f"group-{find(i):05d}" for i in range(len(rows))]


def write_csv(path, rows):
    if not rows:
        raise ValueError("No rows")
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("data/tobacco3482"))
    p.add_argument("--distance", type=int, default=3)
    args = p.parse_args()
    root = args.root
    labels = json.loads((root / "source_manifest.json").read_text())["labels"]
    rows, errors = [], []
    for name, meta in sorted(labels.items()):
        path = root / "images" / safe_name(name)
        try:
            rows.append({"path": name, **meta, **image_stats(path)})
        except (OSError, ValueError, Image.DecompressionBombError) as exc:
            errors.append({"path": name, "error": str(exc)})
    out = root / "audit"
    out.mkdir(exist_ok=True)
    (out / "errors.json").write_text(json.dumps(errors, indent=2))
    if errors:
        raise RuntimeError(f"{len(errors)} image failures; inspect audit/errors.json before splitting")
    for row, group in zip(rows, duplicate_groups(rows, args.distance)):
        row["group_id"] = group
    groups = {}
    for row in rows:
        groups.setdefault(row["group_id"], []).append(row)
    summary = {
        "pages": len(rows), "classes": dict(Counter(r["label"] for r in rows)),
        "groups": len(groups), "duplicate_candidate_groups": sum(len(g) > 1 for g in groups.values()),
        "mixed_label_groups": sum(len({r["label"] for r in g}) > 1 for g in groups.values()),
        "source_cross_split_groups": sum(len({r["source_split"] for r in g}) > 1 for g in groups.values()),
        "dhash_distance": args.distance,
    }
    write_csv(out / "images.csv", rows)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
