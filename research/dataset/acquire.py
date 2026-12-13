"""Download verified source files and extract only labeled regular files."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import tarfile
from urllib.request import urlopen

BASE = "https://huggingface.co/datasets/sasa3396/tobacco3482/resolve/main/data/"
FILES = {
    "tobacco3482.tar.gz": "36f7cf46763ca8302a413e2eb8444e08a34c1f8bb5de55e74c8e175acc408983",
    "train.txt": "ea8a5899ec0d64f0055870d787ce774d06c22fdfc6dd1c41a3be93d46b5c017e",
    "test.txt": "cb74a2393d22112f69c2ceb88d3b45907a184e25114fd56fb1f50a848a51db1d",
}
CLASSES = ("Letter", "Resume", "Scientific", "ADVE", "Email", "Report",
           "News", "Memo", "Form", "Note")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def download(path, expected):
    if path.exists():
        if digest(path) != expected:
            raise ValueError(f"Checksum mismatch: {path}; remove or replace file")
        return
    partial = path.with_suffix(path.suffix + ".part")
    with urlopen(BASE + path.name, timeout=120) as source, partial.open("wb") as out:
        shutil.copyfileobj(source, out)
    if digest(partial) != expected:
        partial.unlink()
        raise ValueError(f"Checksum mismatch: {path.name}")
    partial.replace(path)


def safe_name(name):
    p = PurePosixPath(name)
    if p.is_absolute() or ".." in p.parts or not p.parts or "\\" in name:
        raise ValueError(f"Unsafe archive path: {name!r}")
    return p.as_posix()


def read_labels(root):
    labels = {}
    for split, expected in (("train", 2782), ("test", 700)):
        lines = (root / f"{split}.txt").read_text(encoding="utf-8").splitlines()
        paths = [safe_name(x.strip()) for x in lines if x.strip()]
        if len(paths) != expected or len(set(paths)) != expected:
            raise ValueError(f"Unexpected or repeated {split} paths")
        for path in paths:
            label = PurePosixPath(path).parent.name
            if label not in CLASSES or path in labels:
                raise ValueError(f"Invalid or repeated label entry: {path}")
            labels[path] = {"label": label, "source_split": split}
    return labels


def extract_labeled(archive, target, labels):
    target.mkdir(parents=True, exist_ok=True)
    if target.is_symlink():
        raise ValueError("Extraction target cannot be a symlink")
    found = set()
    with tarfile.open(archive, "r|gz") as tar:
        for member in tar:
            if not member.isfile():
                continue
            name = safe_name(member.name)
            if name not in labels:
                continue
            if name in found:
                raise ValueError(f"Repeated archive entry: {name}")
            dest = target / name
            if not dest.resolve().is_relative_to(target.resolve()):
                raise ValueError(f"Unsafe destination: {name}")
            dest.parent.mkdir(parents=True, exist_ok=True)
            with tar.extractfile(member) as source, dest.open("wb") as out:
                shutil.copyfileobj(source, out)
            found.add(name)
    if found != set(labels):
        raise ValueError(f"Missing {len(set(labels) - found)} labeled archive entries")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/tobacco3482"))
    parser.add_argument("--acknowledge-terms", action="store_true",
                        help="Confirm review of UCSF copyright and research-use conditions")
    args = parser.parse_args()
    if not args.acknowledge_terms:
        parser.error("Review https://www.industrydocuments.ucsf.edu/help/copyright/ first")
    root = args.root
    raw = root / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    for name, expected in FILES.items():
        print(f"Verifying {name}", flush=True)
        download(raw / name, expected)
    labels = read_labels(raw)
    extract_labeled(raw / "tobacco3482.tar.gz", root / "images", labels)
    (root / "source_manifest.json").write_text(
        json.dumps({"source": BASE, "sha256": FILES, "labels": labels},
                   indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Verified and extracted {len(labels)} labeled pages")


if __name__ == "__main__":
    main()
