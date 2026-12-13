"""Local smoke-test CLI; input is a single trusted local image."""
import argparse
import json
from pathlib import Path

from ai_engine.inference.engine import InferenceEngine, MAX_BYTES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image",type=Path)
    parser.add_argument("--artifacts",type=Path,default=Path("artifacts"))
    parser.add_argument("--device",choices=("auto","cpu","mps","cuda"),default="auto")
    parser.add_argument("--explain",action="store_true")
    parser.add_argument("--out",type=Path)
    args = parser.parse_args()
    if args.image.stat().st_size > MAX_BYTES:
        parser.error("Image exceeds 20 MiB")
    if args.out and args.out.exists():
        parser.error("Output exists")
    engine = InferenceEngine.from_artifacts(args.artifacts,args.device)
    with args.image.open("rb") as stream:
        result = engine.predict(stream.read(MAX_BYTES+1),explain=args.explain).to_dict()
    if args.out:
        with args.out.open("x") as stream:
            json.dump(result,stream,indent=2)
        print(f"Private prediction saved: {args.out}")
    else:
        # Explanations can contain private document features and image pixels.
        result.pop("explanation",None)
        print(json.dumps(result,indent=2))


if __name__ == "__main__":
    main()
