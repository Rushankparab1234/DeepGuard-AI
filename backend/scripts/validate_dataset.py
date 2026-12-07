import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.services.training import validate_dataset_manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate a prepared DeepGuard frame manifest and split isolation.")
    parser.add_argument("--manifest", type=Path, required=True, help="Prepared dataset manifest.csv")
    parser.add_argument("--dataset-root", type=Path, required=True, help="Directory containing manifest-relative frames")
    parser.add_argument("--output", type=Path, default=None, help="Optional path for a JSON validation summary")
    args = parser.parse_args()

    report = validate_dataset_manifest(args.manifest, args.dataset_root)
    summary = {
        "manifest": args.manifest.name,
        "sample_count": report["sample_count"],
        "video_count": report["video_count"],
        "source_group_count": report["source_group_count"],
        "class_distribution_by_split": report["class_distribution_by_split"],
        "class_balance_by_split": report["class_balance_by_split"],
        "class_balance_warnings": report["class_balance_warnings"],
        "status": "valid_with_warnings" if report["class_balance_warnings"] else "valid",
    }
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
