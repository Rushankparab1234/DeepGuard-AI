import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.services.dataset_preparation import prepare_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate local videos and prepare a source-group-level split dataset.")
    parser.add_argument(
        "--manifest",
        type=Path,
        required=True,
        help="CSV with path,label,source_video_id,source_group_id columns",
    )
    parser.add_argument("--dataset-root", type=Path, required=True, help="Root directory containing the local source videos")
    parser.add_argument("--output", type=Path, required=True, help="Output directory for sampled frames and manifests")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--interval-seconds", type=float, default=None)
    parser.add_argument("--max-frames-per-video", type=int, default=None)
    parser.add_argument("--provenance", default="User-supplied local dataset; source/license details must be documented.")
    args = parser.parse_args()
    result = prepare_dataset(
        args.manifest,
        args.dataset_root,
        args.output,
        seed=args.seed,
        interval_seconds=args.interval_seconds,
        max_frames_per_video=args.max_frames_per_video,
        dataset_provenance=args.provenance,
    )
    print(f"Prepared {result.summary['samples']} frame samples.")
    print(f"Summary: {args.output / 'summary.json'}")
    print(f"Invalid sources: {result.invalid_path}")


if __name__ == "__main__":
    main()
