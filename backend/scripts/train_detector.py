import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import settings
from app.services.training import train_detector


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the CPU MobileNetV3-Small detector on a prepared local dataset.")
    parser.add_argument("--manifest", type=Path, required=True, help="Prepared dataset manifest.csv")
    parser.add_argument("--dataset-root", type=Path, required=True, help="Directory containing manifest-relative samples")
    parser.add_argument("--output", type=Path, default=settings.model_path)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=0.0003)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--class-weighting",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use inverse-frequency weights calculated from the training split only.",
    )
    args = parser.parse_args()
    metadata = train_detector(
        args.manifest,
        args.dataset_root,
        args.output,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        seed=args.seed,
        class_weighting=args.class_weighting,
    )
    print(f"Training completed: {args.output}")
    print(f"Metadata: {args.output.with_suffix('.json')}")
    print(f"Model version: {metadata['model_version']}")


if __name__ == "__main__":
    main()
