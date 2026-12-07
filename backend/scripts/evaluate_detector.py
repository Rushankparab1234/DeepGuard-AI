import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import settings
from app.services.training import evaluate_detector


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a trained detector on the held-out test split.")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=settings.model_path)
    parser.add_argument("--output", type=Path, default=Path("evaluation.json"))
    args = parser.parse_args()
    metrics = evaluate_detector(args.manifest, args.dataset_root, args.checkpoint, args.output)
    print(f"Evaluation saved to {args.output}")
    print(f"Accuracy: {metrics['accuracy']:.4f}; F1: {metrics['f1']:.4f}")


if __name__ == "__main__":
    main()
