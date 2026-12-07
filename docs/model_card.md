# Model Card

## DeepGuard MobileNetV3-Small training workflow

- Architecture: TorchVision MobileNetV3-Small, two output classes
- Initialization: Random weights (`weights=None`); no pretrained checkpoint is fetched
- Class mapping: `authentic: 0`, `manipulated: 1`
- Training status: No real training run or checkpoint is included with this repository
- Intended use: Local, CPU-compatible research experimentation after the user supplies a licensed dataset
- Out of scope: Legal, safety-critical, identity, or definitive authenticity decisions
- Limitations: Performance depends on dataset coverage and may not transfer across manipulation methods, codecs, identities, or capture conditions. Frame-level scores are not independent and are not calibrated.
- Output: Raw softmax estimates, explicitly marked `uncalibrated`; they must be interpreted with human review
- Checkpoint use: Runtime requires a compatible checkpoint and metadata sidecar; missing or incompatible weights produce `model_unavailable`, never a heuristic/random score

Training on synthetic test fixtures is not an accepted substitute for real labeled media and must not be presented as real-world deepfake detection.
