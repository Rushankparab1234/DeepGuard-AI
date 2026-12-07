# ML Evaluation

The runtime uses a MobileNetV3-Small checkpoint and YuNet face detector with existing licensed/included artifacts. The model pipeline uses RGB PIL images, 224 by 224 resize, and ImageNet normalization.

## Known evaluation

- Video-level accuracy: 75%.
- ROC-AUC: 0.8281.
- Fake-class F1: 0.7143.
- Test set: 16 videos.

These metrics come from the existing small test set and must not be generalized or treated as forensic performance. The output is uncalibrated. It must be labeled as an AI-generated assessment and not definitive evidence.

## Risks

- False positives and false negatives.
- Dataset and source-group leakage risks.
- Compression and distribution shift.
- Face detector failures and no-face videos.
- Poor performance on unseen manipulations or populations.
