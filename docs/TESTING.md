# Backend testing

Run the portable suite from `backend`:

```powershell
python -m pytest tests -q
```

The default pytest configuration excludes only explicitly marked `network`,
`requires_dataset`, and `requires_trained_checkpoint` cases. The default suite
uses synthetic manifests/checkpoints and the SHA-verified YuNet artifact
installed at `backend/artifacts/face_detection_yunet_2023mar.onnx`.

The Phase 4B/4C/4D tests now use generated small fixtures; they do not require
the complete SDFVD dataset, a local trained DeepGuard checkpoint, or cached
ImageNet weights. No current default-suite test has a
`requires_dataset` or `requires_trained_checkpoint` dependency.

The optional cached-pretrained-weight check can be run when the official
TorchVision weight is already present locally:

```powershell
python -m pytest tests/test_phase4c_training.py::test_official_pretrained_weight_cache_exists -q -o addopts=""
```

To run tests tagged for a locally provisioned external dataset or trained
checkpoint, if such tests are added, select the marker explicitly:

```powershell
python -m pytest tests -q -m requires_dataset -o addopts=""
python -m pytest tests -q -m requires_trained_checkpoint -o addopts=""
```
