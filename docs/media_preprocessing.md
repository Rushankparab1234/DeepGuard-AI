# Media preprocessing and dataset workflow

## Supported media and limits

The application currently accepts video only: MP4, MOV, AVI, MKV, and WebM, subject to the codecs available to OpenCV on the host. A server-generated UUID is used for storage; original paths and client MIME types are not trusted. Uploads are streamed to private storage in bounded chunks and hashed while written. The validator checks the container signature, size, duration, frame count, dimensions/frame rate, SHA-256, and at least one actual decoded frame.

Limits are configurable through environment variables:

| Variable | Default |
|---|---:|
| `DEEPGUARD_MAX_UPLOAD_MB` | 250 |
| `DEEPGUARD_MAX_VIDEO_DURATION_SECONDS` | 300 |
| `DEEPGUARD_MAX_VIDEO_FRAMES` | 18000 |
| `DEEPGUARD_MAX_SAMPLED_FRAMES` | 120 |
| `DEEPGUARD_FRAME_INTERVAL_SECONDS` | 1.0 |
| `DEEPGUARD_MAX_PROCESSING_SECONDS` | 120 |

`backend/app/services/video_preprocessing.py` reads frames sequentially and writes only sampled JPEGs. Analysis intermediates use a per-job temporary directory, removed after success or failure. Face detection is not configured.

## Local dataset convention

The source CSV requires `path`, `label`, `source_video_id`, and `source_group_id`; `dataset_provenance` is optional. `source_video_id` identifies one video and `source_group_id` links an original to its related derivatives. Provide explicit, reviewed mapping values; relationships are not inferred from filenames. Paths must resolve beneath the configured dataset root. Labels accept `authentic`/`real`/`0` and `manipulated`/`fake`/`1`.

```powershell
python backend\scripts\prepare_dataset.py --manifest C:\datasets\set\source.csv --dataset-root C:\datasets\set --output data\prepared --seed 42
```

The prepared directory includes sampled frames and:

- `manifest.csv`: frame path, label, source video ID, source group ID, source video SHA-256, group-level split, frame index, timestamp, preprocessing configuration, and provenance.
- `summary.json`: total/class/split counts, per-split class distributions, group assignments, split validation errors, manifest SHA-256, duplicate/conflict counts, seed, and invalid count.
- `invalid_samples.csv`: missing, corrupt, unsupported, duplicate, conflicting, or otherwise failed inputs.

Duplicates are detected by full-file SHA-256. A repeated hash is never silently included. A file hash with conflicting labels is excluded. Split assignment is deterministic by source group; every video and all its frames inherit that group split. Relationships between videos cannot be verified without a correct explicit mapping. `validate_dataset.py` checks required columns/types, source hashes and preprocessing configuration, IDs, labels and per-split class balance, frame-file readability, duplicate samples/paths/frame indices, conflicting video metadata, empty splits, and video/group leakage.

## Train and evaluate

```powershell
python backend\scripts\train_detector.py --manifest data\prepared\manifest.csv --dataset-root data\prepared --output backend\artifacts\deepguard_mobilenet_v3_small.pt --epochs 5 --batch-size 16 --seed 42
python backend\scripts\evaluate_detector.py --manifest data\prepared\manifest.csv --dataset-root data\prepared --checkpoint backend\artifacts\deepguard_mobilenet_v3_small.pt --output backend\artifacts\evaluation.json
```

Training and held-out test evaluation are separate commands. Class weighting is computed from training data only and can be disabled with `--no-class-weighting`. Checkpoint metadata includes architecture, class map, seed/hyperparameters, class counts/weights, manifest SHA-256, source video/group split IDs, provenance, checkpoint SHA-256, and package versions. Evaluation reports frame-, video-, and source-group-level metrics; mixed-label groups are excluded from binary group scores and counted separately. The trainer uses CPU and random initialization; it does not download pretrained weights. Use an appropriately licensed dataset with enough independent source groups for each split. No real-data training has been completed for this repository.

## Windows setup and troubleshooting

- OpenCV wheels bundle decoding libraries for common formats. Different codecs/builds may still fail; try inspecting a local copy with `ffprobe -hide_banner -i input.mp4`.
- FFmpeg is optional for manually transcoding a permitted local video to a supported codec. Install via `winget install --id Gyan.FFmpeg.Shared` or use the official FFmpeg download page; ensure `ffmpeg.exe` and `ffprobe.exe` are on `PATH`. DeepGuard does not execute FFmpeg on uploaded files.
- If PyTorch fails to load native DLLs, install the current Microsoft Visual C++ Redistributable and use the official CPU-only PyTorch index. The backend remains capable of validation and preprocessing, but detector inference and training will report unavailable until compatible CPU wheels and a trained checkpoint are present.
- `decode_failed` can indicate a truncated file or an unavailable codec. `duration_limit`, `frame_count_limit`, `file_too_large`, and `processing_time_limit` are configurable safeguards.
- Keep original data, prepared frames, checkpoints, and private analysis uploads out of Git unless their redistribution rights are explicit.
