# DeepGuard AI

DeepGuard AI is a local video-forensics application and research baseline. It validates uploaded videos, extracts bounded timestamped frames, tracks analysis jobs, and can run a MobileNetV3-Small detector trained locally on a dataset you are authorized to use.

**The included checkpoint is experimental and has not demonstrated reliable real-world forensic performance.** The existing evaluation covered a 16-video test set. Scores are uncalibrated and must not be presented as definitive evidence of authenticity or manipulation. Synthetic test videos validate application behavior only and do not measure detector accuracy. Restricted datasets and private videos are not included in this repository.

The source code has not yet been assigned a repository license. Public visibility alone does not grant permission to reuse, modify, or redistribute it; see the public-release checklist before publishing.

## Windows quick start

Use Python 3.11 and Node.js only if you also want the React frontend.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r backend\requirements.txt
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

The last command installs CPU-only PyTorch/TorchVision wheels. Verify the selected environment before training:

```powershell
python -c "import sys, torch, torchvision; print(sys.version); print(torch.__version__); print(torchvision.__version__); print('CUDA available:', torch.cuda.is_available()); print('CPU tensor:', (torch.tensor([1, 2]) * 2).tolist())"
```

`backend/.env.example` contains placeholders only and is not automatically loaded. Do not use its development secret as a real secret. Set a private, persistent secret before starting the API:

```powershell
$env:DEEPGUARD_SECRET_KEY = "replace-with-a-long-random-local-secret"
uvicorn app.main:app --app-dir backend --reload
```

The default database is SQLite under `backend\deepguard.db`. Configure paths and processing limits through the `DEEPGUARD_*` environment variables in [backend/.env.example](./backend/.env.example). Keep real `.env` files, secrets, databases, and uploads out of version control.

The React UI can be run separately:

```powershell
Set-Location frontend
npm.cmd install
npm.cmd run dev
Set-Location ..
```

For a frontend build or a frontend/API host other than the local Vite development proxy, copy `frontend/.env.example` to `frontend/.env.local` and set `VITE_API_URL` to the API origin.

## Database migration

The project uses SQLAlchemy `create_all()` for initial schema creation only. It does not add columns to an existing `jobs` table. Before upgrading an existing database, inspect and migrate it explicitly:

```powershell
$python = "C:\AI-Projects\DeepGuard-AI\.venv311\Scripts\python.exe"
& $python backend\scripts\migrate_job_claim_schema.py --database C:\path\to\separate.db
& $python backend\scripts\migrate_job_claim_schema.py --database C:\path\to\separate.db --apply --backup C:\path\to\separate.db.bak
```

The first command is a read-only dry run. Application startup never runs this migration automatically. Do not apply it to `backend\deepguard.db` without first stopping workers and creating an independently verified backup.

## Docker configuration

Docker Compose requires a persistent JWT signing secret:

```powershell
$env:DEEPGUARD_SECRET_KEY = "replace-with-at-least-32-random-local-characters"
docker compose up --build
```

## Media and dataset preparation

The upload API accepts video files with MP4, MOV, AVI, MKV, or WebM extensions, but validates the file signature and attempts a real decode. Client MIME types are ignored. Images are intentionally not accepted because the current job/report contract is video-based.

Install optional FFmpeg tooling on Windows for inspecting or manually converting media. The pipeline uses OpenCV and does not invoke an external command on uploaded files:

```powershell
winget install --id Gyan.FFmpeg.Shared
ffmpeg -version
ffprobe -version
```

Prepare a CSV containing paths relative to a local dataset directory:

```csv
path,label,source_video_id,source_group_id,dataset_provenance
authentic/recording_01.mp4,authentic,recording_01,source-pair-01,"Source, license, and acquisition details"
manipulated/recording_02.mp4,manipulated,recording_02,source-pair-01,"Source, license, and acquisition details"
```

`source_video_id` identifies an individual video; `source_group_id` explicitly links an original with related derivatives. Provide a reviewed mapping from dataset metadata. The pipeline does not infer relationships from filenames and rejects missing or conflicting identifiers.

Run preprocessing from the repository root:

```powershell
python backend\scripts\prepare_dataset.py `
  --manifest C:\datasets\my-data\source_manifest.csv `
  --dataset-root C:\datasets\my-data `
  --output data\prepared `
  --seed 42 `
  --interval-seconds 1.0 `
  --max-frames-per-video 120 `
  --provenance "Dataset name; verified license; local acquisition date"
```

The output contains `manifest.csv`, `summary.json`, `invalid_samples.csv`, and sampled JPEGs under `frames\`. Split assignment is deterministic and grouped by `source_group_id`; no video or group can span train, validation, and test. The summary records assignments, per-split class distributions, validation errors, and the prepared manifest SHA-256. Duplicate file hashes are excluded and reported; conflicting labels, video IDs, or group mappings are invalid. Validate required manifest columns/types, frame files, duplicates, class balance, and split isolation before training:

```powershell
python backend\scripts\validate_dataset.py `
  --manifest data\prepared\manifest.csv `
  --dataset-root data\prepared
```

Do not download or commit data automatically through this project. Obtain datasets directly from their official sources, read and retain the dataset terms, verify permitted use—including whether model weights, extracted frames, and public demonstrations are allowed—and record provenance in [docs/data_provenance.md](./docs/data_provenance.md) before preparing samples. The dataset is not included in this repository. See [docs/dataset_card.md](./docs/dataset_card.md), [docs/third_party_licenses.md](./docs/third_party_licenses.md), and the [public-release checklist](./docs/public_release_checklist.md).

## Training and held-out evaluation

Install a compatible CPU-only PyTorch/TorchVision build if the Windows wheel installed by your package index cannot load:

```powershell
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

Training starts from random initialization (`weights=None`); there is no pretrained-weight download. Train only after preparing a properly licensed, source-separated dataset:

```powershell
python backend\scripts\train_detector.py `
  --manifest data\prepared\manifest.csv `
  --dataset-root data\prepared `
  --output backend\artifacts\deepguard_mobilenet_v3_small.pt `
  --epochs 5 `
  --batch-size 16 `
  --seed 42
```

The command saves the checkpoint, a JSON metadata sidecar, and epoch-wise training/validation logs. Evaluate only on the prepared held-out test split:

```powershell
python backend\scripts\evaluate_detector.py `
  --manifest data\prepared\manifest.csv `
  --dataset-root data\prepared `
  --checkpoint backend\artifacts\deepguard_mobilenet_v3_small.pt `
  --output backend\artifacts\evaluation.json
```

Training applies inverse-frequency class weights based on the training split only by default; `--no-class-weighting` disables this. Evaluation reports frame-, video-, and group-level accuracy, precision, recall, F1, confusion matrix, ROC-AUC, and average precision. Video scores are mean frame probabilities; mixed-label groups are counted but excluded from binary group metrics because they have no single binary label. Single-class test sets have undefined ROC-AUC and average precision. Do not treat frames as independent videos or test metrics as cross-dataset generalization. Keep datasets, checkpoints, and private uploads out of version control.

Before any real run, obtain written access/permission appropriate to the intended use, create a reviewed `source_group_id` mapping from authoritative dataset metadata, prepare locally, run `validate_dataset.py`, and resolve every invalid sample, split leakage, and class-balance warning. Use validation data for checkpoint selection; reserve the test split for final evaluation. The exact acquisition checklist and commands are in [docs/real_training_plan.md](./docs/real_training_plan.md). A successful pipeline smoke test is not a real-data training run or evidence of detection performance.

## API and job behavior

- `GET /api/v1/health` is a liveness check.
- `GET /api/v1/ready` checks SQLite and reports detector availability separately.
- `POST /api/v1/analyses` validates the upload signature and queues video validation/preprocessing.
- Analysis and job states are persisted; the single local worker recovers queued jobs after restart.
- The report distinguishes validation, preprocessing, and detection. If weights are missing or incompatible, detection is `unavailable` and the analysis status is `model_unavailable`.
- OpenAPI is available at `/docs`.

## Tests

```powershell
Set-Location backend
python -m pytest tests -q
Set-Location ..
```

Tests create tiny synthetic videos locally and require no dataset download or external service. They validate pipeline behavior only, not detector accuracy.

Build the React frontend from its directory:

```powershell
Set-Location frontend
npm.cmd ci
npm.cmd run build
Set-Location ..
```

## CPU expectations and limitations

Video decoding and MobileNet training are CPU-bound. Preprocessing samples at the configured interval, caps frame count, and processes one frame at a time; it does not load an entire video into memory. Training time depends on CPU and dataset size; start with a small licensed subset and a low epoch count. The defaults cap uploads at 250 MB, videos at 300 seconds / 18,000 source frames, sampled frames at 120, and analysis processing at 120 seconds. Tune these limits for the laptop before accepting larger workloads.

OpenCV codec availability varies by build. FFmpeg is an optional local troubleshooting/conversion tool, not a required paid service. A face detector is not configured; no face-detection or face-crop evidence is claimed. No real dataset training or real-world evaluation has been completed.

## Public release

Before creating or publishing a repository, follow [docs/public_release_checklist.md](./docs/public_release_checklist.md). `.gitignore` reduces accidental additions but does not remove files already tracked or erase prior Git history. Public source publication does not grant rights to datasets, media, model weights, or third-party assets.
