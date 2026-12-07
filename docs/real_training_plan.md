# Real Detector Training Plan

This plan describes the safe acquisition and preparation of a first real-data pilot. **No dataset is included or downloaded, and no real training run has occurred or is authorized by this document.** Synthetic tests are workflow checks only. Official access pages and terms were rechecked on 27 October 2026; the terms presented at actual application/download time take precedence.

## 1. Dataset directory convention

The preparation tool reads arbitrary video paths beneath `--dataset-root` from a CSV manifest. A useful layout for a downloaded dataset is:

```text
datasets/
  <dataset-name-version>/              # acquired manually, never committed
    README-terms.txt                   # local copy/record of accepted terms
    sources.csv                        # input manifest described below
    original_sequences/
      ...
    manipulated_sequences/
      <method>/
        ...
  prepared-<dataset-name>/             # generated, never committed
    manifest.csv                       # frame-level manifest
    summary.json
    invalid_samples.csv
    frames/
      <sample-id>/
        frame_0000_000000000.jpg
        ...
```

Do not assume the provider's folder names imply labels or permission. Confirm labels from the official metadata/readme. Use paths relative to the dataset root; the implementation resolves paths and rejects paths outside that root.

## 2. Source manifest accepted by `prepare_dataset.py`

The source CSV requires `path`, `label`, `source_video_id`, and `source_group_id`. Missing group/video identifiers are reported as invalid; they are never inferred from filenames. Use provider metadata or a separately reviewed explicit mapping to link related originals and manipulations. If those relationships cannot be established defensibly, do not claim leakage-safe evaluation and do not train on the affected data.

| Column | Type | Required by code | Meaning |
|---|---|---:|---|
| `path` | UTF-8 string, relative path preferred | Yes | Video path beneath `--dataset-root` |
| `label` | String | Yes | Accepted values are `authentic`, `real`, `0` for class 0; `manipulated`, `fake`, `1` for class 1 |
| `source_video_id` | UTF-8 string | Yes | Stable ID for one individual video. All rows for that video must agree on label and group. |
| `source_group_id` | UTF-8 string | Yes | Explicit group key shared by an original recording and related manipulated derivatives that must stay together. |
| `dataset_provenance` | UTF-8 string | No | Dataset name/version, official URL, license/terms record, and acquisition note to carry into output rows |

Example (paths/IDs are illustrative, not actual downloaded content):

```csv
path,label,source_video_id,source_group_id,dataset_provenance
original_sequences/youtube/000.mp4,authentic,ffpp-youtube-000,ffpp-pair-000,"FaceForensics++ c23; approved terms; source URL; acquisition date"
manipulated_sequences/Deepfakes/000_123.mp4,manipulated,ffpp-deepfake-000_123,ffpp-pair-000,"FaceForensics++ c23; approved terms; method=Deepfakes"
```

### Source-group mapping and leakage prevention

The preparer assigns each entire `source_group_id` to one deterministic, approximately stratified 70/15/15 train/validation/test split. Every video and sampled frame inherits that assignment. The prepared-manifest validator checks the emitted columns and field types, source hashes/configuration, video/group consistency, duplicate samples/paths/frame indices, readable frames, per-split class balance, non-empty splits, and split leakage. Preparations whose split class distributions are single-class are explicitly summarized; training requires both classes in train and validation. Evaluation allows a single-class test set but reports ROC-AUC and average precision as undefined.

The code can verify consistency of a supplied mapping, but cannot infer whether that mapping accurately captures real-world relationships. Never infer source relations from filename patterns unless the dataset owner documents the pattern and a validated mapping has been reviewed and recorded. If no trustworthy mapping exists, obtain one or use a defensible, documented grouping method before proceeding.

#### FaceForensics++ mapping rule to review

The [official FF++ dataset README](https://github.com/ondyari/FaceForensics/blob/master/dataset/README.md) documents original sequence IDs `0` through `999`, the `conversion_dict.json` mapping to YouTube IDs, and manipulated filenames in the form `<target sequence>_<source sequence>`. This is authoritative documentation of the naming convention, not permission to guess relationships from an arbitrary filename.

For a selected manipulation method, build a reviewed mapping table from the downloaded official file list and the official conversion/sequence metadata. Preserve the exact original sequence IDs and the method/target/source fields in a local audit CSV. Use stable IDs such as `ffpp-original-<sequence>` for individual videos; do not make an original and its fake share a `source_video_id`.

Before deciding the `source_group_id`:

1. Follow the official README's target/source meaning and confirm each selected manipulated file resolves to the expected original sequence IDs. Check the sequence ID against the official list and `conversion_dict.json` where relevant.
2. At minimum, keep each target original together with all selected manipulations derived from that target. If the experiment's leakage policy also requires source identities/recordings not to cross splits, treat each manipulated file as a relationship edge between its documented target and source originals and assign connected originals/derivatives as one transitive group.
3. Check how many connected groups result before splitting. A highly connected graph can collapse into too few groups to populate three meaningful splits; do not break such a component merely to make the split succeed. Reduce the selected method/subset only where the official metadata supports a defensible isolated subset, or choose another dataset/protocol.
4. Manually inspect the mapping, record the rule, source metadata, reviewer/date, and mapping-file SHA-256. The application validates internal IDs/hashes and split boundaries but cannot certify that this mapping reflects all real relationships.

Do not treat a shared face identity, a filename substring, or a convenient index as a source relationship without an authoritative documented mapping rule. If the intended experiment is identity-disjoint rather than original-recording-disjoint, make that a separately stated grouping policy and establish it from authorized identity metadata.

## 3. Prepared frame manifest currently emitted

`prepare_dataset.py` writes one row per successfully sampled frame in `manifest.csv`:

| Column | Type | Meaning |
|---|---|---|
| `sample_id` | String | Prepared sample identifier: video hash prefix/index plus original frame index |
| `relative_path` | POSIX-style relative string | JPEG frame path beneath the prepared output directory |
| `label` | Integer (`0` or `1`) | `0=authentic`, `1=manipulated` |
| `source_video_id` | String | Explicit source CSV identifier for the individual video |
| `source_group_id` | String | Explicit group identifier shared by related videos and derivatives |
| `source_video_sha256` | 64-character hexadecimal string | SHA-256 of the complete source video, repeated for each frame |
| `split` | Enum string | `train`, `validation`, or `test`; all videos in one source group share this split |
| `frame_index` | Integer | Zero-based decoded frame index |
| `timestamp_seconds` | Float | Timestamp of that decoded frame, in seconds |
| `preprocessing_config` | JSON-encoded string | Sampling interval and max frames per video |
| `dataset_provenance` | String | Supplied provenance text |

The output directory's `summary.json` records seed, sample/class/split counts, per-split class distribution, group assignments, split validation errors, SHA-256 identity of the prepared manifest, duplicate/conflict counts, invalid row count, split unit, and sampling settings. `invalid_samples.csv` records malformed, missing, duplicate, conflicting, or undecodable input rows. Preprocessing warnings are reported separately.

## 4. Labels and split requirements

- Use only binary labels supported by the current model mapping: authentic `0`; manipulated `1`.
- Preserve provider labels and manipulation-method metadata outside the binary column where possible. Avoid mixing methods without recording them.
- Training and validation each need both classes. Test evaluation can run on a single-class test set, but ROC-AUC and average precision will be explicitly undefined; meaningful comparison requires both classes and enough independent groups.
- Splits must be assigned at the source-group level, never at the extracted-frame level. Related originals/forgeries and repeated recording/identity groups must not cross splits.
- Keep a held-out test split untouched during preprocessing decisions, threshold selection, and model selection. Use validation for checkpoint selection; use test only for final evaluation.
- Add an external/dataset-held-out evaluation later if claiming cross-dataset robustness.

## 5. Current training/evaluation capability audit

| Requirement | Current behavior | Before a real experiment |
|---|---|---|
| Class imbalance | Configurable inverse-frequency class weights are computed from training-frame labels only and applied to training loss by default; validation uses unweighted loss. Training configuration records counts and weights. | Review frame-level weighting when clip lengths vary substantially; compare with group/video-aware sampling only on training data. Validation and test are not rebalanced. |
| Reproducible seed | Seeds Python `random`, NumPy, Torch and the train DataLoader generator; requests deterministic Torch algorithms with `warn_only=True`; `num_workers=0`. | Record all environment/hardware settings. `warn_only=True` means full bitwise determinism is not guaranteed. Verify repeatability on the selected platform. |
| Source-video/group split | Preparation assigns explicit `source_group_id` values once; every video and frame inherits that split. The validator, trainer, and evaluator reject video/group overlap. | Correctness depends on the submitted mapping being factually complete; review it against provider metadata. Near-duplicate but separately mapped files remain a limitation. |
| Checkpoint metadata | Sidecar records architecture, class map, training parameters, seed, class counts/weights, prepared-manifest SHA-256, source video/group IDs, provenance, checkpoint SHA-256, Python and package versions. | Keep an external record of accepted terms, dataset version/method, mapping provenance, hardware, and acceptance criteria. |
| Held-out evaluation | Separate command verifies manifest identity and group/video separation, then reports accuracy, precision, recall, F1, confusion matrix, ROC-AUC, and average precision at frame and video levels. Group metrics are limited to groups with one binary label. | Report frame, video, and source-group metrics separately. Video scores are the mean frame probability; mixed-label groups have no single binary truth and are excluded from binary group metrics but counted. |
| ROC-AUC and PR-AUC | ROC-AUC and average precision are calculated from manipulated-class probabilities when both test labels are present. | Treat both as undefined (`null`, with status) for a single-class test set. |
| Frame/video/group metrics | Frame metrics are reported as correlated diagnostics; video metrics aggregate each video once. Group counts and binary group metrics for single-label groups are included; mixed-label groups are counted and excluded from binary group metrics. | No uncertainty intervals are currently computed. Do not interpret frame count as independent videos or groups. |
| Missing/incompatible checkpoint | Inference loader raises explicit `ModelUnavailableError` if weights/metadata are missing, architecture/class map/hash/checkpoint do not match. | Preserve this fail-closed behavior; add specific tests for missing, corrupt, and mismatched metadata/checkpoint before deployment. |
| Pretrained weights | Trainer uses `weights=None`; no pretrained weights are downloaded. | Do not change this without separately auditing source, license, local-use and redistribution rights and storage. |

### Metric note

Frame-level metrics are diagnostic only because frames from one video are correlated. Video-level scores are the arithmetic mean of that video's manipulated-class frame probabilities, thresholded at 0.5. Group-level scores are the mean of per-video scores, but binary group metrics are computed only for groups whose videos share one label; groups containing both authentic and manipulated videos are counted and explicitly excluded because a single binary group truth would be invalid. ROC-AUC and average precision are set to `null` with an explanatory status for empty/single-class cases. No uncertainty intervals are currently computed.

## 6. Proposed first controlled experiment

### Conditional recommendation

For a **private, local, non-commercial research/education pilot only**, FaceForensics++ c23 is the most practical conditional candidate among the three compared datasets: its official repository documents access approval, source/manipulation structure, c23 compressed-video storage, and a way to request a limited video count. It is not an unconditional recommendation. Do not apply/download/use it unless the current terms fit the actual user's status and activity.

The FF++ form authorizes non-commercial research and educational use after approval, assigns substantial responsibility/indemnity to the researcher, and requires a commercial employer also to be bound if applicable. It does **not clearly grant public redistribution or establish whether a trained model, extracted frames, embeddings, screenshots, or a public portfolio/demo count as permitted outputs**. Ask the provider for written clarification before publishing or sharing any such material. A private local experiment may still have other obligations; review and accept the current form personally. If public portfolio/demo rights are essential and remain unanswered, do not use FF++ for that purpose.

Celeb-DF is not the first choice for this pipeline because its current form prohibits copying, publishing, distributing, or exploiting dataset videos or derived data; ask the authors whether local frame extraction/training and retention of checkpoints are permitted before even preprocessing. DFDC is not recommended for this zero-budget first pilot: the official access flow requires an AWS account, IAM user/access keys, and account number, while the public page reviewed does not resolve general commercial/redistribution rights or all costs. Do not assume the Kaggle competition route grants broader rights.

### Smallest practical pilot (planning proposal)

Use **100 independently mapped source groups**, one authentic target original and one selected manipulation video per group, all from **one FF++ manipulation method** and the same approved c23 quality. This is about 200 videos if every group has exactly those two members. Under a 70/15/15 split, expect approximately 70 train groups, 15 validation groups, and 15 held-out test groups. Because each group contains one authentic and one manipulated video, each split can contain both classes without splitting a pair. This is a small controlled engineering/research pilot, not a statistically powered benchmark; 15 groups in test are too few for strong performance claims or narrow confidence intervals. The current group-assignment algorithm may vary exact counts and only emits intended class balance in the validation summary; inspect the actual split assignments before any training.

If authoritative mapping produces fewer than three valid groups per split, a class-missing split, or giant connected components, stop and revisit the grouping/protocol rather than weakening the leakage rule. A lower-size smoke subset is useful for file/decode pipeline checks but should not be called a meaningful detector experiment.

After terms are approved and an explicit, reviewed source-group mapping is available:

1. Keep the official benchmark's designated test partition out of model selection. Use only a permitted training/validation portion for this pilot; define a fresh group-held-out test subset from permitted training data only if the terms and research question allow it. Never place the same official source group on both sides.
2. Sample at 1 frame/second with a fixed maximum (for example 120). Use full frames for the first baseline; do not introduce a face detector/weights without a separate license and provenance review.
3. Run preparation and validation only first. Review every invalid row, per-split class distribution, group assignment, mapping checksum, disk usage, and a manually sampled set of frames. Stop if unexpected exclusions, empty splits, group leakage, or ambiguous mappings appear.
4. If separately authorized, run a short CPU training pilot and select a checkpoint using validation loss only. Do not inspect/tune on the held-out test set until the final evaluation.
5. Report frame-, video-, and group-level results separately with group/video counts, class counts, processing failures, and calibration status. Do not claim real-world accuracy, broad generalization, or significance from this small subset.
6. Preserve manifest and mapping hashes, accepted terms/version, provenance, commands, software/hardware versions, class/method counts, split IDs, and limitations. Do not publish/share media, derived frames, model weights, or demonstrations without clear permission.

Do not label the output “real-world verified” or claim cross-dataset generalization from an FF++-only experiment.

## 7. Disk and CPU estimates (planning estimates, not measured promises)

### Disk

**Official input-size anchor:** the current FF++ README reports approximately **10 GB** for all FF++ H.264 c23 videos (and approximately 2 GB c40, 500 GB raw/quality-0, and 2 TB for the raw extracted PNG images). These figures are for the complete collections. The README's separate **22 GB c23** figure is for the DeepFakeDetection subset, not FF++ c23. A 100-group pilot is around 200 videos if it includes one original and one selected manipulation per group. A rough proportional source-video estimate is **about 0.4 GB** only if 200 videos represent 200 of roughly 5,000 full FF++ original/manipulation videos with uniform file sizes; the official collection composition and actual file sizes vary, so this is not a reliable bound. Measure approved sample files before scaling.

For sampled frames, assume:

- 200 clips,
- about 10 seconds per clip,
- one frame per second,
- JPEGs averaging 50–150 KB.

That yields about **2,000 frames / 0.1–0.3 GB**. This depends on actual duration, image dimensions, and JPEG size. Allow **at least 2–5 GB free beyond the acquired video subset** for generated frames, manifests, checkpoints/logs, temporary data, and reruns; keep a larger safety margin if downloading an uncertain subset. Verify with a small approved sample before scaling. The official README's full c23 estimate alone is about 10 GB; do not extract the full collection to PNG.

### CPU time

No CPU model, sustained throughput, or real-data benchmark is recorded for this laptop, so an exact duration cannot be responsibly promised. For the 100-group proposal, assuming 200 videos, 10 seconds/video, one frame/second, and a 70% training split, there are about 1,400 training frames. At 5 epochs this is about 7,000 frame presentations. At an **illustrative, unmeasured** CPU throughput of 5–20 frames/second, model-step time would be about **6–24 minutes**, plus data loading and validation. Real duration may be substantially higher; benchmark after permission on a tiny approved subset. Estimate using:

```text
seconds ≈ (training frames × epochs) / measured training frames per second
```

For example, 10,000 training frames across 5 epochs is 50,000 frame presentations. At a hypothetical 5–20 frames/second on CPU, that is approximately **0.7–2.8 hours** of model steps, plus data loading/validation; slower laptops or large frame sizes may take longer. Both examples are planning assumptions, not measurements of this machine. The synthetic training smoke test does not establish real-data throughput.

CPU and storage will be the main constraints, not GPU compatibility. Use 224x224 input, small batches (e.g. 8–16), `num_workers=0` on Windows, and a capped sample. This does not justify full-dataset training until a pilot confirms time and disk usage.

## 8. Acquisition and validation checklist

Complete and retain this checklist **before preprocessing**:

- [ ] Obtain the data only from the official source; submit required access request and wait for approval. Retain the approved terms/access communication privately.
- [ ] Record dataset name/version, quality/compression, acquisition date, official URL, approved subset/method, and official citation in a local `README-terms.txt` or equivalent.
- [ ] Confirm intended use in the accepted terms: private/local research or education, employment/affiliation conditions, retention, derivative data, trained weights, publications, presentations, portfolio/demo, and redistribution. Seek written clarification for any unstated output rights. Do not assume a model is exempt from derived-data restrictions.
- [ ] Maintain the official label source and a selected-file inventory; verify authentic/manipulated labels against provider metadata, not folder names alone.
- [ ] Build the explicit `source_video_id` / `source_group_id` mapping from authoritative dataset documentation/metadata as described above; independently review the selected original-to-manipulated links and save the mapping checksum and rule.
- [ ] Check video file size, nonzero length, SHA-256, container/decode validity, duration, and sample count. Preserve all failures in the invalid report; do not silently relabel or replace samples.
- [ ] Confirm group-level train/validation/test separation and class distributions using `summary.json` and the validator output. Resolve warnings before training; do not split groups to achieve balance.
- [ ] Check free space on the actual destination drive against downloaded video size + generated JPEG estimate + 2–5 GB working margin. Do not use cloud storage/services that could incur charges.
- [ ] Keep source, prepared frames, mapping files, checkpoints, and accepted terms outside Git and private. Use a dedicated local dataset directory and restrict access.
- [ ] After review, remove only named temporary/download/extraction directories that are no longer needed and only if terms permit deletion; retain provenance, checksums, and required records. Do not delete the only copy of accepted terms/audit data.

## 9. PowerShell environment and disk checks

Run from the repository root. These commands inspect local state only; they do not install packages, download files, or train:

```powershell
Get-PSDrive -Name C | Select-Object Name, @{Name='FreeGB';Expression={[math]::Round($_.Free / 1GB, 2)}}
Get-CimInstance Win32_Processor | Select-Object Name, NumberOfCores, NumberOfLogicalProcessors
.\.venv\Scripts\python.exe --version
.\.venv\Scripts\python.exe -m pip show torch torchvision opencv-python numpy scikit-learn Pillow
.\.venv\Scripts\python.exe -c "import sys, torch, torchvision; print('Python:', sys.version); print('Torch:', torch.__version__); print('Torchvision:', torchvision.__version__); x=torch.tensor([1.0,2.0], device='cpu'); print('CPU tensor:', (x*2).tolist()); from torchvision.models import mobilenet_v3_small; m=mobilenet_v3_small(weights=None, num_classes=2).eval(); print('CPU forward shape:', tuple(m(torch.zeros(1,3,224,224)).shape))"
```

If the virtual environment path differs, activate the intended Python 3.11 environment first and use `python` for the same commands. A successful CPU forward pass verifies local software loading only; it is not evidence of a trained detector.

## 10. Exact preparation and validation commands

After approval, place the selected local c23 video subset and the manually reviewed `sources.csv` under `C:\datasets\ffpp-c23-pilot`. The CSV must contain `path,label,source_video_id,source_group_id,dataset_provenance`; paths are relative to the dataset root. IDs below are examples only—populate them from the official selected-file mapping, not by guessing. Run these commands from the repository root:

```powershell
$DatasetRoot = 'C:\datasets\ffpp-c23-pilot'
$PreparedRoot = Join-Path (Get-Location) 'data\prepared-ffpp-c23-pilot'
$SourceManifest = Join-Path $DatasetRoot 'sources.csv'
$Python = '.\.venv\Scripts\python.exe'

Get-FileHash $SourceManifest -Algorithm SHA256
& $Python backend\scripts\prepare_dataset.py --manifest $SourceManifest --dataset-root $DatasetRoot --output $PreparedRoot --seed 42 --interval-seconds 1 --max-frames-per-video 120 --provenance "FaceForensics++ c23; approval date YYYY-MM-DD; applicable accepted terms; one manipulation method"
if ($LASTEXITCODE -ne 0) { throw 'Dataset preparation failed; inspect the reported error before continuing.' }

& $Python backend\scripts\validate_dataset.py --manifest (Join-Path $PreparedRoot 'manifest.csv') --dataset-root $PreparedRoot --output (Join-Path $PreparedRoot 'validation.json')
if ($LASTEXITCODE -ne 0) { throw 'Dataset validation failed; do not train.' }
```

Review `summary.json`, `invalid_samples.csv`, `validation.json`, class counts, split assignments, and mapping before considering training. The validator returns warnings when a split lacks a class; training requires both classes in train and validation. An empty/invalid split or unresolved group mapping is a hard stop. The commands above only prepare and validate; they do not train.

## 11. External blockers and next action

1. Manually decide whether the experiment is strictly private/local non-commercial research/education or includes public portfolio/demo outputs; the answer determines whether FF++ can even be considered.
2. Read and accept the current provider terms yourself and obtain written clarification on model weights, extracted frames, derived data, and public demonstration if those outputs are intended. If the terms do not explicitly cover the activity, stop.
3. Obtain official access approval and a permitted subset, then construct and manually review the source-group mapping from authoritative metadata. The coding agent can inspect the resulting local manifest/mapping, check split integrity and invalid media, and help fix code/tests without accessing restricted downloads unless you explicitly provide authorized local paths.
4. Check local disk/CPU/PyTorch state with the commands above. Run only the preparation and validation commands first. Do not train until all provenance, license, group, file, and split checks pass and you explicitly authorize training.
5. If FF++ terms do not fit, do not substitute Celeb-DF or DFDC without separately resolving their restrictions/access and possible costs. No compatible dataset is established for public redistribution or commercial use among these three by this review.

No dataset or model download, and no training, is required to complete the current planning work.

## Official access and terms reviewed

- [FF++ official dataset README and access instructions](https://github.com/ondyari/FaceForensics/blob/master/dataset/README.md) and [FF++ access form/terms](https://docs.google.com/forms/d/e/1FAIpQLSdRRR3L5zAv6tQ_CKxmK4W96tAab_pfBu2EKAgQbeDVhmXagg/viewform).
- [Celeb-DF official repository](https://github.com/yuezunli/celeb-deepfakeforensics) and [current terms/access form](https://forms.gle/2jYBby6y1FBU3u6q9).
- [Meta DFDC official dataset page/access instructions](https://ai.meta.com/datasets/dfdc/) and [Kaggle DFDC competition rules page](https://www.kaggle.com/c/deepfake-detection-challenge/rules). Kaggle's complete current terms could not be verified anonymously; applicants must inspect them after login.
