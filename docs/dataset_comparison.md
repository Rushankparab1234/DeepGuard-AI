# Real Deepfake Dataset Comparison

**Research checked:** 27 October 2026. This is a practical project note, not legal advice. Access and terms can change; review the terms shown to you at the time of application and retain the accepted version. Publicly visible files or a successful download do not by themselves grant reuse rights.

## Summary

| Dataset | Official source and access | Verified terms and restrictions | Size and laptop fit |
|---|---|---|---|
| FaceForensics++ (FF++) | [Official project/repository](https://github.com/ondyari/FaceForensics), [dataset instructions](https://github.com/ondyari/FaceForensics/blob/master/dataset/README.md), and [access form / terms](https://docs.google.com/forms/d/e/1FAIpQLSdRRR3L5zAv6tQ_CKxmK4W96tAab_pfBu2EKAgQbeDVhmXagg/viewform). Submit the form and wait for approval and the private download-script link. | The current form requires **non-commercial research and educational use only**. It places responsibility and indemnity obligations on the researcher; if employed by a commercial entity, the employer must also be bound. It allows research associates/colleagues access only if they agree to the terms, reserves access termination, and requests citations. This is not a commercial-use license. The form does not clearly grant general public redistribution of videos, extracted frames, trained weights, or other derived artifacts; keep them private unless the provider clarifies in writing that the intended sharing is allowed. | The official README reports about **10 GB** for all FF++ H.264 c23 videos, **2 GB** for c40, about **500 GB** for raw/quality-0 videos, and about **2 TB** for extracted PNGs. The 10 GB figure is for the full c23 video collection, not a recommended minimum. A small c23 subset is the most manageable candidate for a CPU laptop. The separate **22 GB c23** figure in that README refers to DeepFakeDetection manipulated videos, not FF++ c23. |
| Celeb-DF v2 | [Official dataset repository](https://github.com/yuezunli/celeb-deepfakeforensics) and its [access form/terms](https://forms.gle/2jYBby6y1FBU3u6q9). An academic email is requested; the download link is provided after acceptance. | The form says **non-commercial research only**. It prohibits reproducing, copying, selling, trading, reselling, or exploiting any video **or derived data**, and prohibits copying, publishing, or distributing any portion of the dataset or derived data. It requires citation and reserves access termination. Its original videos were collected from the Internet and are not owned by the authors/institutions. Commercial use is not permitted by the stated terms. | The repository describes 590 Celeb-real videos, 300 YouTube-real videos, and 5,639 synthesized videos, but does not publish a reliable total storage requirement. The relatively modest count does not establish a small download size. A selected subset may fit a laptop, but measure actual files before planning. |
| DFDC (preview/full) | [Meta's official DFDC page](https://ai.meta.com/datasets/dfdc/) describes the 5,000-video preview and 124,000-video full dataset. It directs applicants through an AWS access flow; the page says each user must have an AWS account, IAM user/access keys, and AWS account number. The related [Kaggle competition](https://www.kaggle.com/c/deepfake-detection-challenge) is a separate access/terms route and may require Kaggle login and agreement to competition terms. | The Meta access page and associated [full dataset paper](https://arxiv.org/abs/2006.07397) establish access steps and that recorded subjects agreed to use/manipulation of their likenesses. They do **not**, in the publicly readable access instructions checked here, establish a clear general-purpose commercial license or redistribution grant. Kaggle competition rules govern the competition; do not assume they grant broader reuse. Confirm the current download agreement and storage/transfer costs before access. | Full DFDC has 124,000 videos according to Meta. A reliable total storage figure was not published on the official page retrieved for this review. Treat the full dataset as unsuitable for the current laptop/zero-budget experiment without confirming storage and measuring a small authorized sample. The 5,000-video preview is smaller but still nontrivial. |

## Source notes and limits of verification

### FaceForensics++

The official [dataset README](https://github.com/ondyari/FaceForensics/blob/master/dataset/README.md) reports 1,000 original sequences and manipulations from Deepfakes, Face2Face, FaceSwap, and NeuralTextures. It explains that manipulated files are named `<target sequence>_<source sequence>`, and originals use sequence indices with a `conversion_dict.json` mapping to YouTube IDs. It also recommends downloading compressed videos and extracting frames locally rather than downloading the extracted PNG corpus. The README documents a `--num_videos` option for requesting a limited number; it does not guarantee a particular disk size or a complete balanced original/manipulation group for a given count, so inspect the approved download script's behavior and inventory the result.

The repository's software [LICENSE](https://github.com/ondyari/FaceForensics/blob/master/LICENSE) is MIT, but that license is for code. It does **not** override the separate database terms in the access form or grant rights to the media.

### Celeb-DF

The official [repository README](https://github.com/yuezunli/celeb-deepfakeforensics) gives the v2 directory convention:

```text
Celeb-DF/
  Celeb-real/                  # 590 original celebrity videos
  YouTube-real/                # 300 additional real videos
  Celeb-synthesis/             # 5,639 synthesized videos
  List_of_testing_videos.txt   # official test video list
```

The access form is the source of the non-commercial and no-redistribution terms summarized above. The paper's availability or an accessible repository is not a substitute for accepting the data terms.

### DFDC

Meta's [official dataset page](https://ai.meta.com/datasets/dfdc/) gives the version counts and access prerequisites. Its associated papers describe the data contents, not a replacement license. The Kaggle data and rules pages did not expose a complete, unauthenticated license text in this review. Therefore, the license scope, commercial rights, public redistribution, and AWS-related charges remain unresolved until the actual applicant reviews the current accepted terms and access instructions.

## Recommendation for the first experiment

**Conditional recommendation: FaceForensics++ c23, restricted to a small authorized subset and one manipulation method, only for private/local non-commercial research or education that fits the accepted agreement.** This does not establish permission for public portfolio demonstrations, publishing/sharing trained weights, extracted frames, or other derived material.

Why: its official README provides the clearest published storage figure among these three (10 GB for the full c23 video set), names the manipulation methods, documents the target/source filename convention, and documents a limited-video-count option in the private download tooling. This is the best fit for a manageable CPU experiment **only if** the requester obtains access and is eligible for the non-commercial research/educational terms. Do not select it for commercial use or redistribute media/frames/weights/derived data without written permission.

Before any download:

1. Read and accept the current official terms yourself; request written clarification if portfolio publication, saved model weights, extracted frames, or employer affiliation are not clearly covered.
2. Obtain approval and access; do not bypass the form or share the private download script.
3. Use a small c23 subset from a single manipulation method and its corresponding originals. Record source-to-target relationships from the official filenames/mapping.
4. Do not use the official benchmark test set for training or validation. Reserve independent source groups for test evaluation.
5. Keep media, extracted frames, and artifacts local and out of Git.

If the terms do not cover the intended portfolio/research activity, **do not use FF++**. None of the three should be treated as commercially reusable from the information verified here. Celeb-DF is also explicitly restrictive about derived data; DFDC requires access prerequisites and still needs license clarification.

## Local convention used by DeepGuard

The preparation command accepts a source-video CSV and emits sampled frame rows. The exact columns, types, and split semantics are specified in [real_training_plan.md](./real_training_plan.md). Every source row now requires an explicit `source_video_id` and `source_group_id`; related originals and manipulations inherit one deterministic group split. Filename-based relationships are not inferred. The implementation can verify mapping consistency and prevent observed split leakage, but the user must establish that the submitted group mapping is factually complete.

## References

- FaceForensics++ official repository and access instructions: https://github.com/ondyari/FaceForensics
- FaceForensics++ dataset README (structure and sizes): https://github.com/ondyari/FaceForensics/blob/master/dataset/README.md
- FaceForensics database access terms: https://docs.google.com/forms/d/e/1FAIpQLSdRRR3L5zAv6tQ_CKxmK4W96tAab_pfBu2EKAgQbeDVhmXagg/viewform
- Celeb-DF official repository: https://github.com/yuezunli/celeb-deepfakeforensics
- Celeb-DF terms and access form: https://forms.gle/2jYBby6y1FBU3u6q9
- DFDC Meta access page: https://ai.meta.com/datasets/dfdc/
- DFDC full dataset paper: https://arxiv.org/abs/2006.07397
- DFDC preview paper: https://arxiv.org/abs/1910.08854
- Kaggle DFDC competition: https://www.kaggle.com/c/deepfake-detection-challenge
