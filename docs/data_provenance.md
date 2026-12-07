# Data provenance and acquisition record

## Current repository

No real-world dataset has been downloaded, processed, or used for training. Automated tests generate tiny synthetic videos locally; these are pipeline fixtures only and do not represent authentic or manipulated real-world media.

## Before using a local dataset

For each dataset, maintain a local record containing:

- Dataset name, official source URL, version, and acquisition date.
- License identifier and a link or archived copy of its terms.
- Access agreement and use restrictions (research, commercial, redistribution, or derivative works).
- Attribution requirements and whether redistribution is permitted.
- Whether identity, biometric, personal, or sensitive information is present.
- Where local source files came from and who supplied the labels.
- Any transformations used, manifest checksum, and preparation command.

Never infer permission from a hosting platform or from the license of a preprocessing library. Obtain data from the official source, accept required terms yourself, and do not commit restricted media or credentials to this repository.

The prepared `summary.json` records deterministic source-group split assignments, class counts, validation issues, and manifest checksum. Its `manifest.csv` records the source video hash, individual `source_video_id`, explicit shared `source_group_id`, label, split, sampled frame index/timestamp, preprocessing configuration, and provenance supplied to the preparation command. The code checks that IDs do not cross splits but cannot determine whether a user-supplied group mapping captures every real source relationship; review and retain the mapping evidence.
