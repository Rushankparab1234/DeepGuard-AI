# Public source release checklist

This project may be published as source code, but publication must not expose private or restricted data. No real dataset or trained detector is included. This checklist does not grant legal permission or replace review of dataset/provider terms.

## Before creating a public repository

- [ ] Choose and add a license for this project's source code. There is currently no top-level `LICENSE` file; public visibility alone does not grant reuse rights. Review each third-party component and asset separately.
- [ ] Read the dataset/model cards and provenance documents. Confirm that no restricted source videos, extracted frames, face crops, private manifests, local paths, or access records are staged.
- [ ] Verify rights for any checkpoint, model weight, derived image, embedding, evaluation report, screenshot, or demonstration before sharing it. A non-commercial research permission does not automatically grant redistribution or public-demo rights.
- [ ] Check `.env` files, API keys, passwords, signing keys, tokens, private keys, database files, logs, and local uploads. Keep `.env.example` only when it contains placeholders and no usable credential.
- [ ] Inspect generated artifacts, dataset and training outputs, temporary files, and personal information. `.gitignore` is a safeguard, not a content or license review.
- [ ] Review all files and directories selected for the initial commit, including hidden files. Confirm the Git history is new/clean and contains no earlier secrets or private data.
- [ ] Run backend tests and the frontend production build. Confirm documentation does not imply real-world performance or production readiness.
- [ ] Keep local dataset, manifest, mapping, accepted terms, checkpoints, logs, and private uploads out of the public repository unless the rights and data-protection review explicitly permits publication.

## Git safety

The current workspace may not have Git initialized. Check before acting:

```powershell
git -C C:\AI-Projects\DeepGuard-AI rev-parse --show-toplevel
```

If Git is not initialized, inspect the complete workspace and `.gitignore` first. Only if you choose to create a **local** repository, run:

```powershell
Set-Location C:\AI-Projects\DeepGuard-AI
git init
git status --short --ignored
git add --dry-run .
```

Review the dry-run listing carefully. Do not stage broadly if anything private or unexplained appears; use explicit paths for reviewed source files instead. Before any commit, review `git diff --cached --stat` and `git diff --cached --name-only`, then inspect sensitive/configuration files individually. This checklist does not authorize creating a GitHub repository, changing visibility, committing, or pushing.

### Ignore rules do not clean existing history

An ignore rule prevents some untracked files from being added; it does not untrack a file already committed and does not erase it from prior commits. If private data or a credential was ever committed:

1. Do not publish or push the repository.
2. Revoke/rotate exposed credentials immediately.
3. Keep the local data intact unless its owner authorizes deletion.
4. Ask the repository/data owner to approve a history-removal and incident-response plan. Removing a file in a later commit is not sufficient to remove it from Git history.

## Current safeguards and limitations

The root `.gitignore` excludes local environment files while re-including `.env.example` templates, common video and generated-frame paths, dataset manifests/reports, databases, logs, model weights/checkpoints, Python caches, and frontend build/dependency output. These rules should be checked with `git check-ignore -v <path>` after Git initialization.

This workspace was inspected before initialization and had no `.git` directory. Consequently, there is no tracked-file list or commit history to audit until a local repository is initialized. Existing local media/database files are not removed by this checklist and must be rechecked before staging.
