# Project Completion Audit

## Architecture

- React 18 and TypeScript/Vite frontend.
- FastAPI v1 API with modular auth, analysis, and system routers.
- SQLAlchemy models for users, analyses, and jobs; SQLite for local development.
- Background worker running inside the API process.
- OpenCV media validation and frame preprocessing.
- YuNet ONNX face detection and a MobileNetV3-Small PyTorch checkpoint.
- Local private filesystem storage for uploaded videos.

## Working baseline

- User registration, login, JWT authentication, profile retrieval.
- User-owned analysis history and report access.
- Upload validation, signed-container detection, queued jobs, status updates.
- Frame extraction, face crops, model inference, and report aggregation.
- Terminal-state deletion and health/readiness endpoints.
- 114 passing backend tests and a passing frontend production build.

## Implemented in this completion pass

- Fenced job claims with worker ownership and claim generations.
- Lease expiration recovery and retry scheduling.
- Thread-safe, process-local model caching.
- FastAPI lifespan shutdown handling for the background worker.
- Pydantic v2 configuration migration.
- Security headers and PostgreSQL driver support.
- Frontend report polling for processing jobs.

## Remaining considerations

- SQLite is suitable for local development and a single API process only.
- PostgreSQL plus a persistent worker model is required for distributed production processing.
- Local filesystem storage does not survive ephemeral restarts and is not a shared object store.
- Authentication uses bearer JWTs with no refresh token; keep the access lifetime short and rotate secrets.
- The model is experimental and uncalibrated; scores are not forensic evidence.

## Security weaknesses to monitor

- Add edge/proxy rate limiting for authentication and upload endpoints.
- Protect all cloud storage and database secrets outside source control.
- Validate and continuously scan dependencies.
- Run PostgreSQL migrations before worker startup in production.

## Deployment blockers

- PostgreSQL DSN and persistent secret.
- Persistent object storage or explicit single-instance temporary storage.
- A host with enough RAM/CPU for PyTorch and OpenCV.
- Artifact licenses and distribution verification.
