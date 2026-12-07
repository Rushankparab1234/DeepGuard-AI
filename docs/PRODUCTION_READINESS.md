# Production Readiness

## Implemented and locally tested

- Authentication and user ownership.
- Media validation and upload limits.
- Atomic job fencing primitives.
- Lease recovery and retry behavior.
- Model cache and CPU readiness.
- Frontend build and backend test baseline.
- Local API health, registration, login, profile, and multipart upload smoke checks.

## Not yet verified

- Docker build/run.
- PostgreSQL migration and distributed worker behavior.
- External object storage.
- Public deployment.
- Independent security review.
- Edge authentication/upload rate limiting.

No public provider should be selected or deployed without explicit approval and actual free-tier verification.
