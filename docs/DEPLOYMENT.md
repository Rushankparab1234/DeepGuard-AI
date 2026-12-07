# Deployment

## Recommended architecture

The current application is ready for local Docker use. For production, use:

1. Static frontend hosting.
2. FastAPI API service.
3. PostgreSQL database.
4. Private object storage or a clearly documented ephemeral upload implementation.
5. Dedicated or co-located background worker replicas.

SQLite must not be used on ephemeral cloud storage or with distributed workers.

## Environment

Set these values in the hosting platform:

- `DEEPGUARD_SECRET_KEY`
- `DEEPGUARD_DATABASE_URL`
- `DEEPGUARD_CORS_ORIGINS`
- `DEEPGUARD_STORAGE_DIR`
- `DEEPGUARD_ARTIFACT_DIR`
- `DEEPGUARD_JOB_LEASE_SECONDS`
- `DEEPGUARD_MAX_JOB_ATTEMPTS`
- `DEEPGUARD_MAX_UPLOAD_MB`
- `DEEPGUARD_MAX_VIDEO_DURATION_SECONDS`

The PostgreSQL URL should use SQLAlchemy syntax, for example `postgresql+psycopg://user:password@host:5432/deepguard`.

## Local Docker

```powershell
$env:DEEPGUARD_SECRET_KEY = "<32-or-more-random-characters>"
docker compose up --build
```

The backend listens on port 8000. `/api/v1/health` is liveness and `/api/v1/ready` is readiness.

## Zero-cost limitation

CPU PyTorch inference has substantial RAM and CPU requirements. Provider sleep, limited disk, ephemeral storage, database limits, and build size make a public ₹0 deployment unreliable without approval of a specific provider. No public deployment should be created until a provider and persistent database/storage limits are confirmed.
