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

- `DEEPGUARD_ENVIRONMENT=production`
- `DEEPGUARD_SECRET_KEY`
- `DEEPGUARD_DATABASE_URL`
- `DEEPGUARD_CORS_ORIGINS`
- `DEEPGUARD_ENABLE_API_DOCS=false`
- `DEEPGUARD_STORAGE_DIR`
- `DEEPGUARD_ARTIFACT_DIR`
- `DEEPGUARD_JOB_LEASE_SECONDS`
- `DEEPGUARD_MAX_JOB_ATTEMPTS`
- `DEEPGUARD_MAX_UPLOAD_MB`
- `DEEPGUARD_MAX_VIDEO_PIXELS`
- `DEEPGUARD_MAX_VIDEO_DURATION_SECONDS`
- `DEEPGUARD_AUTH_RATE_LIMIT_PER_MINUTE`
- `DEEPGUARD_UPLOAD_RATE_LIMIT_PER_HOUR`
- `DEEPGUARD_UPLOAD_RETENTION_DAYS`

The PostgreSQL URL should use SQLAlchemy syntax, for example `postgresql+psycopg://user:password@host:5432/deepguard`.
Production startup rejects placeholder signing keys, wildcard/non-HTTPS CORS origins, and missing explicit CORS configuration. Leave `DEEPGUARD_UPLOAD_RETENTION_DAYS=0` to disable media expiration; a positive value removes only original uploads for terminal jobs older than the configured period and keeps their analysis records/reports.

The built-in rate limiter is process-local and is intended as a baseline for a single API process. For multiple API replicas/workers, place a shared rate limiter at the trusted ingress. Do not rely on arbitrary client-supplied forwarding headers for client identity. Configure the ingress to cap the complete multipart request body as well: the application enforces the configured file limit while saving uploads, but multipart parsing may spool request data before that handler runs, especially when clients omit `Content-Length`.

Terminate TLS at a trusted reverse proxy or hosting load balancer, expose HTTPS to users, and set the production frontend API URL to HTTPS. The Compose HTTP port and `.env.example` localhost origins are for local development only. Browser bearer tokens remain JavaScript-readable; deploy a restrictive frontend CSP and prevent untrusted scripts from running on the frontend origin.

## Local Docker

```powershell
$env:DEEPGUARD_SECRET_KEY = "<32-or-more-random-characters>"
docker compose up --build
```

The backend listens on port 8000. `/api/v1/health` is liveness and `/api/v1/ready` is readiness. Local Compose uses development defaults; do not expose this HTTP configuration publicly.

## Zero-cost limitation

CPU PyTorch inference has substantial RAM and CPU requirements. Provider sleep, limited disk, ephemeral storage, database limits, and build size make a public ₹0 deployment unreliable without approval of a specific provider. No public deployment should be created until a provider and persistent database/storage limits are confirmed.
