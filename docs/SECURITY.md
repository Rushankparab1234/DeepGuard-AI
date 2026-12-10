# Security

## Threat model

DeepGuard processes sensitive user-uploaded media and uses model scores that can affect human decisions. Primary threats are unauthorized account access, cross-user media/report access, malicious containers, storage path traversal, resource exhaustion, stale worker writes, secret exposure, and Docker/runtime compromise.

## Controls

- PBKDF2-SHA256 password hashing.
- Short-lived JWT bearer authentication.
- Required JWT expiration and subject claims; signature verification uses the configured allowlisted HMAC algorithm.
- Generic authentication failures and non-enumerating registration acknowledgements.
- User-scoped SQL queries for analyses and reports.
- Filename sanitization and server-generated upload names.
- Extension/signature/container and OpenCV metadata validation.
- Upload size, duration, frame count, and processing time limits.
- Private file creation permissions on POSIX storage.
- Configurable process-local rate limits for authentication and uploads.
- Optional upload expiration for terminal jobs; disabled unless explicitly configured.
- Artifacts and uploads kept outside application/model source directories.
- Fenced worker updates using owner and claim generation.
- Security headers for MIME sniffing, framing, and referrer policy.
- Secrets loaded exclusively from environment variables.
- API documentation disabled by default in production and production CORS restricted to explicit HTTPS origins.

## Secrets

Set `DEEPGUARD_ENVIRONMENT=production` and use a high-entropy `DEEPGUARD_SECRET_KEY` of at least 32 characters. Production startup rejects common placeholders and weak repeated values. Never commit `.env` files or credentials. Rotate JWT signing secrets when a compromise is suspected; existing bearer tokens become invalid after rotation.

## Upload limitations

The detector is not a forensic authority and must not be presented as one. Upload processing uses best-effort container validation and resource limits. Antivirus, provenance verification, trusted transcoding, and malware sandboxing require additional infrastructure and are not currently included.

## Production checklist

- Use PostgreSQL, TLS, and managed backups.
- Set explicit HTTPS-only CORS origins and disable API docs unless required.
- Terminate TLS at a trusted ingress and use a shared rate limiter when running multiple API processes.
- Run one or more dedicated workers with stable unique identities.
- Use a private object store or a documented ephemeral temporary store.
- Set and periodically review `DEEPGUARD_UPLOAD_RETENTION_DAYS`; zero disables automatic upload expiration. Only terminal-job source videos are removed; analysis records and reports are retained.
- Protect the frontend origin with a restrictive CSP. The current bearer-token API stores tokens in browser local storage, so a same-origin script injection could expose a token.
- Use a non-root container and read-only application filesystem where possible.
- Run dependency and container vulnerability scans.
- Never expose database, storage, or signing credentials in logs or images.

The built-in rate limiter stores counters in process memory and does not coordinate across replicas. Use a shared gateway/limiter for multi-process production deployments. This code does not configure TLS termination, a frontend CSP, malware scanning, or isolated media decoding.
