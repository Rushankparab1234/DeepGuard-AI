# Security

## Threat model

DeepGuard processes sensitive user-uploaded media and uses model scores that can affect human decisions. Primary threats are unauthorized account access, cross-user media/report access, malicious containers, storage path traversal, resource exhaustion, stale worker writes, secret exposure, and Docker/runtime compromise.

## Controls

- PBKDF2-SHA256 password hashing.
- Short-lived JWT bearer authentication.
- User-scoped SQL queries for analyses and reports.
- Filename sanitization and server-generated upload names.
- Extension/signature/container and OpenCV metadata validation.
- Upload size, duration, frame count, and processing time limits.
- Artifacts and uploads kept outside application/model source directories.
- Fenced worker updates using owner and claim generation.
- Security headers for MIME sniffing, framing, and referrer policy.
- Secrets loaded exclusively from environment variables.

## Secrets

Set `DEEPGUARD_SECRET_KEY` to at least 32 random characters in every environment. Never commit `.env` files or credentials. Rotate JWT signing secrets when a compromise is suspected; existing bearer tokens become invalid after rotation.

## Upload limitations

The detector is not a forensic authority and must not be presented as one. Upload processing uses best-effort container validation and resource limits. Antivirus, provenance verification, trusted transcoding, and malware sandboxing require additional infrastructure and are not currently included.

## Production checklist

- Use PostgreSQL, TLS, and managed backups.
- Set strict CORS origins.
- Run one or more dedicated workers with stable unique identities.
- Use a private object store or a documented ephemeral temporary store.
- Put authentication and upload endpoints behind rate limiting.
- Use a non-root container and read-only application filesystem where possible.
- Run dependency and container vulnerability scans.
- Never expose database, storage, or signing credentials in logs or images.
