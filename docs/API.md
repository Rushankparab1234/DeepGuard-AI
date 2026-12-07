# API

Base path: `/api/v1`

## System

- `GET /health` - process liveness.
- `GET /ready` - database and model readiness; returns 503 when unavailable.

## Authentication

- `POST /auth/register`
- `POST /auth/login`
- `GET /auth/users/me`

All analysis routes require `Authorization: Bearer <access_token>`.

## Analyses

- `POST /analyses` - multipart upload with `title` and `file`.
- `GET /analyses?page=1&page_size=20`
- `GET /analyses/{id}`
- `GET /analyses/{id}/report`
- `DELETE /analyses/{id}`

Terminal reports include experimental model metadata and limitations. Processing responses may return 202 for reports that are not ready.
