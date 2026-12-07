# Architecture

## Runtime components

The React frontend calls the versioned `/api/v1` FastAPI API. Authentication returns a JWT. Uploads are written to private local storage and an `analyses` row plus unique `jobs` row are committed together.

The worker claims a queued job atomically, renews a lease with heartbeats, and updates only with matching worker owner and claim generation. Expired jobs return to a retryable queue state or fail at the attempt limit.

Media validation reads the container signature and decodable metadata. Preprocessing samples frames and invokes YuNet to produce face crops. MobileNetV3-Small runs on CPU and aggregates crop scores.

## Storage boundaries

- SQLAlchemy database: application state.
- Private storage directory: temporary and user media.
- Artifact directory: inference checkpoint and YuNet model.

PostgreSQL and an object-storage abstraction are required for durable distributed production.
