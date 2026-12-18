# Deployment

Gleipnir runs as two Cloud Run services in `us-east1`, deployed by GitHub Actions on every push to `main`.

| Service | Image | Domain |
|---------|-------|--------|
| `options-desk-backend` | `deployment/docker/backend/Dockerfile` | [api.yunianpan.com](https://api.yunianpan.com/health) |
| `options-desk-frontend` | `deployment/docker/frontend/Dockerfile` | [app.yunianpan.com](https://app.yunianpan.com) |

The service names predate the rename to Gleipnir and are kept so the domain mappings stay intact.

## How a deploy happens

1. A push to `main` that touches the backend (`backend/`, `src/`, `pyproject.toml`, `uv.lock`, its Dockerfile or Cloud Build config) runs `.github/workflows/deploy-backend.yml`; frontend changes run `deploy-frontend.yml`.
2. The workflow authenticates with the `GCP_SA_KEY` secret (a service-account key) and submits `deployment/cloudbuild/<service>.yaml` to Cloud Build.
3. Cloud Build builds and pushes the image tagged with the commit SHA, then deploys it to Cloud Run.

Both workflows can also be started by hand from the Actions tab (`workflow_dispatch`).
CI (`backend-ci.yml`, `frontend-ci.yml`) runs lint and tests on pushes and pull requests and fails the build on any error.

Repository secrets: `GCP_PROJECT_ID` and `GCP_SA_KEY`.

## The backend image

Dependencies are installed exactly from `uv.lock`, so mjollnir is the commit pinned there; moving that pin redeploys the backend.
Only the `web` extra is installed (the API does not use torch).
The API's programs (the Hedging Lab's simulations, the chain fits, the Bayesian fits) take about two minutes to compile on Cloud Run.
Production compiles each one once and keeps it in JAX's persistent compilation cache, in the Cloud Storage bucket `<project>-jax-cache` (`backend/core/compile_cache.py`).
An instance downloads the bucket's programs to local disk when it starts, loads each program on its first use (`WARM_UP=off`), and uploads the programs it compiled when Cloud Run stops it.
Cloud Run allows 10 seconds for that, so the transfers run in parallel through the Cloud Storage client, and an upload never replaces a program another instance saved first.
XLA compiles for the CPU it runs on, and Cloud Run's hosts differ, so production caps the compiled code at AVX2 (`XLA_FLAGS` in `backend.env`), which every host has.
All hosts then share one folder per JAX version; the cap made no measurable difference to the lab's run times.
Without the cap each CPU type gets its own folder.
A bucket that cannot be read or written costs compiles, never a failed startup.
After a deploy that changes a program, the first request that needs it compiles it, once.

Cloud Run settings (`deployment/cloudbuild/backend.yaml`): 4 GiB memory, 2 CPUs with startup CPU boost, 300 s request timeout, port 8080, the gen2 execution environment, and no minimum instance.
The build adds `JAX_CACHE_DIR=gs://<project>-jax-cache` to `backend.env`, because this public repo keeps the project ID out of its files.
The service scales to zero, so it costs nothing while idle; a visitor after an idle spell waits for a cold start.
One instance kept warm (`--min-instances 1`) avoids that wait but costs about $39 a month at 2 CPUs and 4 GiB, billed at Cloud Run's idle rate.

The bucket is created once, before the first deploy that uses it:

```bash
gcloud storage buckets create "gs://$PROJECT_ID-jax-cache" --project="$PROJECT_ID" \
  --location=us-east1 --uniform-bucket-level-access --public-access-prevention \
  --soft-delete-duration=0
```

The service runs as the Compute Engine default service account, whose Editor role covers the bucket.

## Configuration

Backend settings are environment variables read by `backend/core/config.py`; production values live in `deployment/env/backend.env`.

| Variable | Meaning |
|----------|---------|
| `BACKEND_CORS_ORIGINS` | JSON list of allowed browser origins, e.g. `["https://app.yunianpan.com"]` |
| `DEFAULT_RISK_FREE_RATE` | Default rate for endpoints that take one |
| `WARM_UP` | When the compiled programs (lab simulations, Heston chain fit) compile: `startup` (default, before the port opens), `background` (in a thread; `make dev` uses it) or `off` (on first use; production, with the cache) |
| `JAX_CACHE_DIR` | Where compiled programs persist across restarts: a Cloud Storage bucket (`gs://bucket`; production, set by the build) or a directory. Empty (default): no persistent cache |
| `XLA_FLAGS` | XLA's options; production caps compiled CPU code at AVX2 (`--xla_cpu_max_isa=AVX2`) so every Cloud Run host shares the compile cache |
| `MJOLLNIR_JAX_BACKEND` | JAX device: `cpu` (default) or `cuda` |

The frontend reads `REACT_APP_API_URL` at build time from `frontend/.env.production`.

## Manual deploy

```bash
gcloud config set project "$PROJECT_ID"
gcloud builds submit --config=deployment/cloudbuild/backend.yaml \
  --substitutions=COMMIT_SHA="$(git rev-parse HEAD)" .
gcloud builds submit --config=deployment/cloudbuild/frontend.yaml \
  --substitutions=COMMIT_SHA="$(git rev-parse HEAD)" .
```

## Running the production images locally

```bash
docker compose up --build   # web app on http://localhost, API on http://localhost:8000
```

The web app bundle is built from `frontend/.env.production`, so in this setup it still calls the production API; use `make dev` for a fully local stack.

## Logs

```bash
gcloud logging read \
  'resource.type=cloud_run_revision AND resource.labels.service_name=options-desk-backend' \
  --limit 50
```
