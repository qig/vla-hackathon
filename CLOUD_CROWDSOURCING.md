# Public Data Collection + Auto-Retrain (GCS)

Goal: publish `index.html` so anyone can generate demonstrations; upload CSVs to Google Cloud Storage; your machine syncs those CSVs locally and triggers retraining.

## Architecture

- **Public site**: static hosting (GCS static website, Firebase Hosting, GitHub Pages, etc.) serving `index.html` + `script.js`.
- **Upload endpoint**: a small service (Cloud Run) that receives `POST /save` and writes the CSV content into a **GCS bucket**.
- **Local sync + retrain**: `sync_and_retrain.py` polls GCS for new CSVs, downloads them into `./data/`, then calls `http://localhost:8000/retrain`.

## 1) Deploy upload service to Cloud Run

This repo includes a reference implementation under `cloud/upload_service/`.

Required env vars on Cloud Run:

- `GCS_BUCKET`: bucket name to write into
- `GCS_PREFIX`: optional (default `trajectories`)
- `UPLOAD_TOKEN`: optional shared token; request header must include `X-Upload-Token: ...`

The endpoint is:

- `POST https://YOUR_CLOUD_RUN_URL/save`

This service includes CORS headers and supports `OPTIONS` preflight, so it works when called from GitHub Pages.

Payload:

```json
{
  "filename": "Reach_1734123456789.csv",
  "content": "timestamp,taskType,...",
  "folder": "public"
}
```

## 2) Configure the public page to upload to Cloud Run

- Copy `config.example.js` → `config.js`
- Set:
  - `window.CROWDSOURCE_UPLOAD_URL = "https://YOUR_CLOUD_RUN_URL/save"`
  - optionally `window.CROWDSOURCE_UPLOAD_API_KEY = "..."` if you set `UPLOAD_TOKEN` on the service
  - `window.CROWDSOURCE_UPLOAD_FOLDER = "public"`

`index.html` loads `config.js` before `script.js`.

## 3) Publish the data-collection page on GitHub Pages

GitHub Pages will serve `index.html` from your repo.

- Commit `config.js` with your public upload URL (do not commit secrets).
- In GitHub: **Settings → Pages**
  - **Build and deployment**: Deploy from a branch
  - **Branch**: `main`
  - **Folder**: `/ (root)`

Then your page will be at:

- `https://<your-username>.github.io/<your-repo>/`

## 3) Run local server and auto-retrain loop

Start your local server:

```bash
python3 server.py
```

In another terminal, run the sync loop (requires `gsutil` from gcloud):

```bash
python3 sync_and_retrain.py \
  --gcs-uri gs://YOUR_BUCKET/trajectories/public \
  --local-dir data \
  --min-new-files 5 \
  --retrain-url http://localhost:8000/retrain \
  --task-prefix Reach \
  --epochs 100
```

## Notes / Safety

- A fully public upload endpoint can be abused. Consider adding:
  - rate limiting / quotas
  - captcha-based gating
  - basic validation (CSV header/schema)
  - separate buckets/prefixes per experiment
- The fallback token approach (`UPLOAD_TOKEN`) is not a real secret if you embed it into the public page.
