# MLReady 2.0

MLReady is an image-dataset auditing application with a dark Next.js interface and a Python FastAPI audit service.

## Architecture

- `frontend/`: Next.js + React UI. Deploy this directory as the Vercel project root.
- `backend/`: FastAPI API. Deploy the repository root as a Python web service (Render blueprint included).
- `src/`: existing image inspection, quality and YOLO annotation modules retained from the original project.

## Supported dataset inputs

The browser folder picker uploads the selected folder while preserving relative paths. The maximum upload size is 50 MB. The API identifies:
- Classification folders (split-based or class-folder based)
- YOLO image/label layouts
- Unstructured image collections

Supported image formats: JPG, JPEG, PNG, WEBP, BMP, GIF, TIF and TIFF.

## Checks

- Image readability / corruption
- Brightness, contrast, blur, grayscale and blank-image signals
- Exact pixel-identical duplicate detection only
- Resolution statistics and orientation distribution
- Classification folder class counts when present
- YOLO annotation validation when applicable

Data leakage analysis is not part of this version. The original dataset is never modified.

## Run locally

### 1. Backend

Use Python 3.11:

```bash
python -m venv .venv
# Windows:
.venv\\Scripts\\activate
# macOS/Linux:
source .venv/bin/activate
pip install -r requirements.txt
uvicorn backend.main:app --reload --port 8000
```

API health check: `http://localhost:8000/`

### 2. Frontend

```bash
cd frontend
npm install
copy .env.example .env.local
npm run dev
```

Open `http://localhost:3000`. The default API URL is `http://localhost:8000`.

## Deploy backend

1. Push the repository to GitHub.
2. Create a Render Web Service from the repository, or use `render.yaml`.
3. Render uses `pip install -r requirements.txt` and `uvicorn backend.main:app --host 0.0.0.0 --port $PORT`.
4. Copy the deployed backend URL.

## Deploy frontend to Vercel

1. Import the same GitHub repository into Vercel.
2. Set **Root Directory** to `frontend`.
3. Add environment variable `NEXT_PUBLIC_API_URL` with the backend URL, e.g. `https://your-api.onrender.com`.
4. Deploy.

## Important folder-upload note

Browsers do not grant a website direct filesystem access to a local folder. The folder picker sends the selected folder's files to the API and preserves their relative paths. The backend temporarily processes the uploaded copy and deletes it after the request completes.

The application enforces a 50 MB upload-size limit in both the browser and the API. Vercel only hosts the frontend; dataset uploads go directly from the browser to the Python backend. The backend host must allow request bodies slightly larger than 50 MB (multipart form data adds overhead) and provide enough temporary disk space for extraction and processing.

## Current migration scope

The web UI currently exposes the complete audit, image-quality results, duplicate results, resolution analysis, class information, YOLO annotation results, and JSON/CSV report downloads. The original `src/cleaning_export.py` and `src/audit_report.py` utilities are retained as source modules; their interactive cleaning/export workflow still needs a dedicated web endpoint and UI in a subsequent pass. No automatic cleaning is performed.
