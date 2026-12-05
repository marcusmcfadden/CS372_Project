# textleek local interface

React/Vite interface connected to the Python neural codec in `../src/`. It supports UTF-8 text uploads, General/Books/Science model selection, background job status, verified `.leek` downloads, and archive restoration with automatic model detection.

## Run the complete app

From `CS372_Project` in PowerShell:

```powershell
.\start_local.ps1
```

Open **http://127.0.0.1:8000** once the server starts. Keep the terminal open; Ctrl+C stops it. The script builds this interface and starts the Python server, which serves the UI and API together. The existing project `.venv`, saved model weights, and a Node.js/npm installation are required. Missing npm dependencies are installed with `npm ci` on first use.

For a prebuilt interface, start only the backend from the project root:

```powershell
.\.venv\Scripts\python.exe src/server.py
```

## Frontend development

Run the backend on port 8000, then run `npm run dev` here. Vite proxies `/api` to the local backend. `npm run preview` serves only the built frontend and does not proxy the API; use the Python server to preview the complete app.

## Processing and limits

Files are sent to the Python server on this computer. The server binds to `127.0.0.1`, processes one job at a time, and caches the most recently loaded model. It reads the baseline and selected specialist paths from `../docs/experiments/domain_gpu_lr_v1/selected_models.json`. No model download or training occurs.

Text input is limited to 64 KiB and 16,384 tokens; archive uploads to 2 MiB. Uploaded archives must also declare an original size/token count within these limits. Compression includes a full decode and exact-byte check before enabling download. Decompression verifies archive checksums and checkpoint/runtime compatibility. These limits keep this experimental CPU demo bounded; it is not an internet-facing production service.

Temporary inputs and outputs live in server memory; uploads are not written as files. Completed jobs expire after one hour when the job store is next accessed, and older completed jobs are evicted as newer jobs accumulate. Stopping the server clears them. Download results before leaving the page. The server logs job IDs/status and HTTP requests for local diagnosis.

The `.leek` extension retains the notebook's NLAC1 binary format and exact numerical-environment requirement. Files produced by another checkpoint or incompatible operating-system/library environment are rejected rather than silently decoded with different settings.

## Checks

From the project root:

```powershell
.\.venv\Scripts\python.exe tests/test_local_app.py
```

The real-model HTTP checks cover compression/restoration with all three checkpoints, empty input, an existing notebook archive, invalid UTF-8, corrupt archives, input limits, and local-origin/static-path handling.
