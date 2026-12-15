# MindCare AI

MindCare AI is a research prototype for comparing three brain MRI image classifiers. It does not provide a medical diagnosis.

## Run locally on Windows

Use 64-bit Python 3.11 and Node.js 22.12 or later. Run these commands from the project root in PowerShell. Python 3.11 can be installed alongside Python 3.12 with `uv`.

Build the React app, create a fresh Python environment, and start Flask from `server.py`. The copied environment under `backend/venv/` references another machine and its TensorFlow binaries require Python 3.11.

```powershell
npm.cmd ci
npm.cmd run build
uv python install 3.11
uv venv --python 3.11 .venv311
uv pip install --python .\.venv311\Scripts\python.exe -r requirements.txt
.\.venv311\Scripts\python.exe -c "import tensorflow as tf; print(tf.__version__)"
.\.venv311\Scripts\python.exe server.py
```

Open `http://127.0.0.1:5000`. Choose a JPG or PNG up to 10 MB. The first analysis loads the model files from `backend/models/`. Uploaded images are processed without writing a new project file. The API health endpoint is `/api/health`.

## Frontend development

Keep Flask running and start Vite in another PowerShell window.

```powershell
npm.cmd run dev
```

Open `http://127.0.0.1:5173`. Vite proxies `POST /api/upload-mri` to Flask.
