# MindCare AI

MindCare AI is an academic research prototype for comparing three trained brain MRI image classifiers. Use de-identified research images. **Research prototype only. This is not a medical diagnosis.** Class scores have no clinical calibration, and the models have not been medically validated for diagnosis.

## Run locally

Install Git LFS, 64-bit Python 3.11, and Node.js 22.22.3. Use the repository root for all commands.

```powershell
git clone https://github.com/sahifmohammad12/Madhu-mini.git
cd Madhu-mini
git lfs install --local
git lfs pull
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m backend.model_artifacts
npm.cmd ci
npm.cmd run build
$env:TF_NUM_INTRAOP_THREADS = "2"
$env:TF_NUM_INTEROP_THREADS = "1"
python server.py
```

On macOS or Linux, use `python3.11 -m venv .venv`, `source .venv/bin/activate`, and `npm` in place of `npm.cmd`. Set TensorFlow thread counts using `export TF_NUM_INTRAOP_THREADS=2 TF_NUM_INTEROP_THREADS=1`. On Windows, `uv venv --python 3.11 .venv` and `uv pip install -r requirements.txt` also work.

Open `http://127.0.0.1:5000`. Flask serves the Vite build and its API from the same origin. For live frontend development, start `npm run dev` and open `http://127.0.0.1:5173` while Flask runs on port 5000. Root `server.py` is the Flask entry point. The retired `backend/app.py` development server saved uploads to disk and is available in Git history.

## Analysis and reports

- `POST /api/upload-mri` accepts multipart field `mri`. JPG, JPEG and PNG uploads must be single-frame, at most 10 MB and at most 25 megapixels. The legacy `POST /upload-mri` alias uses the same code. JPEG EXIF orientation is applied before inference. The existing RGB, 224×224 resize, and float32 pixel scale are preserved.
- Optional multipart `target_class` selects a common explanation target by index: `0` Non-Demented, `1` Very Mild Demented, `2` Mild Demented, or `3` Moderate Demented. Omission uses each model's predicted class. `explain=false` skips Grad-CAM.
- Responses preserve `filename`, `classes`, `predictions`, percentage-scaled `scores`, and the disclaimer. Each prediction adds `raw_scores`, `score_type`, and `gradcam`. The three shipped models use four-way softmax, with normalized scores verified against synthetic inputs. Score type distinguishes softmax, sigmoid, and untransformed outputs. Clients should use `raw_scores` for the latter.
- Grad-CAM uses the final spatial convolution of Custom CNN (52×52) and the connected, activated spatial backbone outputs of MobileNetV2 and EfficientNetB0 (7×7). The Keras views reuse the original weights and are checked against direct inference. A gradient tape differentiates the selected pre-activation score where available, pools the gradients by channel, applies ReLU to the weighted activations, and normalizes positive influence. Unavailable or flat maps are reported explicitly. The PNG heatmap and JPEG overlay are aligned to a metadata-free display copy up to 512 pixels per side. The original upload is processed in memory.
- `GET /api/report/<token>` serves a PDF created from the same analysis under a random bearer token. The browser requests it when the user selects **Download PDF report**. It expires after five minutes and may be evicted earlier under load, when the process restarts, or during deployment. Only the rendered PDF is held in a bounded process-local cache of 16 reports and 24 MiB. The report excludes the uploaded filename and image metadata. Its original image panel displays the oriented scan. Re-analyze to generate a new report if the token expires.
- `GET /api/health` returns 200 when the model archives are available and 503 if they are missing or invalid. It reports lazy-load status without loading TensorFlow. The first analysis loads the models and checks graph parity. One analysis runs at a time per worker and competing uploads receive 429 with a retry hint.

## Tests

```sh
python -m pip install -r requirements-dev.txt
python -m pip check
python -m backend.model_artifacts
python -m pytest -q
npm ci
npm run build
npx playwright install chromium
npm run test:e2e
```

Run browser tests with an activated Python environment, or set `MINDCARE_PYTHON` to the absolute Python executable. The tests start Flask on port 5001 unless `MINDCARE_BASE_URL` points to an existing build. The test images are generated scans for engineering checks. CI builds the Docker image from Git's tracked inputs, exercises the Git LFS fallback, starts the container with a 0.1 CPU and 512 MB limit without swap, and runs browser upload, Grad-CAM, PDF download, and automated accessibility checks against Gunicorn.

## Render deployment

The repository includes a Docker Blueprint for a single web service. The build uses a locked Vite install and a pinned Python 3.11 dependency set. If the build checkout contains Git LFS pointers, it fetches the public model artifacts from a pinned GitHub revision, then checks each archive, byte size and SHA-256. A failed check stops the build.

```sh
docker build -t mindcare-ai .
docker run -d --rm --name mindcare-ai --cpus 0.1 --memory 512m --memory-swap 512m -e PORT=10000 -p 127.0.0.1:10000:10000 mindcare-ai
curl -fsS http://127.0.0.1:10000/api/health
```

1. In an authorized Render workspace, select **New → Blueprint** and connect `sahifmohammad12/Madhu-mini` on `deploy/render-free`.
2. Confirm the service plan says Free and the dashboard estimate is $0, then apply the Blueprint. The Docker image starts Gunicorn and uses Render's `PORT`. No secret is needed for the public, checksum-pinned artifacts.
3. After the service is live, request `/api/health` on its HTTPS URL. Upload a de-identified fixture and verify the predictions, Grad-CAM and PDF in the browser. Review peak memory and sustained latency in Render Metrics before changing instance size or enabling external traffic.

The Blueprint selects Render Free. This tier provides 0.1 CPU and 512 MB RAM, shares a monthly allowance of 750 free instance hours per workspace, and sleeps after 15 minutes without traffic. The next visit can take around a minute to wake the service, and the first analysis then loads the models. Scans above four megapixels release any cached models before decoding and reload them for inference to stay within the memory limit.

The image uses TensorFlow CPU on Linux, one Gunicorn worker, four HTTP threads, single-threaded TensorFlow execution, and a 240-second worker timeout. The service uses ephemeral storage and keeps reports in process memory. Test with the production URL before sharing it.
Keep public demos limited to de-identified research images. A clinical deployment would require an independent validation and privacy review.

[Render service setup](https://render.com/docs/web-services) · [Render Blueprint reference](https://render.com/docs/blueprint-spec) · [Render compute plans](https://render.com/docs/compute-plans) · [Render pricing](https://render.com/pricing#compute)
