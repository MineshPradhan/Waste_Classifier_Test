# EcoSort AI — Smart Waste Classification and Management System

An AI-powered web app that classifies waste images into 10 categories
(battery, biological, cardboard, clothes, glass, metal, paper, plastic,
shoes, trash), then tells you whether the item is biodegradable, whether
it's recyclable, how to dispose of it, and how you might reuse it.

Built with **TensorFlow/Keras (MobileNetV2 transfer learning)** + **Flask**
backend + a responsive **HTML/CSS/JS** frontend with drag-and-drop upload,
live **webcam capture**, a dashboard, a waste guide, prediction history, and
optional **Grad-CAM** explainability.

---

---

## Quick start (Python 3.10.11, Windows)

```powershell
# 1. Create and activate a virtual environment
python -m venv .venv
.venv\Scripts\activate

# 2. Install runtime dependencies
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

# 3. (Once) create version-independent weights so a future TensorFlow
#    upgrade can't make your trained model unloadable
python training/export_portable.py

# 4. Run the app
python -m flask --app app run --port 5000
#    or:  python app.py
```

Open http://127.0.0.1:5000

### If Windows Device Guard blocks an .exe

If you see *"...\Scripts\flask.exe was blocked by your organization's Device
Guard policy"*, Windows is blocking the small `.exe` launcher shims inside the
venv, not your code. Launch through Python instead, which is an approved
executable:

```powershell
python -m flask --app app run --port 5000
```

Use `python -m <tool>` rather than calling `<tool>.exe` directly. If Python
itself is blocked, move the project out of `Downloads` (a commonly locked-down
folder) to something like `C:\Users\<you>\projects\` and recreate the venv
there.

### To train or evaluate

```powershell
python -m pip install -r requirements-train.txt
python training/preprocessing.py    # dataset report: class balance + duplicates
python training/train.py
python training/evaluate.py
```

### Dependency notes (important)

- **`tensorflow-cpu==2.15.1` is required, not just preferred.** Your model file
  was saved by Keras 2. TensorFlow >= 2.16 ships Keras 3, which cannot read it
  and fails with `ModuleNotFoundError: No module named 'keras.src.engine'`.
  Running `training/export_portable.py` gives you an escape hatch.
- **`numpy==1.26.4` is load-bearing.** TensorFlow 2.15 is built against the
  NumPy 1.x ABI; NumPy 2.x causes an import-time crash.
- Every pinned package has a cp310 Windows wheel, so nothing compiles from
  source.

See **CHANGELOG_V2.md** for everything that changed in this version and why.

---

## 1. Project structure

```
smart-waste-classifier/
├── app.py                     # Flask backend (routes + API)
├── requirements.txt           # runtime deps only
├── requirements-train.txt     # + training/eval deps
├── CHANGELOG_V2.md            # what changed in v2 and why
├── .gitignore
├── README.md
├── model/                     # trained_model files land here (.keras, class_indices.json)
│   └── evaluation/            # confusion matrix, curves, reports (generated)
├── dataset/                   # YOUR downloaded dataset goes here (not committed to git)
├── training/
│   ├── preprocessing.py       # data generators, augmentation, duplicate/class checks
│   ├── train.py                # MobileNetV2 transfer learning + fine-tuning
│   └── evaluate.py             # confusion matrix, classification report, curves
├── utils/
│   ├── architecture.py        # model architecture as code (v2)
│   ├── prediction.py          # inference pipeline + Grad-CAM
│   └── waste_info.py          # metadata for all 10 classes + confidence thresholds
├── templates/                 # Jinja2 HTML pages
├── static/
│   ├── css/style.css
│   └── js/ (main.js, classifier.js, dashboard.js, history.js)
├── uploads/                   # saved uploaded/captured images (runtime)
└── history/history.json       # prediction history (runtime, no personal data)
```

---

## 2. Getting the dataset

This project matches the class structure of the public Kaggle dataset:

**`garbage-classification-v2`** — https://www.kaggle.com/datasets/sumn2u/garbage-classification-v2

1. Download it from Kaggle (you'll need a free Kaggle account + API key, or download the zip manually from the site).
2. Unzip it so you end up with this exact structure inside the project:

```
dataset/
├── battery/
├── biological/
├── cardboard/
├── clothes/
├── glass/
├── metal/
├── paper/
├── plastic/
├── shoes/
└── trash/
```

3. (Recommended for rigorous evaluation) Move ~10% of each class's images
   into a separate `dataset_test/<class>/` folder that `train.py` and
   `preprocessing.py` never see. This gives you a true held-out test set for
   `evaluate.py`, avoiding any optimistic bias from evaluating on validation data.

Do **not** commit `dataset/` or `dataset_test/` to GitHub — they're already
excluded in `.gitignore` because of their size.

---

## 3. Local setup

```bash
# 1. Create and activate a virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt
```

---

## 4. Training the model

```bash
cd training
python preprocessing.py   # sanity-check: class distribution + duplicate detection
python train.py           # trains MobileNetV2 (stage 1: head only, stage 2: fine-tune)
python evaluate.py        # generates confusion matrix, curves, classification report
cd ..
```

**What to expect:**
- `train.py` prints progress per epoch and stops early if validation loss stops
  improving (`EarlyStopping`). It saves `model/waste_model_final.keras` and
  `model/class_indices.json` (critical — this keeps prediction class order in
  sync with training).
- `evaluate.py` writes PNGs and JSON reports to `model/evaluation/` — pull
  these straight into your project report/presentation.
- Training time depends on dataset size and hardware; on CPU, expect it to be
  considerably slower than GPU. Reduce `STAGE1_EPOCHS`/`STAGE2_EPOCHS` in
  `train.py` if you need a quicker run for testing the pipeline first.

If you don't have a trained model yet, `app.py` will still start but return a
friendly "model unavailable" error from `/api/predict` until you train one.

---

## 5. Running the app locally
 
```bash
python app.py
```

Visit **http://localhost:5000**. The model loads once at startup (check the
terminal for `Model loaded. Classes: {...}`), not per-request.

---

## 6. Testing instructions

- **Health check:** `GET /api/health` → `{"status": "ok", "model_ready": true}`
- **Upload flow:** Go to `/classifier` → drag an image or click Browse →
  click "Analyze Waste" → confirm you see a predicted class, confidence
  score, top-3 list, and disposal guidance.
- **Webcam flow:** Switch to the "Webcam" tab → allow camera permission →
  Capture Photo → Analyze Waste. Test on both desktop Chrome and a mobile
  browser (camera access requires HTTPS in production — see deployment notes).
- **Error handling:** Try uploading a non-image file, an oversized file
  (>8MB), and submitting with no file — each should show a friendly message,
  not a server error.
- **Dashboard/History:** After a few predictions, check `/dashboard` for
  updated charts and `/history` for the entries; test "Clear History".

---

## 7. GitHub setup

```bash
git init
git add .
git commit -m "Initial commit: EcoSort AI smart waste classifier"
git branch -M main
git remote add origin https://github.com/<your-username>/<your-repo>.git
git push -u origin main
```

Because `dataset/` and `model/*.keras` are gitignored, you'll need to either:
- Retrain the model after cloning (`training/train.py`), or
- Upload the trained `.keras` file separately (e.g. via Git LFS, a release
  asset, or cloud storage) and download it into `model/` on the deployment
  target before first run.

---

## 8. Deploying to Render

1. Push your repo to GitHub (above).
2. On [Render](https://render.com), create a **New Web Service** and connect
   your GitHub repo.
3. Configure:
   - **Build Command:** `pip install -r requirements.txt`
   - **Start Command:** `gunicorn app:app --bind 0.0.0.0:$PORT --timeout 120`
   - **Environment:** Python 3.11 (set in Render's environment settings or
     add a `runtime.txt` with `python-3.11.9`)
4. Make sure your trained model file is available at `model/waste_model_final.keras`
   in the deployed instance — either commit a Git-LFS-tracked copy, or add a
   build step that downloads it from cloud storage before `gunicorn` starts.
5. **Production considerations:**
   - Render's free tier spins down on inactivity — the first request after
     idle will be slow (cold start + model load). This is expected.
   - Webcam capture requires HTTPS; Render serves HTTPS by default, so this
     works out of the box in production (unlike plain `http://localhost`,
     which some mobile browsers restrict).
   - `uploads/` and `history/history.json` are written at runtime — Render's
     filesystem is ephemeral on redeploy, so treat history as non-permanent
     unless you attach a persistent disk or move history to a real database.
   - Keep `MAX_CONTENT_LENGTH` (8MB) as-is or lower it to control memory use
     under load.

---

## 9. Security notes

- Uploaded filenames are sanitized with `secure_filename` and prefixed with a
  UUID to prevent path traversal or collisions.
- File type is validated by extension AND actual image decoding (a corrupted
  or disguised file will fail cleanly in `predict_image`).
- Upload size is capped at 8MB via `MAX_CONTENT_LENGTH`.
- No API keys or secrets are used by this app; if you add cloud storage or a
  database later, load credentials from environment variables (`.env`, never
  committed) — `.gitignore` already excludes `.env`.

---

## 10. Troubleshooting

| Problem | Likely cause / fix |
|---|---|
| `FileNotFoundError: No trained model found` | Run `training/train.py` first, or place a `.keras` file at `model/waste_model_final.keras`. |
| `/api/predict` returns 503 | Model failed to load at startup — check the terminal log Flask printed on boot. |
| Webcam doesn't start | Browser blocked camera permission, or you're on `http://` in production (needs HTTPS) — check the address bar for a camera-blocked icon. |
| Training is very slow | You're likely on CPU — reduce epochs for a first test run, or use a machine/Colab with GPU. |
| Validation accuracy much lower than training accuracy | Possible overfitting — increase augmentation, add more dropout, or check for class imbalance via `preprocessing.py`. |
| Confusion between visually similar classes (e.g. some plastics vs glass) | Expected and documented — see `model/evaluation/confused_pairs.json` after running `evaluate.py`, and the "Model Limitations" section on the About page. |
| `ModuleNotFoundError` on `tensorflow` | Make sure your virtual environment is activated and `pip install -r requirements.txt` completed without errors. |
| Render deploy succeeds but predictions fail | Model file likely missing from the deployed filesystem — see deployment step 4 above. |

---

## 11. Model limitations (be upfront about these in your report/viva)

- Predictions depend on image quality, lighting, and framing.
- Visually similar materials can be confused (see the confusion matrix).
- Some properties (exact plastic resin type, fabric blend ratio) can't be
  determined from a photo alone — the app says so rather than guessing.
- Recyclability rules vary by location and facility; treat this as
  decision support, not a final authority.
- This is an academic/portfolio project, not a certified environmental tool.
