# XAI Manager

A web-based platform for generating **Explainable AI (XAI) risk assessment reports** on any machine learning model. Upload a trained model, provide input features, and receive a multi-algorithm explanation report in both JSON and PDF formats.

Originally designed around 5G network security risk analysis, but works with any tabular classification or regression model.

---

## What It Does

When you submit a model and a set of input features, the app:

1. **Runs the model** on your input and gets a prediction.
2. **Explains the prediction** using five independent XAI algorithms, each approaching the problem differently.
3. **Scores the risk** of the prediction using an impact × likelihood matrix.
4. **Generates a report** — a structured JSON file and a formatted PDF — containing all narratives, feature importance scores, and visualisation plots.
5. **Stores the report** in a PostgreSQL database linked to your user account.

---

## XAI Algorithms

The five algorithms run in sequence on every report. Each one is independent — if one fails, the others still run.

### 1. SHAP (SHapley Additive exPlanations)
**What it does:** Assigns each feature a "credit score" for the prediction using game-theory-based Shapley values. Shows exactly how much each feature pushed the prediction up or down from the baseline.

**Why it matters:** SHAP is mathematically guaranteed to fairly distribute prediction credit. It answers *"which feature was most responsible?"* with a rigorous, consistent answer.

**Output:** A waterfall plot showing each feature's contribution and magnitude. A narrative listing the top factors increasing and mitigating the prediction.

**Implementation note:** Automatically selects the fastest correct explainer for the model type — `TreeExplainer` for Random Forests / XGBoost / Decision Trees (100–1000× faster), `LinearExplainer` for logistic/linear regression, and `KernelExplainer` as the model-agnostic fallback.

---

### 2. LIME (Local Interpretable Model-agnostic Explanations)
**What it does:** Fits a simple linear model in a small neighbourhood around the input point. That linear model's coefficients become the feature importance weights for this specific prediction.

**Why it matters:** LIME is model-agnostic and works for any black-box model. It answers *"if I pretend the model is linear just around this point, what are the most influential features?"*

**Output:** A feature importance bar chart. A narrative listing the top features pushing the prediction in each direction with their exact weights.

---

### 3. DiCE (Diverse Counterfactual Explanations)
**What it does:** Finds the minimum changes to the input features that would flip the model's prediction to a different class. These are "what-if" scenarios.

**Why it matters:** Counterfactuals answer *"what would need to change to get a different outcome?"* — particularly useful in risk and compliance contexts.

**Output:** A narrative reporting how many actionable counterfactuals were found.

**Note:** Requires real background data (CSV upload). Skipped automatically when only synthetic data is available or the model is a regressor.

---

### 4. Anchors
**What it does:** Finds a minimal set of feature conditions (a rule) that is sufficient to guarantee the current prediction, regardless of how other features change.

**Why it matters:** Anchors answer *"under what conditions is this prediction stable?"* The rules are human-readable: `IF feature_A > 5.2 AND feature_B = 'AMF' THEN prediction = 1 with 95% precision`.

**Output:** A narrative stating the anchor rule and its precision (the percentage of cases where the rule holds).

---

### 5. Integrated Gradients
**What it does:** For neural networks only. Integrates gradients along a path from a baseline (zero) input to the actual input, attributing each feature's contribution via calculus.

**Why it matters:** For differentiable models, IG provides exact mathematical attributions without approximation. It is the most rigorous explanation method for neural networks.

**Output:** A narrative identifying the feature with the highest gradient attribution.

**Note:** Only runs on `.h5` (Keras/TensorFlow) models. Automatically skipped for scikit-learn models.

---

## Risk Scoring

After the XAI pipeline, a risk score is computed from two optional fields in the input:

```
Total Risk Score = impactValue × likelihoodValue
```

This is a standard risk matrix (NIST/ISO 27005). Both values are on a 0–10 scale, producing a 0–100 score.

| Score Range | Classification |
|---|---|
| ≥ 50 | CRITICAL |
| ≥ 25 | HIGH |
| ≥ 10 | MEDIUM |
| < 10 | LOW |

If `impactValue` and `likelihoodValue` are not provided in the features, the risk score defaults to 0 / LOW. The XAI analysis still runs normally.

The app also includes a criticality mapping for 5G network functions:

| Role | Tier |
|---|---|
| AMF, SMF, UPF, AUSF, UDM | TIER_0_CORE |
| PCF | TIER_1_HIGH |
| gNB, CU, DU, RAN | TIER_2_STANDARD |

---

## Tech Stack

| Layer | Technology |
|---|---|
| Web framework | Flask 3 |
| Authentication | Flask-Login (session) + Flask-JWT-Extended (JWT cookies) |
| Database ORM | Flask-SQLAlchemy + Flask-Migrate |
| Database | PostgreSQL 15 |
| Task queue | Celery 5 (Redis broker in production, in-memory for local dev) |
| ML / XAI | TensorFlow 2.14, scikit-learn, SHAP, LIME, DiCE-ML, Alibi |
| PDF generation | fpdf |
| Containerisation | Docker + Docker Compose |

---

## Project Structure

```
XAI manager/
├── app.py                        # Flask application, routes, Celery task definition
├── config.py                     # Configuration (reads from environment / .env)
├── models.py                     # SQLAlchemy ORM models (User, Report)
├── seed.sql                      # PostgreSQL schema + default admin user
├── hash_password.py              # Utility to generate a new password hash
│
├── analysis/
│   ├── data_utils.py             # Feature encoding, background data loading
│   ├── xai.py                    # XAI pipeline orchestrator
│   ├── risk_assessment.py        # Risk formula, criticality matrix
│   ├── report_generation.py      # PDF report builder
│   └── xai_algos/
│       ├── base_explainer.py     # Abstract base class for all explainers
│       ├── shap_exp.py           # SHAP algorithm
│       ├── lime_exp.py           # LIME algorithm
│       ├── dice_exp.py           # DiCE counterfactuals
│       ├── anchors_exp.py        # Anchors rule extraction
│       └── ig_exp.py             # Integrated Gradients (neural nets only)
│
├── templates/
│   ├── login.html                # Login page
│   └── index.html                # Main dashboard and report form
│
├── models/                       # Pre-trained example ML models (.pkl, .h5)
├── reports/                      # Generated reports: one folder per report ID (JSON + PDF + plots)
├── uploads/                      # Temporary upload staging (auto-cleaned)
│
├── requirements.txt              # Python dependencies (pinned)
├── requirements-heavy.txt        # Heavy ML dependencies (TensorFlow, scikit-learn)
├── dockerfile                    # Container image definition
└── docker-compose.yml            # Multi-service orchestration (DB + Redis + app)
```

---

## Setup

### Prerequisites

- Python 3.10+
- PostgreSQL 15
- Redis (optional — only needed for true async background processing)

Or just Docker if you want to skip local setup entirely.

---

### Option A: Local Development (No Docker)

**1. Clone and install dependencies**

```bash
pip install -r requirements-heavy.txt
pip install -r requirements.txt
```

**2. Set up the database**

Create a PostgreSQL database named `XAI`, then run the seed script:

```bash
psql -U postgres -d XAI -f seed.sql
```

This creates the `users` and `reports` tables and inserts a default admin account.

**3. Configure environment**

Copy or edit `.env`:

```
SECRET_KEY=your-secret-key-here
DATABASE_URL=postgresql://postgres:yourpassword@localhost:5432/XAI
```

If you want a separate JWT signing key (recommended):

```
JWT_SECRET_KEY=your-jwt-secret-here
```

**4. Run database migrations**

```bash
flask db upgrade
```

**5. Start the app**

```bash
python app.py
```

The app starts on `http://localhost:5000`. In local mode (no `CELERY_BROKER_URL` set), XAI tasks run synchronously — the browser waits for the result. This is fine for demos and development.

---

### Option B: Docker (Recommended for Full Setup)

Starts PostgreSQL, Redis, and the Flask app together.

```bash
docker-compose up --build
```

The app will be available at `http://localhost:5000`.

To also run a Celery worker for true async background processing, uncomment the `celery_worker` service in `docker-compose.yml`.

---

### Changing the Admin Password

The default credentials are `admin` / `admin123`. To set a new password, run:

```bash
python hash_password.py
```

Copy the output hash and update the `seed.sql` INSERT or run a direct `UPDATE` on the `users` table.

---

## Usage

### 1. Log in

Navigate to `http://localhost:5000/login`. Use the default credentials or any account you created.

### 2. Prepare your input

The input must be a JSON object with a `features` key containing your model's input as key-value pairs:

```json
{
  "features": {
    "ipAddress": "192.168.1.50",
    "networkRole": "AMF",
    "roleConfidence": 0.95,
    "impactValue": 8.5,
    "likelihoodValue": 7.0
  }
}
```

**Any feature names and values are accepted.** The app is generic — it works with whatever features your model was trained on. `ipAddress`, `networkRole`, `impactValue`, and `likelihoodValue` are optional metadata used for risk scoring and report labelling. If they are absent, they default to `"N/A"` / `0`.

**Categorical (string) features** require a background CSV upload (see below).

### 3. Upload a model

Either upload a `.pkl` or `.h5` file directly, or provide a URL to download one.

| Format | Model Type |
|---|---|
| `.pkl` | Any scikit-learn compatible model (Random Forest, SVM, XGBoost, etc.) |
| `.h5` | Keras / TensorFlow neural network |

### 4. Upload background data (optional but recommended)

A background CSV file provides reference data for SHAP, LIME, and DiCE. It should have the same column names as your input features.

- If not provided and all features are numeric: the app generates 100 synthetic background rows by adding small Gaussian noise to the input values. SHAP and LIME still work, but the explanations are less reliable.
- If not provided and any feature is a string: the app **requires** a background CSV and will return an error without one.

### 5. Generate the report

Click **Generate Report**. The pipeline runs (or queues in the background if Redis is configured) and returns links to:

- A **JSON report** with the full narrative, feature weights, and risk summary
- A **PDF report** with formatted text and embedded visualisation plots

Every chart in the PDF has a two-part caption: **How to read** (what the axes and colours mean) and **What it shows** (the key numbers from this report, in plain language). Captions are built from templates in `analysis/captions.py`, not by an LLM, so they always match the chart. The JSON report carries the same text under `plot_captions` (and `samples[].captions` for Jamming Classifier reports).

### Jamming Classifier (ONNX) models

A 5G NR jamming-classification CNN (e.g. `xtrust_cnn_jamming_classifier.onnx`) runs through its own pipeline in `analysis/jamming/`, not the tabular SHAP/LIME pipeline:

1. **Register it once** in the Model Library with Model Kind **Jamming Classifier**. Upload the `.onnx` together with its normalisation `.npz`, which holds the `mu_*`/`std_*` arrays, `class_names` and the comb/pilot/data symbol indices.
2. **Generate a report**: select the registered model (or upload the same `.onnx`; it is matched by SHA-256). Upload the resource grids as the **Input grid file**, then set the JSON to `{}`, or to `{"explain_indices": [0, 5]}` to choose which samples get a detailed explanation (by default: the most confident sample per class plus misclassified ones, up to 6).

Accepted grid files:
- `.h5` captures with `X` [N, 2, 288, 14] and optional `Y`, `JSR`, `META/labelBase`
- `.npz` with raw grids under `X`
- `.npz` with the four preprocessed network inputs (`image_input`, `chs_input`, `energies_input`, `dispersion_input`)

If the file includes labels, the report adds accuracy, a confusion matrix and accuracy by JSR. Each drilldown sample also gets:
- **exact Shapley values** over the 8 scalar features, with the image held fixed
- an **occlusion heatmap** over the 14-symbol × 24-PRB grid, showing the drop in the predicted class's log-odds

---

## API Reference

All API endpoints require a valid JWT cookie (set automatically on login).

### `POST /api/v1/generate-report`

Submits a new XAI analysis job.

**Request:** `multipart/form-data`

| Field | Type | Required | Description |
|---|---|---|---|
| `json` | string | Yes | JSON string with a `features` object |
| `model_file` | file | One of these | `.pkl` or `.h5` model file |
| `model_url` | string | One of these | URL to a `.pkl` or `.h5` model |
| `bg_file` | file | No | Background data CSV |

Also requires the `X-CSRF-TOKEN` header with the value from the `csrf_access_token` cookie.

**Response (synchronous / eager mode):** `200 OK`

```json
{
  "status": "success",
  "reportId": "XAIR-20260519-A1B2C3",
  "reports": {
    "json": "/reports/XAIR-20260519-A1B2C3/XAIR-20260519-A1B2C3.json",
    "pdf": "/reports/XAIR-20260519-A1B2C3/XAIR-20260519-A1B2C3.pdf"
  }
}
```

**Response (async mode with Redis):** `202 Accepted`

```json
{
  "status": "processing",
  "reportId": "XAIR-20260519-A1B2C3",
  "taskId": "abc123..."
}
```

---

### `GET /api/v1/task-status/<task_id>`

Polls the status of an async report job.

**Response:**

```json
{ "status": "processing" }
{ "status": "success", "reports": { "json": "...", "pdf": "..." } }
{ "status": "error", "error": "..." }
```

---

### `GET /reports/<report_id>/<filename>`

Serves a generated report file (JSON, PDF, or PNG plot image). Requires authentication.

Each report lives in its own folder, `reports/<report_id>/`, holding its JSON, PDF and every plot. Old flat links (`/reports/<filename>`) redirect to the new location. To move reports created before this layout, run `python migrate_reports_to_folders.py` (add `--dry-run` first to preview) and `flask db upgrade` to update the stored paths.

---

### `GET /health`

Health check. No authentication required. Returns `{ "status": "ok" }`.

---

## Configuration Reference

All settings are read from environment variables (or the `.env` file).

| Variable | Default | Description |
|---|---|---|
| `SECRET_KEY` | `local-dev-secret-2025` | Flask session signing key. **Change in production.** |
| `JWT_SECRET_KEY` | Falls back to `SECRET_KEY` | JWT cookie signing key. Set separately so you can rotate one without invalidating the other. |
| `DATABASE_URL` | `postgresql://postgres:pass@localhost:5432/XAI` | PostgreSQL connection string |
| `CELERY_BROKER_URL` | *(unset)* | If unset: tasks run synchronously. Set to `redis://localhost:6379/0` to enable async workers. |
| `CELERY_RESULT_BACKEND` | *(unset)* | Celery result backend URL. Must be set alongside `CELERY_BROKER_URL`. |
| `FLASK_DEBUG` | `false` | Set to `true` to enable debug mode **in development only**. Never enable in production. |

---

## Async Processing (Celery + Redis)

By default, XAI analysis runs synchronously inside the HTTP request. SHAP with large background datasets and neural network models can take several minutes, which will cause browser timeouts.

To enable background processing:

**1. Start Redis**

```bash
docker run -p 6379:6379 redis:7-alpine
```

**2. Set environment variables**

```
CELERY_BROKER_URL=redis://localhost:6379/0
CELERY_RESULT_BACKEND=redis://localhost:6379/0
```

**3. Start a Celery worker** (in a separate terminal)

```bash
celery -A app.celery worker --loglevel=info
```

**4. Start the Flask app**

```bash
python app.py
```

When a report is submitted, the Flask app immediately returns a `taskId` (HTTP 202). The browser polls `/api/v1/task-status/<taskId>` every 3 seconds until the worker finishes and the result is ready.

In Docker Compose, uncomment the `celery_worker` service in `docker-compose.yml` to handle this automatically.

---

## Adding a New XAI Algorithm

All explainers inherit from `BaseExplainer` in [analysis/xai_algos/base_explainer.py](analysis/xai_algos/base_explainer.py).

```python
from .base_explainer import BaseExplainer

class MyExplainer(BaseExplainer):
    def explain(self, output_dir, report_id) -> dict:
        # self.model          — the loaded ML model
        # self.data_context   — dict with encoded features and background data
        # self.is_classifier  — bool
        # self.is_nn          — bool (True for .h5 Keras models)
        # self.pred_val       — int prediction class index
        # self.feature_names  — list of feature name strings

        narrative = "..."
        return {
            "narrative": narrative,
            "plots": {"my_algo": str(plot_path)},  # optional
        }
```

Register it in [analysis/xai.py](analysis/xai.py) by adding it to the `explainers` list in `run_agnostic_xai_task`.

---

## Security Notes

- The `.env` file contains credentials. Do not commit it to version control.
- The default admin password (`admin123`) must be changed before exposing the app to any network.
- `JWT_COOKIE_SECURE = False` in `config.py` allows JWT cookies over plain HTTP. Set this to `True` when deploying behind HTTPS.
- `FLASK_DEBUG` must be `false` in production. The Werkzeug debugger allows arbitrary code execution.
- Model files are executed via `joblib.load()` (pickle). Only upload models from sources you trust — pickle files can contain arbitrary code.
