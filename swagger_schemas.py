# swagger_schemas.py
from pydantic import BaseModel, Field, ConfigDict
from typing import Optional
from flask_openapi3 import Tag

# ── Tags ────────────────────────────────────────────────────────────────────

tag_reports = Tag(name="Reports",       description="XAI report generation and retrieval")
tag_models  = Tag(name="Model Library", description="Upload and manage trained models")
tag_system  = Tag(name="System",        description="Health and diagnostic endpoints")

# ── Path parameter models ────────────────────────────────────────────────────

class TaskIdPath(BaseModel):
    task_id: str = Field(..., description="Celery task ID returned by POST /api/v1/generate-report")

class ReportFilePath(BaseModel):
    filename: str = Field(..., description="Report filename, e.g. XAIR-20260519-ABCDEF.pdf")

# ── Form / multipart request models ─────────────────────────────────────────

class GenerateReportForm(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    # Field is named "json" in the multipart form; alias preserves that key name
    # while avoiding the Pydantic BaseModel.json() method clash.
    features_json: str = Field(
        ...,
        alias="json",
        description=(
            'JSON string containing input features. '
            'Example: {"features": {"age": 35, "income": 52000, "credit_score": 720}}'
        ),
    )
    model_file: Optional[bytes] = Field(
        None,
        description=(
            "Trained model binary (.pkl, .h5, or .onnx for a jamming_cnn model already "
            "registered in the Model Library). Required when model_url/model_ref is not provided."
        ),
    )
    model_url: Optional[str] = Field(
        None,
        description="Public HTTPS URL pointing to a .pkl or .h5 model. Required when model_file is not uploaded.",
    )
    model_ref: Optional[str] = Field(
        None,
        description=(
            "Ref of a model already registered in the Model Library (see GET "
            "/api/v1/model-library). Reuses it directly instead of uploading/downloading "
            "a file — the only option for code_vulnerability_remote models, which have "
            "no file at all. Takes priority over model_file/model_url when provided."
        ),
    )
    bg_file: Optional[bytes] = Field(
        None,
        description=(
            "Background reference CSV containing representative training rows. "
            "Required when any input feature has a non-numeric string value (categorical). "
            "Also enables DiCE counterfactual explanations."
        ),
    )
    auth_header_value: Optional[str] = Field(
        None,
        description=(
            "Credential value for the registered model_ref's auth_header_name (e.g. a "
            "bearer token), only if that model was registered with one. Never persisted "
            "— read fresh from this request and forwarded directly to the endpoint call."
        ),
    )
    input_file: Optional[bytes] = Field(
        None,
        description=(
            "Required for jamming_cnn models. Resource grids to classify: an .h5 capture "
            "(dataset X [N, 2, 288, 14], optional Y / JSR / META/labelBase) or an .npz with "
            "either raw grids under X or the four preprocessed network inputs "
            "(image_input, chs_input, energies_input, dispersion_input). Labels (Y or "
            "true_label) enable accuracy and the confusion matrix."
        ),
    )


class ModelUploadForm(BaseModel):
    model_name: str = Field(
        ...,
        description="Human-readable display name. Used as the saved filename base (spaces → underscores).",
    )
    description: Optional[str] = Field(
        "",
        description="Optional notes about the model version, training dataset, or intended use case.",
    )
    model_kind: Optional[str] = Field(
        "tabular",
        description=(
            "'tabular' (default; sklearn/Keras estimator), 'code_vulnerability' (a raw "
            "CodeBERT embeddings matrix used for local k-NN prediction over source code), "
            "'code_vulnerability_remote' (the same task, but served by a live HTTP "
            "prediction endpoint instead of a local file — no model_file at all), or "
            "'jamming_cnn' (a 5G NR jamming-classification CNN exported to .onnx, uploaded "
            "together with its normalisation .npz as norm_file)."
        ),
    )
    # Optional[bytes] so Pydantic doesn't reject the raw FileStorage object at
    # validation time. The actual file is read from request.files in the handler.
    model_file: Optional[bytes] = Field(
        None,
        description=(
            "Trained model binary (.pkl or .h5; .onnx for model_kind='jamming_cnn'). "
            "Not used for model_kind='code_vulnerability_remote'."
        ),
    )
    norm_file: Optional[bytes] = Field(
        None,
        description=(
            "Required when model_kind is 'jamming_cnn'. .npz with the training "
            "normalisation statistics (mu_/std_ for img, chs, energies, dispersion), "
            "class_names, and the comb/pilot/data symbol indices."
        ),
    )
    reference_csv: Optional[bytes] = Field(
        None,
        description=(
            "Required when model_kind is 'code_vulnerability'. Labeled CSV with a "
            "METHOD_CHANGE_code column plus CVE/CWE/CVSS columns, used to build the "
            "nearest-neighbor reference database."
        ),
    )
    endpoint_url: Optional[str] = Field(
        None,
        description=(
            "Required when model_kind is 'code_vulnerability_remote'. HTTPS URL of a live "
            "prediction endpoint accepting POST {\"code\": \"...\"} and returning the same "
            "k-NN CVSS response shape as the local code-vulnerability pipeline."
        ),
    )
    auth_header_name: Optional[str] = Field(
        None,
        description=(
            "Optional, code_vulnerability_remote only. Name of the header the endpoint "
            "expects for auth (e.g. 'Authorization'). Only the NAME is stored here — the "
            "secret value is supplied fresh per report request via auth_header_value, "
            "never persisted to this model's metadata."
        ),
    )

class BaselineSaveBody(BaseModel):
    samples: dict = Field(
        ...,
        description=(
            'One representative feature dict per class, keyed by class label string. '
            'Example: {"0": {"Dst Port": 80, "Protocol": 6, ...}, "1": {...}}'
        ),
    )

# ── Response models ──────────────────────────────────────────────────────────

class ReportLinks(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    # "json" key in the API response — alias avoids the BaseModel method clash
    json_report: str = Field(..., alias="json", description="Relative URL to download the JSON report")
    pdf:         str = Field(...,               description="Relative URL to download the PDF report")


class GenerateReportResponse(BaseModel):
    status:   str                  = Field(..., description="'success' (sync) or 'processing' (async via Celery)")
    reportId: str                  = Field(..., description="Unique report ID, format XAIR-YYYYMMDD-XXXXXX")
    reports:  Optional[ReportLinks] = Field(None, description="Download links — present when status is 'success'")
    taskId:   Optional[str]         = Field(None, description="Celery task ID for polling — present when status is 'processing'")


class TaskStatusResponse(BaseModel):
    status:  str                   = Field(..., description="'success', 'processing', or 'error'")
    reports: Optional[ReportLinks] = None
    error:   Optional[str]         = None


class ModelUploadResponse(BaseModel):
    status:     str = Field(..., description="'success'")
    model_name: str = Field(..., description="Display name as provided by the user")
    filename:   Optional[str] = Field(None, description="Sanitised filename saved under models/ — None for code_vulnerability_remote")
    ref:        Optional[str] = Field(None, description="Stable ref to pass as model_ref on POST /api/v1/generate-report")
    kind:       Optional[str] = Field(None, description="'tabular', 'code_vulnerability', 'code_vulnerability_remote', or 'jamming_cnn'")


class ModelLibraryEntry(BaseModel):
    ref:         str = Field(..., description="Pass as model_ref on POST /api/v1/generate-report")
    name:        Optional[str] = None
    kind:        str = Field(..., description="'tabular', 'code_vulnerability', 'code_vulnerability_remote', or 'jamming_cnn'")
    description: Optional[str] = ""
    auth_header_name: Optional[str] = Field(
        None,
        description=(
            "code_vulnerability_remote only. Name of the header this model expects a "
            "credential in, if any — NOT the secret itself. When set, the client should "
            "prompt for a value and send it as auth_header_value on generate-report."
        ),
    )


class ModelLibraryListResponse(BaseModel):
    models: list[ModelLibraryEntry]


class ErrorResponse(BaseModel):
    error: str = Field(..., description="Human-readable error message")


class HealthResponse(BaseModel):
    status: str = Field(..., description="'ok'")
