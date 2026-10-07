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
        description="Trained model binary (.pkl or .h5). Required when model_url is not provided.",
    )
    model_url: Optional[str] = Field(
        None,
        description="Public HTTPS URL pointing to a .pkl or .h5 model. Required when model_file is not uploaded.",
    )
    bg_file: Optional[bytes] = Field(
        None,
        description=(
            "Background reference CSV containing representative training rows. "
            "Required when any input feature has a non-numeric string value (categorical). "
            "Also enables DiCE counterfactual explanations."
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
            "'tabular' (default; sklearn/Keras estimator) or 'code_vulnerability' "
            "(a raw CodeBERT embeddings matrix used for k-NN prediction over source code)."
        ),
    )
    # Optional[bytes] so Pydantic doesn't reject the raw FileStorage object at
    # validation time. The actual file is read from request.files in the handler.
    model_file: Optional[bytes] = Field(
        None,
        description="Trained model binary (.pkl or .h5).",
    )
    reference_csv: Optional[bytes] = Field(
        None,
        description=(
            "Required when model_kind is 'code_vulnerability'. Labeled CSV with a "
            "METHOD_CHANGE_code column plus CVE/CWE/CVSS columns, used to build the "
            "nearest-neighbor reference database."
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
    filename:   str = Field(..., description="Sanitised filename saved under models/")
    kind:       Optional[str] = Field(None, description="'tabular' or 'code_vulnerability'")


class ErrorResponse(BaseModel):
    error: str = Field(..., description="Human-readable error message")


class HealthResponse(BaseModel):
    status: str = Field(..., description="'ok'")
