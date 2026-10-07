# XAI Manager (R28) — Technical Description for D4.1

---

## 1. Methodological Framework

### 1.1 Overview

The XAI Manager addresses a fundamental tension in operational machine learning systems: the higher the predictive capacity of a model, the less interpretable its decision logic tends to be. In the context of 5G network security — where detection models classify traffic anomalies, identify threatening network roles, and assess risk in near real-time — black-box outputs are operationally insufficient. Network operators need to understand *why* a model flags a particular host as high-risk, *which* traffic features are driving that classification, and *what* would have to change for a different decision to be reached.

The state of the art in Explainable AI has produced a range of post-hoc interpretation methods that can be applied without retraining or modifying the underlying model. The core methodological challenge addressed by this framework is fourfold:

1. **Model heterogeneity.** In realistic deployments, security teams use many different classifier families — from gradient-boosted trees and support vector machines to deep neural networks. A useful XAI framework must operate *across* all of these without requiring model-specific adaptations.
2. **Feature attribution consistency.** Individual XAI methods are grounded in different theoretical assumptions and answer subtly different questions. A single method applied in isolation risks producing misleading or incomplete explanations. Using complementary methods simultaneously provides cross-validation of feature importance.
3. **Interpretability for non-specialist users.** Security operators are not data scientists. The system must translate numerical Shapley values and linear approximation weights into plain-language narratives that can directly inform operational decisions.
4. **Regulatory compliance.** The EU AI Act (Article 13) and the ALTAI trustworthy AI criteria impose transparency requirements on high-risk AI systems. Explanations must be traceable, auditable, and persistently stored per inference.

### 1.2 Addressing the Challenges

**Challenge 1 — Model heterogeneity** is resolved by a *model-agnostic pipeline* built around a formal abstraction (`BaseExplainer`) through which every explanation method receives a standardised interface: a loaded model object, an encoded feature matrix, and a data context dictionary. The system auto-detects the model family at load time (`is_classifier`, `is_nn`, pipeline depth) and selects the computationally optimal explainer variant accordingly. For sklearn Pipelines containing preprocessing steps, the pipeline is automatically decomposed so that attributions reflect raw feature contributions rather than artefacts of internal transformations.

**Challenge 2 — Feature attribution consistency** is resolved by running *two theoretically orthogonal methods* simultaneously on every inference:
- **SHAP** (SHapley Additive exPlanations) delivers a globally consistent decomposition grounded in cooperative game theory, satisfying efficiency, symmetry, dummy, and additivity axioms. It answers: *what is the exact, globally calibrated contribution of each feature to this prediction relative to the model's average?*
- **LIME** (Local Interpretable Model-agnostic Explanations) fits a locally faithful linear surrogate in the neighbourhood of the specific instance. It answers: *in the region of input space closest to this observation, how does each feature influence the decision boundary?*

These two perspectives are preserved as separate, explicitly annotated sections in both the JSON and PDF outputs. When they agree, confidence in the attribution is high. When they diverge, that divergence is itself informative — it indicates regions of high model non-linearity.

**Challenge 3 — Interpretability for non-specialist users** is resolved through *automated narrative generation*. Rather than exposing raw numerical arrays, the system maps each method's output into structured English sentences: "The feature `networkRole = AMF` is the single largest factor *increasing* the predicted risk, contributing +2.3142 probability units above the model baseline." Zero-effect features (below 10⁻⁶ threshold) are suppressed to eliminate numerical noise from the narrative. Reports are generated in both machine-readable JSON (for integration and audit trails) and human-readable PDF (for operational use).

**Challenge 4 — Regulatory compliance** is resolved by *persistent, traceable report identifiers*. Every inference produces a unique `XAIR-YYYYMMDD-XXXXXX` identifier linking the input features, prediction, SHAP attributions, LIME weights, risk score, and report artefacts in both the file system and the relational database. Access is controlled via JWT-authenticated endpoints, and the report archive can be retrieved for downstream audit by the AI ATTESTOR component (Interface IF-XAI-01).

### 1.3 Scope and Design Boundaries

Three additional XAI methods — DiCE (counterfactual explanations), Anchors (rule-based explanations), and Integrated Gradients (gradient attribution for neural networks) — are implemented in the codebase but are not activated in the baseline execution module. This deliberate scoping decision reflects the operational constraints of D4.1:

- **DiCE** requires a real background distribution and is only meaningful for classifiers. It is conditionally activated when a background CSV is present.
- **Anchors** produces rule-based sufficient conditions and is activated only for classifiers with the Alibi library installed.
- **Integrated Gradients** requires differentiable neural network models (`.h5`/Keras); it is activated automatically when a neural network is detected.

Vision-focused methods (Grad-CAM, attention heatmaps) are architecturally inappropriate for tabular network telemetry and are excluded by design. This keeps the framework lightweight, avoids cross-domain mismatches, and meets the project's performance and operational constraints.

---

## 2. High-Level Specifications Analysis

### 2.1 Functional Requirements

| ID | Requirement | Implementation |
|----|-------------|----------------|
| FR-01 | Accept any scikit-learn-compatible serialised model (`.pkl`) or Keras neural network (`.h5`) | `xai.py`: `joblib.load()` / `tf.keras.models.load_model()` with automatic type detection |
| FR-02 | Accept structured feature inputs as JSON | `app.py`: `POST /api/v1/generate-report` multipart form with `json` field |
| FR-03 | Accept optional background reference CSV for categorical features and counterfactuals | `data_utils.py`: `load_and_encode_data()` |
| FR-04 | Generate SHAP feature attributions with auto-selected explainer | `shap_exp.py`: TreeExplainer / LinearExplainer / KernelExplainer |
| FR-05 | Generate LIME local linear approximation | `lime_exp.py`: `LimeTabularExplainer` |
| FR-06 | Generate DiCE counterfactual explanations (conditional) | `dice_exp.py`: activated when background CSV present and model is classifier |
| FR-07 | Generate Anchors rule-based explanations (conditional) | `anchors_exp.py`: activated for classifiers with Alibi installed |
| FR-08 | Generate Integrated Gradients attributions (conditional) | `ig_exp.py`: activated for `.h5` neural network models |
| FR-09 | Compute risk score and classification (LOW / MEDIUM / HIGH / CRITICAL) | `risk_assessment.py`: `total_risk = impact × likelihood` |
| FR-10 | Produce a PDF report with embedded visualisations | `report_generation.py`: FPDF2-based renderer |
| FR-11 | Produce a JSON report for machine consumption and audit | `xai.py`: structured dict serialised to `XAIR-*.json` |
| FR-12 | Store report metadata in persistent database | `models.py`, `Report` table; SQLAlchemy ORM |
| FR-13 | Expose authenticated REST API for report generation and retrieval | `app.py`: flask-openapi3 routes |
| FR-14 | Expose Swagger/OpenAPI documentation | `/api/docs/` — auto-generated by flask-openapi3 |
| FR-15 | Support async report generation via task queue | Celery 5 + Redis broker |
| FR-16 | Allow model upload to a persistent model library | `POST /api/v1/model-library/upload` |

### 2.2 Non-Functional Requirements

| ID | Requirement | Implementation |
|----|-------------|----------------|
| NFR-01 | Authentication: all API endpoints require valid JWT | Flask-JWT-Extended; cookie-based JWT with CSRF protection |
| NFR-02 | Authorisation: users may only retrieve their own reports | `verify_jwt_in_request()` + `current_user.id` check on every API route |
| NFR-03 | File upload limit: 200 MB | `MAX_CONTENT_LENGTH = 200 * 1024 * 1024` in `config.py` |
| NFR-04 | Token lifetime: 8 hours | `JWT_ACCESS_TOKEN_EXPIRES = timedelta(hours=8)` |
| NFR-05 | SSRF protection: model URLs validated against private/loopback ranges | `_is_safe_url()` in `app.py` using `ipaddress` |
| NFR-06 | Extensibility: new explainers added by subclassing `BaseExplainer` | `base_explainer.py` abstract class |
| NFR-07 | Deployability: full stack containerised | `dockerfile` + `docker-compose.yml` |
| NFR-08 | Database schema versioning | Flask-Migrate / Alembic |
| NFR-09 | OpenAPI 3.0 compliance | flask-openapi3 3.1; Pydantic v2 schemas |

### 2.3 System Constraints

- Models must be serialised with a compatible version of scikit-learn or TensorFlow/Keras.
- Background CSV (when provided) must contain the same columns as the input feature dictionary.
- The system does not maintain live connections to external ML production services; all model ingestion is manual and user-initiated.
- European locale numeric strings (comma decimal separator, e.g. `"161,77"`) are normalised automatically before encoding.

---

## 3. Architecture, Specification and Implementation of R28

### 3.1 Context Level Description

The Context diagram (C4 Level 1) shows the XAI Manager (R28) in relation to the actors and external systems that interact with it.

**Actors and systems:**

| Entity | Type | Role |
|--------|------|------|
| Security Analyst | Person | Uploads ML models and feature inputs; downloads and acts on XAI reports |
| XAI Manager (R28) | Software System (internal) | Core system: generates explainability reports, manages model library, computes risk scores |
| AI ATTESTOR | External Software System | Consumes XAI reports via REST API (IF-XAI-01) for attestation and compliance checks |
| CERTH Partner | External Organisation | Receives model files for research validation via secure manual transfer |

**Draw.io XML — Context Diagram:**

```xml
<mxfile host="app.diagrams.net" version="21.0.0">
  <diagram id="c4-context" name="C4 Context — XAI Manager R28">
    <mxGraphModel dx="1422" dy="762" grid="1" gridSize="10" guides="1"
                  tooltips="1" connect="1" arrows="1" fold="1" page="1"
                  pageScale="1" pageWidth="1169" pageHeight="827">
      <root>
        <mxCell id="0"/>
        <mxCell id="1" parent="0"/>

        <!-- ── Person: Security Analyst ── -->
        <mxCell id="10" value="&lt;b&gt;Security Analyst&lt;/b&gt;&lt;br/&gt;[Person]&lt;br/&gt;&lt;br/&gt;Network security engineer or operator who submits ML models, input features, and interprets XAI reports."
          style="shape=mxgraph.c4.person2;whiteSpace=wrap;html=1;fillColor=#08427b;fontColor=#ffffff;strokeColor=#052e56;fontSize=11;"
          vertex="1" parent="1">
          <mxGeometry x="60" y="280" width="160" height="160" as="geometry"/>
        </mxCell>

        <!-- ── System: XAI Manager R28 ── -->
        <mxCell id="20" value="&lt;b&gt;XAI Manager&lt;/b&gt;&lt;br/&gt;[Software System — R28]&lt;br/&gt;&lt;br/&gt;Generates model-agnostic explainability reports (SHAP, LIME) and risk assessments for ML models used in 5G network security."
          style="rounded=1;whiteSpace=wrap;html=1;fillColor=#1168bd;fontColor=#ffffff;strokeColor=#0e5ca8;arcSize=6;fontSize=11;"
          vertex="1" parent="1">
          <mxGeometry x="440" y="260" width="240" height="180" as="geometry"/>
        </mxCell>

        <!-- ── External: AI ATTESTOR ── -->
        <mxCell id="30" value="&lt;b&gt;AI ATTESTOR&lt;/b&gt;&lt;br/&gt;[External System]&lt;br/&gt;&lt;br/&gt;Consumes XAI reports for AI model attestation and regulatory compliance verification within the XTRUST-6G ecosystem."
          style="rounded=1;whiteSpace=wrap;html=1;fillColor=#6c8ebf;fontColor=#ffffff;strokeColor=#5a7aa8;arcSize=6;fontSize=11;"
          vertex="1" parent="1">
          <mxGeometry x="860" y="260" width="240" height="180" as="geometry"/>
        </mxCell>

        <!-- ── External: CERTH ── -->
        <mxCell id="40" value="&lt;b&gt;CERTH Partner&lt;/b&gt;&lt;br/&gt;[External Organisation]&lt;br/&gt;&lt;br/&gt;Receives model files for research validation. Transfer is manual and user-initiated via the XAI User Interface."
          style="rounded=1;whiteSpace=wrap;html=1;fillColor=#6c8ebf;fontColor=#ffffff;strokeColor=#5a7aa8;arcSize=6;fontSize=11;"
          vertex="1" parent="1">
          <mxGeometry x="440" y="540" width="240" height="160" as="geometry"/>
        </mxCell>

        <!-- ── Edges ── -->
        <mxCell id="50" value="Uploads model file and feature JSON;&lt;br/&gt;downloads PDF/JSON report&lt;br/&gt;[HTTPS, Browser UI]"
          style="edgeStyle=orthogonalEdgeStyle;html=1;fontSize=10;labelBackgroundColor=#ffffff;"
          edge="1" source="10" target="20" parent="1">
          <mxGeometry relative="1" as="geometry"/>
        </mxCell>
        <mxCell id="60" value="Sends XAI reports&lt;br/&gt;[REST API — IF-XAI-01]"
          style="edgeStyle=orthogonalEdgeStyle;html=1;fontSize=10;labelBackgroundColor=#ffffff;"
          edge="1" source="20" target="30" parent="1">
          <mxGeometry relative="1" as="geometry"/>
        </mxCell>
        <mxCell id="70" value="Shares model files on request&lt;br/&gt;[Secure manual transfer]"
          style="edgeStyle=orthogonalEdgeStyle;html=1;fontSize=10;dashed=1;labelBackgroundColor=#ffffff;"
          edge="1" source="20" target="40" parent="1">
          <mxGeometry relative="1" as="geometry"/>
        </mxCell>
      </root>
    </mxGraphModel>
  </diagram>
</mxfile>
```

---

### 3.2 Container Level Description

The Container diagram (C4 Level 2) decomposes the XAI Manager into its runtime containers. Each container is a separately deployable unit.

**Containers:**

| Container | Technology | Responsibility |
|-----------|-----------|----------------|
| Web Application | Flask 3 / Python | Handles HTTP requests, authenticates users, dispatches XAI tasks, serves reports |
| Task Worker | Celery 5 / Python | Executes XAI analysis asynchronously; runs SHAP, LIME, and report generation |
| Relational Database | PostgreSQL 15 | Persists user accounts and report metadata |
| Message Broker | Redis 7 | Queues Celery tasks and stores task results |
| File Store | Local filesystem (`models/`, `reports/`, `uploads/`) | Stores model files, generated PDF/JSON reports, and temporary uploads |

**Draw.io XML — Container Diagram:**

```xml
<mxfile host="app.diagrams.net" version="21.0.0">
  <diagram id="c4-container" name="C4 Container — XAI Manager R28">
    <mxGraphModel dx="1422" dy="762" grid="1" gridSize="10" guides="1"
                  tooltips="1" connect="1" arrows="1" fold="1" page="1"
                  pageScale="1" pageWidth="1169" pageHeight="827">
      <root>
        <mxCell id="0"/>
        <mxCell id="1" parent="0"/>

        <!-- ── System boundary ── -->
        <mxCell id="5" value="XAI Manager R28 — System Boundary"
          style="swimlane;startSize=30;fillColor=#f5f5f5;strokeColor=#666666;fontColor=#333333;fontStyle=1;fontSize=13;"
          vertex="1" parent="1">
          <mxGeometry x="20" y="20" width="1100" height="720" as="geometry"/>
        </mxCell>

        <!-- ── Person (outside boundary, but shown for context) ── -->
        <mxCell id="10" value="&lt;b&gt;Security Analyst&lt;/b&gt;&lt;br/&gt;[Person]"
          style="shape=mxgraph.c4.person2;whiteSpace=wrap;html=1;fillColor=#08427b;fontColor=#ffffff;strokeColor=#052e56;fontSize=10;"
          vertex="1" parent="1">
          <mxGeometry x="-200" y="280" width="140" height="140" as="geometry"/>
        </mxCell>

        <!-- ── Web Application ── -->
        <mxCell id="20" value="&lt;b&gt;Web Application&lt;/b&gt;&lt;br/&gt;[Container: Flask 3 / Python]&lt;br/&gt;&lt;br/&gt;Serves the browser UI and REST API. Authenticates users via Flask-Login + JWT. Dispatches XAI tasks via Celery. Exposes OpenAPI docs at /api/docs/."
          style="rounded=1;whiteSpace=wrap;html=1;fillColor=#1168bd;fontColor=#ffffff;strokeColor=#0e5ca8;arcSize=6;fontSize=10;"
          vertex="1" parent="5">
          <mxGeometry x="120" y="220" width="240" height="180" as="geometry"/>
        </mxCell>

        <!-- ── Task Worker ── -->
        <mxCell id="30" value="&lt;b&gt;Task Worker&lt;/b&gt;&lt;br/&gt;[Container: Celery 5 / Python]&lt;br/&gt;&lt;br/&gt;Picks up XAI jobs from the broker queue. Loads model, runs SHAP/LIME/DiCE/Anchors/IG, computes risk score, generates PDF and JSON reports."
          style="rounded=1;whiteSpace=wrap;html=1;fillColor=#1168bd;fontColor=#ffffff;strokeColor=#0e5ca8;arcSize=6;fontSize=10;"
          vertex="1" parent="5">
          <mxGeometry x="460" y="220" width="240" height="200" as="geometry"/>
        </mxCell>

        <!-- ── PostgreSQL ── -->
        <mxCell id="40" value="&lt;b&gt;Relational Database&lt;/b&gt;&lt;br/&gt;[Container: PostgreSQL 15]&lt;br/&gt;&lt;br/&gt;Stores user accounts (users table) and report metadata (reports table), including risk scores, paths to report files, and audit timestamps."
          style="shape=mxgraph.flowchart.database;whiteSpace=wrap;html=1;fillColor=#dae8fc;strokeColor=#6c8ebf;fontSize=10;"
          vertex="1" parent="5">
          <mxGeometry x="120" y="510" width="200" height="140" as="geometry"/>
        </mxCell>

        <!-- ── Redis ── -->
        <mxCell id="50" value="&lt;b&gt;Message Broker&lt;/b&gt;&lt;br/&gt;[Container: Redis 7]&lt;br/&gt;&lt;br/&gt;Queues XAI analysis tasks for the Celery worker. Also stores task result payloads for client polling."
          style="shape=mxgraph.flowchart.database;whiteSpace=wrap;html=1;fillColor=#d5e8d4;strokeColor=#82b366;fontSize=10;"
          vertex="1" parent="5">
          <mxGeometry x="460" y="510" width="200" height="140" as="geometry"/>
        </mxCell>

        <!-- ── File Store ── -->
        <mxCell id="60" value="&lt;b&gt;File Store&lt;/b&gt;&lt;br/&gt;[Container: Local Filesystem]&lt;br/&gt;&lt;br/&gt;models/ — uploaded model library (.pkl, .h5)&lt;br/&gt;reports/ — generated PDF and JSON reports&lt;br/&gt;uploads/ — temporary upload staging area"
          style="shape=mxgraph.flowchart.stored_data;whiteSpace=wrap;html=1;fillColor=#fff2cc;strokeColor=#d6b656;fontSize=10;"
          vertex="1" parent="5">
          <mxGeometry x="790" y="360" width="220" height="180" as="geometry"/>
        </mxCell>

        <!-- ── AI ATTESTOR (external) ── -->
        <mxCell id="70" value="&lt;b&gt;AI ATTESTOR&lt;/b&gt;&lt;br/&gt;[External System]"
          style="rounded=1;whiteSpace=wrap;html=1;fillColor=#6c8ebf;fontColor=#ffffff;strokeColor=#5a7aa8;arcSize=6;fontSize=10;"
          vertex="1" parent="5">
          <mxGeometry x="790" y="60" width="220" height="120" as="geometry"/>
        </mxCell>

        <!-- ── Edges ── -->
        <mxCell id="80" value="HTTPS requests / HTML responses"
          style="edgeStyle=orthogonalEdgeStyle;html=1;fontSize=9;exitX=0;exitY=0.5;entryX=0;entryY=0.5;"
          edge="1" source="10" target="20" parent="1">
          <mxGeometry relative="1" as="geometry"/>
        </mxCell>
        <mxCell id="81" value="Enqueues task [AMQP / Redis protocol]"
          style="edgeStyle=orthogonalEdgeStyle;html=1;fontSize=9;"
          edge="1" source="20" target="50" parent="5">
          <mxGeometry relative="1" as="geometry"/>
        </mxCell>
        <mxCell id="82" value="Consumes task [AMQP]"
          style="edgeStyle=orthogonalEdgeStyle;html=1;fontSize=9;"
          edge="1" source="50" target="30" parent="5">
          <mxGeometry relative="1" as="geometry"/>
        </mxCell>
        <mxCell id="83" value="Reads/writes metadata [SQL]"
          style="edgeStyle=orthogonalEdgeStyle;html=1;fontSize=9;"
          edge="1" source="20" target="40" parent="5">
          <mxGeometry relative="1" as="geometry"/>
        </mxCell>
        <mxCell id="84" value="Writes report metadata [SQL]"
          style="edgeStyle=orthogonalEdgeStyle;html=1;fontSize=9;"
          edge="1" source="30" target="40" parent="5">
          <mxGeometry relative="1" as="geometry"/>
        </mxCell>
        <mxCell id="85" value="Reads model; writes reports [filesystem I/O]"
          style="edgeStyle=orthogonalEdgeStyle;html=1;fontSize=9;"
          edge="1" source="30" target="60" parent="5">
          <mxGeometry relative="1" as="geometry"/>
        </mxCell>
        <mxCell id="86" value="Sends XAI report [REST — IF-XAI-01]"
          style="edgeStyle=orthogonalEdgeStyle;html=1;fontSize=9;"
          edge="1" source="20" target="70" parent="5">
          <mxGeometry relative="1" as="geometry"/>
        </mxCell>
      </root>
    </mxGraphModel>
  </diagram>
</mxfile>
```

---

### 3.3 Component Level Description

The Component diagram (C4 Level 3) zooms into the **Web Application** and **Task Worker** containers to show the internal components and their interactions.

#### 3.3.1 Web Application Components

| Component | File | Responsibility |
|-----------|------|----------------|
| Router / API Layer | `app.py` | Declares HTTP routes; enforces JWT/CSRF; validates uploads; dispatches Celery tasks |
| Authentication Module | `app.py` (Flask-Login + JWT) | Session management (Flask-Login) and stateless API auth (JWT cookies) |
| OpenAPI Schema Registry | `swagger_schemas.py` | Pydantic v2 models describing all request/response shapes; feeds Swagger UI |
| Configuration | `config.py` | Centralised environment-based configuration (DB URL, secrets, Celery broker, JWT lifetime) |
| ORM Models | `models.py` | SQLAlchemy definitions for `User` and `Report` tables |

#### 3.3.2 Task Worker Components

| Component | File | Responsibility |
|-----------|------|----------------|
| XAI Orchestrator | `analysis/xai.py` | Entry point for the Celery task; loads model, encodes data, sequences all explainers, triggers report generation |
| Data Utility | `analysis/data_utils.py` | Coerces feature types (including EU comma decimals), label-encodes categoricals, optionally generates synthetic background |
| SHAP Explainer | `analysis/xai_algos/shap_exp.py` | Auto-selects Tree/Linear/Kernel explainer; unwraps sklearn Pipelines; produces SHAP narrative and waterfall PNG |
| LIME Explainer | `analysis/xai_algos/lime_exp.py` | Fits local linear surrogate; produces LIME narrative and bar-chart PNG |
| DiCE Explainer | `analysis/xai_algos/dice_exp.py` | Generates diverse counterfactual scenarios (conditional on background CSV and classifier) |
| Anchors Explainer | `analysis/xai_algos/anchors_exp.py` | Produces high-precision IF-THEN rules (conditional on classifier and Alibi library) |
| IG Explainer | `analysis/xai_algos/ig_exp.py` | Computes Integrated Gradients attributions (conditional on Keras `.h5` model) |
| Risk Assessor | `analysis/risk_assessment.py` | Computes `total_risk = impact × likelihood`; classifies as LOW/MEDIUM/HIGH/CRITICAL |
| Report Generator | `analysis/report_generation.py` | Renders FPDF2-based PDF with institution logos, KPI cards, narratives, and embedded plots |
| Base Explainer | `analysis/xai_algos/base_explainer.py` | Abstract base class; defines `explain(output_dir, report_id) → dict` contract for all algorithms |

**Draw.io XML — Component Diagram:**

```xml
<mxfile host="app.diagrams.net" version="21.0.0">
  <diagram id="c4-component" name="C4 Component — Task Worker">
    <mxGraphModel dx="1422" dy="762" grid="1" gridSize="10" guides="1"
                  tooltips="1" connect="1" arrows="1" fold="1" page="1"
                  pageScale="1" pageWidth="1654" pageHeight="1169">
      <root>
        <mxCell id="0"/>
        <mxCell id="1" parent="0"/>

        <!-- ── Task Worker boundary ── -->
        <mxCell id="5" value="Task Worker — Celery / Python"
          style="swimlane;startSize=30;fillColor=#dae8fc;strokeColor=#6c8ebf;fontStyle=1;fontSize=13;"
          vertex="1" parent="1">
          <mxGeometry x="20" y="20" width="1580" height="1060" as="geometry"/>
        </mxCell>

        <!-- ── XAI Orchestrator ── -->
        <mxCell id="10" value="&lt;b&gt;XAI Orchestrator&lt;/b&gt;&lt;br/&gt;[Component: analysis/xai.py]&lt;br/&gt;&lt;br/&gt;Entry point for the Celery task. Loads the model, calls data_utils, runs all explainers in sequence (fault-tolerant), invokes risk assessor and report generator, persists results to DB."
          style="rounded=1;whiteSpace=wrap;html=1;fillColor=#1168bd;fontColor=#ffffff;strokeColor=#0e5ca8;arcSize=6;fontSize=10;"
          vertex="1" parent="5">
          <mxGeometry x="630" y="60" width="280" height="180" as="geometry"/>
        </mxCell>

        <!-- ── Data Utility ── -->
        <mxCell id="20" value="&lt;b&gt;Data Utility&lt;/b&gt;&lt;br/&gt;[Component: analysis/data_utils.py]&lt;br/&gt;&lt;br/&gt;Coerces feature types (incl. EU comma decimals). Label-encodes categorical features using background CSV. Generates synthetic background if none provided."
          style="rounded=1;whiteSpace=wrap;html=1;fillColor=#d5e8d4;strokeColor=#82b366;arcSize=6;fontSize=10;"
          vertex="1" parent="5">
          <mxGeometry x="100" y="60" width="240" height="180" as="geometry"/>
        </mxCell>

        <!-- ── Base Explainer ── -->
        <mxCell id="30" value="&lt;b&gt;Base Explainer (Abstract)&lt;/b&gt;&lt;br/&gt;[Component: xai_algos/base_explainer.py]&lt;br/&gt;&lt;br/&gt;Defines the explain(output_dir, report_id) → dict contract. All algorithm components inherit from this class."
          style="rounded=1;whiteSpace=wrap;html=1;fillColor=#fff2cc;strokeColor=#d6b656;arcSize=6;fontSize=10;"
          vertex="1" parent="5">
          <mxGeometry x="1220" y="60" width="260" height="160" as="geometry"/>
        </mxCell>

        <!-- ── SHAP Explainer ── -->
        <mxCell id="40" value="&lt;b&gt;SHAP Explainer&lt;/b&gt;&lt;br/&gt;[Component: xai_algos/shap_exp.py]&lt;br/&gt;&lt;br/&gt;Auto-selects Tree/Linear/Kernel explainer. Decomposes sklearn Pipelines. Produces signed feature attribution narrative and waterfall PNG."
          style="rounded=1;whiteSpace=wrap;html=1;fillColor=#f8cecc;strokeColor=#b85450;arcSize=6;fontSize=10;"
          vertex="1" parent="5">
          <mxGeometry x="100" y="340" width="240" height="180" as="geometry"/>
        </mxCell>

        <!-- ── LIME Explainer ── -->
        <mxCell id="50" value="&lt;b&gt;LIME Explainer&lt;/b&gt;&lt;br/&gt;[Component: xai_algos/lime_exp.py]&lt;br/&gt;&lt;br/&gt;Fits local linear surrogate in the neighbourhood of the instance. Handles categoricals and full pipeline predict functions. Produces weights narrative and bar-chart PNG."
          style="rounded=1;whiteSpace=wrap;html=1;fillColor=#f8cecc;strokeColor=#b85450;arcSize=6;fontSize=10;"
          vertex="1" parent="5">
          <mxGeometry x="400" y="340" width="240" height="180" as="geometry"/>
        </mxCell>

        <!-- ── DiCE Explainer ── -->
        <mxCell id="60" value="&lt;b&gt;DiCE Explainer&lt;/b&gt;&lt;br/&gt;[Component: xai_algos/dice_exp.py]&lt;br/&gt;&lt;br/&gt;Generates diverse counterfactual scenarios. Activated only when background CSV is present and model is a classifier."
          style="rounded=1;whiteSpace=wrap;html=1;fillColor=#e1d5e7;strokeColor=#9673a6;arcSize=6;fontSize=10;"
          vertex="1" parent="5">
          <mxGeometry x="700" y="340" width="220" height="180" as="geometry"/>
        </mxCell>

        <!-- ── Anchors Explainer ── -->
        <mxCell id="70" value="&lt;b&gt;Anchors Explainer&lt;/b&gt;&lt;br/&gt;[Component: xai_algos/anchors_exp.py]&lt;br/&gt;&lt;br/&gt;Produces high-precision IF-THEN rules (sufficient conditions for the prediction). Activated for classifiers with Alibi installed."
          style="rounded=1;whiteSpace=wrap;html=1;fillColor=#e1d5e7;strokeColor=#9673a6;arcSize=6;fontSize=10;"
          vertex="1" parent="5">
          <mxGeometry x="980" y="340" width="220" height="180" as="geometry"/>
        </mxCell>

        <!-- ── IG Explainer ── -->
        <mxCell id="80" value="&lt;b&gt;IG Explainer&lt;/b&gt;&lt;br/&gt;[Component: xai_algos/ig_exp.py]&lt;br/&gt;&lt;br/&gt;Computes Integrated Gradients attribution via TensorFlow GradientTape. Activated for .h5 Keras models only."
          style="rounded=1;whiteSpace=wrap;html=1;fillColor=#e1d5e7;strokeColor=#9673a6;arcSize=6;fontSize=10;"
          vertex="1" parent="5">
          <mxGeometry x="1260" y="340" width="220" height="180" as="geometry"/>
        </mxCell>

        <!-- ── Risk Assessor ── -->
        <mxCell id="90" value="&lt;b&gt;Risk Assessor&lt;/b&gt;&lt;br/&gt;[Component: analysis/risk_assessment.py]&lt;br/&gt;&lt;br/&gt;Computes total_risk = impact × likelihood (0–100). Classifies into LOW / MEDIUM / HIGH / CRITICAL tiers. Maps 5G network roles to criticality tiers (AMF, SMF, UPF = TIER_0_CORE)."
          style="rounded=1;whiteSpace=wrap;html=1;fillColor=#d5e8d4;strokeColor=#82b366;arcSize=6;fontSize=10;"
          vertex="1" parent="5">
          <mxGeometry x="100" y="640" width="260" height="200" as="geometry"/>
        </mxCell>

        <!-- ── Report Generator ── -->
        <mxCell id="100" value="&lt;b&gt;Report Generator&lt;/b&gt;&lt;br/&gt;[Component: analysis/report_generation.py]&lt;br/&gt;&lt;br/&gt;Renders FPDF2-based PDF with institution logos (UTH, XTRUST-6G), KPI risk cards, all SHAP/LIME narratives, and proportionally-scaled embedded plot images. Saves XAIR-*.pdf."
          style="rounded=1;whiteSpace=wrap;html=1;fillColor=#d5e8d4;strokeColor=#82b366;arcSize=6;fontSize=10;"
          vertex="1" parent="5">
          <mxGeometry x="500" y="640" width="260" height="200" as="geometry"/>
        </mxCell>

        <!-- ── Edges ── -->
        <mxCell id="e1" value="calls" style="edgeStyle=orthogonalEdgeStyle;html=1;fontSize=9;" edge="1" source="10" target="20" parent="5"><mxGeometry relative="1" as="geometry"/></mxCell>
        <mxCell id="e2" value="runs (all)" style="edgeStyle=orthogonalEdgeStyle;html=1;fontSize=9;" edge="1" source="10" target="40" parent="5"><mxGeometry relative="1" as="geometry"/></mxCell>
        <mxCell id="e3" value="" style="edgeStyle=orthogonalEdgeStyle;html=1;fontSize=9;" edge="1" source="10" target="50" parent="5"><mxGeometry relative="1" as="geometry"/></mxCell>
        <mxCell id="e4" value="(conditional)" style="edgeStyle=orthogonalEdgeStyle;html=1;fontSize=9;dashed=1;" edge="1" source="10" target="60" parent="5"><mxGeometry relative="1" as="geometry"/></mxCell>
        <mxCell id="e5" value="(conditional)" style="edgeStyle=orthogonalEdgeStyle;html=1;fontSize=9;dashed=1;" edge="1" source="10" target="70" parent="5"><mxGeometry relative="1" as="geometry"/></mxCell>
        <mxCell id="e6" value="(NN only)" style="edgeStyle=orthogonalEdgeStyle;html=1;fontSize=9;dashed=1;" edge="1" source="10" target="80" parent="5"><mxGeometry relative="1" as="geometry"/></mxCell>
        <mxCell id="e7" value="calls" style="edgeStyle=orthogonalEdgeStyle;html=1;fontSize=9;" edge="1" source="10" target="90" parent="5"><mxGeometry relative="1" as="geometry"/></mxCell>
        <mxCell id="e8" value="calls" style="edgeStyle=orthogonalEdgeStyle;html=1;fontSize=9;" edge="1" source="10" target="100" parent="5"><mxGeometry relative="1" as="geometry"/></mxCell>
        <mxCell id="e9" value="inherits" style="edgeStyle=orthogonalEdgeStyle;html=1;fontSize=9;dashed=1;endArrow=open;" edge="1" source="40" target="30" parent="5"><mxGeometry relative="1" as="geometry"/></mxCell>
        <mxCell id="e10" value="inherits" style="edgeStyle=orthogonalEdgeStyle;html=1;fontSize=9;dashed=1;endArrow=open;" edge="1" source="50" target="30" parent="5"><mxGeometry relative="1" as="geometry"/></mxCell>
        <mxCell id="e11" value="inherits" style="edgeStyle=orthogonalEdgeStyle;html=1;fontSize=9;dashed=1;endArrow=open;" edge="1" source="60" target="30" parent="5"><mxGeometry relative="1" as="geometry"/></mxCell>
        <mxCell id="e12" value="inherits" style="edgeStyle=orthogonalEdgeStyle;html=1;fontSize=9;dashed=1;endArrow=open;" edge="1" source="70" target="30" parent="5"><mxGeometry relative="1" as="geometry"/></mxCell>
        <mxCell id="e13" value="inherits" style="edgeStyle=orthogonalEdgeStyle;html=1;fontSize=9;dashed=1;endArrow=open;" edge="1" source="80" target="30" parent="5"><mxGeometry relative="1" as="geometry"/></mxCell>
      </root>
    </mxGraphModel>
  </diagram>
</mxfile>
```

---

## 4. Deployment, Installation and User Guide

### 4.1 Prerequisites

| Requirement | Version | Notes |
|-------------|---------|-------|
| Python | 3.11 or 3.12 | 3.13 supported with minor caveats |
| PostgreSQL | 15+ | Can run locally or via Docker |
| Redis | 7+ | Required for async task mode; not required in eager/dev mode |
| Docker + Docker Compose | 24+ / 2.24+ | Optional but strongly recommended for production |
| pip | 23+ | Package installation |

### 4.2 Local Development Installation

**Step 1 — Clone the repository and create the virtual environment:**

```bash
git clone <repository-url> xai-manager
cd xai-manager
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

**Step 2 — Install dependencies:**

```bash
pip install -r requirements.txt
```

> **Note:** TensorFlow, SHAP, and DiCE-ML are large packages. On first install this can take 5–10 minutes.

**Step 3 — Configure environment variables:**

Copy `.env.example` to `.env` and edit:

```env
SECRET_KEY=your-unique-secret-key-here
JWT_SECRET_KEY=your-unique-jwt-key-here
DATABASE_URL=postgresql://postgres:yourpassword@localhost:5432/XAI
CELERY_BROKER_URL=memory://           # Use redis://localhost:6379/0 in production
CELERY_RESULT_BACKEND=cache+memory:// # Use redis://localhost:6379/0 in production
FLASK_DEBUG=false
```

**Step 4 — Initialise the database:**

```bash
# Create the XAI database in PostgreSQL first
psql -U postgres -c "CREATE DATABASE \"XAI\";"

# Run migrations
flask db upgrade

# Create the default admin user
psql -U postgres -d XAI -f seed.sql
```

> **Important:** The default credentials (`admin` / `admin123`) must be changed immediately after first login. Use `hash_password.py` to generate a new hash:
> ```bash
> python hash_password.py
> ```

**Step 5 — Start the application:**

```bash
python app.py
```

The application will be available at `http://localhost:5000`. The Swagger/OpenAPI documentation is at `http://localhost:5000/api/docs/`.

### 4.3 Production Deployment with Docker Compose

**Step 1 — Set environment variables:**

```bash
cp .env.example .env
# Edit .env with production secrets (never commit .env to git)
```

**Step 2 — Start all services:**

```bash
docker compose up -d --build
```

This starts four containers:
- `xai-web` — Flask web application (port 5000)
- `xai-worker` — Celery task worker
- `xai-db` — PostgreSQL database
- `xai-redis` — Redis message broker

**Step 3 — Run migrations inside the container:**

```bash
docker compose exec xai-web flask db upgrade
docker compose exec xai-web psql -f seed.sql  # or apply via psql directly
```

**Step 4 — Verify deployment:**

```bash
curl http://localhost:5000/health
# Expected: {"status": "ok"}
```

### 4.4 User Guide

#### 4.4.1 Logging In

Navigate to `http://<host>:5000/login`. Enter your username and password. On successful authentication, a JWT cookie is set automatically and you are redirected to the main dashboard. The session remains valid for 8 hours.

#### 4.4.2 Generating an XAI Report

On the main dashboard (`/`):

1. **Enter feature values** in the JSON input editor. Features must be a JSON object:
   ```json
   {
     "features": {
       "networkRole": "AMF",
       "roleConfidence": 0.95,
       "ipAddress": "192.168.1.50",
       "impactValue": 8.5,
       "likelihoodValue": 7.0
     }
   }
   ```
   > European comma decimal separators (e.g., `"161,77"`) are accepted and normalised automatically.

2. **Upload a model file** (`.pkl` or `.h5`, max 200 MB) **or** provide a public model URL.

3. **Optionally upload a background CSV.** This is required when any feature value is categorical (non-numeric). It enables DiCE counterfactual explanations.

4. Click **Generate Report**. If Celery/Redis is configured, the report is generated asynchronously and the UI polls for completion every 3 seconds. In development (eager mode), the report is generated synchronously.

5. Once complete, **download links** appear for the JSON report (machine-readable) and the PDF report (human-readable).

#### 4.4.3 Using the Model Library

Navigate to `/model-library`. Enter a model name, optional description, and upload the model file. The model is saved under `models/<slug>.<ext>` and its metadata is written to `models/meta/<slug>.meta.json`.

Model files stored in the library can be selected for report generation without re-uploading, reducing friction for repeated analyses.

#### 4.4.4 Reading the XAI Report

The PDF report contains:
- **Risk Prediction Summary** — predicted output, total risk score (`impact × likelihood`), risk classification, and 5G network function criticality tier.
- **SHAP Narrative** — ranked list of features with their exact Shapley value contributions, expressed as signed magnitudes relative to the model baseline.
- **LIME Narrative** — ranked list of features with their local linear approximation weights, indicating directional influence in the neighbourhood of the input.
- **SHAP Waterfall Chart** — visual additive decomposition from baseline to final prediction.
- **LIME Bar Chart** — horizontal bar chart of local feature weights.
- **Supplementary explanations** — DiCE counterfactual, Anchors rule, and Integrated Gradients narrative (when applicable).

---

## 5. Communication Interfaces

### 5.1 Interface IF-XAI-01 — XAI Manager to AI ATTESTOR

| Field | Value |
|-------|-------|
| **Interface ID** | IF-XAI-01 |
| **Type** | External |
| **Direction** | XAI Manager (R28) → AI ATTESTOR |
| **Protocol** | REST over HTTPS |
| **Data format** | JSON |
| **Authentication** | JWT Bearer token (to be agreed with AI ATTESTOR team) |
| **Trigger** | On completion of a successful XAI report generation |

**Description:**
Upon successful generation of an XAI report, the XAI Manager sends the report payload to the AI ATTESTOR endpoint. The payload includes the unique report identifier, the structured explanations, and the risk classification, enabling the AI ATTESTOR to perform compliance verification and model attestation without rerunning inference.

**Transmitted payload structure:**

```json
{
  "reportId": "XAIR-20260604-A1B2C3",
  "generated_at": "2026-06-04T21:45:32Z",
  "input_features": {
    "networkRole": "AMF",
    "roleConfidence": 0.95,
    "ipAddress": "192.168.1.50",
    "impactValue": 8.5,
    "likelihoodValue": 7.0
  },
  "prediction": {
    "class": 1,
    "confidence": 0.9200
  },
  "risk_assessment": {
    "impact": 8.5,
    "likelihood": 7.0,
    "total_risk": 59.5,
    "risk_class": "CRITICAL"
  },
  "explanations": {
    "shap": {
      "narrative": "The feature 'networkRole = AMF' is the single largest factor increasing the predicted risk, contributing +2.3142 probability units above the model baseline...",
      "feature_weights": {
        "networkRole": 2.3142,
        "roleConfidence": 0.8754,
        "ipAddress": -0.1230,
        "impactValue": 1.0021,
        "likelihoodValue": 0.9543
      },
      "plot_url": "/reports/XAIR-20260604-A1B2C3_shap.png"
    },
    "lime": {
      "narrative": "Locally, 'networkRole = AMF' contributes the most to the high-risk prediction, with a local weight of +1.8421...",
      "feature_weights": {
        "networkRole": 1.8421,
        "roleConfidence": 0.7632,
        "impactValue": 0.9871,
        "likelihoodValue": 0.8210,
        "ipAddress": -0.0991
      },
      "plot_url": "/reports/XAIR-20260604-A1B2C3_lime.png"
    }
  },
  "pdf_url": "/reports/XAIR-20260604-A1B2C3.pdf",
  "json_url": "/reports/XAIR-20260604-A1B2C3.json"
}
```

> **Note on `plot_url` and `pdf_url`:** These are server-relative paths. The AI ATTESTOR must resolve them against the XAI Manager base URL (e.g., `https://xai-manager.xtrust6g.eu`) to retrieve the artefacts via authenticated `GET /reports/<filename>` requests.

---

### 5.2 Interface IF-XAI-02 — User Interface (Internal)

| Field | Value |
|-------|-------|
| **Interface ID** | IF-XAI-02 |
| **Type** | Internal |
| **Direction** | Browser ↔ Flask Web Application |
| **Protocol** | HTTPS |
| **Data format** | Multipart form data (upload), JSON (API responses), HTML (UI) |
| **Authentication** | JWT cookie (`access_token_cookie`) + CSRF token (`X-CSRF-TOKEN` header) |

**Endpoints exposed:**

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/login` | Login form |
| `POST` | `/login` | Authenticate; sets JWT cookie |
| `GET` | `/logout` | Clears session and JWT cookie |
| `GET` | `/` | Main analysis dashboard |
| `GET` | `/model-library` | Model upload page |
| `POST` | `/api/v1/generate-report` | Submit XAI analysis job |
| `GET` | `/api/v1/task-status/{task_id}` | Poll async task status |
| `POST` | `/api/v1/model-library/upload` | Upload model to library |
| `GET` | `/reports/{filename}` | Download generated report artefact |
| `GET` | `/health` | Health check (no auth) |
| `GET` | `/api/docs/` | Swagger UI (requires login) |

---

### 5.3 Interface IF-XAI-03 — Data Governance (Model Upload)

| Field | Value |
|-------|-------|
| **Interface ID** | IF-XAI-03 |
| **Type** | Internal (user-driven) |
| **Direction** | Model Owner → XAI Manager |
| **Protocol** | HTTPS multipart form upload |
| **Max payload** | 200 MB |
| **Supported formats** | `.pkl` (scikit-learn, joblib), `.h5` (Keras/TensorFlow) |

**Description:**
The framework operates as an isolated ecosystem and does not maintain automated or direct programmatic connections to external ML production systems. Model ingestion relies entirely on a secure, user-driven workflow. Model owners upload their pre-trained files exclusively through the XAI User Interface (`POST /api/v1/model-library/upload`). Once a model asset is submitted, it is contained within the platform environment for local explanation workflows, or it can be manually shared with CERTH upon request. This interface-mediated approach guarantees strict data governance and eliminates the attack surface associated with automated model-pull pipelines.

---

*Document prepared for EU-funded project XTRUST-6G — Deliverable D4.1.*
*XAI Manager component (R28) — Technical Description.*
