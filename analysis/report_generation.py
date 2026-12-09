from fpdf import FPDF
from fpdf.enums import XPos, YPos
from pathlib import Path
import matplotlib

matplotlib.use("Agg")

# DejaVu Sans ships with every matplotlib installation — use it for full Unicode support.
_MPL_FONTS = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
_FONT_REGULAR = str(_MPL_FONTS / "DejaVuSans.ttf")
_FONT_BOLD    = str(_MPL_FONTS / "DejaVuSans-Bold.ttf")
_FONT_ITALIC  = str(_MPL_FONTS / "DejaVuSans-Oblique.ttf")

# --- Design Configuration ---
COLOR_NAVY = (68, 13, 104)  # Deep Navy Blue for headers and structural accents
COLOR_SLATE = (80, 90, 80)  # Slate Gray for readable body text
COLOR_CARD_BG = (245, 247, 250)  # Light cool-gray background for KPI summary cards
COLOR_CARD_BORDER = (200, 205, 215)


class PDFReport(FPDF):
    def header(self):
        # Configure file paths for both potential branding assets
        logo_left = Path("assets/UTH-logo.png")
        logo_right = Path("assets/XTRUST-6G_LOGO.png")

        has_left = logo_left.exists()
        has_right = logo_right.exists()

        # 1. Render branding logos if they exist on disk
        if has_left:
            self.image(str(logo_left), x=20, y=10, h=12)
        if has_right:
            # Render right logo at X=170, leaving a clean margin before the X=190 border limit
            self.image(str(logo_right), x=170, y=10, h=12)

        # 2. Align and draw the title text (Fixes the visual overlap slice)
        self.set_y(11)
        self.set_font("DejaVu", "B", 14)
        self.set_text_color(*COLOR_NAVY)

        if has_left and has_right:
            # Center the title dynamically in the middle of both logos
            self.set_x(55)
            self.cell(
                100,
                10,
                "XAI Risk Assessment Report",
                align="C",
                new_x=XPos.LMARGIN,
                new_y=YPos.NEXT,
            )
        elif has_left:
            # Flush title text to the right if only the left logo is active
            self.set_x(60)
            self.cell(
                130,
                10,
                "XAI Risk Assessment Report",
                align="R",
                new_x=XPos.LMARGIN,
                new_y=YPos.NEXT,
            )
        elif has_right:
            # Flush title text to the left if only the right logo is active
            self.set_x(20)
            self.cell(
                145,
                10,
                "XAI Risk Assessment Report",
                align="L",
                new_x=XPos.LMARGIN,
                new_y=YPos.NEXT,
            )
        else:
            # Universal fallback centering if zero branding assets are uploaded
            self.cell(
                0,
                10,
                "XAI Risk Assessment Report",
                align="C",
                new_x=XPos.LMARGIN,
                new_y=YPos.NEXT,
            )

        # 3. Draw a structural accent line completely clear of the text zone
        self.set_draw_color(*COLOR_NAVY)
        self.set_line_width(0.6)
        self.line(20, 26, 190, 26)

        # Establish layout padding space below the header bounds
        self.set_y(34)

    def footer(self):
        self.set_y(-15)
        self.set_font("DejaVu", "I", 8)
        self.set_text_color(*COLOR_SLATE)
        self.cell(0, 10, f"Page {self.page_no()}", align="C")


def _sanitize_text(text: str) -> str:
    return text.replace("**", "")


def generate_pdf_report(report_data: dict, filepath: Path):
    """
    Generates an eye-catching, enterprise-grade PDF report embedding dynamic
    metadata cards, structured typographic hierarchies, and scaled XAI plots.
    """
    pdf = PDFReport()
    pdf.set_margins(20, 20, 20)
    pdf.add_font("DejaVu", "",  _FONT_REGULAR)
    pdf.add_font("DejaVu", "B", _FONT_BOLD)
    pdf.add_font("DejaVu", "I", _FONT_ITALIC)
    pdf.add_page()

    report_id = report_data.get("reportId", "N/A")
    prediction = report_data.get("prediction", "N/A")

    # --- 1. KPI Analytics Summary Card ---
    current_y = pdf.get_y()
    card_height = 24

    # Draw background container box for the card metrics
    pdf.set_fill_color(*COLOR_CARD_BG)
    pdf.set_draw_color(*COLOR_CARD_BORDER)
    pdf.set_line_width(0.3)
    pdf.rect(20, current_y, 170, card_height, style="FD")

    # Render Left Column Content: Identifier Meta Tracking
    pdf.set_xy(25, current_y + 4)
    pdf.set_font("DejaVu", "B", 8)
    pdf.set_text_color(*COLOR_SLATE)
    pdf.cell(85, 4, "REPORT IDENTIFIER", new_x=XPos.RIGHT, new_y=YPos.NEXT)
    pdf.set_x(25)
    pdf.set_font("DejaVu", "B", 11)
    pdf.set_text_color(*COLOR_NAVY)
    pdf.cell(85, 6, str(report_id))

    # Render Right Column Content: Bold Focal Target Output Numeric Card
    pdf.set_xy(115, current_y + 4)
    pdf.set_font("DejaVu", "B", 8)
    pdf.set_text_color(*COLOR_SLATE)
    pdf.cell(
        70, 4, "TARGET PREDICTION OUTPUT", align="R", new_x=XPos.RIGHT, new_y=YPos.NEXT
    )
    pdf.set_x(115)
    pdf.set_font("DejaVu", "B", 14)
    pdf.set_text_color(*COLOR_NAVY)
    pdf.cell(
        70,
        6,
        (
            f"{prediction:.1f}"
            if isinstance(prediction, (int, float))
            else str(prediction)
        ),
        align="R",
    )

    # Push vertical layout tracking past the bottom edge of the summary card block
    pdf.set_xy(20, current_y + card_height + 10)

    # --- 1b. Flat Local Neighborhood Warning (only when SHAP/LIME found zero sensitivity) ---
    flat_warning = report_data.get("flat_neighborhood_warning")
    if flat_warning:
        warn_y = pdf.get_y()
        pdf.set_fill_color(255, 251, 235)  # pale amber
        pdf.set_draw_color(217, 119, 6)  # amber border
        pdf.set_line_width(0.3)
        pdf.set_xy(20, warn_y)
        pdf.set_font("DejaVu", "B", 9)
        pdf.set_text_color(146, 64, 14)  # dark amber
        pdf.multi_cell(170, 5, f"Warning: {flat_warning}", border=1, fill=True)
        pdf.set_text_color(*COLOR_SLATE)
        pdf.ln(4)

    # --- 2. Baseline Comparison Section (only when baseline exists) ---
    bc = report_data.get("baseline_comparison", {})
    if bc.get("has_baseline") and bc.get("anomaly_score") is not None:
        pdf.set_font("DejaVu", "B", 13)
        pdf.set_text_color(*COLOR_NAVY)
        pdf.cell(0, 8, "Baseline Comparison", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.ln(1)

        score = bc["anomaly_score"]
        pred_cls = bc.get("predicted_class", "?")
        pdf.set_font("DejaVu", "", 10)
        pdf.set_text_color(*COLOR_SLATE)
        pdf.multi_cell(
            0, 6,
            f"Predicted class: {pred_cls}   |   Anomaly Score: {score:.4f}"
            "  (0 = identical to baseline, 1 = maximum deviation)"
        )
        pdf.ln(3)

        deviations = bc.get("top_deviations", [])
        if deviations:
            col_widths = [70, 30, 30, 35]
            headers = ["Feature", "Input", "Baseline", "Deviation"]
            pdf.set_font("DejaVu", "B", 8)
            pdf.set_fill_color(*COLOR_CARD_BG)
            pdf.set_draw_color(*COLOR_CARD_BORDER)
            pdf.set_line_width(0.2)
            for w, h in zip(col_widths, headers):
                pdf.cell(w, 6, h, border=1, fill=True, new_x=XPos.RIGHT, new_y=YPos.LAST)
            pdf.ln()

            pdf.set_font("DejaVu", "", 8)
            COLOR_AMBER = (251, 191, 36)
            for row in deviations:
                dev = row["relative_deviation"]
                fill_amber = dev > 2.0
                pdf.set_fill_color(*(COLOR_AMBER if fill_amber else (255, 255, 255)))

                def _fmt(v):
                    try:
                        return f"{float(v):.4f}"
                    except (TypeError, ValueError):
                        return str(v)

                cells = [
                    str(row["feature"])[:38],
                    _fmt(row["input_value"]),
                    _fmt(row["baseline_value"]),
                    f"{dev:.4f}",
                ]
                for w, val in zip(col_widths, cells):
                    pdf.cell(w, 5, val, border=1, fill=fill_amber,
                             new_x=XPos.RIGHT, new_y=YPos.LAST)
                pdf.ln()

        llm_analysis = bc.get("llm_analysis")
        if llm_analysis:
            pdf.ln(3)
            pdf.set_font("DejaVu", "I", 9)
            pdf.set_text_color(*COLOR_SLATE)
            pdf.multi_cell(0, 5, _sanitize_text(str(llm_analysis)))

        pdf.ln(6)

    # --- 3. LLM Algorithm Advisory ---
    llm_adv = report_data.get("llm_advisory")
    if llm_adv and isinstance(llm_adv.get("recommended"), list):
        pdf.set_font("DejaVu", "B", 13)
        pdf.set_text_color(*COLOR_NAVY)
        pdf.cell(0, 8, "LLM Algorithm Advisory", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.ln(1)

        rec_str = ", ".join(llm_adv.get("recommended", [])) or "none"
        skip_str = ", ".join(llm_adv.get("skip", [])) or "none"
        pdf.set_font("DejaVu", "B", 9)
        pdf.set_text_color(*COLOR_SLATE)
        pdf.cell(30, 5, "Recommended:", new_x=XPos.RIGHT, new_y=YPos.LAST)
        pdf.set_font("DejaVu", "", 9)
        pdf.cell(0, 5, rec_str, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.set_font("DejaVu", "B", 9)
        pdf.cell(30, 5, "Skipped:", new_x=XPos.RIGHT, new_y=YPos.LAST)
        pdf.set_font("DejaVu", "", 9)
        pdf.cell(0, 5, skip_str, new_x=XPos.LMARGIN, new_y=YPos.NEXT)

        rationale = llm_adv.get("rationale", "")
        if rationale:
            pdf.ln(2)
            pdf.set_font("DejaVu", "I", 9)
            pdf.set_text_color(*COLOR_SLATE)
            pdf.multi_cell(0, 5, _sanitize_text(str(rationale)))

        pdf.ln(5)

    # --- 4. SHAP/LIME Consistency Check ---
    cc = report_data.get("xai_consistency")
    if cc and cc.get("consistency_score") is not None:
        pdf.set_font("DejaVu", "B", 13)
        pdf.set_text_color(*COLOR_NAVY)
        pdf.cell(0, 8, "SHAP / LIME Consistency", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.ln(1)

        score_pct = int(round(cc["consistency_score"] * 100))
        pdf.set_font("DejaVu", "", 10)
        pdf.set_text_color(*COLOR_SLATE)
        pdf.multi_cell(
            0, 6,
            f"Feature overlap (top-5): {score_pct}%   "
            f"SHAP top: {', '.join(cc.get('shap_top', [])[:5])}   "
            f"LIME top: {', '.join(cc.get('lime_top', [])[:5])}",
        )

        disagreements = cc.get("disagreements", [])
        if disagreements:
            pdf.ln(1)
            pdf.set_font("DejaVu", "B", 9)
            pdf.set_text_color(217, 119, 6)  # amber text for disagreements
            pdf.multi_cell(
                0, 5,
                f"Disagreements (high SHAP rank, low LIME rank): {', '.join(disagreements)}"
            )

        shap_unc = report_data.get("shap_uncertainty", {})
        if shap_unc:
            top_feat = max(shap_unc, key=lambda k: shap_unc[k])
            pdf.ln(1)
            pdf.set_font("DejaVu", "I", 9)
            pdf.set_text_color(*COLOR_SLATE)
            n_boot = len(shap_unc)
            pdf.cell(
                0, 5,
                f"SHAP bootstrap uncertainty (N=20): largest ±{shap_unc[top_feat]:.4f} on '{top_feat}'.",
                new_x=XPos.LMARGIN, new_y=YPos.NEXT,
            )

        pdf.ln(5)

    # --- 5. XAI Rationale Section ---
    pdf.set_font("DejaVu", "B", 13)
    pdf.set_text_color(*COLOR_NAVY)
    pdf.cell(
        0, 8, "Explainable AI (XAI) Rationale", new_x=XPos.LMARGIN, new_y=YPos.NEXT
    )
    pdf.ln(2)

    xai_data = report_data.get("xai_rationale", {})
    raw_narrative = xai_data.get("narrative", "No explanation available.")
    clean_narrative = _sanitize_text(raw_narrative)

    pdf.set_font("DejaVu", "", 10)
    pdf.set_text_color(*COLOR_SLATE)
    pdf.multi_cell(0, 5.5, clean_narrative)
    pdf.ln(5)

    # --- 3. Embedded Visualization Plots (each with a how-to-read / what-it-shows caption) ---
    plots = report_data.get("plots", {})
    captions = report_data.get("plot_captions") or {}
    output_dir = filepath.parent

    for algo_name, plot_filename in plots.items():
        plot_path = output_dir / Path(plot_filename).name
        if not plot_path.exists():
            continue

        pdf.add_page()
        pdf.set_font("DejaVu", "B", 13)
        pdf.set_text_color(*COLOR_NAVY)
        pdf.cell(
            0,
            8,
            f"{algo_name.upper()} Visual Explanation Mapping",
            new_x=XPos.LMARGIN,
            new_y=YPos.NEXT,
        )
        pdf.ln(6)

        _place_image(pdf, plot_path, width=170, caption=captions.get(algo_name))

    pdf.output(str(filepath))


def generate_code_vuln_pdf_report(report_data: dict, filepath: Path):
    """
    Renders the PDF for a code-vulnerability (CodeBERT k-NN) prediction.
    Distinct from generate_pdf_report because the underlying model has no
    SHAP/LIME attributions — the "explanation" is the nearest-neighbor
    evidence itself, so this lays out a severity summary, a CVSS metrics
    table, and a table of the most similar historical CVEs instead.
    """
    pdf = PDFReport()
    pdf.set_margins(20, 20, 20)
    pdf.add_font("DejaVu", "",  _FONT_REGULAR)
    pdf.add_font("DejaVu", "B", _FONT_BOLD)
    pdf.add_font("DejaVu", "I", _FONT_ITALIC)
    pdf.add_page()

    report_id = report_data.get("reportId", "N/A")
    prediction = report_data.get("prediction", {})
    severity = prediction.get("severity_score", {})
    base_severity = prediction.get("predicted_base_severity", "N/A")

    # --- 1. KPI Summary Card ---
    current_y = pdf.get_y()
    card_height = 24
    pdf.set_fill_color(*COLOR_CARD_BG)
    pdf.set_draw_color(*COLOR_CARD_BORDER)
    pdf.set_line_width(0.3)
    pdf.rect(20, current_y, 170, card_height, style="FD")

    pdf.set_xy(25, current_y + 4)
    pdf.set_font("DejaVu", "B", 8)
    pdf.set_text_color(*COLOR_SLATE)
    pdf.cell(85, 4, "REPORT IDENTIFIER", new_x=XPos.RIGHT, new_y=YPos.NEXT)
    pdf.set_x(25)
    pdf.set_font("DejaVu", "B", 11)
    pdf.set_text_color(*COLOR_NAVY)
    pdf.cell(85, 6, str(report_id))

    pdf.set_xy(115, current_y + 4)
    pdf.set_font("DejaVu", "B", 8)
    pdf.set_text_color(*COLOR_SLATE)
    pdf.cell(70, 4, "PREDICTED SEVERITY", align="R", new_x=XPos.RIGHT, new_y=YPos.NEXT)
    pdf.set_x(115)
    pdf.set_font("DejaVu", "B", 14)
    pdf.set_text_color(*COLOR_NAVY)
    score_str = f"{severity.get('average'):.1f}" if severity.get("average") is not None else "N/A"
    pdf.cell(70, 6, f"{base_severity}  ({score_str}/10)", align="R")

    pdf.set_xy(20, current_y + card_height + 10)

    # --- 2. Reference-set disclosure ---
    pdf.set_font("DejaVu", "I", 8)
    pdf.set_text_color(*COLOR_SLATE)
    pdf.multi_cell(
        0, 5,
        f"Prediction derived from the {prediction.get('k', 'N/A')} nearest neighbors "
        f"among a reference set of {prediction.get('reference_set_size', 'N/A')} labeled "
        f"historical vulnerability fixes. Query code: {prediction.get('token_count', 'N/A')} tokens"
        + (" (truncated to model's 512-token limit)." if prediction.get("truncated") else "."),
    )
    pdf.ln(4)

    # --- 3. CVSS Metrics Table ---
    pdf.set_font("DejaVu", "B", 13)
    pdf.set_text_color(*COLOR_NAVY)
    pdf.cell(0, 8, "Predicted CVSS Metrics", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.ln(1)

    _METRIC_LABELS = [
        ("severity_score", "Base Score"),
        ("base_severity", "Base Severity"),
        ("attack_vector", "Attack Vector"),
        ("attack_complexity", "Attack Complexity"),
        ("privileges_required", "Privileges Required"),
        ("user_interaction", "User Interaction"),
        ("scope", "Scope"),
        ("confidentiality_impact", "Confidentiality Impact"),
        ("integrity_impact", "Integrity Impact"),
        ("availability_impact", "Availability Impact"),
    ]

    col_widths = [55, 35, 35, 45]
    headers = ["Metric", "Average", "Std Dev", "Neighbor Values"]
    pdf.set_font("DejaVu", "B", 8)
    pdf.set_fill_color(*COLOR_CARD_BG)
    pdf.set_draw_color(*COLOR_CARD_BORDER)
    pdf.set_line_width(0.2)
    for w, h in zip(col_widths, headers):
        pdf.cell(w, 6, h, border=1, fill=True, new_x=XPos.RIGHT, new_y=YPos.LAST)
    pdf.ln()

    pdf.set_font("DejaVu", "", 8)
    for key, label in _METRIC_LABELS:
        m = prediction.get(key)
        if not m:
            continue
        avg = m.get("average")
        std = m.get("std")
        values_str = ", ".join(str(v) for v in m.get("values", []) if v is not None)[:60]
        cells = [
            label,
            f"{avg:.3f}" if isinstance(avg, (int, float)) else "N/A",
            f"{std:.3f}" if isinstance(std, (int, float)) else "N/A",
            values_str,
        ]
        for w, val in zip(col_widths, cells):
            pdf.cell(w, 5, val, border=1, new_x=XPos.RIGHT, new_y=YPos.LAST)
        pdf.ln()

    pdf.ln(6)

    # --- 4. Nearest-Neighbor Evidence Table ---
    neighbors = prediction.get("neighbors", [])
    if neighbors:
        pdf.set_font("DejaVu", "B", 13)
        pdf.set_text_color(*COLOR_NAVY)
        pdf.cell(0, 8, "Nearest-Neighbor Evidence (the explanation)", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.ln(1)

        col_widths = [30, 25, 80, 25]
        headers = ["CVE", "CWE", "CWE Name", "Similarity"]
        pdf.set_font("DejaVu", "B", 8)
        pdf.set_fill_color(*COLOR_CARD_BG)
        for w, h in zip(col_widths, headers):
            pdf.cell(w, 6, h, border=1, fill=True, new_x=XPos.RIGHT, new_y=YPos.LAST)
        pdf.ln()

        pdf.set_font("DejaVu", "", 8)
        for n in neighbors:
            cells = [
                str(n.get("cve_id") or "N/A"),
                str(n.get("cwe_id") or "N/A"),
                str(n.get("cwe_name") or "N/A")[:55],
                f"{n.get('similarity', 0):.4f}",
            ]
            for w, val in zip(col_widths, cells):
                pdf.cell(w, 5, val, border=1, new_x=XPos.RIGHT, new_y=YPos.LAST)
            pdf.ln()

        pdf.ln(6)

    # --- 5. Narrative ---
    narrative = report_data.get("narrative")
    if narrative:
        pdf.set_font("DejaVu", "B", 13)
        pdf.set_text_color(*COLOR_NAVY)
        pdf.cell(0, 8, "Analyst Narrative", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.ln(2)
        pdf.set_font("DejaVu", "", 10)
        pdf.set_text_color(*COLOR_SLATE)
        pdf.multi_cell(0, 5.5, _sanitize_text(str(narrative)))
        pdf.ln(4)

    # --- 6. Input Code Snippet ---
    code = report_data.get("input_code")
    if code:
        pdf.add_page()
        pdf.set_font("DejaVu", "B", 13)
        pdf.set_text_color(*COLOR_NAVY)
        pdf.cell(0, 8, "Input Code", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.ln(2)
        pdf.set_font("Courier", "", 8)
        pdf.set_text_color(*COLOR_SLATE)
        pdf.multi_cell(0, 4, code[:4000])

    pdf.output(str(filepath))


_CAPTION_FONT = 8.5
_CAPTION_LINE = 4.3
_CAPTION_PARTS = (("How to read: ", "how", "I"), ("What it shows: ", "what", ""))


def _caption_height(pdf, caption: dict | None) -> float:
    """Height the caption will take, measured without drawing it."""
    if not caption:
        return 0.0
    total = 2.0
    for label, key, style in _CAPTION_PARTS:
        pdf.set_font("DejaVu", style, _CAPTION_FONT)
        total += pdf.multi_cell(
            170, _CAPTION_LINE, label + _sanitize_text(caption.get(key, "")),
            dry_run=True, output="HEIGHT",
        ) + 1.5
    return total


def _draw_caption(pdf, caption: dict | None):
    """Two-part caption under a chart: how to read it, then what it shows here."""
    if not caption:
        return
    for label, key, style in _CAPTION_PARTS:
        text = caption.get(key)
        if not text:
            continue
        pdf.set_x(20)
        pdf.set_font("DejaVu", "B", _CAPTION_FONT)
        pdf.set_text_color(*COLOR_NAVY)
        pdf.write(_CAPTION_LINE, label)
        pdf.set_font("DejaVu", style, _CAPTION_FONT)
        pdf.set_text_color(*COLOR_SLATE)
        pdf.write(_CAPTION_LINE, _sanitize_text(text))
        pdf.ln(_CAPTION_LINE + 1.5)
    pdf.ln(3)


def _place_image(pdf, path: Path, width: float = 170, page_bottom: float = 272,
                 caption: dict | None = None, title: str | None = None):
    """
    Embed an image (plus optional heading above and caption below) at the
    current y. Heading, image and caption move to a new page together if they
    won't fit, so they are never split.
    """
    if not path.exists():
        return
    from PIL import Image

    with Image.open(path) as im:
        w_px, h_px = im.size
    height = width * h_px / w_px
    needed = height + 4 + _caption_height(pdf, caption) + (9 if title else 0)
    if pdf.get_y() + needed > page_bottom and pdf.get_y() > pdf.t_margin + 30:
        pdf.add_page()
    if title:
        _section_title(pdf, title)
    pdf.image(str(path), x=20, y=pdf.get_y(), w=width)
    pdf.set_y(pdf.get_y() + height + 4)
    _draw_caption(pdf, caption)


def _section_title(pdf, text: str):
    pdf.set_font("DejaVu", "B", 13)
    pdf.set_text_color(*COLOR_NAVY)
    pdf.cell(0, 8, text, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.ln(1)


def _table(pdf, headers, rows, col_widths):
    pdf.set_font("DejaVu", "B", 8)
    pdf.set_fill_color(*COLOR_CARD_BG)
    pdf.set_draw_color(*COLOR_CARD_BORDER)
    pdf.set_line_width(0.2)
    pdf.set_text_color(*COLOR_SLATE)
    for w, h in zip(col_widths, headers):
        pdf.cell(w, 6, h, border=1, fill=True, new_x=XPos.RIGHT, new_y=YPos.LAST)
    pdf.ln()
    pdf.set_font("DejaVu", "", 8)
    for r in rows:
        for w, val in zip(col_widths, r):
            pdf.cell(w, 5, str(val), border=1, new_x=XPos.RIGHT, new_y=YPos.LAST)
        pdf.ln()
    pdf.ln(5)


def generate_jamming_pdf_report(report_data: dict, filepath: Path):
    """
    Renders the PDF for a jamming-CNN batch analysis: batch KPIs, class
    distribution / confusion matrix, global scalar-feature importance, then
    one page per drilldown sample with its SHAP bars and occlusion heatmap.
    """
    pdf = PDFReport()
    pdf.set_margins(20, 20, 20)
    pdf.add_font("DejaVu", "",  _FONT_REGULAR)
    pdf.add_font("DejaVu", "B", _FONT_BOLD)
    pdf.add_font("DejaVu", "I", _FONT_ITALIC)
    pdf.add_page()

    output_dir = filepath.parent
    report_id = report_data.get("reportId", "N/A")
    analysis = report_data.get("analysis", {})
    metrics = analysis.get("metrics", {})
    class_names = analysis.get("class_names", [])
    plots = report_data.get("plots", {})
    captions = report_data.get("captions") or {}

    # --- 1. KPI Summary Card ---
    current_y = pdf.get_y()
    card_height = 24
    pdf.set_fill_color(*COLOR_CARD_BG)
    pdf.set_draw_color(*COLOR_CARD_BORDER)
    pdf.set_line_width(0.3)
    pdf.rect(20, current_y, 170, card_height, style="FD")

    acc = metrics.get("accuracy")
    kpis = [
        ("REPORT IDENTIFIER", str(report_id)),
        ("GRIDS CLASSIFIED", str(metrics.get("n_samples", "N/A"))),
        ("ACCURACY", f"{acc:.1%}" if acc is not None else "no labels"),
    ]
    for i, (label, value) in enumerate(kpis):
        x = 25 + i * 56
        pdf.set_xy(x, current_y + 4)
        pdf.set_font("DejaVu", "B", 8)
        pdf.set_text_color(*COLOR_SLATE)
        pdf.cell(54, 4, label)
        pdf.set_xy(x, current_y + 10)
        pdf.set_font("DejaVu", "B", 11)
        pdf.set_text_color(*COLOR_NAVY)
        pdf.cell(54, 6, value)
    pdf.set_xy(20, current_y + card_height + 6)

    pdf.set_font("DejaVu", "I", 8)
    pdf.set_text_color(*COLOR_SLATE)
    pdf.multi_cell(
        0, 5,
        f"Model: {report_data.get('model_name') or 'jamming CNN (ONNX)'}. "
        f"Input format: {analysis.get('source_format', 'N/A')}. "
        f"SHAP: exact Shapley values over the 8 scalar features (image held fixed), "
        f"background = {analysis.get('shap_background', 'N/A')}. "
        "Occlusion: each OFDM symbol x PRB patch replaced by the training mean; "
        "values are the drop in the predicted class's log-odds.",
    )
    pdf.ln(3)

    # --- 2. Narrative ---
    narrative = report_data.get("narrative")
    if narrative:
        _section_title(pdf, "Summary")
        pdf.set_font("DejaVu", "", 9)
        pdf.set_text_color(*COLOR_SLATE)
        pdf.multi_cell(0, 5, _sanitize_text(str(narrative)))
        pdf.ln(4)

    # --- 3. Per-class table ---
    _section_title(pdf, "Per-Class Results")
    pred = metrics.get("predicted_distribution", {})
    true = metrics.get("true_distribution") or {}
    recall = metrics.get("per_class_recall") or {}
    rows = []
    for c in class_names:
        r = recall.get(c)
        rows.append([c, true.get(c, "—"), pred.get(c, 0), f"{r:.1%}" if r is not None else "—"])
    _table(pdf, ["Class", "True count", "Predicted count", "Recall"], rows, [60, 35, 40, 35])

    by_jsr = metrics.get("accuracy_by_jsr") or {}
    if by_jsr:
        _section_title(pdf, "Accuracy by Jammer-to-Signal Ratio")
        _table(
            pdf, ["JSR", "Samples", "Accuracy"],
            [[k, v["n"], f"{v['accuracy']:.1%}"] for k, v in by_jsr.items()],
            [50, 35, 35],
        )

    # --- 4. Batch-level plots ---
    for title, fname in plots.items():
        _place_image(pdf, output_dir / Path(fname).name,
                     width=150 if "Confusion" not in title else 110,
                     caption=captions.get(title), title=title)

    # --- 5. Drilldown samples ---
    for s in analysis.get("samples", []):
        pdf.add_page()
        _section_title(pdf, f"Sample #{s['index']} — {s['predicted_class']}")
        _table(
            pdf,
            ["Predicted", "Confidence", "True class", "JSR"],
            [[
                s["predicted_class"],
                f"{s['confidence']:.2%}",
                s.get("true_class") or "—",
                s.get("jsr_label") or "—",
            ]],
            [55, 35, 50, 30],
        )
        sp = s.get("plots", {})
        sc = s.get("captions", {})
        if sp.get("shap"):
            _place_image(pdf, output_dir / Path(sp["shap"]).name, caption=sc.get("shap"))

        # Feature table details the SHAP chart above; keep it in one piece.
        if pdf.get_y() + 6 + 5 * len(s["shap"]) + 5 > 272:
            pdf.add_page()
        _table(
            pdf, ["Feature", "Raw value", "SHAP"],
            [[k, f"{s['features'][k]:.4g}", f"{s['shap'][k]:+.4f}"] for k in s["shap"]],
            [70, 45, 45],
        )

        if sp.get("occlusion"):
            _place_image(pdf, output_dir / Path(sp["occlusion"]).name, caption=sc.get("occlusion"))

    pdf.output(str(filepath))
