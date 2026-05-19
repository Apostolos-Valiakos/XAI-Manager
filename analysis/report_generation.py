from fpdf import FPDF
from fpdf.enums import XPos, YPos
from pathlib import Path
import matplotlib
matplotlib.use("Agg")


class PDFReport(FPDF):
    def header(self):
        self.set_font("Helvetica", "B", 16)
        self.cell(0, 10, "XAI Risk Assessment Report", new_x=XPos.LMARGIN, new_y=YPos.NEXT, align="C")
        self.ln(5)

    def footer(self):
        self.set_y(-15)
        self.set_font("Helvetica", "I", 8)
        self.cell(0, 10, f"Page {self.page_no()}", align="C")


def _sanitize_text(text: str) -> str:
    text = text.replace("**", "")
    return text.encode("latin-1", errors="replace").decode("latin-1")


def generate_pdf_report(report_data: dict, filepath: Path):
    """
    Generates a PDF report embedding dynamic text and XAI PNG plots.
    Each algorithm's plot gets its own page; images are scaled to fit.
    """
    pdf = PDFReport()
    pdf.add_page()

    # --- 1. Risk Summary ---
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 10, "Risk Prediction Summary", new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    rs = report_data.get("risk_summary", {})
    prediction = report_data.get("prediction", "N/A")

    pdf.set_font("Helvetica", "", 10)
    pdf.multi_cell(
        0,
        6,
        f"Target Prediction Output: {prediction}\n"
        f"Total Risk Score: {rs.get('totalRiskScore', 'N/A')}\n"
        f"Risk Classification: {rs.get('riskClassification', 'UNKNOWN')}\n",
    )
    pdf.ln(5)

    # --- 2. XAI Rationale ---
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 10, "Explainable AI (XAI) Rationale", new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    xai_data = report_data.get("xai_rationale", {})
    raw_narrative = xai_data.get("narrative", "No explanation available.")
    clean_narrative = _sanitize_text(raw_narrative)

    pdf.set_font("Helvetica", "", 10)
    pdf.multi_cell(0, 6, clean_narrative)
    pdf.ln(5)

    # --- 3. Embedded Plots (one per page, scaled to fit) ---
    plots = report_data.get("plots", {})
    output_dir = filepath.parent

    for algo_name, plot_filename in plots.items():
        # plot_filename is stored as just the basename (e.g. "XAIR-..._shap.png")
        plot_path = output_dir / plot_filename
        if not plot_path.exists():
            continue

        pdf.add_page()
        pdf.set_font("Helvetica", "B", 12)
        pdf.cell(0, 10, f"{algo_name.upper()} Visual Explanation", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.ln(5)

        # Scale image to fit page width; fpdf2 auto-calculates height proportionally.
        # If the proportional height would overflow the remaining space, add a new page first.
        max_w = 170
        max_h = pdf.h - pdf.get_y() - pdf.b_margin - 10
        if max_h < 40:
            pdf.add_page()
        pdf.image(str(plot_path), x=20, y=pdf.get_y(), w=max_w)

    pdf.output(str(filepath))
