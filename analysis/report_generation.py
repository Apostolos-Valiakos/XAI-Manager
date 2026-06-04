from fpdf import FPDF
from fpdf.enums import XPos, YPos
from pathlib import Path
import matplotlib

matplotlib.use("Agg")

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
        self.set_y(
            11
        )  # Explicitly force Y up to cleanly match the vertical center of the logos
        self.set_font("Helvetica", "B", 14)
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
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(*COLOR_SLATE)
        self.cell(0, 10, f"Page {self.page_no()}", align="C")


def _sanitize_text(text: str) -> str:
    text = text.replace("**", "")
    return text.encode("latin-1", errors="replace").decode("latin-1")


def generate_pdf_report(report_data: dict, filepath: Path):
    """
    Generates an eye-catching, enterprise-grade PDF report embedding dynamic
    metadata cards, structured typographic hierarchies, and scaled XAI plots.
    """
    pdf = PDFReport()
    pdf.set_margins(20, 20, 20)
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
    pdf.set_font("Helvetica", "B", 8)
    pdf.set_text_color(*COLOR_SLATE)
    pdf.cell(85, 4, "REPORT IDENTIFIER", new_x=XPos.RIGHT, new_y=YPos.NEXT)
    pdf.set_x(25)
    pdf.set_font("Helvetica", "B", 11)
    pdf.set_text_color(*COLOR_NAVY)
    pdf.cell(85, 6, str(report_id))

    # Render Right Column Content: Bold Focal Target Output Numeric Card
    pdf.set_xy(115, current_y + 4)
    pdf.set_font("Helvetica", "B", 8)
    pdf.set_text_color(*COLOR_SLATE)
    pdf.cell(
        70, 4, "TARGET PREDICTION OUTPUT", align="R", new_x=XPos.RIGHT, new_y=YPos.NEXT
    )
    pdf.set_x(115)
    pdf.set_font("Helvetica", "B", 14)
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

    # --- 2. XAI Rationale Section ---
    pdf.set_font("Helvetica", "B", 13)
    pdf.set_text_color(*COLOR_NAVY)
    pdf.cell(
        0, 8, "Explainable AI (XAI) Rationale", new_x=XPos.LMARGIN, new_y=YPos.NEXT
    )
    pdf.ln(2)

    xai_data = report_data.get("xai_rationale", {})
    raw_narrative = xai_data.get("narrative", "No explanation available.")
    clean_narrative = _sanitize_text(raw_narrative)

    pdf.set_font("Helvetica", "", 10)
    pdf.set_text_color(*COLOR_SLATE)
    pdf.multi_cell(0, 5.5, clean_narrative)
    pdf.ln(5)

    # --- 3. Embedded Visualization Plots ---
    plots = report_data.get("plots", {})
    output_dir = filepath.parent

    for algo_name, plot_filename in plots.items():
        plot_path = output_dir / Path(plot_filename).name
        if not plot_path.exists():
            continue

        pdf.add_page()
        pdf.set_font("Helvetica", "B", 13)
        pdf.set_text_color(*COLOR_NAVY)
        pdf.cell(
            0,
            8,
            f"{algo_name.upper()} Visual Explanation Mapping",
            new_x=XPos.LMARGIN,
            new_y=YPos.NEXT,
        )
        pdf.ln(6)

        max_w = 170
        max_h = pdf.h - pdf.get_y() - pdf.b_margin - 10
        if max_h < 40:
            pdf.add_page()

        pdf.image(str(plot_path), x=20, y=pdf.get_y(), w=max_w)

    pdf.output(str(filepath))
