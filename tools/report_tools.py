from fpdf import FPDF
import os
import datetime


def generate_pdf_report(result: dict, output_path: str = "outputs/report.pdf") -> str:
    """
    Generate a PDF report from the analysis results.
    Returns the path to the generated PDF.
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)

    # --- Title Page ---
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 24)
    pdf.cell(0, 40, "", ln=True)
    pdf.cell(0, 15, "AI Data Analyst Report", ln=True, align="C")
    pdf.set_font("Helvetica", "", 12)
    pdf.cell(
        0,
        10,
        f"Generated on {datetime.datetime.now().strftime('%Y-%m-%d %H:%M')}",
        ln=True,
        align="C",
    )
    pdf.cell(0, 30, "", ln=True)

    # --- Dataset Inspection ---
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(0, 10, "1. Dataset Inspection", ln=True)
    pdf.set_font("Helvetica", "", 11)

    inspection = result.get("inspection", {})
    pdf.cell(0, 8, f"Rows: {inspection.get('rows', 'N/A')}", ln=True)
    pdf.cell(0, 8, f"Columns: {inspection.get('columns', 'N/A')}", ln=True)
    pdf.cell(
        0,
        8,
        f"Column Names: {', '.join(inspection.get('column_names', []))}",
        ln=True,
    )
    pdf.cell(
        0, 8, f"Total Missing Values: {inspection.get('total_missing', 'N/A')}", ln=True
    )
    pdf.cell(0, 8, f"Duplicates: {inspection.get('duplicates', 'N/A')}", ln=True)

    # --- EDA Results ---
    pdf.cell(0, 10, "", ln=True)
    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(0, 10, "2. Exploratory Data Analysis", ln=True)
    pdf.set_font("Helvetica", "", 9)

    eda = result.get("eda_results", "No EDA results available.")
    # Split long text into lines that fit the PDF
    for line in eda.split("\n"):
        pdf.cell(0, 5, line[:120], ln=True)

    # --- Charts ---
    all_charts = result.get("charts", [])
    heatmap = result.get("heatmap")
    boxplots = result.get("boxplots", [])

    chart_files = all_charts + ([heatmap] if heatmap else []) + boxplots
    chart_files = [c for c in chart_files if c and os.path.exists(c)]

    if chart_files:
        pdf.add_page()
        pdf.set_font("Helvetica", "B", 16)
        pdf.cell(0, 10, "3. Visualizations", ln=True)

        for chart_path in chart_files:
            try:
                pdf.image(chart_path, w=170)
                pdf.cell(0, 5, "", ln=True)
            except Exception:
                pdf.set_font("Helvetica", "", 10)
                pdf.cell(0, 8, f"[Chart: {os.path.basename(chart_path)}]", ln=True)

    # --- Insights ---
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(0, 10, "4. AI-Generated Insights", ln=True)
    pdf.set_font("Helvetica", "", 11)

    insights = result.get("insights", "No insights generated.")
    for line in insights.split("\n"):
        pdf.multi_cell(0, 7, line)

    # Save
    pdf.output(output_path)
    return output_path
