"""Quick end-to-end test of the data pipeline (no LLM required)."""
import pandas as pd
from tools.data_tools import inspect_dataset, clean_dataset, dataset_statistics
from tools.visualization_tools import generate_histograms, generate_correlation_heatmap, generate_boxplots
from tools.ml_tools import auto_train_model
from tools.report_tools import generate_pdf_report

df = pd.read_csv("data/sample_dataset.csv")

print("=== INSPECT ===")
inspection = inspect_dataset(df)
print(inspection)
print()

print("=== CLEAN ===")
df_clean = clean_dataset(df)
print(f"Cleaned shape: {df_clean.shape}")
print()

print("=== STATS ===")
stats = dataset_statistics(df_clean)
print(stats[:300])
print()

print("=== VISUALIZATIONS ===")
hists = generate_histograms(df_clean)
print(f"Histograms: {hists}")
heatmap = generate_correlation_heatmap(df_clean)
print(f"Heatmap: {heatmap}")
boxplots = generate_boxplots(df_clean)
print(f"Boxplots: {boxplots}")
print()

print("=== AUTO ML ===")
ml = auto_train_model(df_clean, "sales")
print(f"Task: {ml['task_type']}")
print(f"Best model: {ml['best_model']}")
for name, metrics in ml["model_results"].items():
    print(f"  {name}: {metrics}")
print()

print("=== PDF REPORT ===")
fake_result = {
    "inspection": inspection,
    "eda_results": stats,
    "charts": hists,
    "heatmap": heatmap,
    "boxplots": boxplots,
    "insights": "Test insights placeholder.",
}
pdf_path = generate_pdf_report(fake_result)
print(f"PDF generated: {pdf_path}")
print()

print("ALL TESTS PASSED!")
