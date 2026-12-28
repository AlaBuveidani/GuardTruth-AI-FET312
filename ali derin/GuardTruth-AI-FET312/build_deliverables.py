from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches
from pptx import Presentation
from pptx.util import Inches as PptInches


ROOT = Path(__file__).resolve().parent
REPORT_DIR = ROOT / "report"
PRESENTATION_DIR = ROOT / "presentation"
METRICS_DIR = ROOT / "results" / "metrics"
FIGURES_DIR = ROOT / "results" / "figures"


def add_metric_table(document, csv_name):
    frame = pd.read_csv(METRICS_DIR / csv_name)
    table = document.add_table(rows=1, cols=len(frame.columns))
    table.style = "Table Grid"
    for index, column in enumerate(frame.columns):
        table.rows[0].cells[index].text = str(column)
    for _, row in frame.iterrows():
        cells = table.add_row().cells
        for index, value in enumerate(row):
            cells[index].text = str(value)


def build_report():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    document = Document()
    title = document.add_heading("GuardTruth AI", 0)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    document.add_heading("Fake-News Classification Project", 1).alignment = WD_ALIGN_PARAGRAPH.CENTER
    document.add_paragraph(
        "FET312 - Deep Learning\nStudent: Ali Mahdi Salih\nStudent ID: 23040301003"
    ).alignment = WD_ALIGN_PARAGRAPH.CENTER

    sections = [
        ("1. Project Objective", [
            "The project evaluates machine-learning and deep-learning methods for distinguishing fake and true news.",
            "Ali Mahdi Salih is responsible for preprocessing, baselines, and Model A.",
        ]),
        ("2. Dataset", [
            "The Kaggle Fake and Real News dataset contains separate Fake.csv and True.csv files.",
            "The raw merge contains 44,898 rows: 23,481 fake and 21,417 true.",
            "The files were merged, cleaned, and deduplicated to prevent direct data leakage.",
        ]),
        ("3. Preprocessing", [
            "Text was formed from the article title and body.",
            "Agency prefixes such as 'WASHINGTON (Reuters) -' were removed with a regular expression.",
            "Empty records and duplicate text were removed.",
            "A fixed stratified 70/15/15 train, validation, and test split was used.",
            "The cleaned split contains 27,370 training, 5,865 validation, and 5,865 test rows.",
        ]),
        ("4. Baselines", [
            "A majority-class classifier provides the lower-bound baseline.",
            "TF-IDF features with a Logistic Regression classifier provide a stronger non-neural baseline.",
        ]),
        ("5. Model A Architecture", [
            "Model A uses a 100-dimensional random embedding.",
            "A 64-unit LSTM is followed by Dropout 0.3, a second 64-unit LSTM, and a sigmoid output.",
            "The maximum sequence length is 256 tokens.",
        ]),
        ("6. Training Protocol", [
            "Optimizer: Adam.",
            "Maximum epochs: 20.",
            "Batch size: 128.",
            "Early stopping: patience 3 on validation loss.",
            "Seeds: 42, 123, and 999.",
        ]),
        ("7. Baseline Results", []),
        ("8. Model A Results", []),
        ("9. Learning Curves and Error Analysis", [
            "Learning curves show validation behavior across the three random seeds.",
            "Confusion matrices show false-positive and false-negative rates for seed-level error analysis.",
        ]),
        ("10. Conclusion", [
            "The final split and metrics were kept separate from training and hyperparameter selection.",
            "The saved predictions, checkpoints, metrics, and figures support reproducibility and team review.",
        ]),
    ]

    for heading, paragraphs in sections:
        document.add_page_break()
        document.add_heading(heading, 1)
        for paragraph in paragraphs:
            document.add_paragraph(paragraph)
        if heading == "7. Baseline Results":
            add_metric_table(document, "baseline_results.csv")
        if heading == "8. Model A Results":
            if (METRICS_DIR / "modelA_results.csv").exists():
                add_metric_table(document, "modelA_results.csv")
            if (METRICS_DIR / "modelA_summary.csv").exists():
                add_metric_table(document, "modelA_summary.csv")
        if heading == "9. Learning Curves and Error Analysis":
            curve = FIGURES_DIR / "modelA_curves.png"
            if curve.exists():
                document.add_picture(str(curve), width=Inches(6.5))

    document.save(REPORT_DIR / "GuardTruth_AI_Ali_Report.docx")


def build_presentation():
    PRESENTATION_DIR.mkdir(parents=True, exist_ok=True)
    presentation = Presentation()
    presentation.slide_width = PptInches(13.333)
    presentation.slide_height = PptInches(7.5)

    slides = [
        ("GuardTruth AI", "Fake-News Classification\nAli Mahdi Salih"),
        ("Problem and Dataset", "Binary fake/real news classification\nFake.csv + True.csv"),
        ("Data Preparation", "Merge and clean\nRemove Reuters prefixes\nDeduplicate and remove empty text"),
        ("Split Protocol", "70% training / 15% validation / 15% test\nStratified fixed random seed"),
        ("Baselines", "Majority-class lower bound\nTF-IDF (1-2 grams) + Logistic Regression"),
        ("Model A", "Random 100d embedding\n2 x LSTM 64 + Dropout 0.3\nSigmoid binary output"),
        ("Training Protocol", "Adam, 256 tokens, batch 128\nEarly stopping, patience 3\nSeeds 42, 123, 999"),
        ("Results", "See baseline_results.csv and modelA_summary.csv\nLearning curve and seed confusion matrices in results/"),
        ("Error Analysis and Conclusion", "Compare false positives and false negatives\nThree-seed mean and standard deviation support reproducibility"),
    ]

    for title, body in slides:
        slide = presentation.slides.add_slide(presentation.slide_layouts[1])
        slide.shapes.title.text = title
        slide.placeholders[1].text = body

    presentation.save(PRESENTATION_DIR / "GuardTruth_AI_Ali_Presentation.pptx")


if __name__ == "__main__":
    build_report()
    build_presentation()
