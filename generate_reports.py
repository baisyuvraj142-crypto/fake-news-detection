"""
Generates Fake_News_Detection_Technical_Report.docx and .pdf
Contains theoretical foundation, mathematical models, implementation architecture,
tech stack, class structure, and viva presentation guide.
"""

import os
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn

from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, KeepTogether, HRFlowable
)
from reportlab.pdfgen import canvas

DOCS_DIR = r"C:\Users\baisy\.gemini\antigravity\scratch\fake-news-detection\docs"
ARTIFACT_DIR = r"C:\Users\baisy\.gemini\antigravity\brain\088f60a4-357c-4c95-a468-c551c671b004"
os.makedirs(DOCS_DIR, exist_ok=True)

# -------------------------------------------------------------
# 1. GENERATE DOCX (Microsoft Word Document)
# -------------------------------------------------------------
def set_cell_background(cell, fill_hex):
    """Sets background color of a Word table cell."""
    tcPr = cell._element.get_or_add_tcPr()
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    tcPr.append(shd)

def create_docx(filepath):
    doc = Document()

    # Set Margins
    for section in doc.sections:
        section.top_margin = Inches(1)
        section.bottom_margin = Inches(1)
        section.left_margin = Inches(1)
        section.right_margin = Inches(1)

    # Styles
    title_p = doc.add_paragraph()
    title_p.paragraph_format.space_before = Pt(0)
    title_p.paragraph_format.space_after = Pt(4)
    run_title = title_p.add_run("Fake News Detection using Natural Language Processing")
    run_title.font.name = "Arial"
    run_title.font.size = Pt(22)
    run_title.font.bold = True
    run_title.font.color.rgb = RGBColor(15, 23, 42)

    sub_p = doc.add_paragraph()
    sub_p.paragraph_format.space_after = Pt(16)
    run_sub = sub_p.add_run("Technical Documentation, Theory, Implementation & Viva Reference Guide")
    run_sub.font.name = "Arial"
    run_sub.font.size = Pt(12)
    run_sub.font.italic = True
    run_sub.font.color.rgb = RGBColor(71, 85, 105)

    # Metadata Table
    meta_table = doc.add_table(rows=4, cols=2)
    meta_table.alignment = WD_TABLE_ALIGNMENT.CENTER
    meta_data = [
        ("Project Type", "Minor Project (3rd Year, B.Tech CSE – AIML)"),
        ("Author / Student", "Yuvraj Singh Bais"),
        ("Institution", "Lakshmi Narain College of Technology & Science (LNCT&S), Bhopal"),
        ("Version & Date", "Version 1.0 — November 2026")
    ]
    for i, (k, v) in enumerate(meta_data):
        row = meta_table.rows[i]
        c0, c1 = row.cells[0], row.cells[1]
        c0.text = k
        c1.text = v
        c0.paragraphs[0].runs[0].font.bold = True
        c0.paragraphs[0].runs[0].font.size = Pt(9.5)
        c1.paragraphs[0].runs[0].font.size = Pt(9.5)
        set_cell_background(c0, "F1F5F9")
        set_cell_background(c1, "F8FAFC")
    doc.add_paragraph().paragraph_format.space_after = Pt(12)

    # Heading 1
    h1 = doc.add_heading("1. Problem Statement & Theoretical Foundation", level=1)
    h1.paragraph_format.space_before = Pt(14)
    h1.paragraph_format.space_after = Pt(6)

    doc.add_paragraph(
        "Fake news detection is formulated mathematically as a binary text classification problem: "
        "X -> Y, where Y in {0, 1}. Class 0 denotes FAKE (hyperbolic, sensational, or unverified claims), "
        "while Class 1 denotes REAL (objective, factual, and formal news reporting)."
    )
    doc.add_paragraph(
        "Crucial Conceptual Note for Viva: The model operates on stylometric and linguistic features rather "
        "than live internet fact-checking. It evaluates vocabulary distribution, syntactic phrasing, rhetorical tone, "
        "and term distinctiveness to predict authenticity."
    )

    # Heading 2
    h2 = doc.add_heading("2. Natural Language Processing (NLP) Pipeline", level=1)
    h2.paragraph_format.space_before = Pt(14)
    h2.paragraph_format.space_after = Pt(6)

    doc.add_paragraph("The preprocessing architecture converts raw human text into clean semantic tokens:")
    steps = [
        ("1. Lowercasing & Regex Cleaning: ", "Converts text to uniform lowercase and removes noise such as URLs (https?://\\S+), HTML tags, digits, and punctuation using regular expressions."),
        ("2. Data-Leakage Prevention (FR-5): ", "Public news datasets like ISOT often contain giveaway source signatures (e.g. 'WASHINGTON (Reuters) -'). Naive models score ~99% purely by memorizing 'Reuters'. The pipeline explicitly strips publisher tags and ignores subject/date metadata."),
        ("3. Stopword Removal: ", "Filters out non-discriminative grammatical words ('the', 'is', 'at') based on Zipf's Law, eliminating noise without losing topical meaning."),
        ("4. Lemmatization (NLTK WordNet): ", "Reduces words to their vocabulary lemma (e.g. 'investigating' -> 'investigate'). Unlike crude stemming, lemmatization preserves actual lexical context.")
    ]
    for prefix, body in steps:
        p = doc.add_paragraph(style='List Bullet')
        r1 = p.add_run(prefix)
        r1.bold = True
        p.add_run(body)

    # Heading 3
    h3 = doc.add_heading("3. Feature Extraction: TF-IDF with N-Grams", level=1)
    h3.paragraph_format.space_before = Pt(14)
    h3.paragraph_format.space_after = Pt(6)

    doc.add_paragraph(
        "Term Frequency - Inverse Document Frequency (TF-IDF) converts textual sequences into numerical sparse vectors. "
        "TF(t, d) measures the frequency of term t in document d. IDF(t, D) penalizes terms that appear ubiquitously across all documents: "
        "IDF(t, D) = log((1 + |D|) / (1 + |{d in D : t in d}|)) + 1. "
        "The overall score TF-IDF(t, d) = TF(t, d) * IDF(t, D) is normalized using the L2-norm to prevent document length bias. "
        "Unigrams + Bigrams (ngram_range=(1,2)) are extracted to preserve contextual phrases like 'not true' or 'breaking news'."
    )

    # Heading 4
    h4 = doc.add_heading("4. Machine Learning Algorithms & Explainability", level=1)
    h4.paragraph_format.space_before = Pt(14)
    h4.paragraph_format.space_after = Pt(6)

    models_desc = [
        ("Logistic Regression (Selected Model): ", "A linear classifier utilizing the Sigmoid function P(y=1|x) = 1 / (1 + exp(-(w^T x + b))). Feature coefficients provide full transparency: w_i * x_i directly determines whether a word drives the prediction towards REAL (positive weight) or FAKE (negative weight)."),
        ("Multinomial Naive Bayes: ", "A probabilistic model applying Bayes' Theorem with conditional feature independence assumptions and Laplace smoothing (alpha=1.0) to handle unseen words."),
        ("Passive Aggressive Classifier: ", "An online margin-based algorithm that updates weights aggressively upon misclassification and remains passive when a classification margin is satisfied.")
    ]
    for prefix, body in models_desc:
        p = doc.add_paragraph(style='List Bullet')
        r = p.add_run(prefix)
        r.bold = True
        p.add_run(body)

    # Heading 5
    h5 = doc.add_heading("5. Technology Stack & Architectural Justification", level=1)
    h5.paragraph_format.space_before = Pt(14)
    h5.paragraph_format.space_after = Pt(6)

    tech_table = doc.add_table(rows=7, cols=3)
    tech_table.alignment = WD_TABLE_ALIGNMENT.CENTER
    headers = ["Layer", "Technology", "Role & Justification"]
    for j, h in enumerate(headers):
        c = tech_table.rows[0].cells[j]
        c.text = h
        c.paragraphs[0].runs[0].font.bold = True
        c.paragraphs[0].runs[0].font.size = Pt(9.5)
        set_cell_background(c, "E2E8F0")

    tech_rows = [
        ("Language", "Python 3.11+", "Core platform for NLP, ML, and scientific numerical packages."),
        ("NLP Library", "NLTK", "Provides WordNet lemmatization and English stopword corpora."),
        ("Machine Learning", "scikit-learn", "High-performance TF-IDF vectorization and classical classifiers."),
        ("Backend Server", "Flask + Gunicorn", "Lightweight WSGI server with multi-threaded request handling."),
        ("Frontend UI", "Bootstrap 5 + CSS3", "Clean, responsive, modern user interface without heavy JS frameworks."),
        ("DevOps / Cloud", "Docker & Render", "Containerized deployment with model pre-warming and CI/CD automation.")
    ]
    for i, row_data in enumerate(tech_rows, start=1):
        row = tech_table.rows[i]
        for j, val in enumerate(row_data):
            cell = row.cells[j]
            cell.text = val
            cell.paragraphs[0].runs[0].font.size = Pt(9)
            if j == 0:
                cell.paragraphs[0].runs[0].font.bold = True
            set_cell_background(cell, "FFFFFF" if i % 2 == 0 else "F8FAFC")

    # Heading 6
    h6 = doc.add_heading("6. Class & Component Architecture", level=1)
    h6.paragraph_format.space_before = Pt(14)
    h6.paragraph_format.space_after = Pt(6)

    components = [
        ("TextPreprocessor (src/preprocess.py): ", "Encapsulates clean_text() to ensure identical text normalization across training and online prediction."),
        ("ModelTrainer (src/train.py): ", "Handles dataset ingestion, source tag de-biasing, TF-IDF vectorizer fitting, 80/20 train/test evaluation, and serialization to models/model.pkl."),
        ("NewsPredictor (src/predict.py): ", "Loads artifacts once into RAM, validates minimum 20 words, computes probability scores, and extracts top 5 indicator terms via coefficients."),
        ("VeritasWebApp (app.py): ", "Flask routing controller serving Home (/), Model Performance (/performance), About (/about), and the JSON REST API (/api/predict).")
    ]
    for prefix, body in components:
        p = doc.add_paragraph(style='List Bullet')
        r = p.add_run(prefix)
        r.bold = True
        p.add_run(body)

    # Heading 7
    h7 = doc.add_heading("7. Faculty Viva Voce Cheat Sheet", level=1)
    h7.paragraph_format.space_before = Pt(14)
    h7.paragraph_format.space_after = Pt(6)

    viva_table = doc.add_table(rows=6, cols=2)
    viva_table.alignment = WD_TABLE_ALIGNMENT.CENTER
    v_headers = ["Expected Faculty Question", "Recommended Technical Answer"]
    for j, h in enumerate(v_headers):
        c = viva_table.rows[0].cells[j]
        c.text = h
        c.paragraphs[0].runs[0].font.bold = True
        c.paragraphs[0].runs[0].font.size = Pt(9.5)
        set_cell_background(c, "E2E8F0")

    viva_qa = [
        ("Why use classical ML instead of Deep Learning (BERT / LSTM)?",
         "Classical ML ensures fast CPU execution (<100ms), low memory footprint, and full model explainability via linear coefficients, avoiding black-box opacity in viva demonstrations."),
        ("What is the difference between Lemmatization and Stemming?",
         "Stemming uses heuristic suffix slicing ('studying' -> 'studi'), often yielding non-words. Lemmatization uses morphological context and WordNet vocabulary ('studying' -> 'study')."),
        ("Why is data leakage a concern with the ISOT dataset?",
         "Real articles frequently contain 'Reuters' datelines. Models memorize source tags instead of learning fake news patterns. Stripping these tags forces the model to learn linguistic tone."),
        ("How does the app extract the top 5 explanatory keywords?",
         "By computing the dot product of the input TF-IDF vector and the Logistic Regression coefficients. Words with the strongest positive (Real) or negative (Fake) weights are returned."),
        ("Why is a minimum of 20 words required for input?",
         "Short headlines contain very few active terms in a 5,000-dimensional TF-IDF space. 20 words guarantee sufficient feature density for robust classification.")
    ]
    for i, (q, a) in enumerate(viva_qa, start=1):
        row = viva_table.rows[i]
        c0, c1 = row.cells[0], row.cells[1]
        c0.text = q
        c1.text = a
        c0.paragraphs[0].runs[0].font.bold = True
        c0.paragraphs[0].runs[0].font.size = Pt(9)
        c1.paragraphs[0].runs[0].font.size = Pt(9)
        set_cell_background(c0, "F8FAFC")
        set_cell_background(c1, "FFFFFF")

    doc.save(filepath)
    print(f"Successfully generated DOCX at: {filepath}")

# -------------------------------------------------------------
# 2. GENERATE PDF (Using ReportLab)
# -------------------------------------------------------------
class NumberedCanvas(canvas.Canvas):
    """Canvas that adds dynamic page numbers and running header/footer."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._saved_page_states = []

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        num_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self.draw_page_decorations(num_pages)
            super().showPage()
        super().save()

    def draw_page_decorations(self, total_pages):
        self.saveState()
        self.setFont("Helvetica", 8)
        self.setFillColor(colors.HexColor("#64748B"))
        # Header (pages > 1)
        if self._pageNumber > 1:
            self.drawString(54, 750, "Fake News Detection using NLP — Technical & Theoretical Documentation")
            self.setStrokeColor(colors.HexColor("#CBD5E1"))
            self.setLineWidth(0.5)
            self.line(54, 744, 558, 744)

        # Footer
        self.setStrokeColor(colors.HexColor("#CBD5E1"))
        self.setLineWidth(0.5)
        self.line(54, 45, 558, 45)
        self.drawString(54, 32, "LNCT&S Bhopal | Author: Yuvraj Singh Bais | Minor Project")
        self.drawRightString(558, 32, f"Page {self._pageNumber} of {total_pages}")
        self.restoreState()

def create_pdf(filepath):
    doc = SimpleDocTemplate(
        filepath,
        pagesize=letter,
        leftMargin=54,
        rightMargin=54,
        topMargin=54,
        bottomMargin=54
    )

    styles = getSampleStyleSheet()
    
    # Custom styles
    title_style = ParagraphStyle(
        'DocTitle',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=20,
        leading=24,
        textColor=colors.HexColor('#0F172A'),
        spaceAfter=4
    )
    subtitle_style = ParagraphStyle(
        'DocSub',
        parent=styles['Normal'],
        fontName='Helvetica-Oblique',
        fontSize=11,
        leading=14,
        textColor=colors.HexColor('#475569'),
        spaceAfter=14
    )
    h1_style = ParagraphStyle(
        'Heading1Custom',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=13,
        leading=16,
        textColor=colors.HexColor('#1E293B'),
        spaceBefore=14,
        spaceAfter=6,
        keepWithNext=True
    )
    body_style = ParagraphStyle(
        'BodyCustom',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=9.5,
        leading=13.5,
        textColor=colors.HexColor('#334155'),
        spaceAfter=6
    )
    bullet_style = ParagraphStyle(
        'BulletCustom',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=9,
        leading=13,
        textColor=colors.HexColor('#334155'),
        leftIndent=14,
        firstLineIndent=-10,
        spaceAfter=4
    )
    table_text = ParagraphStyle(
        'TableText',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=8.5,
        leading=11,
        textColor=colors.HexColor('#1E293B')
    )
    table_head = ParagraphStyle(
        'TableHead',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=8.5,
        leading=11,
        textColor=colors.HexColor('#0F172A')
    )

    story = []

    # Title & Subtitle
    story.append(Paragraph("Fake News Detection using Natural Language Processing", title_style))
    story.append(Paragraph("Theoretical Foundations, Machine Learning Architecture & Viva Reference Guide", subtitle_style))

    # Meta Table
    meta_rows = [
        [Paragraph("<b>Project Type:</b>", table_head), Paragraph("Minor Project (3rd Year, B.Tech CSE – AIML)", table_text)],
        [Paragraph("<b>Author:</b>", table_head), Paragraph("Yuvraj Singh Bais", table_text)],
        [Paragraph("<b>Institute:</b>", table_head), Paragraph("Lakshmi Narain College of Technology & Science (LNCT&S), Bhopal", table_text)],
        [Paragraph("<b>Version & Date:</b>", table_head), Paragraph("Version 1.0 &bull; November 2026", table_text)]
    ]
    t_meta = Table(meta_rows, colWidths=[110, 394])
    t_meta.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,-1), colors.HexColor('#F8FAFC')),
        ('BOX', (0,0), (-1,-1), 1, colors.HexColor('#E2E8F0')),
        ('INNERGRID', (0,0), (-1,-1), 0.5, colors.HexColor('#E2E8F0')),
        ('TOPPADDING', (0,0), (-1,-1), 4),
        ('BOTTOMPADDING', (0,0), (-1,-1), 4),
        ('LEFTPADDING', (0,0), (-1,-1), 8),
        ('RIGHTPADDING', (0,0), (-1,-1), 8),
    ]))
    story.append(t_meta)
    story.append(Spacer(1, 10))

    # Section 1
    story.append(Paragraph("1. Problem Statement & Theoretical Overview", h1_style))
    story.append(Paragraph(
        "Fake news detection is formulated mathematically as a supervised <b>Binary Text Classification problem</b>: "
        "<i>f : X &rarr; Y</i>, where <i>Y &in; {0, 1}</i> (0 = FAKE, 1 = REAL). "
        "<b>Viva Distinction:</b> The system analyzes <i>stylometric patterns and vocabulary distribution</i> rather than fact-checking claims in real-time.",
        body_style
    ))

    # Section 2
    story.append(Paragraph("2. Natural Language Processing (NLP) Pipeline", h1_style))
    story.append(Paragraph(
        "<b>&bull; Lowercasing & Regex Cleaning:</b> Strips URLs, HTML markup, digits, and special characters to remove formatting noise.<br/>"
        "<b>&bull; Data-Leakage Prevention (FR-5):</b> Public datasets (e.g. ISOT) contain giveaway tags ('WASHINGTON (Reuters) -'). The pipeline explicitly strips source names and ignores subject/date columns so the model learns genuine linguistic markers.<br/>"
        "<b>&bull; Stopword Removal:</b> Eliminates high-frequency grammatical words ('the', 'is', 'at') based on Zipf's Law.<br/>"
        "<b>&bull; Lemmatization (WordNet):</b> Converts words to their dictionary root form ('investigating' &rarr; 'investigate'), preserving context far better than rule-based stemming.",
        body_style
    ))

    # Section 3
    story.append(Paragraph("3. Feature Extraction: TF-IDF with N-Grams", h1_style))
    story.append(Paragraph(
        "Text is transformed into numerical vectors using <b>Term Frequency - Inverse Document Frequency (TF-IDF)</b>. "
        "TF measures within-document frequency, while IDF penalizes common corpus terms: "
        "<i>IDF(t, D) = log((1 + |D|) / (1 + |{d : t &in; d}|)) + 1</i>. "
        "The resulting vectors are L2-normalized. Combining unigrams and bigrams (ngram_range=(1,2)) captures critical local context like 'not true' and 'breaking news'.",
        body_style
    ))

    # Section 4
    story.append(Paragraph("4. Machine Learning Algorithms & Explainability", h1_style))
    story.append(Paragraph(
        "<b>&bull; Logistic Regression (Selected):</b> Linear classifier mapping feature weights through the Sigmoid function. "
        "Provides exact transparency: feature coefficient <i>w<sub>i</sub></i> directly shows whether a word pushes the prediction towards REAL (&gt;0) or FAKE (&lt;0).<br/>"
        "<b>&bull; Multinomial Naive Bayes:</b> Probabilistic classifier using Bayes' Theorem with conditional independence and Laplace smoothing.<br/>"
        "<b>&bull; Passive Aggressive Classifier:</b> Online margin-based model updating weights upon classification error using hinge loss.",
        body_style
    ))

    # Section 5: Tech Stack Table
    story.append(Paragraph("5. Technology Stack & Architectural Rationale", h1_style))
    tech_table_data = [
        [Paragraph("Layer", table_head), Paragraph("Technology", table_head), Paragraph("Role & Justification", table_head)],
        [Paragraph("Language", table_head), Paragraph("Python 3.11+", table_text), Paragraph("Primary language for NLP and scientific computing.", table_text)],
        [Paragraph("NLP Library", table_head), Paragraph("NLTK", table_text), Paragraph("Standard corpora for English stopwords and WordNet lemmatizer.", table_text)],
        [Paragraph("ML Library", table_head), Paragraph("scikit-learn", table_text), Paragraph("TF-IDF vectorizer, candidate classifiers, and evaluation metrics.", table_text)],
        [Paragraph("Backend", table_head), Paragraph("Flask + Gunicorn", table_text), Paragraph("Lightweight WSGI controller with multi-threaded execution.", table_text)],
        [Paragraph("Frontend", table_head), Paragraph("Bootstrap 5 + CSS3", table_text), Paragraph("Modern, responsive UI with real-time word counting.", table_text)],
        [Paragraph("DevOps", table_head), Paragraph("Docker & Render", table_text), Paragraph("Containerized cloud hosting with CI/CD automation on Git push.", table_text)]
    ]
    t_tech = Table(tech_table_data, colWidths=[80, 110, 314])
    t_tech.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#E2E8F0')),
        ('BOX', (0,0), (-1,-1), 1, colors.HexColor('#CBD5E1')),
        ('INNERGRID', (0,0), (-1,-1), 0.5, colors.HexColor('#E2E8F0')),
        ('TOPPADDING', (0,0), (-1,-1), 3),
        ('BOTTOMPADDING', (0,0), (-1,-1), 3),
        ('LEFTPADDING', (0,0), (-1,-1), 6),
        ('RIGHTPADDING', (0,0), (-1,-1), 6),
    ]))
    story.append(t_tech)
    story.append(Spacer(1, 10))

    # Section 6: Viva Cheat Sheet
    story.append(Paragraph("6. Faculty Viva Voce Quick-Reference", h1_style))
    viva_table_data = [
        [Paragraph("Viva Question", table_head), Paragraph("Recommended Technical Answer", table_head)],
        [Paragraph("Why not Deep Learning?", table_head), Paragraph("Classical ML offers fast CPU inference (&lt;100ms), lower resource usage, and full coefficient explainability without black-box opacity.", table_text)],
        [Paragraph("Lemmatization vs Stemming?", table_head), Paragraph("Stemming uses crude heuristic slicing ('studying' &rarr; 'studi'). Lemmatization uses WordNet dictionary lookup to yield actual valid root words ('study').", table_text)],
        [Paragraph("What is Data Leakage?", table_head), Paragraph("Real articles often have 'Reuters' datelines. Models memorize the source instead of linguistic patterns. Removing them forces true NLP learning.", table_text)],
        [Paragraph("How is Explainability achieved?", table_head), Paragraph("By multiplying the input's TF-IDF features by the Logistic Regression coefficients and returning the top 5 highest impact words.", table_text)],
        [Paragraph("Why require 20 words minimum?", table_head), Paragraph("Short headlines produce excessive vector sparsity in a 5,000-feature space. 20 words ensure sufficient semantic signal.", table_text)]
    ]
    t_viva = Table(viva_table_data, colWidths=[160, 344])
    t_viva.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#E2E8F0')),
        ('BOX', (0,0), (-1,-1), 1, colors.HexColor('#CBD5E1')),
        ('INNERGRID', (0,0), (-1,-1), 0.5, colors.HexColor('#E2E8F0')),
        ('TOPPADDING', (0,0), (-1,-1), 4),
        ('BOTTOMPADDING', (0,0), (-1,-1), 4),
        ('LEFTPADDING', (0,0), (-1,-1), 6),
        ('RIGHTPADDING', (0,0), (-1,-1), 6),
    ]))
    story.append(t_viva)

    doc.build(story, canvasmaker=NumberedCanvas)
    print(f"Successfully generated PDF at: {filepath}")

if __name__ == "__main__":
    docx_path = os.path.join(DOCS_DIR, "Fake_News_Detection_Technical_Report.docx")
    pdf_path = os.path.join(DOCS_DIR, "Fake_News_Detection_Technical_Report.pdf")
    
    create_docx(docx_path)
    create_pdf(pdf_path)

    # Also save to artifact directory for convenient direct access
    artifact_docx = os.path.join(ARTIFACT_DIR, "Fake_News_Detection_Technical_Report.docx")
    artifact_pdf = os.path.join(ARTIFACT_DIR, "Fake_News_Detection_Technical_Report.pdf")
    create_docx(artifact_docx)
    create_pdf(artifact_pdf)
