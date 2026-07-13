"""
Clinical PDF Report Generator
Hospital-style clinical report for Alzheimer disease classification
"""

import os
import datetime
from reportlab.lib.pagesizes import A4
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle
)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT, TA_JUSTIFY


# ------------------------------------------------------------------
# Main Generator
# ------------------------------------------------------------------
class AlzheimerReportGenerator:
    """Generate hospital-grade clinical PDF reports for Alzheimer staging."""

    def __init__(self):
        self.styles = getSampleStyleSheet()

        # Premium medical palette
        self.brand_blue = colors.HexColor("#0B3C5D")
        self.accent_gold = colors.HexColor("#D4AF37")
        self.light_panel = colors.HexColor("#F4F8FB")
        self.subtle_border = colors.HexColor("#D0D8E0")
        self.success_green = colors.HexColor("#2e7d32")
        self.warning_orange = colors.HexColor("#f57c00")

        self._setup_styles()

    # ------------------------------------------------------------------
    # Styles
    # ------------------------------------------------------------------
    def _setup_styles(self):
        self.title_style = ParagraphStyle(
            "Title",
            fontSize=22,
            alignment=TA_CENTER,
            textColor=self.brand_blue,
            fontName="Helvetica-Bold",
            spaceAfter=6,
            leading=26,
        )

        self.subtitle_style = ParagraphStyle(
            "Subtitle",
            fontSize=10,
            alignment=TA_CENTER,
            textColor=colors.grey,
            fontName="Helvetica-Oblique",
            spaceAfter=14,
        )

        self.section_style = ParagraphStyle(
            "Section",
            fontSize=13,
            textColor=self.brand_blue,
            fontName="Helvetica-Bold",
            spaceBefore=12,
            spaceAfter=10,
            leading=16,
        )

        self.label_style = ParagraphStyle(
            "Label",
            fontSize=8,
            textColor=colors.grey,
            fontName="Helvetica-Bold",
        )

        self.value_style = ParagraphStyle(
            "Value",
            fontSize=11,
            textColor=self.brand_blue,
            leading=14,
        )

        self.body_style = ParagraphStyle(
            "Body",
            fontSize=10,
            leading=15,
            alignment=TA_JUSTIFY,
            textColor=colors.HexColor("#333333"),
        )

        self.finding_style = ParagraphStyle(
            "Finding",
            fontSize=11,
            leading=16,
            alignment=TA_JUSTIFY,
            textColor=colors.HexColor("#1a1a1a"),
        )

        self.confidence_high = ParagraphStyle(
            "ConfidenceHigh",
            fontSize=10,
            fontName="Helvetica-Bold",
            textColor=self.success_green,
            alignment=TA_CENTER,
        )

        self.confidence_medium = ParagraphStyle(
            "ConfidenceMedium",
            fontSize=10,
            fontName="Helvetica-Bold",
            textColor=self.warning_orange,
            alignment=TA_CENTER,
        )

        self.disclaimer_style = ParagraphStyle(
            "Disclaimer",
            fontSize=8,
            leading=11,
            alignment=TA_JUSTIFY,
            textColor=colors.HexColor("#666666"),
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def generate_report(self, patient_id, prediction_data, output_path):
        doc = SimpleDocTemplate(
            output_path,
            pagesize=A4,
            rightMargin=40,
            leftMargin=40,
            topMargin=60,
            bottomMargin=70,
        )

        story = []

        story += self._header()
        story += self._patient_block(patient_id, prediction_data)
        story += self._clinical_summary(prediction_data)
        story += self._confidence_table(prediction_data)
        story += self._visual_section(prediction_data)
        story += self._model_info()
        story += self._disclaimer()

        doc.build(
            story,
            onFirstPage=self._footer,
            onLaterPages=self._footer
        )

        return output_path

    # ------------------------------------------------------------------
    # Header
    # ------------------------------------------------------------------
    def _header(self):
        return [
            Paragraph("Department of Radiology", self.section_style),
            Paragraph("AI-Assisted Brain MRI Tumor Analysis Report", self.title_style),
            Paragraph("Clinical Decision Support • Research Use Only", self.subtitle_style),
            Spacer(1, 12),
        ]

    # ------------------------------------------------------------------
    # Patient Info
    # ------------------------------------------------------------------
    def _patient_block(self, patient_id, data):
        rows = [
            ["Patient ID", patient_id],
            ["Report Date", data.get("timestamp", "N/A")],
            ["Imaging Modality", "MRI Brain (Axial Slice)"],
            ["Image Resolution", "224 × 224 pixels"],
        ]

        table = Table(rows, colWidths=[2.3 * inch, 3.7 * inch])
        table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), self.light_panel),
            ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 10),
            ("TOPPADDING", (0, 0), (-1, -1), 8),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
            ("GRID", (0, 0), (-1, -1), 0.5, self.subtle_border),
            ("BORDER", (0, 0), (-1, -1), 1.5, self.brand_blue),
        ]))

        return [
            Paragraph("Patient & Study Information", self.section_style),
            table,
            Spacer(1, 18),
        ]

    # ------------------------------------------------------------------
    # Clinical Impression
    # ------------------------------------------------------------------
    def _clinical_summary(self, data):
        predicted = data.get("predicted_class", "N/A").title()
        confidence = data.get("max_confidence", 0)

        if confidence >= 0.9:
            badge_style = self.confidence_high
            badge_text = "✓ HIGH CONFIDENCE"
            badge_color = self.success_green
        else:
            badge_style = self.confidence_medium
            badge_text = "⚠ REVIEW RECOMMENDED"
            badge_color = self.warning_orange

        text = f"""
        The AI-assisted analysis of the submitted brain MRI image indicates imaging
        features most consistent with <b>{predicted}</b>.
        The model reports a confidence score of <b>{confidence:.2%}</b>.
        <br/><br/>
        Grad-CAM visualization highlights spatial regions that contributed most
        significantly to the classification decision.
        """

        panel = Table([[Paragraph(text, self.finding_style)]], colWidths=[6.8 * inch])
        panel.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), colors.white),
            ("TOPPADDING", (0, 0), (-1, -1), 12),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 12),
            ("LEFTPADDING", (0, 0), (-1, -1), 12),
            ("RIGHTPADDING", (0, 0), (-1, -1), 12),
            ("BORDER", (0, 0), (-1, -1), 1.5, self.brand_blue),
        ]))

        badge = Table([[Paragraph(badge_text, badge_style)]], colWidths=[6.8 * inch])
        badge.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#f9f9f9")),
            ("TOPPADDING", (0, 0), (-1, -1), 8),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
            ("BORDER", (0, 0), (-1, -1), 2, badge_color),
        ]))

        return [
            Paragraph("Clinical Impression", self.section_style),
            panel,
            Spacer(1, 10),
            badge,
            Spacer(1, 18),
        ]

    # ------------------------------------------------------------------
    # Confidence Table
    # ------------------------------------------------------------------
    def _confidence_table(self, data):
        rows = [["Tumor Class", "Confidence"]]
        for cls, score in zip(
            data.get("class_names", []),
            data.get("confidence_scores", [])
        ):
            rows.append([cls.title(), f"{score:.2%}"])

        table = Table(rows, colWidths=[3.5 * inch, 2 * inch])
        table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), self.brand_blue),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("BACKGROUND", (0, 1), (-1, -1), self.light_panel),
            ("ALIGN", (1, 1), (-1, -1), "RIGHT"),
            ("GRID", (0, 0), (-1, -1), 0.5, self.subtle_border),
            ("BORDER", (0, 0), (-1, -1), 1.5, self.brand_blue),
        ]))

        return [
            Paragraph("Prediction Confidence Distribution", self.section_style),
            table,
            Spacer(1, 18),
        ]

    # ------------------------------------------------------------------
    # Imaging Section
    # ------------------------------------------------------------------
    def _visual_section(self, data):
        elements = [Paragraph("Imaging & Explainability", self.section_style)]

        images = []
        for key, label in [
            ("original_image", "Original MRI"),
            ("overlay_image", "Grad-CAM Overlay"),
        ]:
            path = f"static/{data.get(key, '')}"
            if os.path.exists(path):
                img = Image(path, width=2.8 * inch, height=2.8 * inch)
                images.append(img)

        if images:
            table = Table([images], colWidths=[3 * inch] * len(images))
            table.setStyle(TableStyle([
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("TOPPADDING", (0, 0), (-1, -1), 10),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 10),
            ]))
            elements.append(table)

        elements.append(Spacer(1, 18))
        return elements

    # ------------------------------------------------------------------
    # Technical Summary
    # ------------------------------------------------------------------
    def _model_info(self):
        text = """
        This analysis was performed using a deep learning Convolutional Neural Network
        trained on labeled brain MRI datasets. Explainability was achieved using
        Gradient-weighted Class Activation Mapping (Grad-CAM).
        """

        panel = Table([[Paragraph(text, self.body_style)]], colWidths=[6.8 * inch])
        panel.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), self.light_panel),
            ("TOPPADDING", (0, 0), (-1, -1), 12),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 12),
            ("LEFTPADDING", (0, 0), (-1, -1), 12),
            ("RIGHTPADDING", (0, 0), (-1, -1), 12),
            ("BORDER", (0, 0), (-1, -1), 1.5, self.subtle_border),
        ]))

        return [
            Paragraph("Technical Summary", self.section_style),
            panel,
            Spacer(1, 18),
        ]

    # ------------------------------------------------------------------
    # Disclaimer
    # ------------------------------------------------------------------
    def _disclaimer(self):
        text = """
        <b>Medical Disclaimer:</b><br/>
        This AI-generated report is intended for research and clinical decision
        support only. It does not replace professional medical judgment.
        Final diagnosis must be made by a qualified clinician.
        """

        panel = Table([[Paragraph(text, self.disclaimer_style)]], colWidths=[6.8 * inch])
        panel.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#fff3e0")),
            ("TOPPADDING", (0, 0), (-1, -1), 10),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 10),
            ("LEFTPADDING", (0, 0), (-1, -1), 10),
            ("RIGHTPADDING", (0, 0), (-1, -1), 10),
            ("BORDER", (0, 0), (-1, -1), 2, self.warning_orange),
        ]))

        return [panel]

    # ------------------------------------------------------------------
    # Footer
    # ------------------------------------------------------------------
    def _footer(self, canvas, doc):
        canvas.setStrokeColor(self.accent_gold)
        canvas.setLineWidth(1.5)
        canvas.line(40, 55, A4[0] - 40, 55)

        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(colors.grey)

        canvas.drawString(
            40, 40,
            "AI Radiology Report • Confidential"
        )

        canvas.drawRightString(
            A4[0] - 40,
            40,
            f"Page {doc.page} | {datetime.datetime.now().strftime('%Y-%m-%d %H:%M')}"
        )


# ------------------------------------------------------------------
# Helper (UNCHANGED)
# ------------------------------------------------------------------
def generate_pdf_report(patient_id, prediction_data):
    os.makedirs("reports", exist_ok=True)
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    path = f"reports/Alzheimer_MRI_Report_{patient_id}_{ts}.pdf"

    generator = AlzheimerReportGenerator()
    generator.generate_report(patient_id, prediction_data, path)

    return path
