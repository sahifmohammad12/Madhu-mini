"""Build private PDF downloads from the same in-memory analysis."""

from collections import OrderedDict
from datetime import datetime
from io import BytesIO
from secrets import token_urlsafe
from threading import Lock
from time import monotonic

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

DISCLAIMER = "Research prototype only. This is not a medical diagnosis."
LIMITATION = (
    "Grad-CAM highlights image regions that positively influenced a selected class score. "
    "It cannot establish disease location or clinical significance. The models are research-only "
    "and have not been medically validated for diagnosis."
)
SCORE_LABELS = {
    "softmax": "Softmax class scores (%)",
    "sigmoid": "Sigmoid class scores (%)",
    "raw": "Raw model scores (unitless)",
}


class ReportCache:
    """Process-local, bounded store with expiring 256-bit bearer tokens."""

    def __init__(self, ttl=300, capacity=16, byte_limit=24 * 1024 * 1024, clock=monotonic):
        self.ttl = ttl
        self.capacity = capacity
        self.byte_limit = byte_limit
        self.clock = clock
        self.entries = OrderedDict()
        self.bytes = 0
        self.lock = Lock()

    def _discard_first(self):
        _, (_, _, pdf) = self.entries.popitem(last=False)
        self.bytes -= len(pdf)

    def _purge(self):
        now = self.clock()
        while self.entries and next(iter(self.entries.values()))[0] <= now:
            self._discard_first()

    def purge(self):
        with self.lock:
            self._purge()

    def put(self, report_id, pdf):
        if len(pdf) > self.byte_limit:
            return None
        with self.lock:
            self._purge()
            while len(self.entries) >= self.capacity or self.bytes + len(pdf) > self.byte_limit:
                self._discard_first()
            token = token_urlsafe(32)
            self.entries[token] = (self.clock() + self.ttl, report_id, pdf)
            self.bytes += len(pdf)
            return token

    def get(self, token):
        with self.lock:
            self._purge()
            entry = self.entries.get(token)
            return entry[1:] if entry else None


def report_image(data, maximum_width, maximum_height):
    image = Image(BytesIO(data))
    scale = min(maximum_width / image.imageWidth, maximum_height / image.imageHeight)
    image.drawWidth = image.imageWidth * scale
    image.drawHeight = image.imageHeight * scale
    return image


def format_scores(model):
    if model["score_type"] == "raw":
        return [f"{score:.5g}" for score in model["raw_scores"]]
    return [f"{score:.2f}%" for score in model["scores"]]


def build_report(report_id, generated_at: datetime, scan, original, classes, predictions, overlays):
    ink = colors.HexColor("#0d272c")
    teal = colors.HexColor("#176953")
    muted = colors.HexColor("#385952")
    pale = colors.HexColor("#eff8f4")
    styles = getSampleStyleSheet()
    styles["Normal"].textColor = ink
    styles["Normal"].leading = 15
    styles["Title"].textColor = ink
    styles["Heading2"].textColor = teal
    caption = ParagraphStyle("ImageCaption", parent=styles["Normal"], alignment=TA_CENTER, textColor=muted)

    def paragraph(text, style="Normal"):
        return Paragraph(text, styles[style])

    def table(rows, widths):
        result = Table(rows, colWidths=widths, hAlign="LEFT", repeatRows=1)
        result.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), teal),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [pale, colors.white]),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("TOPPADDING", (0, 0), (-1, -1), 8),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
            ("FONTSIZE", (0, 0), (-1, -1), 9),
        ]))
        return result

    def decorate(canvas, document):
        canvas.saveState()
        width, height = document.pagesize
        canvas.setFillColor(ink)
        canvas.rect(0, height - 48, width, 48, fill=1, stroke=0)
        canvas.setFillColor(colors.white)
        canvas.setFont("Helvetica-Bold", 14)
        canvas.drawString(42, height - 30, "MindCare AI")
        canvas.setFillColor(muted)
        canvas.setFont("Helvetica", 8)
        canvas.drawString(42, 28, f"Research report  /  {report_id}")
        canvas.drawRightString(width - 42, 28, f"Page {document.page}")
        canvas.restoreState()

    width, height = scan.dimensions
    story = [
        paragraph("Brain MRI Prediction Report", "Title"),
        paragraph(f"<b>Report ID</b> {report_id}"),
        paragraph(f"<b>Generated</b> {generated_at:%Y-%m-%d %H:%M:%S} UTC"),
        paragraph(f"<b>Image</b> {scan.format} · {width} × {height} pixels · {scan.size:,} bytes"),
        Spacer(1, 10),
        report_image(original, 470, 225),
        Paragraph("Original MRI view", caption),
        paragraph("Prediction comparison", "Heading2"),
        paragraph("Percentages are model outputs. They have not been calibrated for clinical use."),
    ]
    rows = [["Model", "Predicted class", "Non-demented", "Very mild", "Mild", "Moderate"]]
    rows.extend([name, model["prediction"], *format_scores(model)] for name, model in predictions.items())
    story.extend([Spacer(1, 8), table(rows, [92, 118, 82, 66, 62, 64]), Spacer(1, 14),
                  paragraph(LIMITATION), paragraph(f"<b>{DISCLAIMER}</b>")])
    for name, model in predictions.items():
        story.extend([
            PageBreak(), paragraph(name, "Title"),
            paragraph(f"<b>Predicted class</b> {model['prediction']}"),
            paragraph(SCORE_LABELS[model["score_type"]], "Heading2"),
            table([["Class", "Score"], *zip(classes, format_scores(model))], [280, 110]),
            paragraph("Grad-CAM", "Heading2"),
        ])
        gradcam = model["gradcam"]
        if name in overlays:
            story.extend([
                paragraph(f"<b>Explained class</b> {gradcam['target_class']}"),
                Spacer(1, 8), report_image(overlays[name], 450, 305),
                Paragraph("Grad-CAM overlay · brighter colors indicate greater positive influence", caption),
            ])
        else:
            story.append(paragraph(f"Visualization unavailable. {gradcam['reason']}"))
        story.extend([Spacer(1, 12), paragraph(LIMITATION), paragraph(f"<b>{DISCLAIMER}</b>")])

    with BytesIO() as output:
        document = SimpleDocTemplate(
            output, topMargin=65, bottomMargin=46, leftMargin=42, rightMargin=42,
            title="MindCare AI Brain MRI Prediction Report", author="MindCare AI",
        )
        document.build(story, onFirstPage=decorate, onLaterPages=decorate)
        return output.getvalue()
