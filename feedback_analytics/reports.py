"""CSV and PDF exports."""
import csv
import io
from datetime import date

from fpdf import FPDF
from fpdf.enums import XPos, YPos

from .insights import period_label

CSV_COLUMNS = ["date", "product", "rating", "sentiment", "score", "confidence",
               "topic", "keywords", "text"]
BLUE, GRAY, RED = (37, 125, 224), (184, 184, 184), (236, 70, 71)
INK, MUTED = (25, 25, 25), (102, 102, 102)


def _safe_cell(value):
    """Stop spreadsheets from running review text as a formula."""
    if isinstance(value, str) and value[:1] in ("=", "+", "-", "@", "\t", "\r"):
        return "'" + value
    return value


def reviews_csv(rows) -> bytes:
    out = io.StringIO(newline="")
    writer = csv.writer(out)
    writer.writerow(CSV_COLUMNS)
    for row in rows:
        row = {**row, "keywords": "; ".join(row["keywords"])}
        writer.writerow([_safe_cell(row[c]) for c in CSV_COLUMNS])
    return out.getvalue().encode("utf-8-sig")  # BOM lets Excel detect UTF-8


def _latin(text) -> str:
    """The built-in PDF fonts only cover Latin-1."""
    text = str(text).translate({0x2018: "'", 0x2019: "'", 0x201C: '"', 0x201D: '"',
                                0x2013: "-", 0x2014: "-", 0x2026: "..."})
    return text.encode("latin-1", "replace").decode("latin-1")


class _Report(FPDF):
    def footer(self):
        self.set_y(-14)
        self.set_font("Helvetica", size=8)
        self.set_text_color(*MUTED)
        self.cell(0, 8, f"Page {self.page_no()}", align="C")

    def line_of_text(self, text, size=10, style="", color=INK, gap=0):
        self.set_font("Helvetica", style, size)
        self.set_text_color(*color)
        self.multi_cell(0, size * 0.55, _latin(text), align="L",
                        new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        self.ln(gap)

    def heading(self, text):
        self.ln(4)
        if self.get_y() > self.h - 50:
            self.add_page()
        self.line_of_text(text, 13, "B", gap=2)

    def legend(self):
        self.set_font("Helvetica", size=8)
        self.set_text_color(*MUTED)
        for name, color in (("Positive", BLUE), ("Neutral", GRAY), ("Negative", RED)):
            self.set_fill_color(*color)
            self.rect(self.get_x(), self.get_y() + 1, 3, 3, "F")
            self.set_x(self.get_x() + 4)
            self.cell(20, 5, name)
        self.ln(7)

    def share_row(self, label, group):
        """A label, a 100% stacked sentiment bar, and the numbers."""
        if self.get_y() > self.h - 25:
            self.add_page()
        y = self.get_y()
        self.set_font("Helvetica", size=9)
        self.set_text_color(*INK)
        text = _latin(label)
        while self.get_string_width(text) > 58:
            text = text[:-4] + "..."
        self.cell(61, 6, text)
        x, width = self.get_x(), 75
        for key, color in (("positive_pct", BLUE), ("neutral_pct", GRAY), ("negative_pct", RED)):
            part = width * group[key] / 100
            if part > 0.6:
                self.set_fill_color(*color)
                self.rect(x, y + 1, part - 0.4, 4, "F")
            x += part
        self.set_xy(self.l_margin + 61 + width + 2, y)
        self.set_text_color(*MUTED)
        self.cell(0, 6, f"{group['positive']} / {group['neutral']} / {group['negative']}"
                        f"  of {group['total']}", new_x=XPos.LMARGIN, new_y=YPos.NEXT)


def insights_pdf(dataset_name, company, insights, rows, filters_text="") -> bytes:
    pdf = _Report()
    pdf.set_auto_page_break(True, margin=18)
    pdf.add_page()
    pdf.line_of_text("Customer Feedback Report", 20, "B", gap=1)
    pdf.line_of_text(f"{company}  |  {dataset_name}  |  {date.today():%d %b %Y}", color=MUTED)
    if filters_text:
        pdf.line_of_text(f"Filters: {filters_text}", 9, color=MUTED)

    summary = insights["summary"]
    pdf.heading("Summary")
    if not summary["total"]:
        pdf.line_of_text("No reviews match the selected filters.")
        return bytes(pdf.output())
    for note in insights["highlights"]:
        pdf.line_of_text(f"- {note}", gap=0.5)
    facts = f"Net sentiment (positive % minus negative %): {summary['net_sentiment']:+.0f}"
    if summary["avg_rating"] is not None:
        facts += f"   |   Average rating: {summary['avg_rating']}"
    pdf.line_of_text(facts, color=MUTED)

    sections = [("Sentiment by topic", "topic", insights["topics"]),
                ("Sentiment by product", "product", insights["products"][:15])]
    if insights["trend"]:
        unit = insights["trend_unit"]
        trend = [{**t, "period": period_label(t["period"], unit)}
                 for t in insights["trend"] if t["total"]][-24:]
        sections.append((f"Sentiment by {unit}", "period", trend))
    for title, key, groups in sections:
        if groups:
            pdf.heading(title)
            pdf.legend()
            for group in groups:
                pdf.share_row(group[key], group)

    pdf.heading("Top keywords")
    for sentiment in ("positive", "negative"):
        words = ", ".join(f"{k['keyword']} ({k['count']})"
                          for k in insights["keywords"][sentiment]) or "none"
        pdf.line_of_text(f"In {sentiment} reviews: {words}", gap=1)

    for title, sentiment, sign in (("Most positive reviews", "positive", -1),
                                   ("Most negative reviews", "negative", 1)):
        # Keyed by text so that repeated reviews are quoted once.
        unique = {r["text"]: r for r in rows if r["sentiment"] == sentiment}.values()
        picks = sorted(unique, key=lambda r: sign * r["score"])[:3]
        if picks:
            pdf.heading(title)
            for row in picks:
                text = row["text"] if len(row["text"]) <= 300 else row["text"][:297] + "..."
                pdf.line_of_text(f'"{text}"', 9, gap=1.5)
    return bytes(pdf.output())
