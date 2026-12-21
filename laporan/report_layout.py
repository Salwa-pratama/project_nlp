#!/usr/bin/env python3
"""Layout PDF laporan: font, gaya paragraf, tabel, gambar, header/footer, cover."""

from __future__ import annotations

import re
import unicodedata
from datetime import datetime
from pathlib import Path

from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.pdfmetrics import registerFontFamily, stringWidth
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    HRFlowable,
    Image,
    KeepTogether,
    NextPageTemplate,
    PageBreak,
    PageTemplate,
    Paragraph,
    Preformatted,
    Spacer,
    Table,
    TableStyle,
)
from reportlab.platypus.tableofcontents import TableOfContents
from xml.sax.saxutils import escape

FONT_DIR = Path("/usr/share/fonts/truetype/dejavu")

NAVY = colors.HexColor("#0f172a")
SLATE = colors.HexColor("#475569")
MUTED = colors.HexColor("#64748b")
TEAL = colors.HexColor("#0d9488")
BLUE = colors.HexColor("#2563eb")
RED = colors.HexColor("#e11d48")
AMBER = colors.HexColor("#d97706")
PURPLE = colors.HexColor("#7c3aed")
GREEN = colors.HexColor("#16a34a")
LIGHT = colors.HexColor("#f8fafc")
BORDER = colors.HexColor("#cbd5e1")
ZEBRA = colors.HexColor("#f1f5f9")


def register_fonts() -> None:
    fonts = {
        "DejaVuSans": "DejaVuSans.ttf",
        "DejaVuSans-Bold": "DejaVuSans-Bold.ttf",
        "DejaVuSans-Oblique": "DejaVuSans-Oblique.ttf",
        "DejaVuSans-BoldOblique": "DejaVuSans-BoldOblique.ttf",
        "DejaVuSerif": "DejaVuSerif.ttf",
        "DejaVuSerif-Bold": "DejaVuSerif-Bold.ttf",
        "DejaVuSerif-Italic": "DejaVuSerif-Italic.ttf",
        "DejaVuSerif-BoldItalic": "DejaVuSerif-BoldItalic.ttf",
        "DejaVuSansMono": "DejaVuSansMono.ttf",
        "DejaVuSansMono-Bold": "DejaVuSansMono-Bold.ttf",
    }
    registered = set(pdfmetrics.getRegisteredFontNames())
    for name, fname in fonts.items():
        path = FONT_DIR / fname
        if name not in registered:
            pdfmetrics.registerFont(TTFont(name, str(path)))
    registerFontFamily(
        "DejaVuSans",
        normal="DejaVuSans",
        bold="DejaVuSans-Bold",
        italic="DejaVuSans-Oblique",
        boldItalic="DejaVuSans-BoldOblique",
    )
    registerFontFamily(
        "DejaVuSerif",
        normal="DejaVuSerif",
        bold="DejaVuSerif-Bold",
        italic="DejaVuSerif-Italic",
        boldItalic="DejaVuSerif-BoldItalic",
    )
    registerFontFamily(
        "DejaVuSansMono",
        normal="DejaVuSansMono",
        bold="DejaVuSansMono-Bold",
        italic="DejaVuSansMono",
        boldItalic="DejaVuSansMono-Bold",
    )


register_fonts()

# Karakter yang tersedia di DejaVuSans (untuk sanitasi teks PDF)
try:
    from fontTools.ttLib import TTFont as FTFont

    _SANS_CMAP = set(FTFont(str(FONT_DIR / "DejaVuSans.ttf")).getBestCmap().keys())
except Exception:  # pragma: no cover
    _SANS_CMAP = set(range(32, 0x2500))

_ZW_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060\ufeff\ufe0f]")
_REPLACE = {"⭐": "★", "✅": "✓", "❌": "✗", "✔": "✓", "➡": "→", "⬅": "←", "🔥": "", "🚀": ""}


def pdf_safe(text) -> str:
    """Bersihkan teks agar semua glyph tersedia di font PDF (DejaVu)."""
    if text is None:
        return ""
    s = str(text)
    s = _ZW_RE.sub("", s)
    s = s.replace("\u00a0", " ").replace("\r\n", "\n").replace("\r", "\n")
    try:
        s = unicodedata.normalize("NFKC", s)
    except Exception:
        pass
    out = []
    for ch in s:
        if ch in ("\n", "\t"):
            out.append(ch)
            continue
        rep = _REPLACE.get(ch, ch)
        for c in rep:
            if ord(c) < 128 or ord(c) in _SANS_CMAP:
                out.append(c)
    return "".join(out)


def esc(text) -> str:
    return escape(pdf_safe(text))


def _clean_inline(text) -> str:
    return pdf_safe(text).replace("\n", " ").strip()


class TocHeading(Paragraph):
    def __init__(self, text, style, toc_level, toc_text):
        super().__init__(text, style)
        self.toc_level = toc_level
        self.toc_text = toc_text
        self.keepWithNext = True


class ReportLayout:
    def __init__(self, data: dict, assets_dir: Path, out_pdf: Path):
        self.data = data
        self.assets = Path(assets_dir)
        self.out_pdf = Path(out_pdf)
        self.chapter = ""
        self.fig_no = 0
        self.tbl_no = 0
        self.styles = self._build_styles()
        self.toc = TableOfContents()
        self.toc.levelStyles = [self.styles["TOC1"], self.styles["TOC2"]]
        self.toc.dotsMinLevel = 0

    # ------------------------------------------------------------------ styles
    def _build_styles(self) -> dict:
        S = {}
        S["Body"] = ParagraphStyle(
            "Body", fontName="DejaVuSerif", fontSize=10, leading=16.2, alignment=TA_JUSTIFY,
            textColor=colors.HexColor("#1f2937"), spaceAfter=6, firstLineIndent=0.7 * cm,
        )
        S["BodyNoIndent"] = ParagraphStyle(
            "BodyNoIndent", parent=S["Body"], firstLineIndent=0, spaceAfter=6,
        )
        S["ListItem"] = ParagraphStyle(
            "ListItem", parent=S["Body"], firstLineIndent=0, leftIndent=0.85 * cm,
            bulletIndent=0.25 * cm, spaceAfter=4.5, bulletFontName="DejaVuSans",
            bulletFontSize=9.5,
        )
        S["Small"] = ParagraphStyle(
            "Small", fontName="DejaVuSans", fontSize=8.3, leading=12, alignment=TA_JUSTIFY,
            textColor=SLATE, spaceAfter=4,
        )
        S["FrontTitle"] = ParagraphStyle(
            "FrontTitle", fontName="DejaVuSans-Bold", fontSize=15, leading=20,
            alignment=TA_CENTER, textColor=NAVY, spaceBefore=4, spaceAfter=14,
        )
        S["ChapterTitle"] = ParagraphStyle(
            "ChapterTitle", fontName="DejaVuSans-Bold", fontSize=17, leading=22,
            alignment=TA_CENTER, textColor=NAVY, spaceBefore=0, spaceAfter=14,
        )
        S["ChapterKicker"] = ParagraphStyle(
            "ChapterKicker", fontName="DejaVuSans-Bold", fontSize=11.5, leading=15,
            alignment=TA_CENTER, textColor=TEAL, spaceBefore=2, spaceAfter=2,
        )
        S["H2"] = ParagraphStyle(
            "H2", fontName="DejaVuSans-Bold", fontSize=12, leading=16.5, textColor=NAVY,
            spaceBefore=13, spaceAfter=6, alignment=TA_LEFT,
        )
        S["H3"] = ParagraphStyle(
            "H3", fontName="DejaVuSans-Bold", fontSize=10.2, leading=14, textColor=TEAL,
            spaceBefore=9, spaceAfter=4, alignment=TA_LEFT,
        )
        S["TOC1"] = ParagraphStyle(
            "TOC1", fontName="DejaVuSans-Bold", fontSize=10, leading=16, textColor=NAVY,
            spaceBefore=6, leftIndent=0, firstLineIndent=0,
        )
        S["TOC2"] = ParagraphStyle(
            "TOC2", fontName="DejaVuSans", fontSize=9.2, leading=13.5, textColor=SLATE,
            leftIndent=16, firstLineIndent=0,
        )
        S["Cell"] = ParagraphStyle(
            "Cell", fontName="DejaVuSans", fontSize=8.1, leading=11.2,
            textColor=colors.HexColor("#1f2937"), alignment=TA_LEFT,
        )
        S["CellBold"] = ParagraphStyle(
            "CellBold", parent=S["Cell"], fontName="DejaVuSans-Bold", textColor=NAVY,
        )
        S["CellCenter"] = ParagraphStyle(
            "CellCenter", parent=S["Cell"], alignment=TA_CENTER,
        )
        S["Header"] = ParagraphStyle(
            "Header", fontName="DejaVuSans-Bold", fontSize=8.1, leading=10.8,
            textColor=colors.white, alignment=TA_LEFT,
        )
        S["HeaderCenter"] = ParagraphStyle(
            "HeaderCenter", parent=S["Header"], alignment=TA_CENTER,
        )
        S["Caption"] = ParagraphStyle(
            "Caption", fontName="DejaVuSans", fontSize=8.4, leading=12,
            alignment=TA_CENTER, textColor=SLATE, spaceBefore=4, spaceAfter=11,
        )
        S["TableTitle"] = ParagraphStyle(
            "TableTitle", fontName="DejaVuSans-Bold", fontSize=8.8, leading=12,
            alignment=TA_CENTER, textColor=NAVY, spaceBefore=6, spaceAfter=4,
        )
        S["Code"] = ParagraphStyle(
            "Code", fontName="DejaVuSansMono", fontSize=7.4, leading=10.4,
            textColor=colors.HexColor("#0f172a"),
        )
        S["Quote"] = ParagraphStyle(
            "Quote", fontName="DejaVuSerif-Italic", fontSize=9.6, leading=15.5,
            alignment=TA_JUSTIFY, textColor=SLATE, leftIndent=0.8 * cm, rightIndent=0.6 * cm,
            spaceBefore=4, spaceAfter=8, borderColor=TEAL, borderWidth=0, backColor=None,
        )
        S["Ref"] = ParagraphStyle(
            "Ref", fontName="DejaVuSans", fontSize=9, leading=13.5, alignment=TA_LEFT,
            leftIndent=0.8 * cm, firstLineIndent=-0.8 * cm, spaceAfter=6, textColor=colors.HexColor("#1f2937"),
        )
        S["Bullet"] = ParagraphStyle(
            "Bullet", parent=S["ListItem"], bulletIndent=4, leftIndent=0.85 * cm,
        )
        return S

    # ------------------------------------------------------------------ helpers
    def set_chapter(self, chapter: str) -> None:
        self.chapter = str(chapter)
        self.fig_no = 0
        self.tbl_no = 0

    def p(self, story, text, style="Body", raw=False):
        content = text if raw else esc(text)
        story.append(Paragraph(content, self.styles[style]))

    def h1(self, story, kicker: str, title: str):
        toc_text = f"{kicker.replace('<br/>', ' ')} {title}".strip()
        story.append(TocHeading(f"{esc(kicker)}<br/>{esc(title)}", self.styles["ChapterTitle"],
                                toc_level=0, toc_text=toc_text))

    def front_title(self, story, text: str, toc: bool = False, level: int = 0):
        if toc:
            story.append(TocHeading(esc(text), self.styles["FrontTitle"], toc_level=level, toc_text=text))
        else:
            story.append(Paragraph(esc(text), self.styles["FrontTitle"]))

    def h2(self, story, text: str):
        story.append(TocHeading(esc(text), self.styles["H2"], toc_level=1, toc_text=text))

    def h3(self, story, text: str):
        story.append(Paragraph(esc(text), self.styles["H3"]))

    def bullets(self, story, items, numbered: bool = False, style="ListItem"):
        for i, item in enumerate(items, 1):
            bullet = f"{i}." if numbered else "•"
            if isinstance(item, tuple):
                head, body = item
                txt = f"<b>{esc(head)}</b> {esc(body)}"
            else:
                txt = esc(item)
            story.append(Paragraph(txt, self.styles[style], bulletText=bullet))
        story.append(Spacer(1, 2))

    def table(self, story, caption: str | None, header, rows, widths, align=None,
              font_size: float = 8.1, header_bg=NAVY, first_col_bold: bool = False,
              keep: bool = True, center_cols: list[int] | None = None, header_center: bool = False):
        """Tabel dengan header berwarna, zebra, dan caption bernomor otomatis."""
        align = align or []
        center_cols = center_cols or []
        flow = []
        if caption:
            self.tbl_no += 1
            flow.append(Paragraph(f"Tabel {esc(self.chapter)}.{self.tbl_no} &nbsp; {esc(caption)}",
                                  self.styles["TableTitle"]))
        cell = ParagraphStyle("cellx", parent=self.styles["Cell"], fontSize=font_size,
                              leading=font_size * 1.36)
        cell_b = ParagraphStyle("cellb", parent=cell, fontName="DejaVuSans-Bold", textColor=NAVY)
        cell_c = ParagraphStyle("cellc", parent=cell, alignment=TA_CENTER)
        header_c = ParagraphStyle("hdr", parent=self.styles["Header"], fontSize=font_size)
        header_c_c = ParagraphStyle("hdrc", parent=header_c, alignment=TA_CENTER)

        def fmt(val, style):
            if isinstance(val, Paragraph):
                return val
            return Paragraph(esc(val), style)

        data = []
        hdr_row = []
        for j, h in enumerate(header):
            hstyle = header_c_c if (header_center or j in center_cols or (align and align[j] == "CENTER")) else header_c
            hdr_row.append(fmt(h, hstyle))
        data.append(hdr_row)
        for i, row in enumerate(rows):
            r = []
            for j, val in enumerate(row):
                st = cell
                if j == 0 and first_col_bold:
                    st = cell_b
                if j in center_cols or (j < len(align) and align[j] == "CENTER"):
                    st = cell_c
                    if j == 0 and first_col_bold:
                        st = ParagraphStyle("bc", parent=cell_b, alignment=TA_CENTER)
                r.append(fmt(val, st))
            data.append(r)

        t = Table(data, colWidths=[w * cm for w in widths], repeatRows=1, hAlign="CENTER")
        style = [
            ("BACKGROUND", (0, 0), (-1, 0), header_bg),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#dbe2ea")),
            ("LINEBELOW", (0, 0), (-1, 0), 0.8, header_bg),
            ("LEFTPADDING", (0, 0), (-1, -1), 5),
            ("RIGHTPADDING", (0, 0), (-1, -1), 5),
            ("TOPPADDING", (0, 0), (-1, -1), 3.5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
        ]
        for i in range(1, len(data)):
            if i % 2 == 0:
                style.append(("BACKGROUND", (0, i), (-1, i), ZEBRA))
        t.setStyle(TableStyle(style))
        flow.append(t)
        flow.append(Spacer(1, 9))
        if keep and len(data) <= 14:
            story.append(KeepTogether(flow))
        else:
            story.extend(flow)

    def figure(self, story, filename: str, caption: str, width_cm: float = 16.0):
        path = self.assets / filename
        with PILImage.open(path) as im:
            w, h = im.size
        width = width_cm * cm
        height = width * h / w
        max_h = 18.5 * cm
        if height > max_h:
            height = max_h
            width = height * w / h
        self.fig_no += 1
        cap = Paragraph(f"Gambar {esc(self.chapter)}.{self.fig_no} &nbsp; {esc(caption)}",
                        self.styles["Caption"])
        img = Image(str(path), width=width, height=height)
        img.hAlign = "CENTER"
        story.append(KeepTogether([Spacer(1, 3), img, cap]))

    def code(self, story, text: str, caption: str | None = None):
        if caption:
            self.tbl_no += 1
            story.append(Paragraph(f"Tabel {esc(self.chapter)}.{self.tbl_no} &nbsp; {esc(caption)}",
                                   self.styles["TableTitle"]))
        safe = pdf_safe(text)
        pre = Preformatted(safe, self.styles["Code"])
        t = Table([[pre]], colWidths=[16.0 * cm], hAlign="CENTER")
        t.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), LIGHT),
            ("BOX", (0, 0), (-1, -1), 0.5, BORDER),
            ("LEFTPADDING", (0, 0), (-1, -1), 8),
            ("RIGHTPADDING", (0, 0), (-1, -1), 8),
            ("TOPPADDING", (0, 0), (-1, -1), 6),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ]))
        story.append(KeepTogether([t, Spacer(1, 9)]))


# ---------------------------------------------------------------------------
# Cover, header, footer
# ---------------------------------------------------------------------------
BULAN = [
    "Januari", "Februari", "Maret", "April", "Mei", "Juni", "Juli",
    "Agustus", "September", "Oktober", "November", "Desember",
]


def _wrap_canvas(canv, text: str, font: str, size: float, max_width: float) -> list[str]:
    words = text.split()
    lines, line = [], ""
    for w in words:
        test = (line + " " + w).strip()
        if stringWidth(test, font, size) <= max_width or not line:
            line = test
        else:
            lines.append(line)
            line = w
    if line:
        lines.append(line)
    return lines


def draw_cover(canv, doc, L: ReportLayout) -> None:
    data = L.data
    W, H = A4
    canv.saveState()
    # Background putih + band atas
    canv.setFillColor(colors.HexColor("#0f172a"))
    canv.rect(0, H - 12.6 * cm, W, 12.6 * cm, stroke=0, fill=1)
    # aksen teal
    canv.setFillColor(colors.HexColor("#0d9488"))
    canv.rect(0, H - 12.75 * cm, W, 0.18 * cm, stroke=0, fill=1)
    # dekorasi lingkaran halus
    canv.setFillColor(colors.HexColor("#134e4a"))
    canv.circle(W - 1.2 * cm, H - 1.0 * cm, 3.6 * cm, stroke=0, fill=1)
    canv.setFillColor(colors.HexColor("#115e59"))
    canv.circle(W - 5.0 * cm, H - 10.8 * cm, 2.2 * cm, stroke=0, fill=1)

    left = 2.0 * cm
    maxw = W - 4.0 * cm
    canv.setFillColor(colors.HexColor("#5eead4"))
    canv.setFont("DejaVuSans-Bold", 8.6)
    canv.drawString(left, H - 2.2 * cm, "LAPORAN PENELITIAN  ·  NATURAL LANGUAGE PROCESSING")
    canv.setFillColor(colors.HexColor("#94a3b8"))
    canv.setFont("DejaVuSans", 8.2)
    canv.drawString(left, H - 2.85 * cm, "Klasifikasi Teks Biner  ·  IndoBERT  ·  Aplikasi Web Monolith")

    title = "DETEKSI PROMOSI JUDI ONLINE (JUDOL) PADA KOMENTAR YOUTUBE BERBAHASA INDONESIA DENGAN FINE-TUNING INDOBERT"
    canv.setFillColor(colors.white)
    canv.setFont("DejaVuSans-Bold", 21.5)
    y = H - 4.6 * cm
    for line in _wrap_canvas(canv, title, "DejaVuSans-Bold", 21.5, maxw - 1.2 * cm):
        canv.drawString(left, y, line)
        y -= 0.95 * cm
    canv.setFillColor(colors.HexColor("#cbd5e1"))
    canv.setFont("DejaVuSans", 10.2)
    sub = ("Pipeline NLP end-to-end: eksplorasi data, preprocessing, fine-tuning, evaluasi, "
           "threshold tuning, dan deployment inference tanpa retraining.")
    y -= 0.25 * cm
    for line in _wrap_canvas(canv, sub, "DejaVuSans", 10.2, maxw - 2.2 * cm):
        canv.drawString(left, y, line)
        y -= 0.55 * cm

    # Kartu statistik
    cards = [
        ("45.592 → 34.204", "komentar mentah → unik siap split", colors.HexColor("#0d9488")),
        ("99,56%", "akurasi pada data test (3.421)", colors.HexColor("#2563eb")),
        ("98,71%", "F1-macro pada data test", colors.HexColor("#d97706")),
    ]
    cw, ch, gap = 5.55 * cm, 2.35 * cm, 0.42 * cm
    cy = H - 16.25 * cm
    for i, (val, label, accent) in enumerate(cards):
        cx = left + i * (cw + gap)
        canv.setFillColor(colors.HexColor("#f8fafc"))
        canv.setStrokeColor(colors.HexColor("#e2e8f0"))
        canv.setLineWidth(0.8)
        canv.roundRect(cx, cy, cw, ch, 0.18 * cm, stroke=1, fill=1)
        canv.setFillColor(accent)
        canv.rect(cx, cy + ch - 0.12 * cm, cw, 0.12 * cm, stroke=0, fill=1)
        canv.setFillColor(colors.HexColor("#0f172a"))
        canv.setFont("DejaVuSans-Bold", 16)
        canv.drawString(cx + 0.35 * cm, cy + ch - 1.05 * cm, val)
        canv.setFillColor(colors.HexColor("#64748b"))
        canv.setFont("DejaVuSans", 7.6)
        for k, ln in enumerate(_wrap_canvas(canv, label, "DejaVuSans", 7.6, cw - 0.7 * cm)):
            canv.drawString(cx + 0.35 * cm, cy + ch - 1.52 * cm - k * 0.38 * cm, ln)

    # Ringkasan isi
    canv.setFillColor(colors.HexColor("#0f172a"))
    canv.setFont("DejaVuSans-Bold", 10.5)
    canv.drawString(left, H - 19.25 * cm, "Cakupan laporan")
    items = [
        "BAB I  Pendahuluan: latar belakang, rumusan masalah, tujuan, batasan, dan manfaat.",
        "BAB II  Perancangan sistem: dataset, seluruh tahap preprocessing, arsitektur model, training, evaluasi, threshold tuning, dan aplikasi web.",
        "BAB III  Kesimpulan dan saran pengembangan.",
        "Lampiran: contoh data, hasil prediksi, tabel threshold lengkap, dan manifest artefak.",
    ]
    canv.setFont("DejaVuSans", 8.8)
    canv.setFillColor(colors.HexColor("#334155"))
    yy = H - 20.0 * cm
    for it in items:
        for k, ln in enumerate(_wrap_canvas(canv, it, "DejaVuSans", 8.8, maxw - 0.4 * cm)):
            canv.drawString(left, yy, ln)
            yy -= 0.42 * cm
        yy -= 0.10 * cm

    # Blok penyusun
    bx, by, bw, bh = left, 1.75 * cm, W - 4.0 * cm, 4.25 * cm
    canv.setFillColor(colors.HexColor("#0f172a"))
    canv.roundRect(bx, by, bw, bh, 0.22 * cm, stroke=0, fill=1)
    now = datetime.now()
    tanggal = f"{now.day} {BULAN[now.month - 1]} {now.year}"
    canv.setFillColor(colors.HexColor("#5eead4"))
    canv.setFont("DejaVuSans-Bold", 8.2)
    canv.drawString(bx + 0.55 * cm, by + bh - 0.85 * cm, "DISUSUN OLEH")
    canv.setFillColor(colors.white)
    canv.setFont("DejaVuSans-Bold", 13)
    canv.drawString(bx + 0.55 * cm, by + bh - 1.65 * cm, "Ananda")
    canv.setFillColor(colors.HexColor("#cbd5e1"))
    canv.setFont("DejaVuSans", 8.6)
    canv.drawString(bx + 0.55 * cm, by + bh - 2.25 * cm,
                    "Mata Kuliah: Natural Language Processing  ·  Semester 7")
    canv.drawString(bx + 0.55 * cm, by + bh - 2.8 * cm, f"Tanggal: {tanggal}")
    canv.setFillColor(colors.HexColor("#94a3b8"))
    canv.setFont("DejaVuSansMono", 7.2)
    canv.drawString(bx + 0.55 * cm, by + 0.7 * cm,
                    "Model: indobenchmark/indobert-base-p1  ·  max_len 128  ·  threshold 0,50")
    canv.setFont("DejaVuSans", 7.2)
    canv.drawString(bx + 0.55 * cm, by + 0.35 * cm,
                    f"Dataset: dataset/dataset.csv  ·  {data['dataset_stats']['cleaning']['rows_after_dedup']:,} teks unik".replace(",", "."))
    canv.restoreState()


def draw_header_footer(canv, doc) -> None:
    W, H = A4
    canv.saveState()
    # Header
    canv.setStrokeColor(colors.HexColor("#e2e8f0"))
    canv.setLineWidth(0.6)
    canv.line(2.2 * cm, H - 1.75 * cm, W - 2.0 * cm, H - 1.75 * cm)
    canv.setFont("DejaVuSans", 7.2)
    canv.setFillColor(colors.HexColor("#64748b"))
    canv.drawString(2.2 * cm, H - 1.5 * cm, "Laporan Penelitian  ·  Deteksi Promosi Judi Online dengan IndoBERT")
    canv.drawRightString(W - 2.0 * cm, H - 1.5 * cm, "Natural Language Processing")
    # Footer
    canv.line(2.2 * cm, 1.55 * cm, W - 2.0 * cm, 1.55 * cm)
    canv.drawString(2.2 * cm, 1.1 * cm, "Pipeline NLP: preprocessing, fine-tuning, evaluasi, dan aplikasi web inference")
    canv.setFont("DejaVuSans-Bold", 7.8)
    canv.setFillColor(colors.HexColor("#0f172a"))
    canv.drawRightString(W - 2.0 * cm, 1.1 * cm, f"Halaman {doc.page}")
    canv.restoreState()


class ReportDoc(BaseDocTemplate):
    def __init__(self, filename: str, layout: ReportLayout, **kw):
        super().__init__(
            filename,
            pagesize=A4,
            leftMargin=2.45 * cm,
            rightMargin=2.2 * cm,
            topMargin=2.45 * cm,
            bottomMargin=2.05 * cm,
            title="Laporan Penelitian: Deteksi Promosi Judi Online dengan IndoBERT",
            author="Ananda",
            subject="Deteksi Judi Online (Judol) - Natural Language Processing",
            creator="ReportLab",
            **kw,
        )
        self.layout = layout
        cover_frame = Frame(0, 0, A4[0], A4[1], id="cover", leftPadding=0, rightPadding=0,
                            topPadding=0, bottomPadding=0)
        body_frame = Frame(self.leftMargin, self.bottomMargin, self.width, self.height,
                           id="normal", leftPadding=0, rightPadding=0, topPadding=4, bottomPadding=0)
        self.addPageTemplates([
            PageTemplate(id="cover", frames=[cover_frame], onPage=self._on_cover),
            PageTemplate(id="normal", frames=[body_frame], onPage=self._on_body),
        ])

    def _on_cover(self, canv, doc):
        draw_cover(canv, doc, self.layout)

    def _on_body(self, canv, doc):
        draw_header_footer(canv, doc)

    def afterFlowable(self, flowable):
        if isinstance(flowable, TocHeading):
            self.notify("TOCEntry", (flowable.toc_level, flowable.toc_text, self.page))
