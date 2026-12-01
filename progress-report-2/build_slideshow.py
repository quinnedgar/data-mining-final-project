#!/usr/bin/env python3
"""Build progress_report_2.pptx from report figures + deck text.

The deck mirrors progress_report_1's visual language: 16:9, dark title slide,
blue/orange accents, figure slides with a one-line insight band, and speaker
notes that match PRESENTATION_SCRIPT.md. Edit content here and rerun for a
deterministic rebuild.

Usage:
    ./venv/bin/python progress-report-2/build_slideshow.py
"""

from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.opc.constants import RELATIONSHIP_TYPE as RT
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

ROOT = Path(__file__).resolve().parent.parent
REPORT = ROOT / "progress-report-2"
FIG_DIR = REPORT / "figures"
OUT_FILE = REPORT / "progress_report_2.pptx"

SLIDE_W, SLIDE_H = 13.333, 7.5
FONT = "Calibri"

DARK = RGBColor(0x2C, 0x3E, 0x50)
ACCENT = RGBColor(0x29, 0x80, 0xB9)
ALERT = RGBColor(0xE6, 0x7E, 0x22)
TEXT = RGBColor(0x34, 0x49, 0x5E)
MUTED = RGBColor(0x7F, 0x8C, 0x8D)
BG = RGBColor(0xF4, 0xF6, 0xF8)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
PALE_BLUE = RGBColor(0xEA, 0xF3, 0xF9)


# --------------------------------------------------------------------------
# low-level helpers
# --------------------------------------------------------------------------
def rgb(hexstr):
    return RGBColor.from_string(hexstr)


def textbox(slide, left, top, width, height, anchor=MSO_ANCHOR.TOP):
    box = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = box.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = 0
    tf.margin_right = 0
    tf.margin_top = 0
    tf.margin_bottom = 0
    return tf


def style_run(run, size, color, bold=False, italic=False):
    run.font.name = FONT
    run.font.size = Pt(size)
    run.font.color.rgb = color
    run.font.bold = bold
    run.font.italic = italic


def add_bullet_paragraph(tf, text, size, color, first=False, bold=False, space_after=6):
    p = tf.paragraphs[0] if first else tf.add_paragraph()
    p.space_after = Pt(space_after)
    p.line_spacing = 1.04
    run = p.add_run()
    run.text = text
    style_run(run, size, color, bold=bold)
    pPr = p._p.get_or_add_pPr()
    pPr.set("marL", str(Pt(18)))
    pPr.set("indent", str(-Pt(18)))
    pPr.append(pPr.makeelement(qn("a:buFont"), {"typeface": "Arial"}))
    pPr.append(pPr.makeelement(qn("a:buChar"), {"char": "\u2022"}))
    return p


def add_plain_paragraph(tf, text, size, color, first=False, bold=False, space_after=4):
    p = tf.paragraphs[0] if first else tf.add_paragraph()
    p.space_after = Pt(space_after)
    p.line_spacing = 1.04
    run = p.add_run()
    run.text = text
    style_run(run, size, color, bold=bold)
    return p


def rounded_rect(slide, left, top, width, height, fill, radius=0.08):
    shape = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE,
        Inches(left), Inches(top), Inches(width), Inches(height),
    )
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill
    shape.line.fill.background()
    shape.shadow.inherit = False
    try:
        shape.adjustments[0] = radius
    except (IndexError, ValueError):
        pass
    return shape


def add_footer(slide, number):
    tf = textbox(slide, 0.5, 7.16, 9.0, 0.25)
    add_plain_paragraph(tf, "NTU Data Mining \u00b7 Enveda CASMI 2026", 9, MUTED, first=True)
    tf2 = textbox(slide, 11.8, 7.16, 1.05, 0.25)
    p = add_plain_paragraph(tf2, str(number), 9, MUTED, first=True)
    p.alignment = PP_ALIGN.RIGHT


def set_notes(slide, text):
    slide.notes_slide.notes_text_frame.text = text.strip()


def add_title_bar(slide, title):
    tf = textbox(slide, 0.5, 0.30, 12.33, 0.92, anchor=MSO_ANCHOR.MIDDLE)
    add_plain_paragraph(tf, title, 30, DARK, first=True, bold=True)
    bar = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(0.5), Inches(1.24), Inches(1.6), Inches(0.055)
    )
    bar.fill.solid()
    bar.fill.fore_color.rgb = ACCENT
    bar.line.fill.background()
    bar.shadow.inherit = False


def add_insight_band(slide, text, alert=False):
    fill = ALERT if alert else ACCENT
    band = rounded_rect(slide, 0.45, 6.38, 12.43, 0.68, fill, radius=0.14)
    tf = band.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = Inches(0.18)
    tf.margin_right = Inches(0.18)
    tf.margin_top = 0
    tf.margin_bottom = 0
    p = tf.paragraphs[0]
    run = p.add_run()
    run.text = text
    style_run(run, 13, WHITE)


def finalize_package(prs):
    """Fix two python-pptx omissions that strict readers reject.

    1. Accessing notes_slide adds a notes-master part and relationship, but
       python-pptx does not add <p:notesMasterIdLst> to presentation.xml.
    2. The template's <p:sldSz type="screen4x3"> survives a 16:9 resize.
    """
    pres = prs.part._element

    sld_sz = pres.find(qn("p:sldSz"))
    if sld_sz is not None:
        sld_sz.set("type", "screen16x9")

    if pres.find(qn("p:notesMasterIdLst")) is None:
        notes_rid = next(
            (rid for rid, rel in prs.part.rels.items() if rel.reltype == RT.NOTES_MASTER),
            None,
        )
        if notes_rid:
            id_list = pres.makeelement(qn("p:notesMasterIdLst"), {})
            id_list.append(
                id_list.makeelement(qn("p:notesMasterId"), {qn("r:id"): notes_rid})
            )
            sld_master_ids = pres.find(qn("p:sldMasterIdLst"))
            if sld_master_ids is not None:
                sld_master_ids.addnext(id_list)
            else:
                pres.insert(0, id_list)


def fit_box(path, left, top, box_w, box_h):
    with Image.open(path) as im:
        iw, ih = im.size
    aspect = iw / ih
    if box_w / box_h > aspect:
        h = box_h
        w = h * aspect
    else:
        w = box_w
        h = w / aspect
    return left + (box_w - w) / 2, top + (box_h - h) / 2, w, h


# --------------------------------------------------------------------------
# slide builders
# --------------------------------------------------------------------------
def add_title_slide(prs, title, subtitle, meta):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    bg = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, 0, 0, prs.slide_width, prs.slide_height
    )
    bg.fill.solid()
    bg.fill.fore_color.rgb = DARK
    bg.line.fill.background()
    bg.shadow.inherit = False

    accent = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(0.9), Inches(2.55), Inches(2.2), Inches(0.09)
    )
    accent.fill.solid()
    accent.fill.fore_color.rgb = ACCENT
    accent.line.fill.background()
    accent.shadow.inherit = False

    tf = textbox(slide, 0.9, 2.85, 11.5, 1.7)
    add_plain_paragraph(tf, title, 40, WHITE, first=True, bold=True)

    tf2 = textbox(slide, 0.9, 4.55, 11.5, 0.6)
    add_plain_paragraph(tf2, subtitle, 22, RGBColor(0xB8, 0xD4, 0xE8), first=True)

    tf3 = textbox(slide, 0.9, 5.55, 11.5, 1.2)
    for i, line in enumerate(meta.split("\n")):
        add_plain_paragraph(tf3, line, 14, RGBColor(0xA9, 0xB7, 0xC4), first=(i == 0), space_after=3)

    return slide


def add_overview_slide(prs, title, bullets, stats):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_title_bar(slide, title)

    tf = textbox(slide, 0.55, 1.44, 12.2, 2.75)
    for i, b in enumerate(bullets):
        add_bullet_paragraph(tf, b, 16, TEXT, first=(i == 0), space_after=8)

    card_w, gap, left = 3.9, 0.315, 0.5
    for i, (number, label) in enumerate(stats):
        x = left + i * (card_w + gap)
        rounded_rect(slide, x, 4.42, card_w, 1.72, BG, radius=0.10)
        ctf = textbox(slide, x + 0.15, 4.60, card_w - 0.3, 0.9, anchor=MSO_ANCHOR.MIDDLE)
        p = add_plain_paragraph(ctf, number, 34, ACCENT, first=True, bold=True)
        p.alignment = PP_ALIGN.CENTER
        ltf = textbox(slide, x + 0.15, 5.50, card_w - 0.3, 0.45)
        p2 = add_plain_paragraph(ltf, label, 13, MUTED, first=True)
        p2.alignment = PP_ALIGN.CENTER

    return slide


def add_figure_slide(prs, title, image, insight, alert=False):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_title_bar(slide, title)
    l, t, w, h = fit_box(image, 0.5, 1.42, 12.33, 4.82)
    slide.shapes.add_picture(str(image), Inches(l), Inches(t), Inches(w), Inches(h))
    add_insight_band(slide, insight, alert=alert)
    return slide


def _cell_style(cell, text, size, color, bold=False, fill=None, align=PP_ALIGN.LEFT):
    if fill is not None:
        cell.fill.solid()
        cell.fill.fore_color.rgb = fill
    cell.margin_left = Inches(0.10)
    cell.margin_right = Inches(0.10)
    cell.margin_top = Inches(0.03)
    cell.margin_bottom = Inches(0.03)
    cell.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf = cell.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.alignment = align
    run = p.add_run()
    run.text = text
    style_run(run, size, color, bold=bold)


def add_table_slide(prs, title, headers, rows, insight, col_widths, font_size=12.5):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_title_bar(slide, title)

    table_top = 1.50
    table_h = 4.55
    n_rows = len(rows) + 1
    shape = slide.shapes.add_table(
        n_rows, len(headers), Inches(0.5), Inches(table_top),
        Inches(sum(col_widths)), Inches(table_h),
    )
    table = shape.table
    table.first_row = True
    table.horz_banding = False

    for i, w in enumerate(col_widths):
        table.columns[i].width = Inches(w)
    header_h = 0.42
    body_h = (table_h - header_h) / len(rows)
    table.rows[0].height = Inches(header_h)
    for r in range(1, n_rows):
        table.rows[r].height = Inches(body_h)

    for c, h in enumerate(headers):
        _cell_style(table.cell(0, c), h, 13, WHITE, bold=True, fill=ACCENT)

    for r, row in enumerate(rows, start=1):
        fill = WHITE if r % 2 else BG
        for c, value in enumerate(row):
            _cell_style(table.cell(r, c), value, font_size, TEXT, fill=fill)

    add_insight_band(slide, insight)
    return slide


def add_two_column_slide(prs, title, left_heading, left_items,
                         right_heading, right_items, insight, bullet_size=13,
                         space_after=7):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_title_bar(slide, title)

    panel_top, panel_h, panel_w = 1.45, 4.62, 6.05
    columns = [
        (0.45, left_heading, left_items),
        (0.45 + panel_w + 0.28, right_heading, right_items),
    ]
    for x, heading, items in columns:
        rounded_rect(slide, x, panel_top, panel_w, panel_h, BG, radius=0.05)
        htf = textbox(slide, x + 0.22, panel_top + 0.16, panel_w - 0.44, 0.42)
        add_plain_paragraph(htf, heading, 16, ACCENT, first=True, bold=True)
        btf = textbox(slide, x + 0.22, panel_top + 0.68, panel_w - 0.44, panel_h - 0.85)
        for i, item in enumerate(items):
            add_bullet_paragraph(btf, item, bullet_size, TEXT, first=(i == 0),
                                 space_after=space_after)

    add_insight_band(slide, insight)
    return slide


def add_flow_slide(prs, title, steps, insight):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_title_bar(slide, title)

    labels = textbox(slide, 0.5, 1.47, 12.3, 0.28)
    add_plain_paragraph(labels, "QUERY SPECTRA", 10, MUTED, first=True, bold=True)
    labels2 = textbox(slide, 0.5, 1.47, 12.3, 0.28)
    p = add_plain_paragraph(labels2, "RANKED SMILES", 10, MUTED, first=True, bold=True)
    p.alignment = PP_ALIGN.RIGHT

    box_w, gap, left, top, height = 2.22, 0.30, 0.5, 1.76, 3.05
    for i, (heading, body, detail) in enumerate(steps):
        x = left + i * (box_w + gap)
        rounded_rect(slide, x, top, box_w, height, BG, radius=0.06)
        strip = slide.shapes.add_shape(
            MSO_SHAPE.RECTANGLE, Inches(x), Inches(top), Inches(box_w), Inches(0.075)
        )
        strip.fill.solid()
        strip.fill.fore_color.rgb = ACCENT if i < 4 else ALERT
        strip.line.fill.background()
        strip.shadow.inherit = False
        htf = textbox(slide, x + 0.16, top + 0.18, box_w - 0.32, 0.55)
        add_plain_paragraph(htf, heading, 15.5, ACCENT if i < 4 else ALERT, first=True, bold=True)
        btf = textbox(slide, x + 0.16, top + 0.76, box_w - 0.32, 1.28)
        add_plain_paragraph(btf, body, 11.6, TEXT, first=True)
        dtf = textbox(slide, x + 0.16, top + 2.10, box_w - 0.32, 0.78)
        add_plain_paragraph(dtf, detail, 9.8, MUTED, first=True)

        if i < len(steps) - 1:
            ax = x + box_w + 0.045
            arrow = slide.shapes.add_shape(
                MSO_SHAPE.RIGHT_ARROW, Inches(ax), Inches(top + height / 2 - 0.13),
                Inches(0.21), Inches(0.26),
            )
            arrow.fill.solid()
            arrow.fill.fore_color.rgb = MUTED
            arrow.line.fill.background()
            arrow.shadow.inherit = False

    note1 = textbox(slide, 0.55, 5.02, 12.2, 0.34)
    add_plain_paragraph(
        note1,
        "OFFLINE ARTIFACTS   728k catalog  \u00b7  mass index  \u00b7  Morgan fingerprints  \u00b7  reference spectra",
        11.5, MUTED, first=True,
    )
    note2 = textbox(slide, 0.55, 5.38, 12.2, 0.34)
    add_plain_paragraph(
        note2,
        "ONLINE   deterministic, bounded to 5,000 candidates per tier, and shared by validation and submission",
        11.5, TEXT, first=True,
    )
    add_insight_band(slide, insight)
    return slide


def add_action_cards(prs, title, cards, insight):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_title_bar(slide, title)

    card_w, gap, left, top, height = 3.95, 0.29, 0.5, 1.55, 4.48
    colors = [ACCENT, ALERT, DARK]
    for i, (number, heading, body, why, target) in enumerate(cards):
        x = left + i * (card_w + gap)
        rounded_rect(slide, x, top, card_w, height, BG, radius=0.06)
        ntf = textbox(slide, x + 0.25, top + 0.22, card_w - 0.5, 0.9)
        add_plain_paragraph(ntf, number, 36, colors[i], first=True, bold=True)
        htf = textbox(slide, x + 0.25, top + 1.18, card_w - 0.5, 0.5)
        add_plain_paragraph(htf, heading, 18, DARK, first=True, bold=True)
        btf = textbox(slide, x + 0.25, top + 1.74, card_w - 0.5, 1.45)
        add_plain_paragraph(btf, body, 14.2, TEXT, first=True)
        wtf = textbox(slide, x + 0.25, top + 2.86, card_w - 0.5, 0.55)
        add_plain_paragraph(wtf, why, 11.5, MUTED, first=True)
        ttf = textbox(slide, x + 0.25, top + 3.58, card_w - 0.5, 0.62)
        add_plain_paragraph(ttf, target, 11.5, colors[i], first=True, bold=True)

    add_insight_band(slide, insight)
    return slide


# --------------------------------------------------------------------------
# timed read-off script (~3:50, target < 4:00)
# --------------------------------------------------------------------------
SCRIPT = {
    1: "This is our second progress report for Enveda CASMI 2026. We now have a submitted retrieval system, but open-world ranking is the bottleneck.",
    2: "The task is to identify a molecule's structure from its tandem mass spectrum and submit up to 25 ranked SMILES. Scoring is MRR@25, with a hit defined by tautomer-canonical InChIKey14. The hidden set is about 400 natural-product-like molecules and is open-world, so training alone cannot solve it. Training: 2.54 million spectra, 275,810 structures. Our local test has real spectra but no labels; only the sample submission is dummy.",
    3: "We built a bounded retrieval and re-ranking pipeline. Spectra become peaks and neutral losses, then one or two neutral-mass hypotheses. These retrieve a mass-gated candidate set from a 728,000-structure training plus COCONUT catalog. Tier 1 scores training candidates by spectral cosine; Tier 2a scores COCONUT candidates by fingerprint transfer from spectral analogs. Scores are fused, deduplicated, and cut to 25. It is offline, deterministic, and shared by validation and submission.",
    4: "Coverage and ambiguity grew together. COCONUT adds 452,000 structures, but at plus or minus 8.5 ppm the median catalog structure has 58 competitors, and only 30.8 percent have 25 or fewer. Mass is a useful filter, but it cannot produce the final top 25.",
    5: "Validation shows the central gap. Closed-world, M2 scores 0.954. On novel_db, where the structure is removed from training but remains in COCONUT, it scores 0.033, up from 0.025 for M1. A simple mass-only ranking scores 0.158, about five times better. Fusion is adding noise.",
    6: "Coverage is not the main local failure. The gold structure is in the 500-candidate pool every time, but only 71.6 percent are in the top 50. The failure is concentrated in the natural-product-like enveda-180 library: 0.0003 for M2 versus 0.069 for mass-only.",
    7: "On the first hidden-test submission we scored 0.075 MRR@25. The output was valid: 400 rows, 9,887 entries, no invalid SMILES, and no fallbacks. Inference took 2,428 seconds, the full build 2,504 seconds, inside the nine-hour limit but four and a half times slower than local.",
    8: "Preprocessing is done once. We stream training into binned peaks and losses, correct adduct offsets, cluster spectra into mass hypotheses, and build a mass index plus Morgan fingerprints. Peaks and losses are direct evidence; mass, ion mode, and adduct condition the score; fingerprints provide the external structure prior. We kept the features small and interpretable.",
    9: "What worked: the retrieval framing, a 0.954 closed-world Tier 1, a reliable submission writer, and leakage-safe validation. What did not: Tier 2a loses to mass-only on novel molecules, enveda-180 is effectively zero, and M3, trained on only 5,000 structures, never beat M2 and was excluded.",
    10: "The main challenges are open-world coverage, fusion calibration, natural-product domain shift, fold variance, and M3 scale. Mitigations are a filtered PubChem pool, a bounded Tier 3 route, weight calibration with a mass-only fallback, an enveda-like holdout, more validation molecules, and full-scale M3 training.",
    11: "Next: calibrate fusion to beat the 0.158 mass-only baseline without regressing closed-world; lift top-50 and top-100 recall; and scale M3 while adding a novelty route. The system is complete, but 0.075 is a baseline, not a final score.",
}


# --------------------------------------------------------------------------
# deck content
# --------------------------------------------------------------------------
def build():
    required = [
        FIG_DIR / "deck_catalog_ambiguity.png",
        FIG_DIR / "deck_validation_gap.png",
        FIG_DIR / "deck_coverage_library.png",
        FIG_DIR / "deck_submission_attempt.png",
    ]
    missing = [p.name for p in required if not p.exists()]
    if missing:
        raise SystemExit(
            f"Missing deck figures in {FIG_DIR}: {', '.join(missing)}. "
            "Run scripts/make_slideshow_figures.py first."
        )

    prs = Presentation()
    prs.slide_width = Emu(12192000)
    prs.slide_height = Emu(6858000)
    core = prs.core_properties
    core.title = "Enveda CASMI 2026 - Second Progress Report"
    core.subject = "Retrieval and re-ranking for open-world molecule identification"
    core.author = "NTU Data Mining Final Project"
    core.comments = "Progress Report 2 slide deck; target runtime under four minutes."

    add_title_slide(
        prs,
        "Retrieval for Open-World Molecule ID",
        "Enveda CASMI 2026 \u2014 Second Progress Report",
        "NTU Data Mining Final Project\n16 November 2026\n0.075 leaderboard MRR@25 \u00b7 728k candidates \u00b7 2.54M spectra",
    )

    add_overview_slide(
        prs,
        "Competition at a Glance",
        [
            "Identify a molecule's 2D structure from LC-MS/MS spectra; submit up to 25 ranked SMILES per molecule.",
            "Metric: molecule-level MRR@25; a hit requires a tautomer-canonical InChIKey14 match.",
            "Hidden test \u2248 400 natural-product-like molecules; open-world, so a training lookup alone cannot solve it.",
            "Local test has 1,213 real spectra over 400 molecules but no labels; only sample_submission is dummy all-CCO.",
        ],
        [("2.54M", "training spectra"), ("275,810", "unique structures"), ("400", "hidden molecules")],
    )

    add_flow_slide(
        prs,
        "What We Built: A7 Retrieval + Re-ranking",
        [
            ("Encode", "Spectra become binned peaks and neutral losses.",
             "0.01 Da peak bins \u00b7 0.02 Da loss bins \u00b7 top 80 peaks."),
            ("Retrieve", "Mass-gated candidates from the unified catalog.",
             "728,171 structures \u00b7 10/25 ppm windows \u00b7 5,000 cap per tier."),
            ("Tier 1 score", "Spectral cosine on training candidates.",
             "Fragment and loss cosine \u00b7 precursor \u00b7 ion mode \u00b7 adduct."),
            ("Tier 2a score", "Fingerprint transfer for COCONUT candidates.",
             "Morgan r2/2048 \u00b7 softmax analog query \u00b7 fuzzy Tanimoto."),
            ("Fuse", "Rank, deduplicate, and emit 25 SMILES.",
             "Mass compatibility \u00b7 NP prior \u00b7 within-tier ranks."),
        ],
        "Offline, deterministic, and bounded: one code path for validation and submission. Tier 3 is disabled, so the system can only retrieve catalog structures.",
    )

    add_figure_slide(
        prs,
        "Coverage Grew, but Mass Ambiguity Grew Too",
        FIG_DIR / "deck_catalog_ambiguity.png",
        "COCONUT adds 452,449 structures, but the median query now has 58 mass-window competitors. Only 30.8% of catalog structures have \u226425 competitors.",
    )

    add_figure_slide(
        prs,
        "Validation Exposes the Open-World Gap",
        FIG_DIR / "deck_validation_gap.png",
        "M2 improves novel_db from 0.025 to 0.033, but a simple mass-only ranking reaches 0.158. The fusion is worse than the baseline it was meant to beat.",
        alert=True,
    )

    add_figure_slide(
        prs,
        "The Gold Is in the Pool; the Ranking Is Not",
        FIG_DIR / "deck_coverage_library.png",
        "Candidate recall@500 is 1.000, so the bottleneck is ordering. On natural-product-like enveda-180, M2 scores 0.0003 versus 0.069 for mass-only.",
        alert=True,
    )

    add_figure_slide(
        prs,
        "Submission Attempt 1: Valid, but Only 0.075",
        FIG_DIR / "deck_submission_attempt.png",
        "400 rows, 9,887 entries, 0 invalid SMILES, 0 fallbacks, 187 duplicate identities removed. Inference: 2,428 s; build: 2,504 s \u2014 safe, but 4.5\u00d7 slower than local.",
    )

    add_two_column_slide(
        prs,
        "Preprocessing and Feature Engineering",
        "Preprocessing, done once",
        [
            "Stream 2.54M spectra: 0.01 Da peak bins, 0.02 Da loss bins, top 80 peaks.",
            "Correct adduct offsets; 96.5% reliable; cluster at 10 ppm into 1\u20132 neutral masses.",
            "Merge train + COCONUT by InChIKey14; 728,171 structures and a sorted mass index.",
            "Precompute Morgan r2/2048 fingerprints for every catalog structure; mask invalid SMILES.",
            "Validate with 5-fold GroupKFold by InChIKey14, 50 molecules per fold.",
        ],
        "Features and selection rationale",
        [
            "Direct evidence: binned fragment peaks and neutral losses.",
            "Conditioning: precursor ppm, ion mode, and adduct family.",
            "External prior: Morgan fingerprint plus a softmax analog query fingerprint.",
            "Fusion: mass compatibility, natural-product prior, and within-tier ranks.",
            "Selection rule: chemically meaningful, interpretable, and fast to compute.",
            "Rejected: large black-box spectrum embeddings for this compute budget.",
        ],
        "Every feature is precomputed and aligned; validation and submission share the same inference path.",
        bullet_size=14.4,
        space_after=13,
    )

    add_two_column_slide(
        prs,
        "What Worked, What Did Not",
        "Worked",
        [
            "Retrieval framing: 728k structures collapse to ~237 mass-gated candidates.",
            "Closed-world Tier 1: MRR@25 = 0.954 with leakage-safe GroupKFold.",
            "Candidate recall@500 is 1.000; the gold structure is in the pool.",
            "Submission writer: 0 invalid SMILES, 0 fallbacks, sample order preserved.",
            "Evaluation harness: four split modes and candidate recall at four depths.",
        ],
        "Did not work",
        [
            "Tier 2a fusion: 0.033 novel_db versus 0.158 for mass-only.",
            "Natural-product transfer: enveda-180 novel_db is effectively zero.",
            "M3 learned fingerprints: 5,000 structures, smoke-only, excluded.",
            "True novelty: PubChem not indexed; Tier 3 disabled.",
            "Kaggle runtime: 4.5\u00d7 slower than local; profile I/O before scaling.",
        ],
        "The next gain is calibration and coverage, not a larger model.",
        bullet_size=14.4,
        space_after=13,
    )

    add_table_slide(
        prs,
        "Challenges and Mitigations",
        ["Challenge", "Evidence", "Mitigation"],
        [
            ["Open-world coverage", "COCONUT only; PubChem not indexed; Tier 3 disabled", "Filtered PubChem; bounded Tier 3 proposals"],
            ["Fusion loses to mass-only", "novel_db: 0.158 baseline vs 0.033 M2", "Calibrate weights; add mass-only fallback"],
            ["Natural-product shift", "enveda-180: 0.0003 vs 0.069 baseline", "enveda-like holdout; reweight libraries"],
            ["Fold variance", "novel_db folds range 0.003\u20130.050", "More molecules; bootstrap confidence intervals"],
            ["M3 scale", "5,000 structures; smoke checks only", "100k\u2013150k structures; full 5-fold run"],
            ["Kaggle runtime", "2,428 s vs 535 s local", "Profile artifact I/O before scaling"],
        ],
        "No implementation blocker remains; the next work is experimental and compute-bound.",
        [2.9, 4.5, 4.9],
    )

    add_action_cards(
        prs,
        "Three Next Moves",
        [
            ("01", "Calibrate fusion",
             "Beat the 0.158 mass-only baseline on novel_db without regressing the 0.954 closed-world score.",
             "Why: fusion loses on 8 of 9 libraries.",
             "TARGET   novel_db > 0.158  \u00b7  closed-world \u2265 0.954"),
            ("02", "Lift recall@50/100",
             "Move more gold structures from the candidate pool into the re-ranker: 0.716 and 0.860 today.",
             "Why: recall@500 is 1.000, but @50 is only 0.716.",
             "NOW     0.716 @50  \u00b7  0.860 @100  \u00b7  1.000 @500"),
            ("03", "Scale and expand",
             "Full M3 at 100k\u2013150k structures; filtered PubChem; a bounded Tier 3 novelty route.",
             "Why: the 5k smoke model is not a tested alternative.",
             "TARGET   full 5-fold M3  \u00b7  filtered PubChem  \u00b7  Tier 3"),
        ],
        "Bottom line: complete, reproducible, and format-valid at 0.075 \u2014 open-world ranking is the bottleneck.",
    )

    for idx, slide in enumerate(prs.slides, start=1):
        set_notes(slide, SCRIPT[idx])
        if idx != 1:
            add_footer(slide, idx)

    finalize_package(prs)
    prs.save(OUT_FILE)

    n_fig = sum(1 for s in prs.slides for sh in s.shapes if sh.shape_type == 13)
    n_notes = sum(
        1 for s in prs.slides
        if s.has_notes_slide and s.notes_slide.notes_text_frame.text.strip()
    )
    print(f"Saved {OUT_FILE}")
    print(f"Slides: {len(prs.slides)} | Figures: {n_fig} | Notes: {n_notes}/{len(prs.slides)}")


if __name__ == "__main__":
    build()
