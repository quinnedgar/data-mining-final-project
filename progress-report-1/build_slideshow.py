#!/usr/bin/env python3
"""Build progress_report_1.pptx from figures + report content.

Single deterministic generator: edit content here, rerun, get the same deck
with updated wording. See PYTHON_SLIDESHOW_EXECUTION_PLAN.md for the spec.

Usage:
    ./venv/bin/python progress-report-1/build_slideshow.py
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
FIG_DIR = ROOT / "output" / "figures"
OUT_FILE = ROOT / "progress-report-1" / "progress_report_1.pptx"

SLIDE_W, SLIDE_H = 13.333, 7.5
FONT = "Calibri"

DARK = RGBColor(0x2C, 0x3E, 0x50)
ACCENT = RGBColor(0x29, 0x80, 0xB9)
ALERT = RGBColor(0xE6, 0x7E, 0x22)
TEXT = RGBColor(0x34, 0x49, 0x5E)
MUTED = RGBColor(0x7F, 0x8C, 0x8D)
BG = RGBColor(0xF4, 0xF6, 0xF8)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)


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
    """Fix two python-pptx omissions that make strict readers reject the file.

    1. Accessing notes_slide adds a notes-master part and relationship, but
       python-pptx does not add <p:notesMasterIdLst> to presentation.xml. The
       dangling relationship breaks PowerPoint/Keynote ("file format is
       incorrect"). Insert the id list in schema order.
    2. The template's <p:sldSz type="screen4x3"> survives a 16:9 resize; set
       the type to match the dimensions.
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

    set_notes(
        slide,
        "Welcome. This is our first progress report for the Enveda CASMI 2026 "
        "molecule-identification competition. We will cover the data, what we "
        "learned from exploring it, our preprocessing, and our planned methods.",
    )
    return slide


def add_overview_slide(prs, title, bullets, stats, notes):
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

    set_notes(slide, notes)
    return slide


def add_figure_slide(prs, title, images, insight, notes, alert=False):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_title_bar(slide, title)

    body_top, body_h = 1.42, 4.82
    if len(images) == 1:
        l, t, w, h = fit_box(images[0], 0.5, body_top, 12.33, body_h)
        slide.shapes.add_picture(str(images[0]), Inches(l), Inches(t), Inches(w), Inches(h))
    else:
        half_w = 6.05
        for i, img in enumerate(images[:2]):
            x0 = 0.45 + i * (half_w + 0.28)
            l, t, w, h = fit_box(img, x0, body_top, half_w, body_h)
            slide.shapes.add_picture(str(img), Inches(l), Inches(t), Inches(w), Inches(h))

    add_insight_band(slide, insight, alert=alert)
    set_notes(slide, notes)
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


def add_table_slide(prs, title, headers, rows, notes, col_widths,
                    font_size=13, header_size=13, insight=None):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_title_bar(slide, title)

    table_top = 1.50
    table_h = 4.55 if insight else 5.35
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
        _cell_style(table.cell(0, c), h, header_size, WHITE, bold=True, fill=ACCENT)

    severity_col = next((i for i, h in enumerate(headers) if h.lower() == "severity"), None)
    for r, row in enumerate(rows, start=1):
        fill = WHITE if r % 2 else BG
        for c, value in enumerate(row):
            color = TEXT
            bold = False
            if severity_col is not None and c == severity_col:
                low = value.lower()
                if low in ("high", "critical"):
                    color = ALERT
                    bold = True
                elif low == "medium":
                    color = rgb("D68910")
                    bold = True
            _cell_style(table.cell(r, c), value, font_size, color, bold=bold, fill=fill)

    if insight:
        add_insight_band(slide, insight)
    set_notes(slide, notes)
    return slide


def add_two_column_slide(prs, title, left_heading, left_items,
                         right_heading, right_items, notes,
                         insight=None, bullet_size=13):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_title_bar(slide, title)

    panel_top, panel_h, panel_w = 1.45, 4.80, 6.05
    columns = [
        (0.45, left_heading, left_items),
        (0.45 + panel_w + 0.28, right_heading, right_items),
    ]
    for x, heading, items in columns:
        rounded_rect(slide, x, panel_top, panel_w, panel_h, BG, radius=0.05)
        htf = textbox(slide, x + 0.22, panel_top + 0.16, panel_w - 0.44, 0.42)
        add_plain_paragraph(htf, heading, 16, ACCENT, first=True, bold=True)
        btf = textbox(slide, x + 0.22, panel_top + 0.66, panel_w - 0.44, panel_h - 0.82)
        for i, item in enumerate(items):
            add_bullet_paragraph(btf, item, bullet_size, TEXT, first=(i == 0), space_after=7)

    if insight:
        add_insight_band(slide, insight)
    set_notes(slide, notes)
    return slide


# --------------------------------------------------------------------------
# timed read-off script (~3:55, 529 words) — mirrors PRESENTATION_SCRIPT.md
# --------------------------------------------------------------------------
SCRIPT = {
    1: "Hi, this is our first progress report for Enveda CASMI 2026: identifying small molecules from their MS/MS spectra.",
    2: "Our goal is to predict a molecule's structure, as SMILES, from its tandem mass spectrum. Each molecule can have several spectra, and we submit up to twenty-five ranked guesses. Scoring is MRR at twenty-five, with a hit requiring a tautomer-canonical InChIKey14 match. Training has 2.54 million spectra from 275,810 structures.",
    3: "The data comes from eleven libraries. enveda-180 dominates with 45 percent of spectra and 66 percent of structures. Public libraries add many spectra but fewer unique structures. Because the hidden test is natural-product-like, enveda-180 and enveda-np-examples are our closest proxies.",
    4: "We found several quality issues: base-peak intensity is missing in 46 percent of spectra, collision energy in 13 percent, and 84 percent of multi-adduct structures disagree on neutral mass. The local test set is a dummy, so validation must be internal.",
    5: "Training structures have a median of six spectra, with a long tail up to 1,468, while test molecules have about three. Fusing spectra per molecule can improve fragment coverage, and we should aggregate the three test spectra at inference.",
    6: "Positive mode is 75 percent of spectra, but adduct profiles differ by library; 16 percent of enveda-180 spectra are dimer adducts. After correcting adduct offsets, train and test neutral masses align, making neutral mass our primary retrieval coordinate.",
    7: "Collision energy is a library fingerprint; enveda-180 uses a fixed six-point grid. Spectra have a median of 42 peaks, and the top five peaks hold 48 percent of intensity. So top-K representations work, and collision energy should be a model input.",
    8: "Our key finding is mass ambiguity. At plus or minus 8.5 ppm, the median structure has 40 isomers in its mass window, and only 12 percent have five or fewer. Exact mass alone cannot identify a molecule, so retrieval must be followed by fragment-based reranking or generation.",
    9: "Fragments are collision-energy dependent: low-mass fragments dominate but are nonspecific, while water and CO losses are ubiquitous. No test spectra duplicate training, but 28,000 structures span multiple libraries. Random splits would leak, so GroupKFold by InChIKey14 is mandatory.",
    10: "enveda-180 and enveda-np-examples have higher molecular weight, more rings and stereocenters, and lower sp3 fraction, which are natural-product signatures. They are the best proxies for the hidden test.",
    11: "We validate with five-fold GroupKFold by InChIKey14 to prevent structure leakage. Our exact-mass-only baseline scores MRR at twenty-five of zero on a held-out fold, confirming mass filtering is necessary but far from sufficient.",
    12: "Five takeaways: fuse spectra per molecule; mass filtering leaves about 40 candidates; preprocessing must be library-aware; enveda libraries best proxy the hidden test; and GroupKFold by InChIKey14 is mandatory. Each is supported by our figures.",
    13: "We stream the three-gigabyte file once and build a four-stage cache: quality profile, spectrum summaries, structure aggregates, and RDKit properties. From these we engineer neutral mass, collision energy, peak complexity, library and adduct labels, and structural descriptors.",
    14: "We are considering retrieval-plus-reranking, a generative spectrum-to-SMILES model, and a hybrid we recommend: mass retrieval, then cross-attention reranking, with optional generative refinement. Main challenges, missing collision energy, unreliable neutral masses, the dummy test, and domain shift, all have concrete mitigations.",
}


# --------------------------------------------------------------------------
# deck content
# --------------------------------------------------------------------------
def build():
    required = [FIG_DIR / f"fig{i:02d}_{name}.png" for i, name in [
        (1, "library_composition"),
        (2, "spectra_per_structure"),
        (3, "ionmode_adduct"),
        (4, "precursor_neutral_mass"),
        (5, "collision_energy"),
        (6, "spectrum_complexity"),
        (7, "mass_window_ambiguity"),
        (8, "fragment_statistics"),
        (9, "overlap_leakage"),
        (10, "structure_properties"),
        (11, "validation_design"),
    ]]
    missing = [p.name for p in required if not p.exists()]
    if missing:
        raise SystemExit(f"Missing figures in {FIG_DIR}: {', '.join(missing)}")

    prs = Presentation()
    prs.slide_width = Emu(12192000)
    prs.slide_height = Emu(6858000)

    add_title_slide(
        prs,
        "Molecule Identification from MS/MS Spectra",
        "Enveda CASMI 2026 \u2014 First Progress Report",
        "NTU Data Mining Final Project\n28 October 2026\n2.54M spectra \u00b7 275,810 structures \u00b7 11 libraries",
    )

    add_overview_slide(
        prs,
        "Competition Overview",
        [
            "Predict a molecule's 2D structure (SMILES) from its LC-MS/MS tandem spectrum.",
            "Molecules yield many spectra across collision energies, adducts, and ion modes.",
            "Submit up to 25 ranked SMILES per molecule_id; scoring is molecule-level MRR@25.",
            "A hit = tautomer-canonical InChIKey14 match (stereo/tautomers ignored); hidden test \u2248 400 natural-product-like molecules.",
        ],
        [("2.54M", "training spectra"), ("275,810", "unique structures"), ("MRR@25", "molecule-level metric")],
        "The competition asks us to reconstruct a small molecule's structure from its "
        "tandem mass spectrum. Each molecule can have several spectra, and we submit a "
        "ranked list of up to 25 SMILES. A prediction counts if the tautomer-canonical "
        "InChIKey14 matches, so stereochemistry and tautomers are ignored. Training has "
        "2.54 million spectra over 275,810 structures; the hidden test is about 400 "
        "natural-product-like molecules.",
    )

    add_figure_slide(
        prs,
        "Data Composition",
        [FIG_DIR / "fig01_library_composition.png"],
        "enveda-180 alone supplies 45% of spectra and 66% of structures. Public libraries add "
        "many spectra but fewer unique structures, and the natural-product-like test makes "
        "enveda-180 and enveda-np-examples the closest proxies.",
        "This figure shows how the training data is distributed across 11 source libraries. "
        "enveda-180 dominates with 1.15 million spectra and 182,000 structures, while public "
        "libraries such as GNPS, MassBank, and MoNA contribute spectra but fewer unique "
        "structures because of cross-library overlap. The hidden test is natural-product-like, "
        "so enveda-180 and enveda-np-examples are our best distributional proxies, and models "
        "will be biased toward enveda chemistry unless we reweight.",
    )

    add_table_slide(
        prs,
        "Key Data Quality Issues",
        ["Issue", "Severity", "Detail"],
        [
            ["Missing base_peak_intensity", "High", "45.8% missing in train"],
            ["Missing collision energy", "Medium", "13.3% of spectra lack CE annotation"],
            ["Precursor m/z outliers", "Medium", "Max 2.4M; <0.1% above 2000"],
            ["Adduct mass-table gaps", "Low", "13 rare adducts fixed; 18 variants unmapped"],
            ["Neutral-mass disagreement", "Medium", "83.7% of multi-adduct structures disagree >10 ppm"],
            ["Dummy local test", "Critical", "All SMILES = CCO; no local scoring possible"],
        ],
        "Before modelling we profiled data quality. Nearly half the spectra lack a base-peak "
        "intensity, and about 13% lack collision energy. Precursor m/z has extreme outliers, "
        "and among structures measured with multiple adducts, 83.7% disagree on neutral mass by "
        "more than 10 ppm, mostly from rare or mislabeled adducts. The local test set is a dummy "
        "with placeholder SMILES, so we can only validate internally.",
        [3.95, 1.4, 6.98],
        insight="Most issues are manageable with per-library imputation and reliability flags; "
                "the dummy test set means validation must be internal and leakage-safe.",
    )

    add_figure_slide(
        prs,
        "Spectra per Structure & Fusion Opportunity",
        [FIG_DIR / "fig02_spectra_per_structure.png"],
        "Median 6 spectra per structure in train (max 1,468) but only ~3 per test molecule. "
        "Fusing spectra per molecule can raise fragment coverage and S/N; inference should "
        "aggregate the ~3 test spectra.",
        "This histogram and ECDF show how many spectra we have per structure. The training "
        "median is 6, with 90% of structures at 14 or fewer, but a long tail reaches 1,468 "
        "spectra for one structure. Test molecules have a median of 3 spectra. That means "
        "fusing multiple spectra per molecule is a direct way to improve signal, and at "
        "inference we should aggregate the roughly three spectra each test molecule provides.",
    )

    add_figure_slide(
        prs,
        "Ion Mode, Adducts & Neutral Mass",
        [FIG_DIR / "fig03_ionmode_adduct.png", FIG_DIR / "fig04_precursor_neutral_mass.png"],
        "Positive mode is 75%, but adduct profiles are library-specific: 16% of enveda-180 "
        "spectra are dimer adducts. Corrected adduct offsets align train and test neutral "
        "mass, making mass the primary retrieval coordinate.",
        "The left figure breaks down ion mode and adducts by library. Positive mode dominates "
        "at 75%, but the adduct mix varies sharply: enveda-180 has a large share of dimer "
        "adducts, pluskal_ms2 is formate-heavy, and spectraverse is ammonium-heavy. The right "
        "figure shows precursor m/z and neutral mass for train and test. Once adduct offsets "
        "are corrected, the test range sits inside the training bulk, so neutral mass is a "
        "reliable primary coordinate for candidate retrieval.",
    )

    add_figure_slide(
        prs,
        "Collision Energy & Spectrum Complexity",
        [FIG_DIR / "fig05_collision_energy.png", FIG_DIR / "fig06_spectrum_complexity.png"],
        "Collision-energy protocols are library fingerprints (enveda-180 uses a fixed 6-point "
        "grid). Median spectra have 42 peaks and the top 5 peaks hold 48% of intensity \u2014 "
        "top-K representations are viable and CE should be a model input.",
        "On the left, collision energy is clearly library-specific: enveda-180 uses a fixed "
        "six-point grid, pluskal_ms2 uses eight values, while riken and massbank are nearly "
        "continuous. On the right, spectrum complexity: median peak count is 42, the top five "
        "peaks hold about 48% of total intensity, and the precursor peak is present in 61% of "
        "train and 73% of test spectra. This supports sparse top-K peak representations and "
        "conditioning models on collision energy.",
    )

    add_figure_slide(
        prs,
        "Mass-Window Ambiguity (Key Finding)",
        [FIG_DIR / "fig07_mass_window_ambiguity.png"],
        "Key finding: at \u00b18.5 ppm the median structure has 40 isomers inside its mass window "
        "(max 382); only 12% have \u22645. Exact mass alone cannot identify a molecule \u2014 "
        "fragment matching or generative ranking is required.",
        "This is our key data finding. For every training structure we counted how many other "
        "structures fall within a high-resolution mass tolerance. At plus or minus 8.5 ppm the "
        "median structure has 40 competitors and the maximum is 382; only 12% have five or "
        "fewer. At 20 ppm the median rises to 79. Exact mass filtering is useful, but it leaves "
        "dozens of isomers, so retrieval must be followed by fragment-based reranking or a "
        "generative model.",
        alert=True,
    )

    add_figure_slide(
        prs,
        "Fragment Patterns & Leakage Checks",
        [FIG_DIR / "fig08_fragment_statistics.png", FIG_DIR / "fig09_overlap_leakage.png"],
        "Fragments are CE-dependent: low-mass bins dominate but are non-specific, while H\u2082O "
        "and CO losses are ubiquitous. Zero test spectra duplicate train, yet 28K structures span "
        "multiple libraries \u2014 random splits leak, so GroupKFold by InChIKey14 is mandatory.",
        "The left figure summarizes fragment statistics from a 200,000-spectrum sample. Low-mass "
        "bins such as 43, 41, and 39 Da are most common but not very specific, and water and "
        "carbon-monoxide losses dominate. The heatmap shows fragment patterns shift with "
        "collision energy, so features should be CE-aware. The right figure covers overlap and "
        "leakage: no local test spectrum duplicates training data, but about 28,000 structures "
        "appear in more than one library, and 1,756 SMILES collapse to 1,612 InChIKey14. Random "
        "splits would therefore leak, making GroupKFold by InChIKey14 mandatory.",
    )

    add_figure_slide(
        prs,
        "Structure Properties & Test Proxy",
        [FIG_DIR / "fig10_structure_properties.png"],
        "enveda-180 and enveda-np-examples skew to higher MW, more rings and stereocenters, and "
        "lower sp\u00b3 fraction \u2014 natural-product chemistry. They are the best training and "
        "validation proxies for the hidden test.",
        "Using RDKit we computed structure properties by library. enveda-180 and "
        "enveda-np-examples have higher molecular weight, more rings, more stereocenters, and a "
        "lower sp3 fraction than public libraries such as GNPS and MassBank. Those are typical "
        "natural-product signatures, so these two libraries best resemble the hidden test and "
        "should be prioritized for training and validation.",
    )

    add_figure_slide(
        prs,
        "Validation Design",
        [FIG_DIR / "fig11_validation_design.png"],
        "Validation uses 5-fold GroupKFold by InChIKey14 to prevent structure leakage. The "
        "exact-mass-only baseline scores MRR@25 = 0.0000 on a held-out fold: mass filtering is "
        "necessary but far from sufficient.",
        "Our validation design uses five-fold GroupKFold grouped by InChIKey14, which keeps all "
        "spectra of a structure in the same fold and prevents leakage. Folds are balanced at "
        "roughly 55,000 structures each. As a rough reference we ran an exact-mass candidate "
        "ranking baseline on a held-out fold and it scored MRR@25 of zero, because the true "
        "structure is never in the candidate pool and mass alone leaves dozens of isomers. This "
        "sets a floor and motivates fragment-aware methods.",
    )

    add_table_slide(
        prs,
        "Top 5 Takeaways",
        ["Rank", "Takeaway", "Evidence"],
        [
            ["1", "Fuse multiple spectra per molecule", "Median 6 train spectra (max 1,468); ~3 per test molecule"],
            ["2", "Mass filtering is necessary but leaves ~40 candidates", "\u00b18.5 ppm: median 40 isomers; only 12% have \u22645"],
            ["3", "Library-aware preprocessing is critical", "enveda-180 dimers; fixed vs continuous CE grids"],
            ["4", "enveda-180 + enveda-np-examples proxy the hidden test", "Higher MW, rings, stereo; lower sp\u00b3 fraction"],
            ["5", "GroupKFold by InChIKey14 is mandatory", "28K multi-library structures; leakage-safe split"],
        ],
        "Five takeaways organize the rest of the project. First, fuse spectra per molecule. "
        "Second, mass filtering is necessary but leaves about 40 candidates. Third, preprocessing "
        "must be library-aware because adducts and CE grids differ. Fourth, enveda-180 and "
        "enveda-np-examples are the best proxies for the hidden test. Fifth, validation must use "
        "GroupKFold by InChIKey14 to avoid leakage. Each is tied to a figure we have shown.",
        [0.9, 5.5, 5.93],
    )

    add_two_column_slide(
        prs,
        "Preprocessing Pipeline & Features",
        "4-stage streaming cache (data/processed/)",
        [
            "1. Quality profile \u2014 missing rates, duplicates, structure links",
            "2. Spectrum summaries \u2014 neutral mass, CE, complexity flags",
            "3. Structure aggregates \u2014 spectra, libraries, adducts per key",
            "4. RDKit properties \u2014 MW, rings, stereo, QED, Bertz",
        ],
        "Key engineered features",
        [
            "Neutral mass from precursor m/z + corrected adduct offset",
            "Collision energy as float; library-specific grids for imputation",
            "Top-5 intensity fraction and precursor-peak presence",
            "Library ID, ion mode, and adduct type",
            "Structure descriptors for domain and complexity signals",
        ],
        "We never load the full 3 GB parquet. Instead we stream it once in 100,000-row batches "
        "and build a four-stage cache: quality profile, per-spectrum summaries, per-structure "
        "aggregates, and RDKit properties. From these we engineer neutral mass, collision "
        "energy, peak-complexity features, library and adduct labels, and structural "
        "descriptors. Everything is precomputed and aligned by spectrum index and InChIKey14, "
        "so later experiments never re-read the raw data.",
        insight="All features are precomputed and aligned by spectrum_idx and inchikey14, so "
                "experiments never re-read the 3 GB raw parquet.",
    )

    add_two_column_slide(
        prs,
        "Proposed Approaches & Challenges",
        "Proposed approaches",
        [
            "A \u00b7 Retrieval + rerank \u2014 mass window \u2192 fragment cosine \u2192 top-25",
            "B \u00b7 Generative \u2014 spectrum encoder \u2192 SMILES decoder (beam 25)",
            "C \u00b7 Hybrid (recommended) \u2014 mass retrieval \u2192 cross-attention reranker \u2192 optional generative refinement",
        ],
        "Challenges & mitigations",
        [
            "13% missing CE \u2192 impute per-library CE grids",
            "84% neutral-mass disagreement \u2192 flag unreliable, use median",
            "Dummy test \u2192 GroupKFold internal validation only",
            "Class imbalance \u2192 library-aware sampling / loss weights",
            "Hidden domain shift \u2192 prioritize enveda libraries",
        ],
        "We are considering three approaches. Retrieval plus fragment reranking is simple and "
        "interpretable and cannot hallucinate structures. A generative spectrum-to-SMILES model "
        "can propose novel structures but is harder to train and may produce invalid SMILES. Our "
        "recommended direction is a hybrid: use mass to retrieve about 40 candidates, then a "
        "cross-attention reranker trained on fused spectra, with optional generative refinement "
        "for isomers. The main challenges are missing collision energy, unreliable neutral "
        "masses, the dummy test set, class imbalance, and domain shift; each has a concrete "
        "mitigation shown here.",
        insight="Recommended direction: hybrid retrieval + reranking, validated with GroupKFold "
                "and prioritized toward enveda chemistry.",
    )

    # Override the long-form notes with the timed ~4-minute read-off script so
    # the deck matches PRESENTATION_SCRIPT.md.
    for idx, slide in enumerate(prs.slides, start=1):
        set_notes(slide, SCRIPT[idx])
        if idx != 1:
            add_footer(slide, idx)

    finalize_package(prs)
    prs.save(OUT_FILE)

    n_fig = sum(1 for s in prs.slides for sh in s.shapes if sh.shape_type == 13)
    n_notes = sum(1 for s in prs.slides if s.has_notes_slide and s.notes_slide.notes_text_frame.text.strip())
    print(f"Saved {OUT_FILE}")
    print(f"Slides: {len(prs.slides)} | Figures: {n_fig} | Notes: {n_notes}/{len(prs.slides)}")


if __name__ == "__main__":
    build()
