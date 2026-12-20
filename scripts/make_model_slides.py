# /// script
# dependencies = ["python-pptx"]
# ///
"""Builds docs/slides/model_comparison.pptx: model comparison, hard prompts, robustness, new
objects and the evaluation pitfalls we fixed (numbers: data/eval/final_v2_quick, docs/EVAL_LOG.md).

Uses docs/slides/control_and_small_fms.pptx as the template (theme, layout, footer) and leaves
it untouched.

    uv run scripts/make_model_slides.py
"""
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

REPO = Path(__file__).resolve().parent.parent
TEMPLATE = REPO / 'docs/slides/control_and_small_fms.pptx'
OUT = REPO / 'docs/slides/model_comparison.pptx'
DATA = REPO / 'data/eval/final_v2_quick'
FOOTER = 'Visual Servoing with Foundation Models  ·  Group C  ·  Elias Bitsch'

INK = RGBColor(0x1B, 0x24, 0x30)
INK2 = RGBColor(0x3D, 0x4A, 0x5C)
CARD = RGBColor(0xEE, 0xF1, 0xF4)
ORANGE = RGBColor(0xE4, 0x57, 0x2E)
TEAL = RGBColor(0x17, 0xA3, 0x98)
SLATE = RGBColor(0x5B, 0x6C, 0x82)
BLUE = RGBColor(0x2E, 0x86, 0xAB)
GRID = RGBColor(0xC9, 0xD1, 0xDA)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)


def text(slide, x, y, w, h, parts, size=15, color=INK2, bold=False, italic=False,
         align=None, anchor=None, font='Calibri'):
    """parts: str, or list of paragraphs; a paragraph is str or list of (text, colour|None)."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(0.02)
    if anchor:
        tf.vertical_anchor = anchor
    paras = parts if isinstance(parts, list) else [parts]
    for i, para in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        if align:
            p.alignment = align
        runs = para if isinstance(para, list) else [(para, None)]
        for t, c in runs:
            r = p.add_run()
            r.text = t
            f = r.font
            f.name, f.size, f.bold, f.italic = font, Pt(size), bold, italic
            f.color.rgb = c or color
    return tb


def card(slide, x, y, w, h, fill=CARD):
    s = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w),
                               Inches(h))
    s.adjustments[0] = 0.04
    s.fill.solid()
    s.fill.fore_color.rgb = fill
    s.line.fill.background()
    s.shadow.inherit = False
    return s


def badge(slide, x, y, n, color):
    s = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x), Inches(y), Inches(0.45), Inches(0.45))
    s.fill.solid()
    s.fill.fore_color.rgb = color
    s.line.fill.background()
    s.shadow.inherit = False
    tf = s.text_frame
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = str(n)
    r.font.size, r.font.bold, r.font.name = Pt(15), True, 'Calibri'
    r.font.color.rgb = WHITE


def _border(cell, color=GRID):
    tcPr = cell._tc.get_or_add_tcPr()
    for tag in ('a:lnL', 'a:lnR', 'a:lnT', 'a:lnB'):
        ln = tcPr.find(qn(tag))
        if ln is None:
            ln = tcPr.makeelement(qn(tag), {})
            tcPr.append(ln)
        ln.set('w', '9525')
        for child in list(ln):
            ln.remove(child)
        fill = ln.makeelement(qn('a:solidFill'), {})
        clr = fill.makeelement(qn('a:srgbClr'), {'val': str(color)})
        fill.append(clr)
        ln.append(fill)


def table(slide, x, y, widths, rows, size=13, row_h=0.42, header_size=None):
    """rows[0] = header. A cell is str or (str, colour) for a highlighted value."""
    shape = slide.shapes.add_table(len(rows), len(widths), Inches(x), Inches(y),
                                   Inches(sum(widths)), Inches(row_h * len(rows)))
    tbl = shape.table
    tblPr = tbl._tbl.tblPr
    tblPr.set('firstRow', '1')
    tblPr.set('bandRow', '0')
    style = tblPr.find(qn('a:tableStyleId'))
    if style is None:
        style = tblPr.makeelement(qn('a:tableStyleId'), {})
        tblPr.append(style)
    style.text = '{5940675A-B579-460E-94D1-54222C63F5DA}'  # "No Style, Table Grid"
    for i, w in enumerate(widths):
        tbl.columns[i].width = Inches(w)
    for r, row in enumerate(rows):
        tbl.rows[r].height = Inches(row_h)
        for c, val in enumerate(row):
            cell = tbl.cell(r, c)
            t, colour = val if isinstance(val, tuple) else (val, None)
            cell.fill.solid()
            cell.fill.fore_color.rgb = INK if r == 0 else WHITE
            cell.margin_left = cell.margin_right = Inches(0.08)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            _border(cell, INK if r == 0 else GRID)
            p = cell.text_frame.paragraphs[0]
            run = p.add_run()
            run.text = t
            f = run.font
            f.name = 'Calibri'
            f.size = Pt(header_size or size) if r == 0 else Pt(size)
            f.bold = r == 0 or colour is not None
            f.color.rgb = WHITE if r == 0 else (colour or INK)
    return shape


def new_slide(prs, title, notes):
    s = prs.slides.add_slide(prs.slide_layouts[1])
    next(iter(s.placeholders)).text = title
    # python-pptx does not copy the layout's slide-number placeholder: a small number instead
    text(s, 12.13, 7.0, 0.6, 0.3, str(len(prs.slides._sldIdLst)), size=10,
         color=RGBColor(0x9A, 0xA5, 0xB4), align=PP_ALIGN.RIGHT)
    s.notes_slide.notes_text_frame.text = notes
    return s


def stat_card(slide, x, y, w, h, big, small, color):
    card(slide, x, y, w, h)
    text(slide, x + 0.3, y + 0.15, w - 0.6, 0.75, big, size=30, color=color, bold=True,
         font='Cambria')
    text(slide, x + 0.3, y + 0.9, w - 0.6, h - 1.0, small, size=14)


def point_card(slide, x, y, w, h, n, color, head, body):
    card(slide, x, y, w, h)
    badge(slide, x + 0.28, y + 0.25, n, color)
    text(slide, x + 0.88, y + 0.2, w - 1.1, 0.6, head, size=15, color=INK, bold=True,
         anchor=MSO_ANCHOR.MIDDLE)
    text(slide, x + 0.28, y + 0.88, w - 0.5, h - 0.95, body, size=13)


def prepare():
    prs = Presentation(str(TEMPLATE))
    # drop the template's slides, keep theme and layouts
    sld_ids = prs.slides._sldIdLst
    for sid in list(sld_ids):
        prs.part.drop_rel(sid.rId)
        sld_ids.remove(sid)
    for shape in prs.slide_layouts[1].shapes:
        if shape.has_text_frame and 'Group C' in shape.text_frame.text:
            run = shape.text_frame.paragraphs[0].runs[0]
            for extra in shape.text_frame.paragraphs[0].runs[1:]:
                extra._r.getparent().remove(extra._r)
            run.text = FOOTER
    return prs


def slide_models(prs):
    s = new_slide(prs, 'Seven models, one job: find the target once', (
        'Every model only seeds the SAM 2 tracker; IBVS does the control. Parameters are counted '
        'from the weight files we run; Qwen is a mixture of experts, 36 billion in total but '
        '3.9 billion per token. LocateAnything (NVIDIA, non-commercial research licence) has '
        '3.4 billion '
        'in the language model and 0.4 billion in the vision encoder, runs locally in bf16 and '
        'needs '
        '8.9 GB of GPU memory. The cloud models publish nothing: outside estimates for the Opus 4 '
        'generation range from 0.3 to 6 trillion, we assume about 3.5 trillion, which would need '
        'about 3.5 TB of GPU memory at 8 bit per weight. Time per call is the median during the '
        'hard-prompt runs; cloud times include network and CLI. From the next campaign on, '
        'GPT-6.2 Sol, the mid-size model, replaces Astra, which hit the usage limit twice.'))
    rows = [['Model', 'Type', 'Parameters', 'Runs as', 'Time per call'],
            ['Grounding DINO tiny', 'detector', '172 million', 'fp32, laptop GPU', '0.4 s'],
            ['Grounding DINO base', 'detector', '232 million', 'fp32, laptop GPU', '0.5 s'],
            ['Gemma 4 E4B', 'VLM', '4.7 billion', '4-bit, llama.cpp', '3.8 s'],
            ['Qwen 4 35B-A3B', 'VLM, MoE', '36 billion (3.9 active)', '2-bit, llama.cpp', '6.0 s'],
            ['LocateAnything-3B', 'VLM', '3.8 billion', 'bf16, laptop GPU', '1.2 s'],
            ['Claude Opus 5.5', 'VLM', ('~3.5 trillion*', SLATE), 'cloud', '7.9 s'],
            ['GPT-6.2 Astra', 'VLM', ('~3.5 trillion*', SLATE), 'cloud', '10.3 s'],
            ['SAM 2.1 tiny', 'tracker', '39 million', 'fp32, every frame', '0.06-0.13 s']]
    table(s, 0.6, 1.45, [2.3, 1.15, 2.35, 1.75, 1.35], rows, size=13, row_h=0.42)
    text(s, 0.6, 5.35, 8.9, 0.9, [
        '* not published; our estimate (outside estimates for Opus 4: 0.3-6 trillion; ~3.5 '
        'trillion ≈ 3.5 TB GPU memory at 8 bit). Laptop GPU: RTX 3080 Ti, 16 GB. '
        'Next campaign: GPT-6.2 Sol (mid-size) instead of Astra (usage limit).'], size=12)
    stat_card(s, 9.85, 1.45, 2.88, 1.6, '×90 000', 'size range: SAM 2 (39 M) to a '
              'cloud VLM (~3.5 T)', BLUE)
    stat_card(s, 9.85, 3.2, 2.88, 1.6, '50 Hz', 'control loop; SAM 2 bridges the '
              '0.4-10 s per model call', TEAL)
    stat_card(s, 9.85, 4.95, 2.88, 1.6, '1 call', 'per target; again only after a loss',
              INK2)


def slide_hard(prs):
    s = new_slide(prs, 'Harder language separates the models', (
        'Descriptions name neither the object nor its colour; traps combine a colour and a noun '
        'that both exist in the scene but not together, like blue can. A detector scores words '
        'separately and always returns its best match, so it drives to the red can for red box. '
        'Only VLMs can say no target. LocateAnything ignores two of its three valid traps but '
        'boxes the blue box for blue can; its ball description converged 5.8 mm off. Opus '
        'rejects all four traps but is cautious with boxes: two '
        'descriptions converged 5.2 and 5.4 mm from the goal, just outside the 5 mm tolerance. '
        'The drinking vessel goes to the red can for every model: a drinks can is a drinking '
        'vessel, so this prompt is ambiguous rather than hard. One start pose per prompt: '
        'counts, not rates.'))
    rows = [['Model', 'Descriptions solved', 'Traps ignored'],
            ['Grounding DINO tiny', '3 / 4', ('0 / 4', ORANGE)],
            ['Grounding DINO base', '3 / 4', ('0 / 4', ORANGE)],
            ['Qwen 4 35B-A3B', '2 / 4', ('0 / 4', ORANGE)],
            ['Gemma 4 E4B', '1 / 3', ('0 / 3', ORANGE)],
            ['LocateAnything-3B', '2 / 4', '2 / 3'],
            ['Claude Opus 5.5', ('1 / 4', ORANGE), ('4 / 4', TEAL)],
            ['GPT-6.2 Astra', '3 / 4', '2 / 4']]
    text(s, 0.6, 1.3, 7.3, 0.4, 'Closed loop, start pose 1, valid runs only', size=15, color=INK,
         bold=True)
    table(s, 0.6, 1.8, [2.9, 2.2, 2.2], rows, size=14, row_h=0.45)
    text(s, 0.6, 5.5, 7.3, 0.8, 'Description: "the flat rectangular object". Trap: "blue can" '
         '(blue box and red can exist, a blue can does not).', size=13, italic=True)
    stat_card(s, 8.6, 1.3, 4.13, 1.6, 'Never "no"', 'Detectors always return their best match: '
              'every trap drives the arm to another object', ORANGE)
    stat_card(s, 8.6, 3.1, 4.13, 1.6, 'Opus 4 / 4', 'rejects every trap, but two of its '
              'boxes end 5.2 / 5.4 mm off (tolerance 5 mm)', TEAL)
    stat_card(s, 8.6, 4.9, 4.13, 1.6, '"drinking vessel"', 'goes to the red can for every '
              'model: a can is one too, the prompt is ambiguous', SLATE)


def slide_robust(prs):
    s = new_slide(prs, 'Occlusion biases depth, lighting does not matter', (
        'Grounding DINO plus SAM 2, four targets, start pose 1. Lighting from 30 to 150 percent: '
        'all runs succeed. A grey plate over 20 percent of the object: every run converges with '
        'the image error at zero, but the arm stops about 18 mm short along the optical axis. '
        'SAM 2 segments only the visible part, the smaller area reads as farther away, so IBVS '
        'moves closer until the visible part has the area of the whole object in the reference. '
        'At 40 percent the centroid moves too and the track ends on a neighbouring object. '
        'Converged is not arrived: only the ground truth shows it.'))
    rows = [['Condition', 'Success', 'Median final error', 'Outcome'],
            ['Nominal', '4 / 4', '4.1 mm', 'converged'],
            ['Light 30 %', '4 / 4', '3.6 mm', 'converged'],
            ['Light 150 %', '4 / 4', '3.9 mm', 'converged'],
            ['Occlusion 20 %', ('0 / 4', ORANGE), '18.9 mm', ('converged, short', ORANGE)],
            ['Occlusion 20 %, centre', ('0 / 4', ORANGE), '18.1 mm', ('converged, short', ORANGE)],
            ['Occlusion 40 %', ('0 / 4', ORANGE), '84.7 mm', ('wrong object', ORANGE)],
            ['Occlusion 40 %, centre', ('0 / 4', ORANGE), '58.8 mm', ('wrong object', ORANGE)]]
    table(s, 0.6, 1.45, [2.7, 1.2, 2.2, 2.2], rows, size=14, row_h=0.5)
    card(s, 9.2, 1.45, 3.53, 4.0)
    text(s, 9.5, 1.65, 3.0, 0.5, 'Why 18 mm short', size=17, color=INK, bold=True)
    text(s, 9.5, 2.2, 3.0, 3.2, [
        'Depth comes from the mask area.',
        'The plate hides part of the object: smaller area → "farther away" → the arm moves '
        'closer.',
        [('Image error ≈ 0, pose error 18 mm: ', ORANGE), ('only ground truth shows it.', None)]],
        size=14)


def slide_new_objects(prs):
    s = new_slide(prs, 'New objects: a transparent bottle and a metal can', (
        'Two objects spawned into the lab world at run time. The water bottle is transparent '
        'with a white cap; from above the cap and a faint ring are all there is. Only Opus '
        'finds it; its runs converge on it but 12 to 27 mm off, the same depth effect as under '
        'occlusion. Qwen finds it first, then SAM 2 loses the transparent body; DINO boxes a grey '
        'robot link and drives out of the workspace. For metal can every model takes the red '
        'can, already in the reference view: from above the shiny can looks like a ball. A '
        'wrong reference is invisible to IBVS, it converges back onto it; the runner now checks '
        'the reference centroid against the image centre.'))
    for i, (img, cap) in enumerate([('water_bottle_reference.png', 'water bottle (centre)'),
                                    ('metal_can_reference.png', 'metal can (centre)')]):
        path = DATA / 'ext_plain_opus55/images' / img
        if path.exists():
            s.shapes.add_picture(str(path), Inches(0.6 + i * 3.05), Inches(1.4), Inches(2.9))
        text(s, 0.6 + i * 3.05, 3.62, 2.9, 0.35, cap, size=12, italic=True)
    rows = [['Prompt', 'DINO', 'Qwen 4', 'Opus 5.5'],
            ['water bottle', ('safety stop', ORANGE), ('lost', ORANGE), ('27 mm', TEAL)],
            ['the transparent object', ('lost', ORANGE), ('lost', ORANGE), ('12 mm', TEAL)],
            ['metal can', ('red can', ORANGE), ('red can', ORANGE), ('red can', ORANGE)],
            ['red bottle (trap)', ('false box', ORANGE), ('false box', ORANGE),
             ('false box', ORANGE)]]
    table(s, 0.6, 4.15, [2.4, 1.4, 1.1, 1.1], rows, size=13, row_h=0.45)
    stat_card(s, 7.0, 1.4, 5.73, 1.6, 'Only Opus sees the bottle', 'converges on it 12-27 mm '
              'off: the mask covers the cap, depth is biased as under occlusion', TEAL)
    stat_card(s, 7.0, 3.2, 5.73, 1.6, '"metal can" → red can', 'all three models, already in '
              'the reference view: from above the shiny can looks like a ball', ORANGE)
    stat_card(s, 7.0, 5.0, 5.73, 1.6, 'Wrong reference', 'still "converges": IBVS returns to '
              'it without noticing; now checked against the image centre', SLATE)


def slide_pitfalls(prs):
    s = new_slide(prs, 'Evaluation pitfalls we hit, and how we fixed them', (
        'The Gemma contradiction from the intermediate presentation: Gemma solved a description '
        'in one plot and failed it in another. The runner waited a fixed time, and a slow model '
        'that had not answered yet was counted as not found. Now the runner listens to every '
        'model answer: no target counts only when the model says so three times; timeouts and '
        'failed calls are not counted. The same mistake was in the offline benchmark: Astra '
        'HTTP 502 errors and an OWLv2 bug were scored as answers. Rows where the model returned '
        'boxes but the tracker never held the target are now a counted failure. Every fix is in '
        'docs/EVAL_LOG.md.'))
    pts = [
        (ORANGE, 'Timeouts counted as "not found"', 'The Gemma contradiction: a slow model that '
         'had not answered yet scored as a miss. Now only real answers count.'),
        (ORANGE, 'Failed calls scored as answers', 'Offline benchmark: Astra HTTP 502 and an '
         'OWLv2 bug read as "not found". Now no row; OWLv2 0.00 → 0.69.'),
        (SLATE, 'Boxes, but no held track', 'Gemma: 32 boxes for the blue box, each a third '
         'off. Now "detected, track did not hold", a counted failure.'),
        (SLATE, 'Wrong reference converges', 'IBVS returns to a wrong reference without '
         'noticing. Now its centroid is checked against the image centre.'),
        (BLUE, 'Stale ground truth after a crash', 'A leftover node kept publishing the old '
         'pose. Now killed before each run; both blocks rerun.'),
        (BLUE, 'Ambiguous prompt', '"The drinking vessel" fits the can too: reported as '
         'ambiguity, not as a model failure.'),
    ]
    for i, (col, head, body) in enumerate(pts):
        x = 0.6 + (i % 3) * 4.1
        y = 1.4 + (i // 3) * 2.75
        point_card(s, x, y, 3.85, 2.5, i + 1, col, head, body)


def main():
    prs = prepare()
    slide_models(prs)
    slide_hard(prs)
    slide_robust(prs)
    slide_new_objects(prs)
    slide_pitfalls(prs)
    prs.save(str(OUT))
    print(f'wrote {OUT}')


if __name__ == '__main__':
    main()
