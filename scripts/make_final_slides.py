# /// script
# dependencies = ["python-pptx", "matplotlib"]
# ///
"""Builds docs/slides/draft_presentation.pptx, the draft of the final presentation, on the FHTW
template (docs/slides/fhtw_template.pptx). Every content slide names its speaker in the title.
Result figures come from the evaluation notebook (notebooks/figures), so run the notebook first.
The team finished final_presentation.pptx by hand in PowerPoint; this script does not touch it.

    uv run scripts/make_final_slides.py
"""
import copy
import math
import re
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.dml import MSO_LINE
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE, PP_PLACEHOLDER
from pptx.enum.text import PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

REPO = Path(__file__).resolve().parent.parent
TEMPLATE = REPO / 'docs/slides/fhtw_template.pptx'
OUT = REPO / 'docs/slides/draft_presentation.pptx'
FIG = REPO / 'notebooks/figures'
DOCS = REPO / 'docs'
FOOTER = 'Bitsch, Stix, Zhou: Visual Servoing with Foundation Models, MVSR Lab, 22.12.2026'
ELIAS, PHILIP, JIAYI = 'Elias Bitsch', 'Philip Stix', 'Jiayi Zhou'
GREY = RGBColor(0x72, 0x77, 0x7A)
BLACK = RGBColor(0, 0, 0)
BEST = RGBColor(0x00, 0x64, 0x9C)  # FHTW blue: best value in a table
CLOUD_SIZE = '~3.5 T (estimate)'
LAYOUT_TITLE, LAYOUT_CONTENT = 4, 7  # "1_TITELFOLIE Balken Blau", "INHALTSFOLIE 01 Weiss"
LEFT, WIDTH = 0.3, 9.4               # content area of the template, inches
TOP = 0.8
# IEEE style, numbered in order of first citation in the slides
REFERENCES = [
    'N. Ravi et al., "SAM 2: Segment anything in images and videos," in Proc. ICLR, 2025.',
    'F. Chaumette and S. Hutchinson, "Visual servo control. I. Basic approaches," IEEE Robot. '
    'Autom. Mag., vol. 13, no. 4, pp. 82-90, 2006.',
    'N. Koenig and A. Howard, "Design and use paradigms for Gazebo, an open-source multi-robot '
    'simulator," in Proc. IEEE/RSJ IROS, 2004, pp. 2149-2154.',
    'A. Lukežič, T. Vojíř, L. Čehovin Zajc, J. Matas, and M. Kristan, "Discriminative '
    'correlation filter with channel and spatial reliability," in Proc. IEEE CVPR, 2017.',
    'O. Tahri and F. Chaumette, "Point-based and region-based image moments for visual '
    'servoing of planar objects," IEEE Trans. Robot., vol. 21, no. 6, pp. 1116-1127, 2005.',
    'C. W. Wampler, "Manipulator inverse kinematic solutions based on vector formulations and '
    'damped least-squares methods," IEEE Trans. Syst., Man, Cybern., vol. 16, no. 1, '
    'pp. 93-101, 1986.',
    'A. Scherl, S. Thalhammer, B. Neuberger, W. Wöber, and J. García-Rodríguez, "ViT-VS: On '
    'the applicability of pretrained vision transformer features for generalizable visual '
    'servoing," in Proc. IEEE/RSJ IROS, 2025, arXiv:2503.04545.',
    'L. Yu, P. Poirson, S. Yang, A. C. Berg, and T. L. Berg, "Modeling context in referring '
    'expressions," in Proc. ECCV, 2016, pp. 69-85.',
    'C. Liu, H. Ding, and X. Jiang, "GRES: Generalized referring expression segmentation," in '
    'Proc. IEEE/CVF CVPR, 2023.',
    'S. He, H. Ding, C. Liu, and X. Jiang, "GREC: Generalized referring expression '
    'comprehension," arXiv:2308.16182, 2023.',
    'E. B. Wilson, "Probable inference, the law of succession, and statistical inference," '
    'J. Amer. Statist. Assoc., vol. 22, no. 158, pp. 209-212, 1927.',
    'S. Liu et al., "Grounding DINO: Marrying DINO with grounded pre-training for open-set '
    'object detection," in Proc. ECCV, 2024.',
    'M. Minderer, A. Gritsenko, and N. Houlsby, "Scaling open-vocabulary object detection," in '
    'Proc. NeurIPS, 2023.',
    'T. Cheng et al., "YOLO-World: Real-time open-vocabulary object detection," in Proc. '
    'IEEE/CVF CVPR, 2024.',
    'B. Xiao et al., "Florence-2: Advancing a unified representation for a variety of vision '
    'tasks," in Proc. IEEE/CVF CVPR, 2024.',
    'NVIDIA, "LocateAnything-3B," model card. [Online]. Available: '
    'huggingface.co/nvidia/LocateAnything-3B',
    'Google DeepMind, "Gemma 4 E4B," open-weight model (GGUF, llama.cpp).',
    'Qwen Team, Alibaba, "Qwen 4 35B-A3B," open-weight model (GGUF, llama.cpp).',
    'Anthropic, "Claude Opus 5.5," cloud model, accessed Dec. 2026.',
    'OpenAI, "GPT-6.3 Astra," cloud model, accessed Dec. 2026.',
    'X. Zhai, B. Mustafa, A. Kolesnikov, and L. Beyer, "Sigmoid loss for language image '
    'pre-training," in Proc. IEEE/CVF ICCV, 2023.',
    'M. Tschannen et al., "SigLIP 2: Multilingual vision-language encoders with improved '
    'semantic understanding, localization, and dense features," arXiv:2502.14786, 2025.',
    'A. Chen, H. Yu, Y. Wang, and R. Xiong, "CNS: Correspondence encoded neural image servo '
    'policy," arXiv:2309.09047, 2023.',
    'Qwen Team, "Qwen3-VL technical report," arXiv:2511.21631, 2025.',
]
# Short form and link of each reference, same order: the source line at the foot of a slide
LINKS = [
    ('Ravi et al., ICLR 2025', 'https://arxiv.org/abs/2408.00714'),
    ('Chaumette, Hutchinson, RAM 2006', 'https://doi.org/10.1109/MRA.2006.250573'),
    ('Koenig, Howard, IROS 2004', 'https://doi.org/10.1109/IROS.2004.1389727'),
    ('Lukežič et al., CVPR 2017', 'https://arxiv.org/abs/1611.08461'),
    ('Tahri, Chaumette, T-RO 2005', 'https://doi.org/10.1109/TRO.2005.853500'),
    ('Wampler, T-SMC 1986', 'https://doi.org/10.1109/TSMC.1986.4308957'),
    ('Scherl et al., IROS 2025', 'https://arxiv.org/abs/2503.04545'),
    ('Yu et al., ECCV 2016', 'https://arxiv.org/abs/1608.00272'),
    ('Liu et al., CVPR 2023', 'https://arxiv.org/abs/2306.00968'),
    ('He et al., 2023', 'https://arxiv.org/abs/2308.16182'),
    ('Wilson, JASA 1927', 'https://doi.org/10.1080/01621459.1927.10502953'),
    ('Liu et al., ECCV 2024', 'https://arxiv.org/abs/2303.05499'),
    ('Minderer et al., NeurIPS 2023', 'https://arxiv.org/abs/2306.09683'),
    ('Cheng et al., CVPR 2024', 'https://arxiv.org/abs/2401.17270'),
    ('Xiao et al., CVPR 2024', 'https://arxiv.org/abs/2311.06242'),
    ('NVIDIA, LocateAnything-3B', 'https://huggingface.co/nvidia/LocateAnything-3B'),
    ('Google DeepMind, Gemma 4', 'https://deepmind.google/models/gemma/'),
    ('Qwen Team, Qwen 4', 'https://qwen.ai'),
    ('Anthropic, Claude Opus 5.5', 'https://www.anthropic.com/claude'),
    ('OpenAI, GPT-6.3', 'https://openai.com'),
    ('Zhai et al., ICCV 2023', 'https://arxiv.org/abs/2303.15343'),
    ('Tschannen et al., 2025', 'https://arxiv.org/abs/2502.14786'),
    ('Chen et al., 2023', 'https://arxiv.org/abs/2309.09047'),
    ('Qwen Team, Qwen3-VL, 2025', 'https://arxiv.org/abs/2511.21631'),
]
# Short explanations of the terms on a slide, appended to its speaker notes
TERMS = {
    'Task and approach': [
        'IBVS (image-based visual servoing): the controller compares image features with '
        'those of a reference image and moves the camera until they match; no 3D pose needed',
        'Foundation model: large model trained by others on web data; we use it as published, '
        'without own training',
        'Open vocabulary: the target can be any text, not a fixed list of classes'],
    'System architecture': [
        'SAM 2: Segment Anything 2 (Meta); turns a box into a pixel mask and follows it from '
        'frame to frame with a memory of past frames',
        'Mask features: area (distance), centre (x, y), principal axis (rotation)',
        'Hand-eye transform: fixed pose of the camera on the gripper',
        'Damped least squares: stable inverse of the robot Jacobian, also near singularities',
        'Ground truth: true object and camera poses from Gazebo; only for the evaluation'],
    'Evaluation protocol': [
        'Converged: feature error below its threshold, the robot stops',
        'Success (ViT-VS): converged and the error reduced by more than 90 % of the start error',
        'IoU: overlap of two boxes, intersection divided by union; Acc@0.5: share of boxes '
        'with IoU of at least 0.5; mIoU: mean IoU',
        'N-acc: share of prompts for absent objects that the model correctly rejects',
        'CI: 95 % confidence interval; with few runs the true rate lies in this range with '
        '95 % probability; Wilson interval because it also works for small n and rates near '
        '0 or 100 %'],
    'Main configuration: Grounding DINO + SAM 2': [
        'CI: 95 % confidence interval (Wilson); 31/32 means the true rate is very likely '
        'between 84 and 99 %',
        'CSRT: classic box tracker from OpenCV; follows an image patch, gives only a box, no '
        'mask; loses the target more often when the view changes',
        'SAM 2 tracker: follows a pixel mask; area and axis stay exact while the camera moves',
        'Median: half of the runs are better, half worse; robust against single outliers',
        'Fig. 2: feature error on a log scale falls almost linearly, i.e. exponentially, as '
        'IBVS predicts'],
    'Model latency and the tracker': [
        'Problem: the model needs 0.3-8 s per call, the control loop runs every 33 ms',
        'Tracker: the model is called once, SAM 2 then delivers a mask in every frame',
        'Without tracker: the controller only gets new features when the model answers; '
        'possible for a fast detector (1 s), not for an 8 s VLM',
        'Price of the tracker: a few millimetres end error, because the mask follows the '
        'object less exactly than a fresh detection'],
    'Inside the models': [
        'Backbone / encoder: network that turns an image or a text into feature vectors',
        'Token: small piece of the input as a vector, a word piece or an image patch',
        'Attention: every token weighs which other tokens matter for it',
        'Decoder: produces the output, boxes, text or a mask',
        'Memory bank: SAM 2 stores the masks of past frames there',
        'Cloud models: architecture not published, used through their API'],
    'Inside a VLM: Qwen3-VL': [
        'Patch: small square of the image, e.g. 16 x 16 pixels',
        'Token: one patch or one word piece as a vector; the language model reads tokens',
        'Native resolution: the image is not squeezed to a fixed size, large images give more '
        'tokens',
        'Mixture of experts (MoE): many small sub-networks, only a few work per token; fast '
        'like a small model, knowledge like a large one',
        'DeepStack: image tokens go into several layers of the language model, not only the '
        'first'],
    'Model comparison, closed loop': [
        'Plain: name and colour, e.g. "blue box"; Description: neither name nor colour; Trap: '
        'object not in the scene, correct answer is "no target"',
        'Parameters: size of the model; Time/call: one answer of the model',
        'Blue: best value per column'],
    'Ranking: correct cases against time': [
        'Sorted by correct cases; same number: faster model first',
        'Blue: no other model is faster with as many correct cases',
        'Choice depends on the time budget: YOLO-World < 0.1 s, DINO tiny < 1 s, '
        'LocateAnything < 3 s, Opus without limit'],
    'Local and cloud VLMs': [
        'VLM (vision-language model): reads image and prompt, answers in text',
        'Local: runs on our GPU (llama.cpp, quantised); cloud: through the API',
        'Active parameters: Qwen is a mixture of experts, only 3.9 B of 36 B work per token'],
    'Failure cases on new objects': [
        'Orange box: the box the model returned; empty list: the model found nothing',
        'Observation only; the cause is not tested'],
    'Demo': [
        'Lichtblick: browser view of robot, camera and plots; marimo: notebook with the live '
        'controls'],
}
# Closed loop, four lab objects from start pose 1 (data/eval/final_v3_quick):
# model [ref], parameters, median time per call, plain, description, trap rejected
MODELS = [
    ('Grounding DINO tiny [12]', '172 M', '0.3 s', '4/4', '3/4', '0/4'),
    ('Grounding DINO base [12]', '232 M', '0.4 s', '3/4', '2/4', '0/4'),
    ('OWLv2 [13]', '155 M', '0.3 s', '1/4', '0/4', '1/4'),
    ('YOLO-World v2 S [14]', '~13 M + CLIP text', '0.04 s', '1/4', '0/4', '1/4'),
    ('Florence-2 base [15]', '230 M', '0.6 s', '3/4', '0/4', '0/4'),
    ('LocateAnything-3B [16]', '3.8 B', '2.4 s', '3/4', '4/4', '2/4'),
    ('Gemma 4 E4B [17]', '4.7 B', '3.8 s', '3/4', '2/4', '0/4'),
    ('Qwen 4 35B-A3B [18]', '36 B (3.9 B active)', '6.0 s', '3/4', '4/4', '0/4'),
    ('Claude Opus 5.5 [19]', CLOUD_SIZE, '7.9 s', '4/4', '4/4', '4/4'),
    ('GPT-6.3 Astra [20]', CLOUD_SIZE, '9.9 s', '4/4', '4/4', '4/4'),
]


def _value(cell):
    """Leading number of a table value ('0.29 / 0.26' -> 0.29, '3/4' -> 3), None if none."""
    m = re.match(r'[~≤]?\s*(\d+(?:\.\d+)?)', cell)
    return float(m.group(1)) if m else None


def best(cells, lower=False):
    """Marks the best of the given values as (value, True); ties all marked, all equal none."""
    vals = [_value(c) for c in cells]
    known = [v for v in vals if v is not None]
    if len(set(known)) < 2:
        return list(cells)
    top = min(known) if lower else max(known)
    return [(c, True) if v == top else c for c, v in zip(cells, vals)]


def best_row(row, lower=False):
    """Row of a comparison table: label, then one value per model."""
    return [row[0]] + best(row[1:], lower)


def best_columns(rows, cols, lower=()):
    """Marks the best value in each of the given columns (rows[0] is the header)."""
    out = [list(r) for r in rows]
    for c in cols:
        marked = best([r[c] for r in rows[1:]], c in lower)
        for r, val in zip(out[1:], marked):
            r[c] = val
    return out


def wilson(k, n, z=1.96):
    """95 % Wilson score interval in percent."""
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return f'{100 * max(0, centre - half):.0f}-{100 * min(1, centre + half):.0f} %'


def prepare():
    """Template with its sample slides removed: masters, layouts and theme stay."""
    prs = Presentation(str(TEMPLATE))
    sld_ids = prs.slides._sldIdLst
    for sid in list(sld_ids):
        prs.part.drop_rel(sid.rId)
        sld_ids.remove(sid)
    return prs


def text(slide, x, y, w, h, paras, size=14, color=BLACK, align=None, font=None, gap=0):
    """Plain text box; paras is a string or a list of paragraphs, gap: points after each."""
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = True
    for i, para in enumerate(paras if isinstance(paras, list) else [paras]):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        if align:
            p.alignment = align
        p.space_after = Pt(gap)
        run = p.add_run()
        run.text = para
        run.font.size, run.font.color.rgb = Pt(size), color
        if font:
            run.font.name = font
    return box


def new_slide(prs, title, speaker, notes):
    """Content slide: title with the speaker's name, footer and slide number from the layout."""
    layout = prs.slide_layouts[LAYOUT_CONTENT]
    s = prs.slides.add_slide(layout)
    head = s.shapes.title
    x, y, h = head.left, head.top, head.height  # inherited; setting width alone resets them
    head.left, head.top, head.width, head.height = x, y, Inches(7.0), h
    run = head.text_frame.paragraphs[0].add_run()
    run.text, run.font.size = title, Pt(22)
    if speaker:  # speaker right-aligned in the title row
        text(s, 7.3, head.top.inches, 2.4, head.height.inches, speaker, size=16, color=GREY,
             align=PP_ALIGN.RIGHT).text_frame.vertical_anchor = head.text_frame.vertical_anchor
    # python-pptx does not copy footer and slide number: take them over from the layout
    for ph in layout.placeholders:
        kind = ph.placeholder_format.type
        if kind in (PP_PLACEHOLDER.FOOTER, PP_PLACEHOLDER.SLIDE_NUMBER):
            el = copy.deepcopy(ph._element)
            s.shapes._spTree.append(el)
            if kind == PP_PLACEHOLDER.FOOTER:
                s.placeholders[ph.placeholder_format.idx].text_frame.text = FOOTER
    terms = TERMS.get(title)
    if terms:
        notes += '\n\nTerms:\n' + '\n'.join('- ' + t for t in terms)
    s.notes_slide.notes_text_frame.text = notes
    return s


def bullets(slide, items, x=LEFT, y=TOP, w=WIDTH, h=4.3, size=15):
    """Fills the layout's body placeholder (template bullets); items: str or (str, level)."""
    body = next(ph for ph in slide.placeholders
                if ph.placeholder_format.type == PP_PLACEHOLDER.BODY)
    body.left, body.top, body.width, body.height = Inches(x), Inches(y), Inches(w), Inches(h)
    tf = body.text_frame
    for i, item in enumerate(items):
        line, level = item if isinstance(item, tuple) else (item, 0)
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.level = level
        run = p.add_run()
        run.text = line
        run.font.size = Pt(size if level == 0 else size - 2)
    return body


def drop_body(slide):
    """Removes the unused body placeholder."""
    for ph in slide.placeholders:
        if ph.placeholder_format.type == PP_PLACEHOLDER.BODY:
            ph._element.getparent().remove(ph._element)


def _rule(cell, side, width, colour='000000'):
    """Sets one cell border: width in points, 0 = none."""
    tcPr = cell._tc.get_or_add_tcPr()
    tag = qn(f'a:ln{side}')
    ln = tcPr.find(tag)
    if ln is None:
        ln = tcPr.makeelement(tag, {})
        tcPr.append(ln)
    for child in list(ln):
        ln.remove(child)
    ln.set('w', str(int(width * 12700)))
    if width:
        fill = ln.makeelement(qn('a:solidFill'), {})
        fill.append(fill.makeelement(qn('a:srgbClr'), {'val': colour}))
        ln.append(fill)
    else:
        ln.append(ln.makeelement(qn('a:noFill'), {}))
    # The schema wants the borders (lnL, lnR, lnT, lnB) before the cell fill; PowerPoint ignores
    # borders that come after it
    order = [qn(f'a:ln{x}') for x in 'LRTB']
    borders = sorted((c for c in tcPr if c.tag in order), key=lambda c: order.index(c.tag))
    for child in borders:
        tcPr.remove(child)
    for i, child in enumerate(borders):
        tcPr.insert(i, child)


def table(slide, x, y, widths, rows, size=12, row_h=0.3):
    """Academic table: rule above and below the header and below the last row, thin grey rules
    between the body rows for reading across, no fills.
    A cell is a string, or (string, True) for the best value, set bold in FHTW blue.
    """
    shape = slide.shapes.add_table(len(rows), len(widths), Inches(x), Inches(y),
                                   Inches(sum(widths)), Inches(row_h * len(rows)))
    tbl = shape.table
    tblPr = tbl._tbl.tblPr
    tblPr.set('firstRow', '0')
    tblPr.set('bandRow', '0')
    style = tblPr.find(qn('a:tableStyleId'))
    if style is None:
        style = tblPr.makeelement(qn('a:tableStyleId'), {})
        tblPr.append(style)
    style.text = '{2D5ABB26-0587-4C30-8999-92F81FD0307C}'  # "No Style, No Grid"
    for i, w in enumerate(widths):
        tbl.columns[i].width = Inches(w)
    last = len(rows) - 1
    for r, row in enumerate(rows):
        tbl.rows[r].height = Inches(row_h)
        for c, val in enumerate(row):
            cell = tbl.cell(r, c)
            cell.fill.background()
            cell.margin_left = cell.margin_right = Inches(0.06)
            cell.margin_top = cell.margin_bottom = Inches(0.03)
            _rule(cell, 'L', 0)
            _rule(cell, 'R', 0)
            if r == 0:
                _rule(cell, 'T', 1.0)
            elif r == 1:
                _rule(cell, 'T', 0.75)
            else:
                _rule(cell, 'T', 0.5, 'BFBFBF')
            if r in (0, last):
                _rule(cell, 'B', 0.75)
            else:
                _rule(cell, 'B', 0.5, 'BFBFBF')
            t, top = val if isinstance(val, tuple) else (val, False)
            run = cell.text_frame.paragraphs[0].add_run()
            run.text = t
            run.font.size, run.font.bold = Pt(size), r == 0 or top
            run.font.color.rgb = BEST if top else BLACK
    return shape


def sources(slide):
    """Line above the footer with every reference cited on the slide, each one a link."""
    found = []
    for shape in slide.shapes:
        if shape.has_table:
            texts = [c.text for row in shape.table.rows for c in row.cells]
        elif shape.has_text_frame:
            texts = [shape.text_frame.text]
        else:
            continue
        for t in texts:
            found += [int(n) for n in re.findall(r'\[(\d+)\]', t)]
    if not found:
        return
    box = slide.shapes.add_textbox(Inches(LEFT), Inches(4.88), Inches(WIDTH), Inches(0.3))
    box.text_frame.word_wrap = True
    p = box.text_frame.paragraphs[0]
    for i, n in enumerate(sorted(set(found))):
        short, url = LINKS[n - 1]
        run = p.add_run()
        run.text = f'[{n}] {short}'
        run.hyperlink.address = url
        run.font.size = Pt(8)
        if i < len(set(found)) - 1:
            sep = p.add_run()
            sep.text = ';  '
            sep.font.size, sep.font.color.rgb = Pt(8), GREY


def figure(slide, path, x, y, caption, w=None, h=None):
    """Picture with a numbered caption below it."""
    pic = slide.shapes.add_picture(str(path), Inches(x), Inches(y),
                                   Inches(w) if w else None, Inches(h) if h else None)
    text(slide, x, y + pic.height.inches + 0.02, pic.width.inches, 0.3, caption, size=10,
         color=GREY)
    return pic


def untitled(path, top):
    """Copy of a notebook figure without its title rows; the slide caption replaces the title,
    so the plot itself can be shown larger."""
    from PIL import Image
    out = path.with_name(path.stem + '_slide.png')
    with Image.open(path) as im:
        im.crop((0, top, im.width, im.height)).save(out)
    return out


def slide_title(prs):
    s = prs.slides.add_slide(prs.slide_layouts[LAYOUT_TITLE])
    s.shapes.title.text = 'Visual Servoing with Foundation Models'
    body = next(ph for ph in s.placeholders if ph.placeholder_format.type == PP_PLACEHOLDER.BODY)
    body.text_frame.text = f'{ELIAS}, {PHILIP}, {JIAYI}\nMVSR Lab, Group C, 22.12.2026'
    s.notes_slide.notes_text_frame.text = (
        'Group C: we drive a simulated UR5e with a wrist camera to an object named in natural '
        'language. Elias presents approach, system, evaluation and the VLMs, Philip the control '
        'law, precision, YOLO-World and robustness, Jiayi deployment, OWLv2, Florence-2, the '
        'comparison with published work and the conclusion.')


def slide_approach(prs):
    s = new_slide(prs, 'Task and approach', ELIAS, (
        'The target is given as a text prompt, not as a marker. A foundation model turns the '
        'prompt into a box once; SAM 2 turns the box into a mask in every frame; the mask gives '
        'the image features; IBVS moves the camera until the features match the reference.'))
    bullets(s, [
        'Task (lab specification): move the wrist camera of a UR5e to 0.30 m above a target '
        'object that is named in natural language',
        'The model is only the sensor; the control law is classical IBVS [2]',
        'Ten models behind one detector interface, compared in Gazebo [3]',
    ], w=5.7, h=2.6)
    figure(s, DOCS / 'scene_overview.png', 6.2, TOP + 0.1,
           'Fig. 1: Simulated lab scene, UR5e with wrist camera.', w=3.5)
    y, h, w, gap = 3.95, 0.7, 1.6, 0.35
    steps = [('Text prompt', 'e.g. "blue box"'),
             ('Foundation model', 'prompt → box, one call'),
             ('SAM 2 [1]', 'box → mask, every frame'),
             ('Mask features', 'area, centroid, axis'),
             ('IBVS [2]', 'feature error → camera motion')]
    for i, (title, sub) in enumerate(steps):
        x = LEFT + i * (w + gap)
        block(s, x, y, w, h, title, sub)
        if i:
            arrow(s, x - gap, y + h / 2, x, y + h / 2)


PANEL = RGBColor(0xF2, 0xF2, 0xF2)
LINE = RGBColor(0x40, 0x40, 0x40)


def block(slide, x, y, w, h, title, sub, dashed=False):
    """Diagram block: white box with a black outline, name and a small grey line below."""
    shp = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    shp.fill.solid()
    shp.fill.fore_color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
    shp.line.color.rgb = GREY if dashed else BLACK
    shp.line.width = Pt(1)
    if dashed:
        shp.line.dash_style = MSO_LINE.DASH
    shp.shadow.inherit = False
    tf = shp.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(0.05)
    for i, (t, size, color, bold) in enumerate([(title, 12, BLACK, True), (sub, 10, GREY, False)]):
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        para.alignment = PP_ALIGN.CENTER
        run = para.add_run()
        run.text = t
        run.font.size, run.font.bold = Pt(size), bold
        run.font.color.rgb = color
    return shp


def panel(slide, x, y, w, h, label, below=False):
    """Grey area behind the blocks of one container, label in its top (or bottom) left corner."""
    shp = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    shp.fill.solid()
    shp.fill.fore_color.rgb = PANEL
    shp.line.fill.background()
    shp.shadow.inherit = False
    text(slide, x + 0.03, y + h - 0.26 if below else y, w, 0.25, label, size=10, color=GREY)


def arrow(slide, x1, y1, x2, y2, label=None, dashed=False, dx=0.05, dy=-0.24):
    """Straight connector with an arrow head at (x2, y2); label next to its middle."""
    con = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1),
                                     Inches(x2), Inches(y2))
    con.line.color.rgb = GREY if dashed else LINE
    con.line.width = Pt(1.25)
    if dashed:
        con.line.dash_style = MSO_LINE.DASH
    ln = con.line._get_or_add_ln()
    ln.append(ln.makeelement(qn('a:tailEnd'), {'type': 'triangle', 'w': 'med', 'len': 'med'}))
    if label:
        text(slide, min(x1, x2) + dx, (y1 + y2) / 2 + dy, 1.6, 0.25, label, size=10, color=GREY)


def slide_system(prs):
    s = new_slide(prs, 'System architecture', ELIAS, (
        'The loop runs left to right and back. The text prompt goes once to the foundation model, '
        'which returns a box. SAM 2 turns it into a mask and follows it in every frame; the mask '
        'gives the features, IBVS turns their error into joint velocities, ros2_control moves '
        'the UR5e in Gazebo, and the wrist camera closes the loop. Gazebo also gives the '
        'ground-truth pose, but only to the evaluation, never to the controller. The lab package '
        'vs_sim is unchanged except for the added objects. Local VLMs run in llama.cpp on the '
        'host, cloud VLMs through their APIs.'))
    drop_body(s)
    top, bottom, h = 1.3, 3.1, 0.8
    panel(s, 1.85, 1.0, 7.9, 1.3, 'our container: ROS 2 Jazzy nodes perception_node and ibvs_node')
    panel(s, 2.35, 2.95, 7.4, 1.35, 'lab package vs_sim (unchanged, objects added)', below=True)
    block(s, 0.3, top, 1.3, h, 'Text prompt', 'lab object or free text')
    block(s, 2.0, top, 1.85, h, 'Foundation model', 'detector or VLM, one call; local or cloud')
    block(s, 4.35, top, 1.65, h, 'SAM 2 tracker [1]', 'mask in every frame')
    block(s, 6.5, top, 1.35, h, 'Mask features', 'area, centroid, axis')
    block(s, 8.3, top, 1.35, h, 'IBVS', 'hand-eye, damped least squares')
    block(s, 8.3, bottom, 1.35, h, 'UR5e', 'ros2_control')
    block(s, 2.5, bottom, 5.4, h, 'Gazebo Harmonic [3]', 'six objects, wrist camera at 10 Hz, '
          'ground-truth poses')
    block(s, 0.3, bottom, 1.75, h, 'Evaluation', 'pose error, metrics, notebook', dashed=True)
    mid, low = top + h / 2, bottom + h / 2
    arrow(s, 1.6, mid, 2.0, mid)
    arrow(s, 3.85, mid, 4.35, mid, 'box')
    arrow(s, 6.0, mid, 6.5, mid, 'mask')
    arrow(s, 7.85, mid, 8.3, mid)
    arrow(s, 8.975, top + h, 8.975, bottom, 'joint velocities', dx=-1.45, dy=-0.12)
    arrow(s, 8.3, low, 7.9, low)
    arrow(s, 3.2, bottom, 3.2, top + h, 'image, once', dy=-0.12)
    arrow(s, 5.2, bottom, 5.2, top + h, 'image, every frame', dy=-0.12)
    arrow(s, 2.5, low, 2.05, low, dashed=True)
    text(s, LEFT, 4.38, WIDTH, 0.3, 'Gazebo\'s ground truth goes only to the evaluation (dashed), '
         'never to the controller. All parts run in Docker.', size=12)


def slide_deployment(prs):
    s = new_slide(prs, 'Deployment and hardware detection', JIAYI, (
        'start.sh on Linux, start.bat on Windows. The script detects the GPU, selects the '
        'matching image, pulls images and model weights on the first start and launches the '
        'stack. Cloud models are optional.'))
    bullets(s, [
        'One command: start.sh (Linux) or start.bat (Windows)',
        'Detects the GPU vendor and selects the matching container image',
        'Pulls images and model weights on the first start',
        'Cloud models are optional; all experiments run with local models',
    ], h=1.9)
    rows = [['Hardware', 'Configuration'],
            ['NVIDIA GPU', 'CUDA image, all local models'],
            ['AMD GPU', 'ROCm image, same models'],
            ['No GPU', 'CPU fallback, smaller models'],
            ['No cloud subscription', 'local models only']]
    table(s, LEFT, 2.85, [3.0, 4.0], rows, size=13, row_h=0.36)


def slide_control(prs):
    s = new_slide(prs, 'Control law', PHILIP, (
        'Features from the SAM 2 mask: normalised area for depth, the centroid scaled by it for '
        'x and y, the principal axis for yaw (only for the box). With these features the '
        'interaction matrix is nearly constant. The camera twist goes through the hand-eye '
        'transform to joint velocities by damped least squares.'))
    text(s, LEFT, TOP, 4.6, 0.5, 'v = −λ L⁺ (s − s*)', size=22, font='Cambria Math')
    rows = [['Feature', 'Definition (SAM 2 mask)', 'Controls'],
            ['a_n', 'Z* √(a*/a)', 'v_z'],
            ['x_n, y_n', 'a_n · centroid', 'v_x, v_y'],
            ['α', 'principal axis, mod 180°', 'ω_z']]
    table(s, LEFT, TOP + 0.7, [1.0, 2.4, 1.0], rows, size=13, row_h=0.34)
    bullets(s, [
        'Moment-based features: interaction matrix L nearly constant, almost straight camera '
        'path [2], [5]',
        'Joint velocities by damped least squares [6]',
        ('q̇ = Jᵀ(JJᵀ + d²I)⁻¹ v', 1),
        'Limits: 0.1 m/s, 0.5 rad/s',
        'Safety monitor: 0.2 s look-ahead; stop on stale features (0.5 s) or lost target',
    ], x=5.0, w=4.7, size=14)


def slide_method(prs):
    s = new_slide(prs, 'Evaluation protocol', ELIAS, (
        'Closed loop: as in ViT-VS a run succeeds when it converges and removes more than 90 '
        'percent of its start error. The reference pose 0.30 m above the object is only where '
        'the reference image is taken; the controller never sees it and servos on the image '
        'alone. Gazebo gives the pose afterwards as ground truth, so the end error is a camera '
        'pose error in millimetres and degrees, as in ViT-VS and CNS. An image-only error is '
        'weaker: under occlusion the image error is zero while the camera is 18 mm too high. '
        'Offline: Acc@0.5 and mIoU as on RefCOCO; N-acc as in '
        'gRefCOCO / GREC for prompts naming an absent object. Wilson intervals on all rates.'))
    drop_body(s)
    rows = [['Metric', 'Definition', 'Source'],
            ['Success rate', 'converged and error reduced by > 90 %', 'ViT-VS [7]'],
            ['End error', 'camera pose to reference pose, mean ± sd [mm, deg]', 'ViT-VS [7]'],
            ['Length ratio', 'camera path / straight line', 'ViT-VS [7]'],
            ['Acc@0.5, mIoU', 'box overlap with ground truth (offline)', 'RefCOCO [8]'],
            ['N-acc', 'rejects prompts of absent objects', 'gRefCOCO [9], GREC [10]'],
            ['95 % CI', 'Wilson score interval', 'Wilson [11]']]
    table(s, LEFT, TOP + 0.1, [1.6, 4.9, 2.4], rows, size=13, row_h=0.36)
    text(s, LEFT, 3.6, WIDTH, 1.2, [
        'Reference pose: where the reference image is taken. The controller only sees the '
        'image; Gazebo measures the pose error afterwards',
        'Closed loop: 6 objects, 8 start poses, 3 prompt levels (plain, description, trap)',
        'Offline benchmark: recorded camera frames, 14 prompts per level and model',
        'Conditions: light 30-150 %, occlusion 20 % and 40 %, target removed during the run'],
        size=13)


def slide_design(prs):
    s = new_slide(prs, 'Experiment design', ELIAS, (
        'Every run starts at the reference pose 0.30 m above the object, where the reference '
        'image is taken, then the arm moves to one of eight start poses and servos back. The '
        'start poses come from the lab package: translation only, rotations about the optical '
        'axis up to 170 degrees, which is a known weak point of IBVS, a tilted view, far and '
        'close. The target is visible from every start pose. The main configuration runs all '
        'four lab objects from all eight poses, 32 runs; the model comparison uses start pose '
        'S1 so that only the model changes.'))
    drop_body(s)
    # start_configurations in vs_sim/config/targets.yaml: offset from the reference pose
    rows = [['Start pose', 'dx, dy, dz [cm]', 'roll, pitch, yaw [°]'],
            ['S1 translation', '5, 3, 8', '0, 0, 0'],
            ['S2 rotation 30°', '0, 0, 5', '0, 0, 30'],
            ['S3 combined', '−3, 2, 10', '−4, 3, −35'],
            ['S4 far', '3, −4, 20', '−5, 5, 20'],
            ['S5 tilted', '6, 0, 6', '0, −12, 10'],
            ['S6 rotation 90°', '0, 3, 5', '0, 0, 90'],
            ['S7 rotation 170°', '0, 0, 5', '0, 0, 170'],
            ['S8 close', '−2, −2, −5', '4, 4, −15']]
    table(s, LEFT, TOP, [1.8, 1.6, 1.7], rows, size=12, row_h=0.3)
    text(s, LEFT, TOP + 2.8, 5.1, 0.5, 'Offset from the reference pose (0.30 m above the '
         'object); yaw about the optical axis. Lab specification.', size=10, color=GREY)
    text(s, 5.6, TOP, 4.1, 3.6, [
        'Main configuration: 4 lab objects (red can, blue box, green cup, yellow ball) '
        '× 8 start poses = 32 runs',
        'Model comparison: the same 4 objects from S1, three prompts each (plain, '
        'description, trap), 10 models',
        'New objects: water bottle and metal can from S1',
        'Robustness: light, occlusion and target removal during the run',
        'Ground truth from Gazebo only for the evaluation'], size=13, gap=6)


def slide_main_result(prs):
    s = new_slide(prs, 'Main configuration: Grounding DINO + SAM 2', ELIAS, (
        'Four objects, eight start poses each, 32 runs. 31 converge, median end error 5.4 mm '
        'after 10.8 s. 22 of 32 meet the ViT-VS criterion: converged runs after a small start '
        'offset end 5 to 7 mm from the goal, which is more than a tenth of the start error. '
        'With the CSRT box tracker 23 converge and 12 succeed.'))
    drop_body(s)
    rows = [['', 'SAM 2 tracker', 'CSRT tracker [4]'],
            best_row(['Converged', f'31/32  (CI {wilson(31, 32)})',
                      f'23/32  (CI {wilson(23, 32)})']),
            best_row(['Success, error reduced > 90 % [7]', f'22/32  (CI {wilson(22, 32)})',
                      f'12/32  (CI {wilson(12, 32)})']),
            ['Median end error / time', '5.4 mm / 10.8 s', 'not evaluated']]
    table(s, LEFT, TOP, [3.2, 3.1, 3.1], rows, size=13, row_h=0.32)
    text(s, LEFT, TOP + 1.33, WIDTH, 0.3, 'CI: 95 % confidence interval [11]. CSRT: classic '
         'box tracker, follows an image patch, no mask.', size=10, color=GREY)
    figure(s, untitled(FIG / 'all_runs_over_time.png', 40), LEFT + 0.5, 2.42,
           'Fig. 2: Feature error and camera speed over time, all 32 runs, Grounding DINO tiny '
           '+ SAM 2.1 tiny.', w=8.1)


def slide_precision(prs):
    s = new_slide(prs, 'Precision: stop criterion, gain, latency', PHILIP, (
        'The 5 mm end error of the main configuration is not a limit of the perception. The '
        'controller stops when the feature error falls below its threshold, which corresponds '
        'to a few millimetres. With a higher gain and a feed-forward of the 0.1 s pipeline '
        'latency every run gets below 2 mm in under 3 s, without overshoot. A length ratio of '
        '1.03 confirms the nearly straight camera path that moment features promise.'))
    drop_body(s)
    rows = [['Gain λ, latency compensation', 'Conv. time (box / can)', 'Overshoot',
             'Error < 2 mm'],
            ['0.6, none (main configuration)', '18.4 s / 6.4 s', '≤ 3.1 mm', '0.16'],
            ['1.5, 0.1 s', ('2.9 s / 2.6 s', True), ('0 mm', True), ('1.00', True)],
            ['2.5, none', '2.7 s / 2.7 s', '1.2-1.4 mm', ('1.00', True)],
            ['2.5, 0.1 s', '2.8 s / 2.0 s', '< 0.1 mm', ('1.00', True)]]
    table(s, LEFT, TOP, [3.0, 2.2, 1.3, 1.2], rows, size=12, row_h=0.3)
    figure(s, FIG / 'gain_study.png', LEFT, 2.45, 'Fig. 3: Convergence time and overshoot '
           'over the gain, one start pose per target.', w=5.3)
    text(s, 5.8, 2.45, 3.9, 2.3, [
        'Main configuration: 0.97 of the runs end within 10 mm, 0.31 within 5 mm, 0.16 '
        'within 2 mm: the stop threshold sets the end error',
        'Without compensation a high gain overshoots by about 1.3 mm; the latency feed-forward '
        'removes it',
        'Length ratio 1.03 ± 0.05: almost straight path, as predicted for moment features [5]'],
        size=12, gap=6)


def slide_latency(prs):
    s = new_slide(prs, 'Model latency and the tracker', ELIAS, (
        'SAM 2 decouples the slow model from the control loop. The model is called once per '
        'target; between calls the tracker delivers a mask every frame. A detector called only '
        'every 5 s with an additional second of delay still converges in every run. The control '
        'period stays at 33 ms for every model, including the 8 s cloud VLM.'))
    drop_body(s)
    rows = [['Detector period', 'Converged', 'Conv. time', 'End error'],
            ['Main configuration (one call)', '31/32', '10.8 s', '5.40 mm'],
            ['0.2 s', '4/4', '7.0 s', '4.29 mm'],
            ['1 s', '4/4', '6.9 s', '3.87 mm'],
            ['5 s', '4/4', '8.6 s', '4.36 mm'],
            ['5 s + 1 s delay', '4/4', '7.8 s', '4.70 mm'],
            ['1 s, no tracker', '4/4', ('5.9 s', True), ('0.70 mm', True)]]
    table(s, LEFT, TOP, [2.5, 1.0, 1.0, 1.0], rows, size=12, row_h=0.3)
    rows = [['Stage', 'DINO [12]', 'Opus 5.5 [19]'],
            best_row(['Model call', '0.45 s', '7.9 s'], lower=True),
            ['Control period', '33-34 ms', '33-34 ms']]
    table(s, 6.0, TOP, [1.35, 1.0, 1.3], rows, size=12, row_h=0.3)
    text(s, LEFT, 3.05, WIDTH, 1.5, [
        'The control loop never waits for the model: its period is the same for a 0.45 s '
        'detector and an 8 s VLM',
        'Even a detection every 5 s with 1 s delay converges in all runs: latency costs time, '
        'not success',
        'Without the tracker the end error falls to 0.7 mm: part of the 4-5 mm comes from the '
        'SAM 2 mask, which follows the object less exactly than a fresh detection'],
        size=12, gap=6)
    text(s, LEFT, 4.5, WIDTH, 0.3, 'One start pose per target, four targets per row.', size=10,
         color=GREY)


def slide_literature(prs):
    s = new_slide(prs, 'Comparison with published results', JIAYI, (
        'ViT-VS, also training-free, reports full convergence in unperturbed scenes and up to '
        '31 percent better than classical IBVS under perturbation. CNS is trained and reaches '
        'sub-millimetre accuracy. Our accuracy is in the millimetre range, set by the stop '
        'threshold; our contribution is selecting the target by text. The setups differ, so '
        'this is an orientation, not a benchmark.'))
    drop_body(s)
    rows = [['', 'ViT-VS [7]', 'CNS [23]', 'This work'],
            ['Target given by', 'reference image, same category', 'reference image',
             ('text prompt', True)],
            ['Training', ('none', True), 'trained policy', ('none', True)],
            ['Features', 'DINOv2 correspondences', 'learned correspondences',
             'SAM 2 mask moments'],
            ['Convergence', ('full, unperturbed', True), '-', '31/32 (0.97)'],
            ['End error', '-', ('< 0.3°, sub-mm', True), '4.96 ± 1.93 mm, 0.10°'],
            ['Rejects absent targets', 'not part of the method', 'not part of the method',
             ('cloud VLMs, 4/4', True)]]
    table(s, LEFT, TOP, [2.0, 2.5, 2.2, 2.7], rows, size=12, row_h=0.34)
    text(s, LEFT, 3.35, WIDTH, 1.4, [
        'Convergence comparable to the training-free ViT-VS; the end error is an order of '
        'magnitude '
        'above the trained CNS and set by our stop threshold (slide Precision)',
        'A text prompt replaces the reference image of the object, and a VLM can answer that '
        'the object is absent, which neither image-based method can',
        'Different scenes, robots and start poses: orientation, not a benchmark'], size=12, gap=6)


def slide_architectures(prs):
    s = new_slide(prs, 'Inside the models', ELIAS, (
        'Grounding DINO, read bottom up: the text backbone turns the prompt into text features, '
        'the image backbone turns the image into image features. The feature enhancer lets both '
        'look at each other; that is attention: every image region checks which words fit it. '
        'Query selection keeps the regions that fit the text best. The cross-modality decoder '
        'turns them into boxes with a score per word; we take the best box above a threshold.\n'
        'Florence-2: the image encoder cuts the image into patches and turns them into tokens, '
        'like words. The prompt becomes tokens too. A transformer reads both and writes the '
        'answer token by token; for us that is the box as four location tokens.\n'
        'SAM 2 works on video. The image encoder runs on every frame. Memory attention compares '
        'the frame with the memory bank, the masks of earlier frames, so it knows what to look '
        'for. The prompt encoder gets our box, only once. The mask decoder gives the mask, and '
        'the memory encoder stores it for the next frame.'))
    drop_body(s)
    figure(s, DOCS / 'slides/fig_arch_grounding_dino.png', LEFT, TOP,
           'Fig. 4: Grounding DINO [12].', h=3.75)
    figure(s, DOCS / 'slides/fig_arch_florence2.png', 3.4, TOP, 'Fig. 5: Florence-2 [15], '
           'a VLM.', w=3.6)
    figure(s, DOCS / 'slides/fig_arch_sam2.png', 3.4, 3.1, 'Fig. 6: SAM 2 [1].', w=5.8)
    text(s, 7.25, TOP, 2.45, 2.2, [
        'Detector: text and image encoded separately, fused, boxes with scores',
        'VLM: image as tokens, answer as text with box coordinates',
        'SAM 2: box once, a memory of past frames carries the mask'], size=11, gap=6)


def slide_vlm_architecture(prs):
    s = new_slide(prs, 'Inside a VLM: Qwen3-VL', ELIAS, (
        'Read the figure from the bottom. Images and video go in at their own resolution. The '
        'vision encoder cuts them into small patches and turns each into a vector; neighbouring '
        'patches are merged into one token, so the language model gets fewer tokens. Above, the '
        'language model reads image tokens and text tokens in one row, like one long sentence, '
        'and writes the answer word by word. For us the answer is the box as JSON, or an empty '
        'list. DeepStack on the right also feeds image tokens into the first layers of the '
        'language model, which keeps fine details. Our Qwen 4 is the successor; Gemma 4 has the '
        'same three parts with a smaller vision encoder.'))
    drop_body(s)
    figure(s, DOCS / 'slides/fig_arch_qwen3vl.png', LEFT, TOP,
           'Fig. 7: Qwen3-VL [24], predecessor of our Qwen 4.', w=5.9)
    text(s, 6.45, TOP, 3.25, 3.9, [
        'Vision encoder (SigLIP 2 [22]): image in its own resolution, cut into patches, each '
        'patch becomes a token',
        'Merger: four neighbouring patches become one token',
        'Language model: reads image and text tokens together, writes the answer; for us the '
        'box as JSON',
        'DeepStack: image tokens also enter the first layers, for fine details',
        'Qwen 4 35B-A3B [18]: successor, mixture of experts, 3.9 B of 36 B active',
        'Gemma 4 E4B [17]: same three parts, 150 M vision encoder'], size=12, gap=6)


def slide_models(prs):
    s = new_slide(prs, 'Model comparison, closed loop', ELIAS, (
        'Every model on the same four objects from the same start pose. Plain: name and colour. '
        'Description: neither name nor colour. Trap: an object that is not in the scene; '
        'correct is to report no target. Time per call on an RTX 3080 Ti laptop GPU.'))
    drop_body(s)
    rows = [['Model', 'Parameters', 'Time/call', 'Plain', 'Description', 'Trap rejected']]
    rows += [list(m) for m in MODELS]
    rows = best_columns(rows, [2, 3, 4, 5], lower=(2,))
    table(s, LEFT, TOP, [2.5, 2.1, 1.0, 0.9, 1.2, 1.4], rows, size=12, row_h=0.3)
    text(s, LEFT, 4.15, WIDTH, 0.6, 'Four objects, start pose 1. Time per call: RTX 3080 Ti '
         'laptop GPU (local), API response time (cloud). Cloud sizes are not published; '
         'the values are estimates. Best value per column in blue.', size=10, color=GREY)


def _ranking():
    """Models ranked by correct cases of 12 (plain + description + trap), ties by time per
    call; Pareto-optimal: no other model is both at least as fast and at least as correct."""
    rows = []
    for m in MODELS:
        name = re.sub(r' \[\d+\]$', '', m[0])
        t = float(m[2].split()[0])
        correct = sum(int(c.split('/')[0]) for c in m[3:6])
        rows.append((name, t, correct, m[0]))
    rows.sort(key=lambda r: (-r[2], r[1]))
    front = {r[0] for r in rows
             if not any((o[1] <= r[1] and o[2] >= r[2]) and (o[1] < r[1] or o[2] > r[2])
                        for o in rows)}
    return rows, front


def _pareto_figure(rows, front, path):
    """Scatter of correct cases over time per call (log), Pareto front as a step line."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family': 'Arial', 'font.size': 11})
    blue, grey = '#00649C', '#72777A'
    fig, ax = plt.subplots(figsize=(5.4, 3.5), dpi=200)
    pts = sorted((r for r in rows if r[0] in front), key=lambda r: r[1])
    xs, ys = [pts[0][1]], [pts[0][2]]
    for r in pts[1:]:
        xs += [r[1], r[1]]
        ys += [ys[-1], r[2]]
    ax.plot(xs, ys, color=blue, lw=1.2, zorder=1)
    offsets = {'Grounding DINO base': (6, -12), 'OWLv2': (6, 4), 'YOLO-World v2 S': (6, -12),
               'Qwen 4 35B-A3B': (-8, -14), 'GPT-6.3 Astra': (-22, -4),
               'Claude Opus 5.5': (-8, 8), 'LocateAnything-3B': (-6, 6)}
    for name, t, c, _ in rows:
        on = name in front
        ax.scatter(t, c, s=36, color=blue if on else grey, zorder=2)
        dx, dy = offsets.get(name, (6, 4))
        ax.annotate(name, (t, c), xytext=(dx, dy), textcoords='offset points', fontsize=9,
                    color=blue if on else grey, fontweight='bold' if on else 'normal',
                    ha='right' if dx < 0 else 'left')
    ax.set_xscale('log')
    ax.set_xlim(0.025, 20)
    ax.set_ylim(0, 13)
    ax.set_xlabel('time per call [s], log scale')
    ax.set_ylabel('correct cases of 12')
    ax.grid(color='#dddddd', lw=0.6)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def slide_ranking(prs):
    s = new_slide(prs, 'Ranking: correct cases against time', ELIAS, (
        'The same closed-loop runs as on the previous slide, summed: plain, description and trap, '
        'twelve cases per model. The table is sorted by correct cases; with the same number, the '
        'faster model comes first. Blue marks the models no other model beats: none is faster '
        'with as many correct cases. More correct cases cost time, so the blue line rises like a '
        'staircase: YOLO-World below 0.1 s, DINO tiny below 1 s, LocateAnything below 3 s, '
        'Opus without a time limit. Twelve cases are few, so one case more or less moves a '
        'model by a rank.'))
    drop_body(s)
    rows, front = _ranking()
    path = FIG / 'model_pareto.png'
    _pareto_figure(rows, front, path)
    figure(s, path, LEFT, TOP, 'Fig. 8: Correct cases over time per call; blue: best '
           'trade-off.', w=5.4)
    table_rows = [['#', 'Model', 'Correct', 'Time']]
    for i, (name, t, c, _) in enumerate(rows, 1):
        on = name in front
        table_rows.append([str(i), (name, on), (f'{c}/12', on), (f'{t:g} s', on)])
    table(s, 6.0, TOP, [0.35, 2.05, 0.75, 0.6], table_rows, size=11, row_h=0.27)
    text(s, 6.0, TOP + 0.27 * 11 + 0.1, 3.75, 0.8, [
        'Sorted by correct cases; with the same number, the faster model first.',
        'Blue: no other model is faster with as many correct cases.'], size=10, color=GREY)


def slide_yolo(prs):
    s = new_slide(prs, 'YOLO-World', PHILIP, (
        'YOLO-World is a real-time open-vocabulary detector: a YOLO detector whose classes come '
        'from a CLIP text encoder. Fastest model by far, but weak on anything beyond colour and '
        'name. Its scores are low, so at the threshold most absent objects are rejected, and '
        'present ones are often missed as well.'))
    bullets(s, [
        'Real-time open-vocabulary detector [14]: YOLO backbone, class names via CLIP text '
        'encoder, ~13 M parameters',
        'Fastest model: 0.06 s per call in the benchmark',
        'Text understanding limited to names and colours; descriptions mostly fail',
        'Low confidence scores: absent objects rejected (N-acc 0.86), but present objects are '
        'missed as well',
    ], w=4.5, size=14)
    rows = [['Metric', 'YOLO-World', 'DINO tiny [12]'],
            best_row(['Acc@0.5 / mIoU', '0.29 / 0.26', '0.73 / 0.69']),
            best_row(['Attribute prompts', '0.43', '1.00']),
            best_row(['Descriptions', '0.29', '0.43']),
            best_row(['N-acc (absent object)', '0.86', '0.00']),
            best_row(['Time per call', '0.06 s', '0.23 s'], lower=True),
            best_row(['Closed loop: plain', '1/4', '4/4']),
            best_row(['Closed loop: description', '0/4', '3/4']),
            best_row(['Closed loop: trap rejected', '1/4', '0/4'])]
    table(s, 5.0, TOP + 0.1, [2.2, 1.25, 1.35], rows, size=12, row_h=0.3)


def slide_verifier(prs):
    s = new_slide(prs, 'Box verifier with SigLIP 2', PHILIP, (
        'Detectors always return a box, also for objects that are not in the scene. The '
        'verifier crops each detector box and scores it against the prompt with SigLIP 2. '
        'The sigmoid loss gives an absolute score per image-text pair, so no list of '
        'alternatives is needed. Boxes below the threshold are dropped before the tracker is '
        'seeded. Measured in the November campaign, not part of the final model comparison.'))
    bullets(s, [
        'Crop of the detector box (square, 15 % context) scored against "a photo of a '
        '<prompt>." with SigLIP 2 [22]',
        'Sigmoid loss [21]: absolute score per image-text pair, no list of alternatives',
        'Threshold 0.002, calibrated on ground-truth crops',
        ('kept: 99 % of attribute prompts, 3 % of other objects, 0 % of absent objects', 1),
        'Limit: bare categories ("can") are kept in only 57 % of the cases',
    ], w=4.6, size=13)
    rows = [['Grounding DINO + SAM 2', 'without', 'with verifier'],
            best_row(['False positives, absent objects', '1.00', '0.00'], lower=True),
            best_row(['Attribute prompts correct', '1.00', '0.99']),
            best_row(['Camera travel, absent prompt', '92-95 mm', '0 mm'], lower=True),
            ['Converged, 4 targets x 8 starts', '32/32', '32/32'],
            best_row(['Median end error', '4.28 mm', '4.24 mm'], lower=True),
            ['Extra time per call', '-', '21 ms']]
    table(s, 5.1, TOP + 0.1, [2.5, 0.9, 1.2], rows, size=12, row_h=0.36)
    text(s, 5.1, 3.5, 4.6, 0.6, 'Measured in the November campaign (31 benchmark frames, '
         'closed loop from the red can start pose); not part of the final model comparison.',
         size=10, color=GREY)


def slide_owl_florence(prs):
    s = new_slide(prs, 'OWLv2 and Florence-2', JIAYI, (
        'OWLv2 scores every image region against the text and can also search by an example '
        'image. Florence-2 is a sequence-to-sequence vision model that writes the box as text; '
        'it has no confidence score, so it always returns a box and never rejects a prompt.'))
    bullets(s, [
        'OWLv2 [13]: region-text matching, 155 M parameters',
        ('also searches by an example image: 0.67 correct', 1),
        # wording by Jiayi (SharePoint, 21.12.)
        ('very conservative: rejects absent objects, but also misses many overhead\u00a0view '
         'perspectives due to region-text alignment failure', 1),
        'Florence-2 [15]: sequence-to-sequence, 230 M parameters',
        ('writes the box as text, no confidence score', 1),
        ('always returns a box: "convergence" less meaningful -> not able to reject traps', 1),
    ], w=4.6, size=14)
    rows = [['Metric', 'OWLv2', 'Florence-2'],
            best_row(['Acc@0.5 / mIoU', '0.37 / 0.33', '0.46 / 0.45']),
            best_row(['Attribute prompts', '0.43', '0.86']),
            best_row(['Descriptions', '0.29', '0.29']),
            best_row(['N-acc (absent object)', '0.82', '0.00']),
            best_row(['Time per call', '0.19 s', '0.36 s'], lower=True),
            best_row(['Closed loop: plain', '1/4', '3/4']),
            best_row(['Closed loop: description', '0/4', '0/4']),
            best_row(['Closed loop: trap rejected', '1/4', '0/4'])]
    table(s, 5.1, TOP + 0.1, [2.4, 1.1, 1.1], rows, size=12, row_h=0.3)


def slide_vlms(prs):
    s = new_slide(prs, 'Local and cloud VLMs', ELIAS, (
        'Vision-language models answer the prompt with a box or with an empty list. The local '
        'Qwen solves every description but drives into the traps; only the cloud models reject '
        'all traps. The cloud models were measured in the closed loop only.'))
    bullets(s, [
        'VLMs return the box as JSON, or an empty list if the object is absent',
        'Qwen 4 best local model: all descriptions solved, but no trap rejected',
        'Only the cloud models reject all four traps, at 8-10 s per call',
        'Too slow for the control loop: one call per target, SAM 2 tracks in between',
    ], y=3.45, h=1.4, size=13)
    rows = [['Metric', 'Gemma 4 E4B [17]', 'Qwen 4 35B-A3B [18]', 'Claude Opus 5.5 [19]',
             'GPT-6.3 Astra [20]'],
            ['Parameters', '4.7 B', '36 B (3.9 B active)', CLOUD_SIZE, CLOUD_SIZE],
            best_row(['Time per call', '3.8 s', '6.0 s', '7.9 s', '9.9 s'], lower=True),
            best_row(['Acc@0.5 (offline)', '0.52', '0.85', 'not measured', 'not measured']),
            best_row(['N-acc (offline)', '0.25', '0.04', 'not measured', 'not measured']),
            best_row(['Closed loop: plain', '3/4', '3/4', '4/4', '4/4']),
            best_row(['Closed loop: description', '2/4', '4/4', '4/4', '4/4']),
            best_row(['Closed loop: trap rejected', '0/4', '0/4', '4/4', '4/4'])]
    table(s, LEFT, TOP, [2.4, 1.6, 1.9, 1.8, 1.7], rows, size=12, row_h=0.32)


def slide_model_errors(prs):
    s = new_slide(prs, 'Failure cases on new objects', ELIAS, (
        'Two objects added to the lab world: a transparent water bottle and a metal can. From '
        'above the bottle is mostly its white cap, the metal can looks like a grey sphere. '
        'Likely cause, not tested: web images show these objects mostly from the side, the wrist '
        'camera looks straight down. We train nothing; every model is used as published. Every '
        'call is saved with its image and box.'))
    figure(s, untitled(FIG / 'model_errors.png', 60), LEFT, TOP, 'Fig. 9: Model input and '
           'returned box (orange), water bottle and metal can.', h=3.95)
    bullets(s, [
        'Top view: can and cup appear as discs, the bottle as a white cap',
        'Qwen selects the red can, Gemma returns nothing',
        'Opus and GPT find the bottle, not the metal can',
        'Model errors, not pipeline errors: each call is logged with image and box',
    ], x=7.0, w=2.75, size=12)


def slide_robustness(prs):
    s = new_slide(prs, 'Robustness: light, occlusion, lost target', PHILIP, (
        'Light from 30 to 150 percent changes nothing. Occlusion makes the mask smaller, which '
        'the area feature reads as farther away: the arm stops 18 mm short although the image '
        'error is zero. The enclosing-circle feature removes this at 20 percent occlusion. '
        'When the target is removed, the arm stands within 0.15 s.'))
    drop_body(s)
    rows = [['Condition', 'Converged', 'Median end error'],
            ['Light 30 % / 150 %', '4/4 / 4/4', '3.8 mm / 5.0 mm'],
            ['Occlusion 20 %, area feature', '8/8', '17.6 mm'],
            ['Occlusion 20 %, enclosing circle', '8/8', ('5.3 mm / 4.8 mm', True)],
            ['Occlusion 40 %, area feature', '8/8', '59-85 mm'],
            ['Occlusion 40 %, enclosing circle', '8/8', ('57 mm (side), 4.2 mm (centre)', True)],
            ['Target removed during the run', '12/12 stopped', '≤ 0.15 s, drift ≤ 1.6 mm']]
    table(s, LEFT, TOP, [3.4, 1.8, 3.4], rows, size=13, row_h=0.34)
    text(s, LEFT, 3.4, WIDTH, 1.4, [
        'Occlusion reduces the mask area, which the depth feature reads as a larger distance: '
        'the image error converges while the camera is still too high.',
        'The enclosing circle of the visible contour is independent of partial occlusion for '
        'round objects.'], size=14)


def slide_demo(prs):
    s = new_slide(prs, 'Demo', ELIAS, (
        'In the video: Grounding DINO with the plain prompt servos onto the blue box; Claude '
        'Opus 5.5 gets a trap and reports that the object is not in the scene.'))
    drop_body(s)
    video, poster = REPO / 'data/demo_video.mp4', REPO / 'data/demo_poster.png'
    w = 7.0
    if video.exists() and poster.exists():
        s.shapes.add_movie(str(video), Inches((10 - w) / 2), Inches(TOP), Inches(w),
                           Inches(w * 9 / 16), poster_frame_image=str(poster),
                           mime_type='video/mp4')
    else:
        text(s, LEFT, TOP, WIDTH, 0.5, 'Demo video missing: data/demo_video.mp4', size=14)


def slide_conclusion(prs):
    s = new_slide(prs, 'Conclusion and outlook', JIAYI, (
        'Each statement rests on a measurement from the previous slides. One model call plus '
        'SAM 2 is enough for IBVS from a text prompt. The precision is set by the controller, '
        'the model latency only costs time. Which model to use depends on whether the prompt '
        'needs understanding or the system must refuse absent objects.'))
    bullets(s, [
        'Conclusion',
        ('One model call plus SAM 2 tracking suffices for IBVS from a text prompt: 31/32 '
         'converged, 4.96 ± 1.93 mm, length ratio 1.03', 1),
        ('Precision is set by the controller, not the model: gain 1.5 with latency '
         'compensation reaches < 2 mm in every run, in under 3 s', 1),
        ('Model latency costs time, not success: one detection every 5 s still converges; the '
         'control period is 33 ms for every model', 1),
        ('Detectors are fast but return their best match; only the cloud VLMs reject all '
         'traps, at 8-10 s per call', 1),
        ('Limits: occlusion biases the area-based depth (17.6 mm at 20 %); transparent and '
         'metal objects seen from above fail for all models', 1),
        'Outlook',
        ('Depth from the depth camera instead of the mask area', 1),
        ('SigLIP 2 verifier in the full model comparison; transfer to the real UR5e', 1),
    ], size=14)


def slide_references(prs):
    s = new_slide(prs, 'References', None, 'Sources cited in the slides, IEEE style.')
    drop_body(s)
    half = (len(REFERENCES) + 1) // 2
    for col, start in enumerate((0, half)):
        refs = REFERENCES[start:start + half]
        box = text(s, LEFT + col * 4.75, TOP - 0.1, 4.6, 4.3, refs, size=8)
        for i, p in enumerate(box.text_frame.paragraphs, start):
            p.space_after = Pt(3)
            num = copy.deepcopy(p.runs[0]._r)  # linked number in front of the entry
            p.runs[0]._r.addprevious(num)
            p.runs[0].text = f'[{i + 1}]'
            p.runs[0].hyperlink.address = LINKS[i][1]
            p.runs[1].text = '  ' + p.runs[1].text


def main():
    prs = prepare()
    slide_title(prs)
    slide_approach(prs)
    slide_system(prs)
    slide_deployment(prs)
    slide_control(prs)
    slide_method(prs)
    slide_design(prs)
    slide_main_result(prs)
    slide_precision(prs)
    slide_latency(prs)
    slide_architectures(prs)
    slide_vlm_architecture(prs)
    slide_models(prs)
    slide_ranking(prs)
    slide_yolo(prs)
    slide_verifier(prs)
    slide_owl_florence(prs)
    slide_vlms(prs)
    slide_model_errors(prs)
    slide_robustness(prs)
    slide_literature(prs)
    slide_demo(prs)
    slide_conclusion(prs)
    for slide in list(prs.slides)[1:]:
        sources(slide)
    slide_references(prs)
    prs.save(str(OUT))
    print(f'wrote {OUT}')


if __name__ == '__main__':
    main()
