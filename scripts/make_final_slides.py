# /// script
# dependencies = ["python-pptx"]
# ///
"""Builds docs/slides/final_presentation.pptx, the 10-minute final presentation: approach,
system, control, implementation decisions, evaluation method, results, demo, difficulties.

Same template, theme and helpers as the earlier decks (make_model_slides.py). Result figures
come from the evaluation notebook (notebooks/figures), so run the notebook first.

    uv run scripts/make_final_slides.py
"""
import math

import make_model_slides as base
from make_model_slides import (
    BLUE,
    INK,
    INK2,
    ORANGE,
    SLATE,
    TEAL,
    badge,
    card,
    new_slide,
    point_card,
    table,
    text,
)
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches

REPO = base.REPO
OUT = REPO / 'docs/slides/final_presentation.pptx'
FIG = REPO / 'notebooks/figures'
DOCS = REPO / 'docs'
TEAM = 'Elias Bitsch  ·  Philip Stix  ·  Jiayi Zhou'
# Model comparison, four lab objects from start pose 1 (data/eval/final_v3_quick):
# model, parameters, median time per call, plain, description, trap rejected
MODELS = [
    ('Grounding DINO tiny', '172 million', '0.3 s', '4 / 4', '3 / 4', '0 / 4'),
    ('Grounding DINO base', '232 million', '0.4 s', '3 / 4', '2 / 4', '0 / 4'),
    ('OWLv2', '155 million', '0.3 s', '1 / 4', '0 / 4', '1 / 4'),
    ('YOLO-World v2 S', '~13 M + CLIP text', '0.04 s', '1 / 4', '0 / 4', '1 / 4'),
    ('Florence-2 base', '230 million', '0.6 s', '3 / 4', '0 / 4', '0 / 4'),
    ('LocateAnything-3B', '3.8 billion', '2.4 s', '3 / 4', '4 / 4', '2 / 4'),
    ('Gemma 4 E4B', '4.7 billion', '3.8 s', '3 / 4', '2 / 4', '0 / 4'),
    ('Qwen 4 35B-A3B', '36 B (3.9 active)', '6.0 s', '3 / 4', '4 / 4', '0 / 4'),
    ('Claude Opus 5.5', '~3.5 trillion*', '7.9 s', '4 / 4', '4 / 4', '4 / 4'),
    ('GPT-6.3 Astra', '~3.5 trillion*', '9.9 s', '4 / 4', '4 / 4', '4 / 4'),
]


def picture(slide, path, x, y, w=None, h=None):
    """Adds the picture if it exists (figures come from the notebook)."""
    if not path.exists():
        text(slide, x, y, w or 4, 0.4, f'missing: {path.name}', size=12, color=ORANGE)
        return None
    return slide.shapes.add_picture(str(path), Inches(x), Inches(y),
                                    Inches(w) if w else None, Inches(h) if h else None)


def flow(slide, x, y, w, steps):
    """Vertical chain of numbered steps: (colour, head, detail)."""
    h, gap = 0.78, 0.22
    for i, (colour, head, detail) in enumerate(steps):
        top = y + i * (h + gap)
        card(slide, x, top, w, h)
        badge(slide, x + 0.2, top + 0.16, i + 1, colour)
        text(slide, x + 0.8, top + 0.04, w - 1.0, h - 0.08,
             [[(head + '   ', INK), (detail, INK2)]], size=15, anchor=MSO_ANCHOR.MIDDLE)
        if i < len(steps) - 1:
            text(slide, x + 0.33, top + h - 0.04, 0.3, gap + 0.08, '↓', size=12, color=SLATE,
                 align=PP_ALIGN.CENTER)


def slide_title(prs):
    s = prs.slides.add_slide(prs.slide_layouts[0])
    s.notes_slide.notes_text_frame.text = (
        'Group C. We drive a simulated UR5e with a wrist camera to an object named in plain '
        'language. A foundation model finds the object once, SAM 2 tracks it, and image-based '
        'visual servoing moves the camera above it.')
    pic = picture(s, DOCS / 'scene_overview.png', 7.1, 0.0, h=7.5)
    if pic is not None:  # keep robot and objects: crop the wide render to the right column
        keep = (13.333 - 7.1) / pic.width.inches
        pic.crop_left, pic.crop_right = 0.3, 1 - 0.3 - keep
        pic.width = Inches(13.333 - 7.1)
    text(s, 0.7, 1.7, 6.6, 1.9, 'Visual Servoing with Foundation Models', size=44, color=INK,
         bold=True, font='Cambria')
    text(s, 0.7, 3.75, 6.2, 1.2, 'Say which object, and the robot camera servos above it: '
         'open-vocabulary detection, SAM 2 tracking, IBVS on a UR5e', size=18, color=INK2)
    text(s, 0.7, 5.35, 6.2, 0.4, TEAM, size=16, color=INK, bold=True)
    text(s, 0.7, 5.8, 6.2, 0.4, 'MVSR Lab, FH Technikum Wien  ·  Group C  ·  December 2026',
         size=14, color=SLATE)


def slide_approach(prs):
    s = new_slide(prs, 'One sentence in, the camera above the object out', (
        'The task: servo the wrist camera to a pose 0.30 m above a target. The target is not '
        'given as a marker or a colour but as a text prompt. A foundation model turns the prompt '
        'into a box once; SAM 2 turns the box into a mask in every frame; the mask gives the '
        'image features; IBVS moves the camera until the features match the reference. The '
        'model is only the sensor: the control law is classic visual servoing.'))
    steps = [(SLATE, 'Prompt', '"the blue box", "the transparent object"'),
             (BLUE, 'Foundation model', 'finds the object once: a box'),
             (BLUE, 'SAM 2 tracker', 'box → mask in every frame, 0.06-0.13 s'),
             (TEAL, 'Mask features', 'area, centroid, orientation'),
             (TEAL, 'IBVS', 'camera twist → joint velocities')]
    flow(s, 0.6, 1.45, 6.3, steps)
    stat = [('1 call', 'per target: the model is slow (0.4-10 s), the tracker bridges the gap',
             BLUE),
            ('11 models', 'behind one interface: detectors, local VLMs, cloud VLMs', TEAL),
            ('0.30 m', 'goal: camera above the target, reference image from the standard prompt',
             SLATE)]
    for i, (big, small, colour) in enumerate(stat):
        base.stat_card(s, 7.4, 1.45 + i * 1.72, 5.33, 1.5, big, small, colour)


def slide_system(prs):
    s = new_slide(prs, 'Four parts, started with one command', (
        'Everything runs in Docker. The lab package vs_sim (Gazebo Harmonic, UR5e, wrist camera) '
        'is unchanged except for two added objects. Our container holds perception, control and '
        'evaluation as ROS 2 Jazzy nodes. Local VLMs run in llama.cpp on the host, cloud VLMs '
        'through their APIs. start.sh or start.bat detects NVIDIA, AMD or CPU, pulls the images '
        'and models and starts everything; code and lab files are mounted as volumes.'))
    parts = [
        (SLATE, 'Simulation  (vs_sim, lab package)', 'Gazebo Harmonic, UR5e with wrist camera, '
         'ros2_control; 4 lab objects + water bottle and metal can'),
        (BLUE, 'Perception  (perception_node)', 'detector registry (11 models), SAM 2 / CSRT '
         'tracker, mask features, re-detection after a loss'),
        (TEAL, 'Control  (ibvs_node)', 'IBVS on mask features, hand-eye transform, damped least '
         'squares, safety monitor'),
        (ORANGE, 'Evaluation + demo', 'campaign runner, ground truth from Gazebo, notebook; '
         'demo app and Lichtblick panel with prompt bar'),
    ]
    for i, (colour, head, body) in enumerate(parts):
        x = 0.6 + (i % 2) * 3.2
        y = 1.45 + (i // 2) * 2.65
        point_card(s, x, y, 3.0, 2.45, i + 1, colour, head, body)
    card(s, 7.2, 1.45, 5.53, 5.1)
    text(s, 7.5, 1.6, 5.0, 0.5, 'Runs anywhere the lecturer starts it', size=17, color=INK,
         bold=True)
    rows = [['Machine', 'What runs'],
            ['NVIDIA GPU', 'all local models on CUDA'],
            ['AMD GPU', 'ROCm image, same models'],
            ['no GPU', 'CPU fallback, smaller models'],
            ['no AI subscription', 'local models only, cloud optional']]
    table(s, 7.5, 2.2, [1.9, 3.0], rows, size=13, row_h=0.45)
    text(s, 7.5, 4.65, 5.0, 1.7, ['./start.sh   or   start.bat',
                                  'detects the hardware, pulls images and model weights, starts '
                                  'the stack; nothing to install by hand'], size=14)


def slide_control(prs):
    s = new_slide(prs, 'IBVS on mask features, joints by damped least squares', (
        'Features from the SAM 2 mask: normalised area for depth, the centroid scaled by it for '
        'x and y, the principal axis for yaw (only for the box: round objects have no defined '
        'axis). With these features the interaction matrix is nearly constant, so the camera '
        'path is almost straight. The camera twist goes through the hand-eye transform to joint '
        'velocities by damped least squares; a safety monitor looks 0.2 s ahead for collision, '
        'height and workspace, and the arm stops on stale features or a lost target.'))
    card(s, 0.6, 1.45, 6.2, 1.5)
    text(s, 0.95, 1.6, 5.6, 0.75, 'v = −λ L⁺ (s − s*)', size=32, color=INK, bold=True,
         font='Cambria')
    text(s, 0.95, 2.35, 5.6, 0.5, 'L nearly constant for these features → almost straight path',
         size=14)
    rows = [['Feature', 'From the SAM 2 mask', 'Drives'],
            ['a_n', 'Z* √(a*/a), normalised area', 'v_z (depth)'],
            ['x_n, y_n', 'a_n · centroid (normalised)', 'v_x, v_y'],
            ['α', 'principal axis, mod 180°', 'ω_z (yaw)']]
    table(s, 0.6, 3.25, [1.2, 3.3, 1.7], rows, size=14, row_h=0.48)
    text(s, 0.6, 5.4, 6.2, 1.2, ['Stops on stale features (0.5 s) and on a lost target; zero '
                                 'command on shutdown.',
                                 'Safe-stop test: target removed during the run, arm still within '
                                 '0.15 s.'], size=14, color=ORANGE, italic=True)
    steps = [(SLATE, 'Camera image', 'wrist camera'),
             (BLUE, 'Features s', 'a_n, x_n, y_n, α'),
             (TEAL, 'IBVS law', '≤ 0.1 m/s, 0.5 rad/s'),
             (TEAL, 'Hand-eye + DLS', 'q̇ = Jᵀ(JJᵀ + d²I)⁻¹ v'),
             (ORANGE, 'Safety guard', 'look-ahead 0.2 s')]
    flow(s, 7.3, 1.45, 5.43, steps)


def slide_decisions(prs):
    s = new_slide(prs, 'Decisions that made it work', (
        'Six decisions. The model seeds a tracker instead of running every frame: the control '
        'loop needs fresh features faster than any model answers. Mask moments instead of box '
        'corners: a box tracker cannot follow the rotated box. One detector interface: a new '
        'model is one class and one line in the campaign file. The reference image always comes '
        'from the standard prompt, so a harder prompt is tested against the same goal. The '
        'reference is checked against the image centre, because a wrong reference still '
        'converges. And the evaluation is a resumable campaign file with ground truth from '
        'Gazebo.'))
    pts = [
        (BLUE, 'Model seeds a tracker', 'A call takes 0.4-10 s, the loop needs features every '
         'frame: SAM 2 tracks, the model is asked again only after a loss.'),
        (BLUE, 'Mask, not box', 'Area, centroid and axis of the mask: CSRT\'s upright box cannot '
         'follow the rotated blue box (0/8).'),
        (TEAL, 'One model interface', 'Detectors, local and cloud VLMs behind one registry; '
         'switchable at run time from the demo.'),
        (TEAL, 'Same goal for every prompt', 'The reference comes from the standard prompt; a '
         'description or a trap is tested against the same goal pose.'),
        (ORANGE, 'Check the reference', 'A reference on the wrong object still converges: its '
         'centroid is checked against the image centre.'),
        (SLATE, 'Campaigns, not single runs', 'One YAML file, resumable blocks, ground truth '
         'from Gazebo; a crashed simulation is restarted automatically.'),
    ]
    for i, (colour, head, body) in enumerate(pts):
        point_card(s, 0.6 + (i % 3) * 4.1, 1.4 + (i // 3) * 2.75, 3.85, 2.5, i + 1, colour,
                   head, body)


def slide_method(prs):
    s = new_slide(prs, 'Evaluated with the metrics of recent papers', (
        'Closed loop: as in ViT-VS (IROS 2025) and DMLVS a run succeeds when it converges and '
        'removes more than 90 percent of its start error in position and rotation; we report '
        'the end error as mean and standard deviation and the camera path length over the '
        'straight line. Localisation in the offline benchmark: Acc@0.5 and mIoU as on RefCOCO; '
        'for prompts naming an object that is not there, N-acc and T-acc as in gRefCOCO / GREC. '
        'Every rate comes with a 95 percent Wilson interval, because the counts are small. '
        'Rotation errors respect symmetry: round objects have no yaw, the box is compared '
        'modulo 180 degrees.'))
    rows = [['Metric', 'Meaning', 'Source'],
            ['Success rate', 'converged, error reduced > 90 % (position and rotation)',
             'ViT-VS (IROS 2025), DMLVS'],
            ['End error', 'mean ± sd in mm and deg, ground truth from Gazebo', 'ViT-VS'],
            ['Length ratio', 'camera path / straight line', 'ViT-VS'],
            ['Acc@0.5, mIoU', 'box overlap with the ground truth', 'RefCOCO'],
            ['N-acc, T-acc', 'says "no target" when there is none / finds it when there is',
             'gRefCOCO, GREC'],
            ['95 % CI', 'Wilson score interval on every rate', 'small samples']]
    table(s, 0.6, 1.45, [1.9, 5.0, 2.6], rows, size=13, row_h=0.55)
    card(s, 10.4, 1.45, 2.33, 3.85)
    text(s, 10.6, 1.6, 2.0, 3.6, ['6 objects', '8 start poses', '3 prompt levels: plain, '
                                  'description, trap', 'light, occlusion, lost target'],
         size=14, color=INK)
    text(s, 0.6, 5.6, 12.1, 0.9, 'Ground truth from the simulation: the evaluation sees what '
         'the image error hides, such as a run that converges 18 mm short under occlusion.',
         size=14, italic=True, color=SLATE)


def wilson(k, n, z=1.96):
    """95 % Wilson score interval in percent."""
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return f'{100 * max(0, centre - half):.0f}-{100 * min(1, centre + half):.0f} %'


def slide_main_result(prs):
    s = new_slide(prs, '31 of 32 runs converge, 5.4 mm from the goal', (
        'Main configuration: Grounding DINO tiny finds the target once, SAM 2 tracks it. Four '
        'objects, eight start poses each, 32 runs. 31 converge; the median end error is 5.4 mm '
        'after 10.8 s. Under the success criterion of ViT-VS, error reduced by more than 90 '
        'percent, 22 of 32 count as successful. The other converged runs end 5 to 7 mm from '
        'the goal after a small start offset: the controller stops at about 5 mm, which is '
        'more than a tenth of a small start error. The same runs with the CSRT box tracker: '
        '23 converge, 12 succeed, because the upright box cannot follow the rotated blue box.'))
    stats = [('31 / 32', f'converged  ·  95 % CI {wilson(31, 32)}', TEAL),
             ('22 / 32', f'error reduced > 90 % (ViT-VS)  ·  CI {wilson(22, 32)}', BLUE),
             ('5.4 mm', 'median end error, median time 10.8 s', INK2)]
    for i, (big, small, colour) in enumerate(stats):
        base.stat_card(s, 0.6, 1.45 + i * 1.72, 4.1, 1.5, big, small, colour)
    picture(s, FIG / 'all_runs_over_time.png', 5.0, 1.45, w=7.73)
    text(s, 5.0, 5.15, 7.73, 1.4, [
        'Not counted as success: converged runs that end 5-7 mm short after a small start '
        'offset; the controller stops at ~5 mm.',
        'CSRT box tracker instead of SAM 2: 23/32 converged, 12/32 success.'], size=14)


def slide_models(prs):
    s = new_slide(prs, 'Ten models, three prompt levels', (
        'Every model on the same four objects from the same start pose. Plain: name and colour. '
        'Description: neither name nor colour, for example "the object with the colour of a ripe '
        'tomato". Trap: an object that is not there, such as "red box"; correct is to say no '
        'target. Detectors always return their best match and drive to it. Only the cloud VLMs '
        'reject all four traps; Qwen and LocateAnything solve every description. Parameters and '
        'time per call measured on our RTX 3080 Ti laptop GPU; cloud models do not publish '
        'their size.'))
    rows = [['Model', 'Parameters', 'Time per call', 'Plain', 'Description', 'Trap: says no']]
    rows += [[m, p, t, pl, de, (tr, TEAL if tr == '4 / 4' else None)]
             for m, p, t, pl, de, tr in MODELS]
    table(s, 0.6, 1.4, [2.6, 2.35, 1.5, 1.0, 1.35, 1.45], rows, size=13, row_h=0.4)
    text(s, 11.0, 1.4, 1.75, 4.8, ['Plain, description: target reached.',
                                   'Trap: model answers "no target" instead of driving to a '
                                   'similar object.',
                                   '* cloud size not published, estimate.'], size=12)


def slide_robustness(prs):
    s = new_slide(prs, 'Light, occlusion and a lost target', (
        'Light from 30 to 150 percent changes nothing. Occlusion is the hard case: a box '
        'covering 20 percent of the object makes the mask smaller, which the area feature reads '
        'as farther away, so the arm stops 18 mm short although the image error is zero. With '
        'the circle feature, fitted to the visible contour, 20 percent occlusion costs nothing. '
        'At 40 percent the circle helps for the centred occluder only. When the target is '
        'removed during the run, the arm stands within 0.15 seconds in all 12 runs.'))
    rows = [['Condition', 'Converged', 'Median end error'],
            ['Light 30 %  /  150 %', '4/4  ·  4/4', '3.8 mm  ·  5.0 mm'],
            ['Occlusion 20 %, area feature', '8/8', ('17.6 mm', ORANGE)],
            ['Occlusion 20 %, circle feature', '8/8', ('5.3  ·  4.8 mm', TEAL)],
            ['Occlusion 40 %, area feature', '8/8', ('59-85 mm', ORANGE)],
            ['Occlusion 40 %, circle feature', '8/8', '57 mm side  ·  4.2 mm centre'],
            ['Target removed during the run', '12/12 stop', ('≤ 0.15 s, drift ≤ 1.6 mm', TEAL)]]
    table(s, 0.6, 1.45, [3.4, 1.55, 3.15], rows, size=14, row_h=0.55)
    base.stat_card(s, 9.2, 1.45, 3.53, 1.75, '0.15 s',
                   'arm stands after the target vanishes, 12 of 12 runs', TEAL)
    base.stat_card(s, 9.2, 3.4, 3.53, 1.75, '18 mm',
                   'short at 20 % occlusion: smaller mask reads as farther away', ORANGE)
    text(s, 0.6, 5.6, 12.1, 0.9, 'A covered object looks smaller, so it looks farther away: '
         'the image error reaches zero while the camera is still too high.', size=14,
         italic=True, color=SLATE)


def slide_model_errors(prs):
    s = new_slide(prs, 'New objects: where the models fail, and why', (
        'Two objects added to the lab world: a transparent water bottle and a shiny metal can. '
        'These are hard for every model. The pictures show exactly what each model received and '
        'which box it returned. From above, the bottle is mostly its white cap on a transparent '
        'body; the metal can looks like a grey sphere. The same happens on the lab objects: '
        'from above the red can and the green cup are plain discs. Qwen then picks the object '
        'it sees from the side as a cylinder, Gemma answers with an empty list. The models '
        'know objects from the side; the wrist camera looks straight down. Errors of the '
        'model, not of the pipeline: every call is saved with its image and box.'))
    picture(s, FIG / 'model_errors.png', 0.6, 1.35, w=7.7)
    rows = [['Model', 'Water bottle', 'Metal can'],
            ['Grounding DINO tiny', ('other object', ORANGE), ('other object', ORANGE)],
            ['Qwen 4 35B-A3B', ('red can', ORANGE), ('red can', ORANGE)],
            ['Gemma 4 E4B', ('nothing', ORANGE), ('nothing', ORANGE)],
            ['Claude Opus 5.5', ('found', TEAL), ('other can', ORANGE)],
            ['GPT-6.3 Astra', ('found', TEAL), ('other can', ORANGE)]]
    table(s, 8.6, 1.35, [2.0, 1.1, 1.03], rows, size=12, row_h=0.38)
    text(s, 8.6, 3.9, 4.13, 2.7, ['From above, can and cup are discs, the bottle a white cap, '
                                  'the metal can a grey sphere.',
                                  'Qwen picks what looks like a can from the side; Gemma finds '
                                  'nothing.',
                                  'Every model call is saved with its image and box.'],
         size=13)


def slide_demo(prs):
    s = new_slide(prs, 'Demo', (
        'The demo app: choose a model, a target and a prompt level, then run. Lichtblick shows '
        'the camera image with the mask, the features and the robot. In the video: Grounding '
        'DINO with the plain prompt, Qwen 4 with a description, Claude Opus 5.5 with a trap.'))
    video = REPO / 'data/demo_video.mp4'
    poster = REPO / 'data/demo_poster.png'
    if video.exists() and poster.exists():
        s.shapes.add_movie(str(video), Inches(1.96), Inches(1.3), Inches(9.42), Inches(5.3),
                           poster_frame_image=str(poster), mime_type='video/mp4')
    else:
        text(s, 0.6, 1.4, 8, 0.5, 'demo video: data/demo_video.mp4', size=16, color=ORANGE)


def slide_difficulties(prs):
    s = new_slide(prs, 'What was hard, and what we would do next', (
        'Difficulties: occlusion makes the mask smaller, which reads as farther away, so the arm '
        'stops short; transparent and shiny objects are hard for every model; detectors never '
        'say no, they drive to the best match; and the evaluation itself had pitfalls, such as '
        'slow answers counted as misses. Next steps: depth from the camera instead of the mask '
        'area, a verifier that lets detectors reject a box, and the step to the real robot.'))
    hard = [(ORANGE, 'Occlusion biases depth', 'A smaller mask reads as farther away: the arm '
             'stops ~18 mm short while the image error is zero.'),
            (ORANGE, 'Detectors never say no', 'They return the best match: "red box" drives to '
             'the red can. Only VLMs reject traps.'),
            (ORANGE, 'Transparent and shiny', 'The bottle is nearly invisible from above, the '
             'metal can is taken for another can.')]
    nxt = [(TEAL, 'Depth from the camera', 'Use the depth image for Z instead of the mask '
            'area: occlusion no longer moves the goal.'),
           (TEAL, 'Let detectors say no', 'A verifier (SigLIP) on the detector box rejects '
            'objects that are not there.'),
           (TEAL, 'Real UR5e', 'Same nodes on the lab robot; the safety monitor and the stop on '
            'a lost target are already in place.')]
    text(s, 0.6, 1.3, 6.0, 0.45, 'Difficulties', size=18, color=INK, bold=True)
    text(s, 6.9, 1.3, 6.0, 0.45, 'Next steps', size=18, color=INK, bold=True)
    for i, (colour, head, body) in enumerate(hard):
        point_card(s, 0.6, 1.85 + i * 1.65, 5.95, 1.5, i + 1, colour, head, body)
    for i, (colour, head, body) in enumerate(nxt):
        point_card(s, 6.78, 1.85 + i * 1.65, 5.95, 1.5, i + 1, colour, head, body)


def main():
    base.FOOTER = f'Visual Servoing with Foundation Models  ·  Group C  ·  {TEAM}'
    prs = base.prepare()
    slide_title(prs)
    slide_approach(prs)
    slide_system(prs)
    slide_control(prs)
    slide_decisions(prs)
    slide_method(prs)
    slide_main_result(prs)
    slide_models(prs)
    slide_robustness(prs)
    slide_model_errors(prs)
    slide_demo(prs)
    slide_difficulties(prs)
    prs.save(str(OUT))
    print(f'wrote {OUT}')


if __name__ == '__main__':
    main()
