# /// script
# dependencies = ["python-pptx", "matplotlib"]
# ///
"""Builds docs/slides/followup_local_4gb.pptx and its two figures from the local campaign of
11.12. (data/eval/local_4gb, EVAL_LOG entries 11 and 12): the enclosing-circle countermeasure
under occlusion, the small VLMs on the new prompts, and what the evaluation taught us.

Same template and helpers as scripts/make_model_slides.py; figures are drawn from the data,
not typed in.

    uv run scripts/make_followup_slides.py
"""
import csv
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from pptx.enum.text import PP_ALIGN  # noqa: E402
from pptx.util import Inches  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_model_slides as base  # noqa: E402

REPO = base.REPO
DATA = REPO / 'data/eval/local_4gb'
OUT = REPO / 'docs/slides/followup_local_4gb.pptx'
FIG_OCCL = REPO / 'docs/slides/fig_occlusion_circle.png'
FIG_PROMPTS = REPO / 'docs/slides/fig_small_vlm_prompts.png'
base.FOOTER = 'Visual Servoing with Foundation Models  ·  Group C  ·  Philip Stix'

# Categorical slots 1-3 of the dataviz reference palette (validated: CVD and normal-vision
# separation pass; orange and aqua are below 3:1 on white, so every bar carries its value)
BLUE, ORANGE, AQUA = '#257de0', '#f47230', '#00b894'
TEXT, TEXT2, GRIDC = '#191919', '#666666', '#e3e3e3'
ROUND = ('red_can', 'green_cup', 'yellow_ball')
TOL_MM = 5.0


def rows(block):
    with open(DATA / block / 'summary.csv', newline='') as fh:
        return list(csv.DictReader(fh))


def errors_mm(block):
    """Final position errors of the round targets; runs without a final pose are counted."""
    errs, missing = [], 0
    for r in rows(block):
        if r['target'] not in ROUND:
            continue
        if r['final_pos_err_m'] in ('', 'nan'):
            missing += 1
        else:
            errs.append(1000 * float(r['final_pos_err_m']))
    return errs, missing


def style(ax):
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_color(GRIDC)
    ax.tick_params(colors=TEXT2, labelsize=9, length=0)
    ax.yaxis.grid(True, color=GRIDC, linewidth=0.8)
    ax.set_axisbelow(True)


def fig_occlusion():
    """Every run as a dot, moments vs. circle, per occlusion case; log axis (2-150 mm)."""
    panels = [
        ('Grounding DINO', [('none', 'main_dino_sam2', 'main_dino_circle'),
                            ('20 %\nmid-run', 'rob_occl20_mid', 'rob_occl20_mid_circle'),
                            ('40 %\nmid-run', 'rob_occl40_mid', 'rob_occl40_mid_circle'),
                            ('20 %\nfrom start', 'rob_occl20', 'rob_occl20_circle'),
                            ('40 %\nfrom start', 'rob_occl40', 'rob_occl40_circle')]),
        ('Gemma 4 E2B', [('none', 'det_gemma4_e2b', 'det_gemma4_e2b_circle'),
                         ('20 %\nfrom start', 'rob_occl20_gemma4_e2b',
                          'rob_occl20_circle_gemma4_e2b'),
                         ('40 %\nfrom start', 'rob_occl40_gemma4_e2b',
                          'rob_occl40_circle_gemma4_e2b')]),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), dpi=200, sharey=True,
                             gridspec_kw={'width_ratios': [5, 3]})
    for ax, (title, cases) in zip(axes, panels):
        style(ax)
        ax.axhline(TOL_MM, color=TEXT2, linewidth=1, linestyle=(0, (4, 3)))
        for i, (label, mom, circ) in enumerate(cases):
            for dx, block, colour, marker in ((-0.17, mom, BLUE, 'o'), (0.17, circ, ORANGE, '^')):
                errs, missing = errors_mm(block)
                # spread the dots of one group a little so equal values stay visible
                xs = [i + dx + (k - (len(errs) - 1) / 2) * 0.025 for k in range(len(errs))]
                ax.scatter(xs, errs, s=34, color=colour, marker=marker, zorder=3,
                           edgecolors='white', linewidths=1.2)
                if missing:
                    # above the plot area's data: no run ends beyond 160 mm
                    ax.text(i + dx, 195, f'{missing}× not\nfound', ha='center', va='top',
                            fontsize=7, color=TEXT2)
        ax.set_xticks(range(len(cases)), [c[0] for c in cases])
        ax.set_xlim(-0.6, len(cases) - 0.4)
        ax.set_title(title, loc='left', fontsize=11, color=TEXT, fontweight='bold')
    ax0 = axes[0]
    ax0.set_yscale('log')
    ax0.set_ylim(1.5, 210)
    ticks = [2, 5, 10, 20, 50, 100, 200]
    ax0.set_yticks(ticks, [str(t) for t in ticks])
    ax0.set_ylabel('final position error [mm], log scale', fontsize=9, color=TEXT2)
    ax0.text(-0.55, TOL_MM * 1.08, '5 mm tolerance', fontsize=8, color=TEXT2, va='bottom')
    handles = [plt.Line2D([], [], marker='o', linestyle='', color=BLUE, markersize=7,
                          label='mask moments (before)'),
               plt.Line2D([], [], marker='^', linestyle='', color=ORANGE, markersize=7,
                          label='enclosing circle (new)')]
    fig.legend(handles=handles, loc='upper right', ncol=2, frameon=False, fontsize=9,
               labelcolor=TEXT)
    fig.text(0.01, 0.97, 'Final position error per run: can, cup and ball, 3 start poses each',
             fontsize=12, color=TEXT, fontweight='bold', va='top')
    fig.text(0.01, 0.02, 'Data: data/eval/local_4gb (11.12.); runs ≥ 100 mm ended on another '
             'object (detection under occlusion, not the feature).', fontsize=8, color=TEXT2)
    fig.tight_layout(rect=(0, 0.04, 1, 0.9))
    fig.savefig(FIG_OCCL, facecolor='white')
    plt.close(fig)


def bench_rates():
    """Offline benchmark, nominal + extended frames: share correct / traps ignored."""
    with open(DATA / 'bench/results.csv', newline='') as fh:
        res = [r for r in csv.DictReader(fh) if r['condition'] in ('nominal', 'extended scene')]
    groups = defaultdict(list)
    for r in res:
        if r['level'] == 'trap':
            groups[('traps ignored', r['detector'])].append(1 - int(r['false_positive']))
        elif r['level'] == 'description':
            groups[('all descriptions', r['detector'])].append(int(r['correct']))
            if r['object'] == 'green_cup':
                groups[('"colour of fresh grass"', r['detector'])].append(int(r['correct']))
        elif r['level'] == 'attribute':
            groups[('colour + name', r['detector'])].append(int(r['correct']))
    lat = defaultdict(list)
    for r in res:
        if r['latency_s']:
            lat[r['detector']].append(float(r['latency_s']))
    return ({k: sum(v) / len(v) for k, v in groups.items()},
            {k: statistics.median(v) for k, v in lat.items()})


MODELS = [('grounding_dino', 'Grounding DINO', BLUE), ('gemma4_e2b', 'Gemma 4 E2B', ORANGE),
          ('qwen3vl_4b', 'Qwen3-VL 4B', AQUA)]
METRICS = ['colour + name', 'all descriptions', '"colour of fresh grass"', 'traps ignored']


def fig_prompts(rates):
    # Same aspect as its place on the slide (8.3 x 5.35 in next to the card)
    fig, ax = plt.subplots(figsize=(8.3, 5.35), dpi=200)
    style(ax)
    w = 0.26
    for j, (key, name, colour) in enumerate(MODELS):
        for i, m in enumerate(METRICS):
            v = rates[(m, key)]
            x = i + (j - 1) * w
            ax.bar(x, v, width=w - 0.03, color=colour, zorder=3)
            ax.text(x, v + 0.02, f'{v:.0%}', ha='center', va='bottom', fontsize=8, color=TEXT)
    ax.set_xticks(range(len(METRICS)), [m.replace(' of ', '\nof ') for m in METRICS],
                  fontsize=10, color=TEXT)
    ax.set_ylim(0, 1.12)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0], ['0', '25 %', '50 %', '75 %', '100 %'])
    handles = [plt.Rectangle((0, 0), 1, 1, color=c, label=n) for _, n, c in MODELS]
    fig.legend(handles=handles, loc='upper left', bbox_to_anchor=(0.0, 0.88), ncol=3,
               frameon=False, fontsize=9, labelcolor=TEXT)
    fig.text(0.01, 0.97, 'Offline benchmark: share of correct boxes (IoU ≥ 0.5)\nand of '
             'traps without a box', fontsize=12, color=TEXT, fontweight='bold', va='top')
    fig.text(0.01, 0.02, 'Data: data/eval/local_4gb/bench (lab + extended scene, top box per '
             'query).\nTraps: "blue can", "red box", ... for objects that do not exist.',
             fontsize=8, color=TEXT2)
    fig.tight_layout(rect=(0, 0.06, 1, 0.8))
    fig.savefig(FIG_PROMPTS, facecolor='white')
    plt.close(fig)


def slide_occlusion(prs):
    s = base.new_slide(prs, 'Occlusion: take the size from the outline, not the area', (
        'Partial occlusion shrinks the SAM 2 mask; the area feature then reads "too far" and IBVS '
        'drives closer: 13-60 mm error. For round targets we now take centre and size from the '
        'smallest circle enclosing the mask outline. It stays exact while the visible part still '
        'holds more than half of the outline. Mid-run occlusion: 18 of 18 runs within 5 mm '
        '(before 0 of 18). From the start it helps wherever the detector still finds the right '
        'object; at 40 % the plate hides more than half of the can from the oblique start poses '
        'and the detector picks something else, which no feature can repair. The box keeps its '
        'moments and is the control. Without occlusion the circle changes nothing for DINO and '
        'removes Gemma\'s 22 mm cup bias (its mask is 11 % smaller), so it fixes tight masks in '
        'general.'))
    s.shapes.add_picture(str(FIG_OCCL), Inches(0.6), Inches(1.35), Inches(12.1))


def slide_prompts(prs, rates, lat):
    s = base.new_slide(prs, 'Small VLMs read descriptions, only Qwen can say no', (
        'The ambiguous "the drinking vessel" (the can is one too) is retired and replaced by "the '
        'object with the colour of fresh grass". DINO matches words and fails it, the VLMs '
        'understand it. Traps are prompts for objects that do not exist: DINO and Gemma always '
        'box something, Qwen declines almost always. But Qwen takes 3.9 of the 4 GB; next to SAM 2 '
        'a call takes 29 s instead of 1.2 s, and it calls the can seen from above a sphere. So on '
        'a 4 GB laptop the model that can say no is not the one that fits next to the tracker.'))
    s.shapes.add_picture(str(FIG_PROMPTS), Inches(0.6), Inches(1.35), Inches(8.3))
    base.card(s, 9.15, 1.35, 3.55, 5.35)
    base.text(s, 9.4, 1.5, 3.1, 0.4, 'Median time per call', size=14, color=base.INK, bold=True)
    for i, (key, name, _) in enumerate(MODELS):
        base.text(s, 9.4, 1.95 + i * 0.42, 3.1, 0.4,
                  [[(f'{name}  ', base.INK), (f'{lat[key]:.1f} s', None)]], size=13)
    base.text(s, 9.4, 3.35, 3.1, 3.3, [
        'Closed loop, Gemma 4 E2B:',
        '· fresh grass: right object 2/3',
        '· traps ignored 0/12',
        '· can lost under occlusion and bright light',
        '',
        'Qwen3-VL 4B only offline: no room next to SAM 2 on 4 GB.'], size=12)


def slide_lessons(prs):
    s = base.new_slide(prs, 'What the evaluation itself taught us', (
        'Four ways the numbers could have told a wrong story, each found in our own data and '
        'fixed in the runner or reported explicitly.'))
    pts = [
        (base.ORANGE, 'Wrong distance is not wrong object',
         'Every run > 50 mm off was "wrong object". Occlusion runs end 9-15 mm sideways but '
         '56-62 mm in height. Now "converged, depth error"; 19 rows relabelled.'),
        (base.ORANGE, 'Offline accuracy ≠ closed loop',
         '"Metal can": DINO boxes it in the oblique start frames (5/5), but in the top-down '
         'reference view it takes the red can (0/3 in the loop). The view decides.'),
        (base.SLATE, 'One prompt, two meanings',
         '"The drinking vessel" fits the can as well. Retired as ambiguous; the replacement '
         'separates models that understand from models that match words.'),
        (base.BLUE, 'A model that does not fit is slow, not broken',
         'Qwen next to SAM 2 spills to system memory: 29 s per call looks like a model failure. '
         'Measured alone: 1.2 s.'),
    ]
    for i, (col, head, body) in enumerate(pts):
        x = 0.6 + (i % 2) * 6.15
        y = 1.4 + (i // 2) * 2.75
        base.point_card(s, x, y, 5.9, 2.5, i + 1, col, head, body)


def main():
    fig_occlusion()
    rates, lat = bench_rates()
    fig_prompts(rates)
    prs = base.prepare()
    slide_occlusion(prs)
    slide_prompts(prs, rates, lat)
    slide_lessons(prs)
    prs.save(str(OUT))
    print(f'wrote {OUT}, {FIG_OCCL.name}, {FIG_PROMPTS.name}')
    for m in METRICS:
        print(m, {k: round(rates[(m, k)], 2) for k, _, _ in MODELS})


if __name__ == '__main__':
    main()
