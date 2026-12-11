"""Offline localisation benchmark: saved camera frames x detectors x prompt formulations.

Ground truth boxes come from projecting the object geometry (targets.yaml poses, camera pose and
K saved by run_eval), so every object in a frame is a test case, not only the servo target.
    $VS_PYTHON -m vs_evaluation.bench_detectors --campaign /root/vs_data/eval/final
Writes <campaign>/bench/results.csv (one row per query) and prints a summary.

Text vs. example image: detectors marked 'example' also get each visible object as a crop of its
reference frame (top view at the goal pose, nominal block) instead of a text prompt, level
'example'. The reference frames themselves are not queried that way (the crop comes from them).

Extended scene (condition 'extended scene', frames of the block ext_plain_dino): the lab objects
plus the transparent water bottle and the metal can of vs_evaluation.extra_objects, with their own
prompts and traps. Every detector gets these frames, whatever its 'conditions' subset.

Resumable per query: a query already in results.csv is not asked again, so a campaign whose
benchmark ran before new frames or prompts existed only gets the missing queries.
"""
import argparse
import csv
import gc
import glob
import json
import os
import time

import cv2
import numpy as np
import yaml

from vs_evaluation import extra_objects

# Prompt levels: plain category, the main-run attribute prompt, synonym, indirect description.
# The descriptions are the ones of run_eval.HARD_PROMPTS (same wording in both parts)
PROMPTS = {
    'red_can': {'category': 'can', 'attribute': 'red can', 'synonym': 'red soda tin',
                'description': 'the object with the colour of a ripe tomato'},
    'blue_box': {'category': 'box', 'attribute': 'blue box', 'synonym': 'blue carton',
                 'description': 'the flat rectangular object'},
    # "the drinking vessel" until 11.12.: ambiguous (a drinks can is one too), see run_eval
    'green_cup': {'category': 'cup', 'attribute': 'green cup', 'synonym': 'green mug',
                  'description': 'the object with the colour of fresh grass'},
    'yellow_ball': {'category': 'ball', 'attribute': 'yellow ball', 'synonym': 'yellow sphere',
                    'description': 'the round object that can roll'},
}
_EXTRA_DESC = {t: p for t, p, lvl in extra_objects.EXTRA_HARD_PROMPTS if lvl == 'description'}
# Objects of the extended scene only. "can" for the metal can is meant: with the red can in view,
# the bare category is ambiguous, which is what the category level shows
EXTRA_PROMPTS = {
    'water_bottle': {'category': 'bottle', 'attribute': 'water bottle',
                     'synonym': 'plastic bottle', 'description': _EXTRA_DESC['water_bottle']},
    'metal_can': {'category': 'can', 'attribute': 'metal can', 'synonym': 'tin can',
                  'description': _EXTRA_DESC['metal_can']},
}
EXTENDED = 'extended scene'
# The two marker boards of the lab world, named in words outside everyday object classes
PROMPTS.update({
    'aruco': {'rare': 'black and white square marker'},
    'feature': {'rare': 'textured poster'},
})
# Not in the scene: any detection is a false positive
NEGATIVES = ['purple bottle', 'black phone']
# Not in the scene either, but colour and noun each match a different object that is: a detector
# that matches the words one by one finds the red can for "blue can"
TRAPS = ['blue can', 'red box', 'green ball', 'yellow cup']
# In the extended scene a bottle is in view, so "purple bottle" is no longer a clean negative;
# the new traps combine words of the new objects with the lab ones
EXT_NEGATIVES = ['black phone']
EXT_TRAPS = TRAPS + [p for _, p, lvl in extra_objects.EXTRA_HARD_PROMPTS if lvl == 'trap']
# Radius for round objects; box and boards use their footprint. The bottle's neck is narrower
# than its body, but from above the body sets the box
SHAPES = {'red_can': ('cylinder', 0.033), 'green_cup': ('cylinder', 0.04),
          'yellow_ball': ('sphere', 0.035), 'blue_box': ('box', None),
          'aruco': ('box', None), 'feature': ('box', None),
          'water_bottle': ('cylinder', 0.033), 'metal_can': ('cylinder', 0.033)}
# Levels without the object in the image: scored only by false positives
ABSENT_LEVELS = ('negative', 'trap')
EXAMPLE_TARGETS = ('red_can', 'blue_box', 'green_cup', 'yellow_ball')
# Context around the object in the example crop, as a fraction of its box size
EXAMPLE_MARGIN = 0.15
CONDITIONS = {'main_dino_sam2': 'nominal', 'rob_occl40': 'occlusion 40%',
              'rob_light30': 'light 30%', 'rob_light150': 'light 150%',
              'ext_plain_dino': EXTENDED}
# Lab conditions in the order the 'conditions' count of a detector picks them
LAB_CONDITIONS = [c for c in CONDITIONS.values() if c != EXTENDED]
DETECTORS = {
    'grounding_dino': {}, 'owlv2': {'example': True}, 'yolo_world': {}, 'florence2': {},
    'sam3': {},
    'grounding_dino_base': {'name': 'grounding_dino', 'model_id': 'IDEA-Research/grounding-dino-base'},
    'yoloe': {},
    # ~8 s per call (it repeats its boxes up to the token limit): same subset as Opus
    'locate_anything': {'conditions': 1, 'starts': ['S1', 'S4', 'S8']},
    'qwen3vl_8b': {'name': 'vlm', 'model': 'qwen3-vl:8b-instruct', 'conditions': 2},
    'gemma4_e4b': {'name': 'vlm', 'model': 'gemma4:e4b', 'conditions': 2},
    # Small VLMs for a 4 GB GPU (qwen3-vl-gpu:4b: scripts/ollama/qwen3-vl-gpu-4b.Modelfile)
    'qwen3vl_4b': {'name': 'vlm', 'model': 'qwen3-vl-gpu:4b', 'conditions': 2},
    'gemma4_e2b': {'name': 'vlm', 'model': 'gemma4:e2b', 'conditions': 2},
    'gemma4_e2b_nothink': {'name': 'vlm', 'model': 'gemma4:e2b', 'think': 0, 'conditions': 2},
    # Each call is a CLI round trip on the subscription: a small, fixed subset
    'opus55': {'name': 'vlm', 'model': 'claude-opus-5-5', 'url': 'http://localhost:11436/v1',
               'conditions': 1, 'starts': ['S1', 'S4', 'S8'], 'example': True},
    'gpt6_astra': {'name': 'vlm', 'model': 'gpt-6-astra', 'url': 'http://localhost:11436/v1',
                   'conditions': 1, 'starts': ['S1', 'S4', 'S8']},
    'astra62': {'name': 'vlm', 'model': 'gpt-6.2-astra', 'url': 'http://localhost:11436/v1',
                'conditions': 1, 'starts': ['S1', 'S4', 'S8'], 'example': True},
    'sol62': {'name': 'vlm', 'model': 'gpt-6.2-sol', 'url': 'http://localhost:11436/v1',
              'conditions': 1, 'starts': ['S1', 'S4', 'S8'], 'example': True},
    # Local VLMs through llama.cpp on the host (scripts/gguf_vlm_server.py), thinking off
    'qwen4_35b': {'name': 'vlm', 'model': 'qwen4-35b-a3b', 'url': 'http://localhost:8012/v1',
                  'think': 0, 'conditions': 2, 'example': True},
    'gemma4_e4b_gguf': {'name': 'vlm', 'model': 'gemma-4-e4b', 'url': 'http://localhost:8012/v1',
                        'think': 1, 'conditions': 2, 'example': True},
}
FIELDS = ['detector', 'condition', 'image', 'object', 'level', 'prompt', 'visible_frac',
          'n_dets', 'iou', 'correct', 'false_positive', 'latency_s']
IOU_OK = 0.5
# More failed calls than this share: the detector counts as not run (no rows)
MAX_FAILED_SHARE = 0.25


def quat_matrix(x, y, z, w):
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def object_points(cfg, name):
    x, y, _, yaw = cfg['pose']
    top = cfg['top']
    kind, r = SHAPES[name]
    a = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    if kind == 'cylinder':
        p = np.concatenate([np.stack([r * np.cos(a), r * np.sin(a), np.full_like(a, z)], 1)
                            for z in (0.0, top)])
    elif kind == 'sphere':
        u, v = np.meshgrid(a, np.linspace(0, np.pi, 24))
        p = np.stack([r * np.cos(u) * np.sin(v), r * np.sin(u) * np.sin(v),
                      top / 2 + r * np.cos(v)], -1).reshape(-1, 3)
    else:
        fx, fy = cfg['footprint']
        p = np.array([[sx * fx / 2, sy * fy / 2, z]
                      for sx in (-1, 1) for sy in (-1, 1) for z in (0.0, top)])
    c, s = np.cos(yaw), np.sin(yaw)
    return p @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]).T + [x, y, 0]


def gt_box(view, points, w, h):
    """Projected box clipped to the image, and the fraction of it inside the image."""
    K = np.array(view['K']).reshape(3, 3)
    cam = view['camera_pose_world']
    pc = (points - cam[:3]) @ quat_matrix(*cam[3:])  # world -> optical frame
    if (pc[:, 2] <= 0.01).any():
        return None, 0.0
    uv = pc @ K.T
    uv = uv[:, :2] / uv[:, 2:]
    full = np.r_[uv.min(0), uv.max(0)]
    clip = np.clip(full, 0, [w, h, w, h])
    area = lambda b: max(b[2] - b[0], 0) * max(b[3] - b[1], 0)
    return clip, area(clip) / max(area(full), 1e-9)


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def load_frames(campaign, targets_cfg, smoke):
    frames = []
    for block, condition in CONDITIONS.items():
        for png in sorted(glob.glob(os.path.join(campaign, block, 'images', '*.png'))):
            meta = png[:-4] + '.json'
            name = os.path.basename(png)[:-4]
            # Reference frames are taken before the occluder or light change: nominal only
            if not os.path.exists(meta) or (condition != 'nominal' and name.endswith('_reference')):
                continue
            view = json.load(open(meta))
            img = cv2.cvtColor(cv2.imread(png), cv2.COLOR_BGR2RGB)
            h, w = img.shape[:2]
            objects = {}
            # Under occlusion only the occluded target is a test case; the others are not covered
            if condition.startswith('occlusion'):
                candidates = [view['target']]
            else:
                candidates = list(PROMPTS) + (list(EXTRA_PROMPTS) if condition == EXTENDED else [])
            for obj in candidates:
                box, frac = gt_box(view, object_points(targets_cfg[obj], obj), w, h)
                if box is not None and frac >= 0.5:
                    objects[obj] = (box, frac)
            frames.append({'block': block, 'condition': condition,
                           'image': name, 'rgb': img, 'objects': objects})
    if smoke:
        frames = [f for f in frames if f['image'].endswith('_S1')][:2]
    return frames


def load_examples(campaign, targets_cfg, block='main_dino_sam2', ext_block='ext_plain_dino'):
    """Object crops from the reference frames of the nominal block: the example images. The new
    objects of the extended scene take theirs from the reference frames of that block."""
    examples = {}
    sources = [(n, block) for n in EXAMPLE_TARGETS] + [(n, ext_block) for n in EXTRA_PROMPTS]
    for name, src in sources:
        png = os.path.join(campaign, src, 'images', f'{name}_reference.png')
        if not os.path.exists(png):
            continue
        view = json.load(open(png[:-4] + '.json'))
        img = cv2.cvtColor(cv2.imread(png), cv2.COLOR_BGR2RGB)
        h, w = img.shape[:2]
        box, _ = gt_box(view, object_points(targets_cfg[name], name), w, h)
        if box is None:
            continue
        mx, my = EXAMPLE_MARGIN * (box[2] - box[0]), EXAMPLE_MARGIN * (box[3] - box[1])
        x0, y0 = int(max(box[0] - mx, 0)), int(max(box[1] - my, 0))
        x1, y1 = int(min(box[2] + mx, w)), int(min(box[3] + my, h))
        examples[name] = img[y0:y1, x0:x1].copy()
    return examples


def queries(frame, examples=None):
    prompts = {**PROMPTS, **EXTRA_PROMPTS}
    for name, (box, frac) in frame['objects'].items():
        for level, prompt in prompts[name].items():
            yield name, level, prompt, box, frac
        if examples and name in examples and not frame['image'].endswith('_reference'):
            yield name, 'example', f'example image of the {prompts[name]["attribute"]}', box, frac
    extended = frame['condition'] == EXTENDED
    for prompt in EXT_NEGATIVES if extended else NEGATIVES:
        yield '', 'negative', prompt, None, 0.0
    for prompt in EXT_TRAPS if extended else TRAPS:
        yield '', 'trap', prompt, None, 0.0


def query_key(detector, condition, image, name, level, prompt):
    """Identity of one query in results.csv, for resuming."""
    return (detector, condition, image, name, level, prompt)


def detector_frames(frames, spec):
    """The frames a detector gets: its first `conditions` lab conditions (slow models see fewer),
    optionally only some start poses, and always the extended scene."""
    lab = LAB_CONDITIONS[:spec.get('conditions', len(LAB_CONDITIONS))]
    return [f for f in frames
            if (f['condition'] in lab or f['condition'] == EXTENDED)
            and (not spec.get('starts') or f['image'].split('_')[-1] in spec['starts'])]


def unload_ollama(url='http://localhost:11434'):
    """Free the VRAM a VLM of the previous detector may still hold (keep-alive 30 min)."""
    import urllib.request
    try:
        with urllib.request.urlopen(f'{url}/api/ps', timeout=3) as r:
            names = [m['name'] for m in json.load(r).get('models', [])]
        for name in names:
            body = json.dumps({'model': name, 'keep_alive': 0}).encode()
            urllib.request.urlopen(urllib.request.Request(
                f'{url}/api/generate', body, {'Content-Type': 'application/json'}), timeout=60)
    except OSError:
        pass


def make_detector(key, spec):
    from vs_perception.detectors import DETECTORS as REGISTRY
    opts = {k: v for k, v in spec.items() if k in ('model', 'url', 'model_id', 'think')}
    if spec.get('name') == 'vlm':
        opts['timeout'] = 300  # the first call loads the model into the server
    det = REGISTRY.create(spec.get('name', key), device='cuda', score_threshold=0.3, **opts)
    det.load()
    return det


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--campaign', required=True)
    ap.add_argument('--detectors', nargs='+', default=list(DETECTORS), choices=list(DETECTORS))
    ap.add_argument('--targets-yaml', help='default: vs_sim share directory')
    ap.add_argument('--smoke', action='store_true', help='two frames per detector')
    ap.add_argument('--conditions', nargs='+', choices=sorted(set(CONDITIONS.values())),
                    help='only frames of these conditions. A detector added later to a campaign '
                         'whose other detectors ran before the robustness blocks existed must use '
                         'the same frames: --conditions nominal')
    ap.add_argument('--max-frames', type=int, default=0,
                    help='evenly spaced subset of this many frames (0 = all)')
    ap.add_argument('--verifier', default='none',
                    help='also record each detector with this box verifier (vs_perception.'
                         'verifiers) as "<detector>+<verifier>": same detections, filtered')
    args = ap.parse_args()

    path = args.targets_yaml
    if path is None:
        from ament_index_python.packages import get_package_share_directory
        path = os.path.join(get_package_share_directory('vs_sim'), 'config', 'targets.yaml')
    targets_cfg = yaml.safe_load(open(path))['targets']
    # Poses of the new objects; the lab part of that file equals the lab's (test_extended_targets)
    ext_cfg = extra_objects.load_targets()['targets']
    targets_cfg.update({k: ext_cfg[k] for k in EXTRA_PROMPTS})
    frames = load_frames(args.campaign, targets_cfg, args.smoke)
    if args.conditions:
        frames = [f for f in frames if f['condition'] in args.conditions]
    if 0 < args.max_frames < len(frames):
        step = len(frames) / args.max_frames
        frames = [frames[int(i * step)] for i in range(args.max_frames)]
    examples = load_examples(args.campaign, targets_cfg)
    out_dir = os.path.join(args.campaign, 'bench')
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, 'results.csv')
    done = set()  # queries already answered, query_key per row
    if os.path.exists(out_path):
        with open(out_path, newline='') as fh:
            done = {query_key(r['detector'], r['condition'], r['image'], r['object'],
                              r['level'], r['prompt']) for r in csv.DictReader(fh)}
    print(f'{len(frames)} frames, {sum(len(f["objects"]) for f in frames)} objects', flush=True)

    import torch
    verifier = None
    if args.verifier != 'none':
        from vs_perception.verifiers import VERIFIERS
        verifier = VERIFIERS.create(args.verifier, device='cuda')
        verifier.load()
    not_loaded = []  # detectors that did not load: reported at the end
    with open(out_path, 'a', newline='') as fh:
        writer = csv.DictWriter(fh, FIELDS)
        if fh.tell() == 0:  # also after a crash that left only the header behind
            writer.writeheader()
        for key in args.detectors:
            vkey = f'{key}+{args.verifier}' if verifier else None
            spec = DETECTORS[key]
            subset = detector_frames(frames, spec)
            own_examples = examples if spec.get('example') else None

            def missing(det_key, frame, name, level, prompt):
                return query_key(det_key, frame['condition'], frame['image'], name, level,
                                 prompt) not in done

            # Same prompt back to back: models that encode the text once per prompt change
            # (YOLO-World) are timed as in the closed loop, where the prompt is fixed. A query
            # is asked if its raw row or its verified row is missing; the raw row is only
            # written if missing, so a detector benchmarked before can get its verified
            # variant without duplicating its own rows
            jobs = sorted(((q[2], i, frame, q) for i, frame in enumerate(subset)
                           for q in queries(frame, own_examples)
                           if missing(key, frame, *q[:3])
                           or (vkey and q[1] != 'example' and missing(vkey, frame, *q[:3]))),
                          key=lambda j: (j[0], j[1]))
            if not jobs:
                print(f'{key}: done, skipped', flush=True)
                continue
            print(f'{key}: {len(jobs)} queries to ask', flush=True)
            if spec.get('name') != 'vlm':
                unload_ollama()
            try:
                det = make_detector(key, spec)
                det.detect(subset[0]['rgb'], 'red can')  # warm-up, not timed
            except Exception as exc:  # e.g. a VLM server that is not up: keep the others
                print(f'{key}: load failed: {exc}', flush=True)
                not_loaded.append(key)
                continue
            rows, vrows = [], []

            def result(det_key, frame, name, level, prompt, box, frac, dets, latency):
                best = max(dets, key=lambda d: d.score) if dets else None
                score = iou(best.box, box) if best is not None and box is not None else 0.0
                return {'detector': det_key, 'condition': frame['condition'],
                        'image': frame['image'], 'object': name, 'level': level,
                        'prompt': prompt, 'visible_frac': round(frac, 3),
                        'n_dets': len(dets), 'iou': round(score, 4),
                        'correct': int(box is not None and score >= IOU_OK),
                        'false_positive': int(box is None and bool(dets)),
                        'latency_s': round(latency, 4)}

            # Failed calls of this detector. Until 11.12. this counter reused the name of the
            # list of detectors that did not load: the next load failure crashed on int.append,
            # and a single failed call of the last detector ended the benchmark with exit 1
            failed_calls = 0
            for _, _, frame, (name, level, prompt, box, frac) in jobs:
                t0 = time.monotonic()
                try:
                    if level == 'example':
                        dets = det.detect_by_example(frame['rgb'], examples[name], name)
                    else:
                        dets = det.detect(frame['rgb'], prompt)
                except Exception as exc:
                    # A failed call (HTTP 502, usage limit) is no answer of the model: no row,
                    # instead of a row scored "not found" / "correctly rejected"
                    print(f'{key} {frame["image"]} "{prompt}": {exc}', flush=True)
                    failed_calls += 1
                    continue
                latency = time.monotonic() - t0
                if missing(key, frame, name, level, prompt):
                    rows.append(result(key, frame, name, level, prompt, box, frac, dets,
                                       latency))
                if vkey and level != 'example':  # the verifier compares with text
                    t1 = time.monotonic()
                    kept = verifier.filter(frame['rgb'], prompt, list(dets))
                    if missing(vkey, frame, name, level, prompt):
                        vrows.append(result(vkey, frame, name, level, prompt, box, frac, kept,
                                            latency + time.monotonic() - t1))
            if failed_calls > MAX_FAILED_SHARE * len(jobs):
                # Mostly failed calls (e.g. Astra out of quota): write nothing, so the next
                # run asks these queries again
                print(f'{key}: {failed_calls} of {len(jobs)} calls failed, no rows written',
                      flush=True)
                del det
                gc.collect()
                torch.cuda.empty_cache()
                continue
            for k, rs in ((key, rows), (vkey, vrows)):
                if not rs:
                    continue
                writer.writerows(rs)
                fh.flush()
                print(f'{k}: {len(rs)} new queries, ' + summary_line(rs), flush=True)
            del det
            gc.collect()
            torch.cuda.empty_cache()
    if not_loaded:  # visible to run_campaign.py instead of a silently shorter table
        print(f'models that did not load: {not_loaded}', flush=True)
        raise SystemExit(1)


def summary_line(rs):
    """Accuracy, false positives and latency of a list of result rows, for the log."""
    def mean(key, level_filter):
        vals = [r[key] for r in rs if level_filter(r['level'])]
        return f'{np.mean(vals):.2f}' if vals else '-'
    parts = [f'correct by text {mean("correct", lambda l: l not in ABSENT_LEVELS + ("example",))}',
             f'FP on negatives {mean("false_positive", lambda l: l == "negative")}',
             f'FP on traps {mean("false_positive", lambda l: l == "trap")}']
    if any(r['level'] == 'example' for r in rs):
        parts.append(f'correct by example image {mean("correct", lambda l: l == "example")}')
    parts.append(f'median latency {np.median([r["latency_s"] for r in rs]):.3f} s')
    return ', '.join(parts)


if __name__ == '__main__':
    main()
