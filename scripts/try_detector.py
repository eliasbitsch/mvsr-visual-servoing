#!/usr/bin/env python3
"""Smoke test for a detector adapter: one saved camera frame, one prompt, no ROS, no robot.

From the repository root (in WSL or Linux):
    docker compose run --rm --no-deps -v "$PWD:/repo" fm bash -lc \
      '$VS_PYTHON /repo/scripts/try_detector.py yolo_world "blue box"'

Prints every box with its score and the time of the call, and writes the frame with the boxes
drawn to data/try_<detector>.png. Options of the adapter go after --opt, e.g.
--opt model_id=IDEA-Research/grounding-dino-base.
"""
import argparse
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
# Import the adapters straight from the source tree, so no colcon build is needed
sys.path.insert(0, os.path.join(REPO, 'student_ws', 'src', 'vs_perception'))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('detector', help='registered name, e.g. grounding_dino, owlv2, yolo_world')
    ap.add_argument('prompt', nargs='?', default='blue box')
    ap.add_argument('--image', default=os.path.join(REPO, 'docs', 'sample_frame.png'),
                    help='camera frame (default: red can, green cup, blue box, yellow ball)')
    ap.add_argument('--threshold', type=float, default=0.3)
    ap.add_argument('--device', default='auto', help='auto (GPU if there is one), cuda or cpu')
    ap.add_argument('--opt', nargs='*', default=[], metavar='KEY=VALUE',
                    help='extra options passed to the adapter')
    args = ap.parse_args()

    import cv2

    from vs_perception.detectors import DETECTORS

    options = dict(o.split('=', 1) for o in args.opt)
    det = DETECTORS.create(args.detector, device=args.device, score_threshold=args.threshold,
                           **options)
    print(f'loading {args.detector} on {det.device} ...', flush=True)
    det.load()
    bgr = cv2.imread(args.image)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    det.detect(rgb, args.prompt)  # warm-up: the first call includes compilation and caching
    t0 = time.time()
    found = det.detect(rgb, args.prompt)
    dt = time.time() - t0
    print(f'"{args.prompt}": {len(found)} box(es) in {dt:.2f} s')
    for d in sorted(found, key=lambda d: -d.score):
        x0, y0, x1, y1 = map(int, d.box)
        print(f'  score {d.score:.2f}  box ({x0}, {y0})-({x1}, {y1})  label "{d.label}"')
        cv2.rectangle(bgr, (x0, y0), (x1, y1), (46, 87, 228), 2)
        cv2.putText(bgr, f'{d.score:.2f}', (x0, max(12, y0 - 4)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (46, 87, 228), 1)
    out = os.path.join(REPO, 'data', f'try_{args.detector}.png')
    os.makedirs(os.path.dirname(out), exist_ok=True)
    cv2.imwrite(out, bgr)
    print('image with boxes:', out)
    # A model with an empty answer for an object that is in the frame is the case to look at
    return 0 if found else 1


if __name__ == '__main__':
    sys.exit(main())
