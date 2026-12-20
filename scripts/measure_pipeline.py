#!/usr/bin/env python3
"""Processing time per pipeline stage, measured on the running stack (wall clock).

    (fm container, stack running and servoing or tracking)
    $VS_PYTHON /repo/scripts/measure_pipeline.py --seconds 30 --label grounding_dino

Stages:
  camera      period between camera frames (/camera/image_raw)
  tracker     camera frame received -> features with the same image stamp published
              (tracker / mask -> features), per frame
  model call  detector latency per foundation-model call (/vs/detector_trace latency_s)
  control     period of the IBVS loop (/ibvs_node/error)
Prints median / p90 per stage and appends one row per stage to --csv.
"""
import argparse
import csv
import json
import os
import statistics
import time

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from std_msgs.msg import Float64MultiArray, String
from vs_interfaces.msg import ObjectFeatures


class Probe(Node):
    def __init__(self):
        super().__init__('vs_pipeline_probe')
        self.img_wall = {}       # image stamp (ns) -> wall time received
        self.cam, self.track, self.model, self.ctrl = [], [], [], []
        self.last_img = self.last_err = None
        self.create_subscription(Image, '/camera/image_raw', self.on_img, qos_profile_sensor_data)
        self.create_subscription(ObjectFeatures, '/vs/features', self.on_feat, 50)
        self.create_subscription(String, '/vs/detector_trace', self.on_trace, 20)
        self.create_subscription(Float64MultiArray, '/ibvs_node/error', self.on_err, 50)
        self.start = time.monotonic()

    @staticmethod
    def key(stamp):
        return stamp.sec * 10**9 + stamp.nanosec

    def on_img(self, m):
        now = time.monotonic()
        if self.last_img is not None:
            self.cam.append(now - self.last_img)
        self.last_img = now
        self.img_wall[self.key(m.header.stamp)] = now
        if len(self.img_wall) > 200:
            for k in sorted(self.img_wall)[:100]:
                del self.img_wall[k]

    def on_feat(self, m):
        t0 = self.img_wall.get(self.key(m.header.stamp))
        if t0 is not None and m.source == 'tracker':
            self.track.append(time.monotonic() - t0)

    def on_trace(self, m):
        try:
            t = json.loads(m.data)
        except ValueError:
            return
        # Traces latched from before the probe started are not part of this measurement
        started = time.time() - (time.monotonic() - self.start)
        if t.get('time', 0) >= started and not t.get('error'):
            self.model.append(float(t.get('latency_s', 0)))

    def on_err(self, _m):
        now = time.monotonic()
        if self.last_err is not None:
            self.ctrl.append(now - self.last_err)
        self.last_err = now


def stats(values):
    if not values:
        return None, None, 0
    v = sorted(values)
    return statistics.median(v), v[int(0.9 * (len(v) - 1))], len(v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seconds', type=float, default=30.0)
    ap.add_argument('--label', default='')
    ap.add_argument('--csv', default='/root/vs_data/eval/pipeline_timing.csv')
    args = ap.parse_args()
    rclpy.init()
    probe = Probe()
    end = time.monotonic() + args.seconds
    while time.monotonic() < end:
        rclpy.spin_once(probe, timeout_sec=0.05)
    rows = []
    for stage, values in (('camera period', probe.cam), ('tracker per frame', probe.track),
                          ('model call', probe.model), ('control period', probe.ctrl)):
        med, p90, n = stats(values)
        rows.append({'label': args.label, 'stage': stage, 'n': n,
                     'median_ms': '' if med is None else round(med * 1000, 1),
                     'p90_ms': '' if p90 is None else round(p90 * 1000, 1)})
        print(f'{stage:18s} n={n:5d} median={rows[-1]["median_ms"]} ms '
              f'p90={rows[-1]["p90_ms"]} ms')
    new = not os.path.exists(args.csv)
    with open(args.csv, 'a', newline='') as fh:
        w = csv.DictWriter(fh, ['label', 'stage', 'n', 'median_ms', 'p90_ms'])
        if new:
            w.writeheader()
        w.writerows(rows)
    rclpy.shutdown()


if __name__ == '__main__':
    main()
