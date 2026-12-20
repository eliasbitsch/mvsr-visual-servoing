"""Metrics and plots of one run_eval output folder: what the assignment asks the evaluation to output.

    ros2 run vs_evaluation plot_eval data/eval/<folder>      (start.sh calls it after run_eval)

Prints success rate, final position / orientation / feature error and convergence time over all
valid runs, and writes per run into <folder>/plots/ the control error and the commanded camera
velocity over time, the camera trajectory in Cartesian space and the feature trajectory in the
image plane.
"""
import argparse
import csv
import math
from pathlib import Path

import matplotlib

matplotlib.use('Agg')  # no display in the container
import matplotlib.pyplot as plt  # noqa: E402  (backend first)

IMAGE_W, IMAGE_H = 640, 480  # wrist camera of the lab simulation


def read_csv(path):
    with open(path, newline='') as fh:
        return list(csv.DictReader(fh))


def num(row, key):
    """Float of a CSV cell, NaN when empty or missing."""
    try:
        return float(row.get(key, ''))
    except ValueError:
        return math.nan


def mean(values):
    vals = [v for v in values if not math.isnan(v)]
    return sum(vals) / len(vals) if vals else math.nan


def summarize(rows):
    """Metrics over the valid runs of a summary.csv."""
    valid = [r for r in rows if r.get('valid', '1') != '0']
    ok = [r for r in valid if r.get('success') == '1']
    return {
        'runs': len(valid),
        'success_rate': len(ok) / len(valid) if valid else math.nan,
        'pos_err_mm': mean([num(r, 'final_pos_err_m') * 1000 for r in valid]),
        'rot_err_deg': mean([num(r, 'final_rot_err_deg') for r in valid]),
        'feature_err': mean([num(r, 'final_feature_err') for r in valid]),
        'conv_time_s': mean([num(r, 'conv_time_s') for r in ok]),
    }


def plot_run(series_csv, out_png):
    rows = read_csv(series_csv)
    if not rows:
        return False
    col = {k: [num(r, k) for r in rows] for k in rows[0]}
    t = col['t']
    fig = plt.figure(figsize=(13, 9))
    fig.suptitle(series_csv.stem)

    ax = fig.add_subplot(2, 2, 1)
    for k in ('e_x', 'e_y', 'e_area', 'e_angle'):
        ax.plot(t, col[k], label=k)
    ax.set(title='image feature error', xlabel='t [s]', ylabel='normalised error')
    ax.legend()
    ax.grid(alpha=0.3)

    ax = fig.add_subplot(2, 2, 2)
    for k in ('v_x', 'v_y', 'v_z'):
        ax.plot(t, col[k], label=f'{k} [m/s]')
    for k in ('w_x', 'w_y', 'w_z'):
        ax.plot(t, col[k], '--', label=f'{k} [rad/s]')
    ax.set(title='commanded camera velocity', xlabel='t [s]')
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = fig.add_subplot(2, 2, 3, projection='3d')
    ax.plot(col['cam_x'], col['cam_y'], col['cam_z'])
    ax.scatter(col['cam_x'][0], col['cam_y'][0], col['cam_z'][0], c='tab:green', label='start')
    ax.scatter(col['cam_x'][-1], col['cam_y'][-1], col['cam_z'][-1], c='tab:red', label='end')
    ax.set(title='camera trajectory', xlabel='x [m]', ylabel='y [m]', zlabel='z [m]')
    ax.legend()

    ax = fig.add_subplot(2, 2, 4)
    ax.plot(col['u'], col['v'])
    ax.scatter(col['u'][0], col['v'][0], c='tab:green', label='start')
    ax.scatter(col['u'][-1], col['v'][-1], c='tab:red', label='end')
    ax.set(title='feature centroid in the image', xlabel='u [px]', ylabel='v [px]',
           xlim=(0, IMAGE_W), ylim=(IMAGE_H, 0))  # image coordinates: v points down
    ax.legend()
    ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_png, dpi=90)
    plt.close(fig)
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('folder', type=Path, help='output folder of run_eval')
    folder = ap.parse_args().folder
    m = summarize(read_csv(folder / 'summary.csv'))
    print(f'valid runs:              {m["runs"]}')
    print(f'success rate:            {m["success_rate"]:.0%}')
    print(f'final position error:    {m["pos_err_mm"]:.1f} mm (mean)')
    print(f'final orientation error: {m["rot_err_deg"]:.2f} deg (mean)')
    print(f'final feature error:     {m["feature_err"]:.4f} (mean, normalised)')
    print(f'convergence time:        {m["conv_time_s"]:.1f} s (mean of the successful runs)')
    plots = folder / 'plots'
    plots.mkdir(exist_ok=True)
    n = sum(plot_run(p, plots / f'{p.stem}.png') for p in sorted((folder / 'runs').glob('*.csv')))
    print(f'plots:                   {n} in {plots}')


if __name__ == '__main__':
    main()
