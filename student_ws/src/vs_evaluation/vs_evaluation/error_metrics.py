"""Error metrics that do not depend on the controller's stop criterion.

    $VS_PYTHON -m vs_evaluation.error_metrics --campaign /root/vs_data/eval/final

Success (run_eval's `success` column, the notebook, the demo app) is defined here once, as in
ViT-VS (IROS 2025) and DMLVS: the run converged and removed more than 90 % of its start error,
in position and in rotation; the rotation with the target's symmetry and only where the start is
turned.

A converged run stops where the controller does: once the feature error stays below
converged_threshold (0.01) for converged_hold_time, about 4-5 mm of position error at the
default gain. The metrics below look past that stop rule.

These metrics come from the ground-truth position error over time (runs/<target>_S<n>.csv):
  t_<N>mm     first time the error falls below N mm (10, 5, 2), nan if never
  min_err_mm  smallest error reached during the run
  iae_mm_s    integral of the error over the first HORIZON seconds (mm*s). After a converged run
              the arm stands still, so its last error is held until HORIZON; this way a fast run
              is not rewarded just for ending early
Lost-target tests and runs without a reference or detection are left out.

Writes error_metrics.csv (one row per run) and error_metrics_summary.csv (one row per block and
target) into the campaign folder.
"""
import argparse
import math
from pathlib import Path

import numpy as np

THRESHOLDS_MM = (10, 5, 2)
HORIZON = 15.0  # s, longer than every converged run of the main configuration
SKIP_OUTCOMES = ('no reference', 'not detected', 'lost test')
# Success criterion (ViT-VS, DMLVS): share of the start error a run has to remove
REDUCTION = 0.9
# Below this start rotation there is nothing to reduce (S1 is a pure translation)
MIN_START_ROT = math.radians(2.0)
# Seen from above: 'round' has no yaw, 'pi' looks the same after half a turn (run_eval.TARGETS
# and extra_objects.EXTRA_TARGETS; test_error_metrics checks that both agree with this)
SYMMETRY = {'blue_box': 'pi'}


def _rotvec_to_matrix(r):
    theta = float(np.linalg.norm(r))
    if theta < 1e-12:
        return np.eye(3)
    k = np.asarray(r) / theta
    kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(theta) * kx + (1 - math.cos(theta)) * kx @ kx


def _angle(R):
    return math.acos(max(-1.0, min(1.0, (np.trace(R) - 1.0) / 2.0)))


def symmetric_rot_err(rx, ry, rz, symmetry):
    """Rotation error (rad) that ignores what the target's symmetry makes invisible.

    (rx, ry, rz) is the rotation vector of R_d^T R_c in the desired camera frame (lab ground
    truth). Exact angles: the earlier small-tilt version overstated the error at large yaw.
    """
    if any(math.isnan(v) for v in (rx, ry, rz)):
        return math.nan
    R = _rotvec_to_matrix((rx, ry, rz))
    if symmetry == 'round':  # yaw invisible: angle between the optical axes only
        return math.acos(max(-1.0, min(1.0, R[2, 2])))
    if symmetry == 'pi':  # the box looks the same after half a turn about the optical axis
        return min(_angle(R), _angle(np.diag([-1.0, -1.0, 1.0]) @ R))
    return _angle(R)


def error_reduced(start, end, reduction=REDUCTION):
    """(position [m], rotation [rad]) at start and end: both reduced by more than `reduction`;
    the rotation only where the start is turned by at least MIN_START_ROT."""
    (t0, r0), (t1, r1) = start, end
    rot_ok = not r0 >= MIN_START_ROT or r1 < (1 - reduction) * r0
    return bool(t1 < (1 - reduction) * t0 and rot_ok)


def series_success(series, converged, target, reduction=REDUCTION):
    """Success of one run from its time series (runs/<...>.csv as a DataFrame)."""
    s = series.dropna(subset=['gt_et', 'gt_rx', 'gt_ry', 'gt_rz'])
    if not converged or len(s) < 2:
        return False
    symmetry = SYMMETRY.get(target, 'round')
    first, last = s.iloc[0], s.iloc[-1]
    return error_reduced(
        (first.gt_et, symmetric_rot_err(first.gt_rx, first.gt_ry, first.gt_rz, symmetry)),
        (last.gt_et, symmetric_rot_err(last.gt_rx, last.gt_ry, last.gt_rz, symmetry)), reduction)


def first_below(t, err, threshold):
    """First time err < threshold, nan if never."""
    idx = np.flatnonzero(err < threshold)
    return float(t[idx[0]]) if len(idx) else np.nan


def iae(t, err, horizon, hold_last):
    """Integral of err over [t0, t0 + horizon]. hold_last: extend the last value to the horizon
    (the arm stands after a converged run), else integrate only the recorded part."""
    t = np.asarray(t, dtype=float) - t[0]
    err = np.asarray(err, dtype=float)
    if t[-1] > horizon:  # cut exactly at the horizon, the value there interpolated
        end = np.interp(horizon, t, err)
        keep = t < horizon
        t, err = np.append(t[keep], horizon), np.append(err[keep], end)
    elif hold_last and t[-1] < horizon:
        t, err = np.append(t, horizon), np.append(err, err[-1])
    return float(np.sum(np.diff(t) * (err[1:] + err[:-1]) / 2))


def series_metrics(series, converged):
    """Metrics of one run from its time series (columns t, gt_et in m)."""
    s = series[['t', 'gt_et']].dropna()
    if len(s) < 2:
        return {}
    t, err_mm = s['t'].to_numpy(), 1000 * s['gt_et'].to_numpy()
    out = {f't_{n}mm': first_below(t - t[0], err_mm, n) for n in THRESHOLDS_MM}
    out['min_err_mm'] = float(err_mm.min())
    out['iae_mm_s'] = iae(t, err_mm, HORIZON, hold_last=bool(converged))
    return out


def run_tag(r):
    """File name stem of a summary row: run_eval tags runs with a harder prompt by it."""
    level = r.get('level', 'attribute')
    if level == 'attribute' or not isinstance(level, str):
        return r['target']
    return f"{r['target']}_{str(r['prompt']).replace(' ', '-')}"


def collect(campaign):
    import pandas as pd  # here, not at the top: run_eval imports this module without pandas
    rows = []
    for block_dir in sorted(p for p in Path(campaign).iterdir() if p.is_dir()):
        summary_path = block_dir / 'summary.csv'
        if not summary_path.exists():
            continue
        for _, r in pd.read_csv(summary_path).iterrows():
            if r['outcome'] in SKIP_OUTCOMES:
                continue
            run_csv = block_dir / 'runs' / f'{run_tag(r)}_S{r["start"]}.csv'
            if not run_csv.exists():
                continue
            series = pd.read_csv(run_csv)
            m = series_metrics(series, r['converged'] == 1)
            if m:
                ok = series_success(series, r['converged'] == 1, r['target'])
                rows.append({'block': block_dir.name, 'target': r['target'], 'start': r['start'],
                             'outcome': r['outcome'], 'success': int(ok),
                             'final_err_mm': 1000 * r['final_pos_err_m'], **m})
    return pd.DataFrame(rows)


def summarise(df):
    agg = {'runs': ('start', 'size'), 'success': ('success', 'mean'),
           'final_err_mm_median': ('final_err_mm', 'median'),
           'min_err_mm_median': ('min_err_mm', 'median'),
           'iae_mm_s_median': ('iae_mm_s', 'median')}
    for n in THRESHOLDS_MM:
        # Share of runs that got below n mm at all, and the median time for those that did
        agg[f'reached_{n}mm'] = (f't_{n}mm', lambda x: x.notna().mean())
        agg[f't_{n}mm_median'] = (f't_{n}mm', 'median')
    return df.groupby(['block', 'target']).agg(**agg).reset_index()


def main():
    import pandas as pd
    ap = argparse.ArgumentParser()
    ap.add_argument('--campaign', required=True, help='campaign folder, e.g. data/eval/final')
    args = ap.parse_args()
    out = Path(args.campaign)
    df = collect(out)
    if df.empty:
        raise SystemExit(f'no runs with time series in {out}')
    df.to_csv(out / 'error_metrics.csv', index=False)
    summary = summarise(df)
    summary.to_csv(out / 'error_metrics_summary.csv', index=False)
    with pd.option_context('display.width', 200, 'display.precision', 2,
                           'display.max_rows', 200):
        print(summary.to_string(index=False))
    print(f'written to {out}/error_metrics*.csv')


if __name__ == '__main__':
    main()
