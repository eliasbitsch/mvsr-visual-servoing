import math

import numpy as np
import pytest

pd = pytest.importorskip('pandas')  # in the venv ($VS_PYTHON), not in the system python

from vs_evaluation import error_metrics as em  # noqa: E402


def test_first_below():
    t = np.array([0.0, 1.0, 2.0])
    assert em.first_below(t, np.array([12.0, 8.0, 4.0]), 10) == 1.0
    assert np.isnan(em.first_below(t, np.array([12.0, 11.0, 10.5]), 10))


def test_iae_holds_the_last_value_only_for_converged_runs():
    t, err = np.array([0.0, 2.0]), np.array([10.0, 2.0])
    assert np.isclose(em.iae(t, err, horizon=4.0, hold_last=False), 12.0)
    assert np.isclose(em.iae(t, err, horizon=4.0, hold_last=True), 16.0)   # + 2 mm * 2 s
    # Longer runs are cut exactly at the horizon (value there interpolated: 6 mm at t = 4 s)
    t, err = np.array([0.0, 2.0, 6.0]), np.array([10.0, 2.0, 10.0])
    for hold_last in (False, True):
        assert np.isclose(em.iae(t, err, horizon=4.0, hold_last=hold_last), 12.0 + 8.0)


def test_series_metrics_from_a_decay():
    t = np.arange(0, 5.01, 0.05) + 100.0   # wall time does not start at 0
    series = pd.DataFrame({'t': t, 'gt_et': 0.02 * np.exp(-(t - 100.0))})
    m = em.series_metrics(series, converged=True)
    assert np.isclose(m['t_10mm'], np.log(2), atol=0.05)
    assert np.isclose(m['t_2mm'], np.log(10), atol=0.05)
    assert m['min_err_mm'] < 0.2
    assert em.series_metrics(series.iloc[:1], converged=True) == {}


def test_collect_skips_runs_without_servoing(tmp_path):
    block = tmp_path / 'main'
    (block / 'runs').mkdir(parents=True)
    rows = [{'target': 'red_can', 'start': s, 'outcome': o, 'success': int(o == 'converged'),
             'converged': int(o == 'converged'), 'final_pos_err_m': 0.004}
            for s, o in [(1, 'converged'), (2, 'not detected'), (3, 'lost test')]]
    pd.DataFrame(rows).to_csv(block / 'summary.csv', index=False)
    series = pd.DataFrame({'t': [0.0, 1.0, 2.0], 'gt_et': [0.012, 0.006, 0.004],
                           'gt_rx': 0.0, 'gt_ry': 0.0, 'gt_rz': 0.0})
    for s in (1, 3):
        series.to_csv(block / 'runs' / f'red_can_S{s}.csv', index=False)
    df = em.collect(tmp_path)
    assert list(df['start']) == [1]
    # success is recomputed from the series: 12 -> 4 mm removes only 67 % of the start error
    assert list(df['success']) == [0]
    summary = em.summarise(df)
    assert summary.loc[0, 'reached_5mm'] == 1.0 and summary.loc[0, 'reached_2mm'] == 0.0
    assert np.isclose(summary.loc[0, 't_5mm_median'], 2.0)


def test_error_reduced_needs_90_percent_in_position_and_rotation():
    turned = math.radians(20.0)
    assert em.error_reduced((0.10, turned), (0.009, math.radians(1.0)))
    assert not em.error_reduced((0.10, turned), (0.011, math.radians(1.0)))   # 89 % only
    assert not em.error_reduced((0.10, turned), (0.005, math.radians(3.0)))   # rotation 85 %
    # A start without rotation (S1) has no rotation to reduce
    assert em.error_reduced((0.10, math.radians(0.5)), (0.005, math.radians(0.8)))
    assert not em.error_reduced((math.nan, math.nan), (0.001, 0.0))


def test_series_success_ignores_the_yaw_of_round_targets():
    yaw = math.radians(30.0)  # a yaw that stays: invisible on the can, a 30 deg error on the box
    s = pd.DataFrame({'gt_et': [0.10, 0.004], 'gt_rx': [0.3, 0.0], 'gt_ry': [0.0, 0.0],
                      'gt_rz': [yaw, yaw]})
    assert em.series_success(s, True, 'red_can')
    assert not em.series_success(s, True, 'blue_box')
    assert not em.series_success(s, False, 'red_can')


def test_symmetry_matches_the_targets():
    run_eval = pytest.importorskip('vs_evaluation.run_eval')  # needs ROS
    for target, (_, symmetry) in run_eval.ALL_TARGETS.items():
        assert em.SYMMETRY.get(target, 'round') == symmetry, target


def test_no_top_level_pandas_import():
    # run_eval imports error_metrics under the system python, which has no pandas (20.12.: every
    # run_eval start failed with ModuleNotFoundError)
    import ast
    tree = ast.parse(open(em.__file__, encoding='utf-8').read())
    top = [a.name for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))
           for a in n.names]
    assert 'pandas' not in top


def test_run_tag_matches_run_eval_file_names():
    assert em.run_tag(pd.Series({'target': 'red_can', 'level': 'attribute'})) == 'red_can'
    assert em.run_tag(pd.Series({'target': 'red_can'})) == 'red_can'  # older campaigns
    row = pd.Series({'target': 'red_can', 'level': 'description', 'prompt': 'the soda can'})
    assert em.run_tag(row) == 'red_can_the-soda-can'


def test_safe_stop_is_measured_from_the_first_frame_without_target():
    run_eval = pytest.importorskip('vs_evaluation.run_eval')  # needs ROS
    i_valid = run_eval.SERIES_FIELDS.index('feat_valid')

    def row(t, valid):
        r = [math.nan] * len(run_eval.SERIES_FIELDS)
        r[0], r[i_valid] = t, valid
        return r
    rows = [row(2.9, 1), row(3.0, 1), row(4.1, 1), row(4.2, 0), row(4.3, 0)]
    assert run_eval.vanish_time(rows, 3.0) == 4.2   # the model moved 1.2 s after the command
    assert run_eval.vanish_time(rows[:3], 3.0) == 3.0  # never gone: the command time
