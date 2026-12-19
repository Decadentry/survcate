import numpy as np
import pytest

from survcate import (
    blp,
    calibration_test,
    dr_rmst_scores,
    group_calibration,
    heterogeneity_signals,
    insample_cate,
    oof_cate,
    rate,
    simulate_cohort,
    true_rmst_diff,
)
from survcate.rmst import aipcw_transform, ipcw_transform, km_curve, q_function, rmst_from_curves
from survcate.scores import make_grid


def _exp_data(n, rate_t, rate_c, seed):
    rng = np.random.default_rng(seed)
    t = rng.exponential(1 / rate_t, n)
    c = rng.exponential(1 / rate_c, n)
    # rounding keeps the time grid small (memory) without biasing the comparison materially
    return np.round(np.minimum(t, c), 2) + 0.005, (t <= c).astype(int), t


def test_km_matches_no_censoring_ecdf():
    t = np.array([1.0, 2.0, 2.0, 3.0, 5.0])
    e = np.ones(5, int)
    grid = np.array([0.5, 1.0, 2.0, 4.0, 5.0])
    np.testing.assert_allclose(km_curve(t, e, grid), [1.0, 0.8, 0.4, 0.2, 0.0])


def test_rmst_of_exponential():
    tau, lam = 3.0, 0.5
    grid = np.linspace(0.001, tau, 6000)
    s = np.exp(-lam * grid)[None, :]
    expected = (1 - np.exp(-lam * tau)) / lam
    assert abs(rmst_from_curves(s, grid, tau)[0] - expected) < 2e-3


def test_rmst_requires_tau_last():
    with pytest.raises(ValueError):
        rmst_from_curves(np.ones((1, 3)), np.array([1.0, 2.0, 3.0]), 4.0)


def test_q_function_bounds():
    grid = np.linspace(0.1, 2.0, 20)
    s = np.exp(-grid)[None, :]
    q = q_function(s, grid, 2.0)
    assert np.all(q >= grid - 1e-9) and np.all(q <= 2.0 + 1e-9)


def test_aipcw_without_censoring_is_identity():
    t = np.array([0.5, 1.5, 2.5, 4.0])
    e = np.array([1, 1, 1, 0])
    tau = 3.0
    grid = make_grid(t, tau)
    s = np.tile(np.exp(-0.3 * grid), (4, 1))
    g = np.ones_like(s)
    ys = aipcw_transform(t, e, s, g, grid, tau)
    np.testing.assert_allclose(ys, np.minimum(t, tau))


@pytest.mark.parametrize("which", ["aipcw", "ipcw"])
def test_transforms_unbiased_with_true_nuisances(which):
    rate_t, rate_c, tau = 0.4, 0.3, 2.0
    time, event, _ = _exp_data(20000, rate_t, rate_c, 1)
    grid = make_grid(time, tau)
    n = len(time)
    s = np.tile(np.exp(-rate_t * grid), (n, 1))
    g = np.tile(np.exp(-rate_c * grid), (n, 1))
    if which == "aipcw":
        ys = aipcw_transform(time, event, s, g, grid, tau)
    else:
        ys = ipcw_transform(time, event, g, grid, tau)
    truth = (1 - np.exp(-rate_t * tau)) / rate_t
    assert abs(ys.mean() - truth) < 0.03


def test_aipcw_robust_to_wrong_censoring_model():
    rate_t, rate_c, tau = 0.4, 0.3, 2.0
    time, event, _ = _exp_data(20000, rate_t, rate_c, 2)
    grid = make_grid(time, tau)
    n = len(time)
    s = np.tile(np.exp(-rate_t * grid), (n, 1))
    g_wrong = np.tile(np.exp(-0.05 * grid), (n, 1))
    truth = (1 - np.exp(-rate_t * tau)) / rate_t
    assert abs(aipcw_transform(time, event, s, g_wrong, grid, tau).mean() - truth) < 0.03
    assert abs(ipcw_transform(time, event, g_wrong, grid, tau).mean() - truth) > 0.05


def test_simulation_design_and_truth():
    c = simulate_cohort(scenario="hte_null_ate", seed=3)
    assert c.x.shape == (2466, 20)
    assert 0.25 < c.w.mean() < 0.40
    assert 120 < c.event.sum() < 260
    assert abs(c.theta.mean()) < 0.5
    assert c.theta.min() < 0 < c.theta.max()
    assert np.all(simulate_cohort(scenario="no_effect", seed=1).theta == 0)
    th = true_rmst_diff(c.x[:5], "homogeneous", 60.0)
    assert np.all(th > 0)
    with pytest.raises(ValueError):
        simulate_cohort(scenario="nope")


@pytest.fixture(scope="module")
def sim_scores():
    c = simulate_cohort(n=1200, scenario="homogeneous", seed=5)
    d = dr_rmst_scores(c.x, c.w, c.time, c.event, 60.0, n_folds=3, seed=5)
    return c, d


def test_dr_scores_ate_reasonable(sim_scores):
    c, d = sim_scores
    lo, hi = d.ate_ci()
    assert lo < hi
    assert abs(d.ate - c.theta.mean()) < 4 * d.ate_se
    assert np.all((d.ehat >= 0.025) & (d.ehat <= 0.975))
    assert np.all(d.mu1 <= 60.0 + 1e-6) and np.all(d.mu0 > 0)


def test_dr_scores_input_validation():
    x = np.zeros((5, 2))
    with pytest.raises(ValueError):
        dr_rmst_scores(x, np.array([0, 1, 2, 0, 1]), np.ones(5), np.ones(5, int), 0.5)
    with pytest.raises(ValueError):
        dr_rmst_scores(x, np.array([0, 1, 1, 0, 1]), np.ones(5), np.ones(5, int), 10.0)
    with pytest.raises(ValueError):
        dr_rmst_scores(x, np.array([0, 1]), np.ones(5), np.ones(5, int), 0.5)


def test_rsf_and_ipcw_options_run():
    c = simulate_cohort(n=500, scenario="no_effect", seed=7)
    d = dr_rmst_scores(c.x, c.w, c.time, c.event, 60.0, n_folds=2, surv_kind="rsf",
                       transform="ipcw", seed=7)
    assert np.isfinite(d.gamma).all()


def test_oof_cate_and_insample(sim_scores):
    c, d = sim_scores
    oof = oof_cate(c.x, d.gamma, "linear", n_folds=3, n_repeats=2, seed=1)
    ins = insample_cate(c.x, d.gamma, "rf", seed=1)
    assert oof.shape == ins.shape == d.gamma.shape
    # in-sample predictions track the noisy scores more closely than honest ones
    assert np.corrcoef(ins, d.gamma)[0, 1] > np.corrcoef(oof, d.gamma)[0, 1]


def test_group_calibration_shape():
    rng = np.random.default_rng(0)
    th = rng.normal(size=400)
    g = th + rng.normal(size=400)
    cal = group_calibration(th, g, 4)
    assert list(cal.group) == ["Q1", "Q2", "Q3", "Q4"]
    assert cal.n.sum() == 400
    assert cal.estimate.iloc[-1] > cal.estimate.iloc[0]


def test_rate_detects_true_and_null():
    rng = np.random.default_rng(1)
    th = rng.normal(size=3000)
    g = th + rng.normal(scale=2, size=3000)
    assert rate(th, g, "AUTOC", n_boot=100)["lo"] > 0
    assert rate(th, g, "QINI", n_boot=100)["estimate"] > 0
    noise = rng.normal(size=3000)
    r0 = rate(noise, g, "AUTOC", n_boot=100)
    assert r0["lo"] < 0 < r0["hi"]
    with pytest.raises(ValueError):
        rate(th, g, "XYZ", n_boot=2)


def test_blp_recovers_slope():
    rng = np.random.default_rng(2)
    x = rng.normal(size=(5000, 2))
    g = 1.0 + 2.0 * x[:, 0] + rng.normal(size=5000)
    out = blp(g, x, ["a", "b"])
    assert abs(out.estimate.iloc[1] - 2.0) < 0.1
    assert out.p.iloc[2] > 0.001


def test_calibration_test_and_signals():
    rng = np.random.default_rng(3)
    x = rng.normal(size=(2000, 3))
    th = x[:, 0]
    g = th + rng.normal(size=2000)
    ct = calibration_test(th, g)
    assert abs(ct["diff_coef"] - 1) < 0.15 and ct["p_diff"] < 0.001
    sig = heterogeneity_signals(th, g, x, n_boot=50)
    assert sig["rate_sig"] and sig["calib_diff_sig"] and sig["q4_minus_q1"] > 0


def test_cli_simulate_and_analyze(tmp_path, capsys):
    from survcate.cli import main

    out = tmp_path / "c.csv"
    assert main(["simulate", "--n", "600", "--scenario", "homogeneous", "--out", str(out)]) == 0
    capsys.readouterr()
    rc = main(["analyze", str(out), "--time", "time", "--event", "event", "--treat", "treat",
               "--tau", "60", "--folds", "3", "--repeats", "1", "--learner", "linear",
               "--n-boot", "20"])
    assert rc == 0
    import json

    res = json.loads(capsys.readouterr().out)
    assert len(res["quartiles"]) == 4 and "research" in res["note"]


def test_cli_errors(tmp_path, capsys):
    from survcate.cli import main

    assert main(["analyze", str(tmp_path / "missing.csv"), "--time", "t", "--event", "e",
                 "--treat", "w", "--tau", "1"]) == 2
    f = tmp_path / "d.csv"
    f.write_text("t,e,w,x\n1,1,0,a\n2,0,1,b\n")
    assert main(["analyze", str(f), "--time", "t", "--event", "e", "--treat", "zz",
                 "--tau", "1"]) == 2
    assert main(["analyze", str(f), "--time", "t", "--event", "e", "--treat", "w",
                 "--tau", "1"]) == 2
    with pytest.raises(SystemExit):
        main(["analyze", str(f), "--time", "t", "--event", "e", "--treat", "w", "--tau", "1",
              "--folds", "1"])


def test_gbsg2_loader():
    from survcate.data import load_gbsg2_arrays

    x, w, time, event, names = load_gbsg2_arrays()
    assert x.shape == (686, len(names)) and set(np.unique(w)) == {0, 1}
    assert time.max() < 8 and event.sum() == 299


def test_aipcw_robust_to_wrong_event_model():
    rate_t, rate_c, tau = 0.4, 0.3, 2.0
    time, event, _ = _exp_data(20000, rate_t, rate_c, 4)
    grid = make_grid(time, tau)
    n = len(time)
    s_wrong = np.tile(np.exp(-1.5 * grid), (n, 1))
    g = np.tile(np.exp(-rate_c * grid), (n, 1))
    truth = (1 - np.exp(-rate_t * tau)) / rate_t
    assert abs(aipcw_transform(time, event, s_wrong, g, grid, tau).mean() - truth) < 0.03


def test_event_and_treatment_must_be_binary():
    c = simulate_cohort(n=400, scenario="no_effect", seed=8)
    ev = c.event.copy()
    ev[:3] = 2
    with pytest.raises(ValueError, match="event"):
        dr_rmst_scores(c.x, c.w, c.time, ev, 60.0)
    w = c.w.astype(float)
    w[0] = 0.9
    with pytest.raises(ValueError, match="binary"):
        dr_rmst_scores(c.x, w, c.time, c.event, 60.0)
    with pytest.raises(ValueError, match="arm"):
        dr_rmst_scores(c.x, np.ones(400, int), c.time, c.event, 60.0)


def test_truth_follows_log_lambda():
    a = simulate_cohort(n=300, scenario="homogeneous", seed=1)
    b = simulate_cohort(n=300, scenario="homogeneous", seed=1, log_lambda=-6.5)
    assert b.theta.mean() > 2 * a.theta.mean()
    np.testing.assert_allclose(b.theta, true_rmst_diff(b.x, "homogeneous", 60.0, log_lambda=-6.5))


def test_toc_ties_and_constant_priorities():
    from survcate.evaluate import toc_curve

    g = np.random.default_rng(5).normal(size=200)
    np.testing.assert_allclose(toc_curve(np.zeros(200), g), 0.0, atol=1e-12)
    assert rate(np.zeros(200), g, "AUTOC", n_boot=5)["estimate"] == pytest.approx(0.0, abs=1e-12)


def test_cli_more_errors(tmp_path, capsys):
    from survcate.cli import main

    empty = tmp_path / "empty.csv"
    empty.write_text("")
    assert main(["analyze", str(empty), "--time", "t", "--event", "e", "--treat", "w",
                 "--tau", "1"]) == 2
    assert main(["simulate", "--out", str(tmp_path / "nodir" / "x.csv")]) == 2
    assert main(["demo", "--tau", "100", "--n-boot", "5"]) == 2
    with pytest.raises(SystemExit):
        main(["analyze", str(empty), "--time", "t", "--event", "e", "--treat", "w", "--tau",
              "1", "--n-boot", "1"])
