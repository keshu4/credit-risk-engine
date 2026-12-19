import numpy as np
from sklearn.isotonic import IsotonicRegression

from credit_risk_engine.calibration import IsotonicCalibrator
from credit_risk_engine.modeling.metrics import ece, ks_statistic, summarize
from credit_risk_engine.modeling.profit import profit_per_1000


def test_perfect_ranking_and_random_scores():
    y = np.array([0] * 90 + [1] * 10)
    perfect = np.linspace(0, 1, 100)
    assert ks_statistic(y, perfect) == 1.0
    assert summarize(y, perfect)["gini"] == 1.0
    rng = np.random.default_rng(0)
    assert abs(summarize(rng.integers(0, 2, 20000), rng.random(20000))["auc"] - 0.5) < 0.02


def test_ece_is_zero_when_probabilities_match_rates():
    rng = np.random.default_rng(0)
    p = rng.uniform(0, 0.3, 200_000)
    y = (rng.random(200_000) < p).astype(int)
    assert ece(y, p) < 0.005
    assert ece(y, np.clip(p * 2, 0, 1)) > 0.05


def test_json_calibrator_matches_sklearn():
    rng = np.random.default_rng(0)
    s = rng.random(5000)
    y = (rng.random(5000) < s**2).astype(int)
    iso = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(s, y)
    ours = IsotonicCalibrator.fit(s, y)
    grid = np.linspace(-0.5, 1.5, 1001)
    np.testing.assert_allclose(ours.predict(grid), iso.predict(grid), atol=1e-12)


def test_profit_curve_counts_only_approved_loans():
    pd_ = np.array([0.05, 0.10, 0.50])
    y = np.array([0, 1, 1])
    amount = np.array([100.0, 100.0, 100.0])
    got = profit_per_1000(pd_, y, amount, np.array([0.07, 0.2, 1.1]), margin=0.1, lgd=0.5)
    np.testing.assert_allclose(got, [10 / 3 * 1000, (10 - 50) / 3 * 1000, (10 - 100) / 3 * 1000])
