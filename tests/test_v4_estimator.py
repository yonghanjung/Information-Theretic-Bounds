import numpy as np
import pytest

from fbound.estimators.v4 import (
    DIVERGENCES,
    UndefinedFit,
    conjugate,
    cross_fit_endpoints,
    cross_fit_endpoints_many,
    debiased_loss,
    intersection,
    make_default_dual_solver,
    marginal_endpoints,
    radius,
    radius_derivative,
)


def test_five_radii_and_exact_propensity_one():
    expected = {
        "KL": np.log(4.0),
        "JS": 0.3803956658485779,
        "Hellinger": 0.5,
        "TV": 0.75,
        "Chi2": 1.5,
    }
    assert set(DIVERGENCES) == set(expected)
    for name, value in expected.items():
        np.testing.assert_allclose(radius(name, [0.25, 1.0]), [value, 0.0], atol=0.0)
        numerical = (radius(name, 0.25 + 1e-6) - radius(name, 0.25 - 1e-6)) / 2e-6
        np.testing.assert_allclose(radius_derivative(name, 0.25), numerical, rtol=1e-8)
    with pytest.raises(ValueError, match="propensity"):
        radius("KL", 0.0)


def test_open_and_closed_conjugate_edges():
    caps = {"KL": 0.0, "JS": 0.5 * np.log(2), "Hellinger": 0.5, "Chi2": 0.5, "TV": 0.5}
    for name, cap in caps.items():
        below, above = np.nextafter(cap, -np.inf), np.nextafter(cap, np.inf)
        actual = conjugate(name, [below, cap, above])
        assert np.isfinite(actual[0])
        assert actual[1] == {"Chi2": 1.0, "TV": 0.5}.get(name, np.inf)
        assert actual[2] == np.inf


def test_debiased_loss_matches_observed_and_counterfactual_arm_terms():
    phi = np.array([1.0, -1.0, 0.4, 0.7])
    a = np.array([0, 1, 1, 0])
    e1 = np.array([0.19, 0.24, 0.71, 0.85])
    scale = np.array([[0.7, 1.2], [1.4, 0.8], [1.1, 1.9], [0.5, 1.3]])
    offset = np.full_like(scale, 2.0)
    e = np.column_stack((1 - e1, e1))
    rows = np.arange(a.size)
    for name in DIVERGENCES:
        scale_a, offset_a = scale[rows, a], offset[rows, a]
        observed = scale_a * (
            radius(name, e[rows, a]) + conjugate(name, (phi - offset_a) / scale_a)
        ) + offset_a
        correction = scale * e * radius_derivative(name, e) * (np.eye(2)[a] - e)
        actual = debiased_loss(name, phi, a, e1, scale, offset)
        np.testing.assert_allclose(actual, observed + correction.sum(axis=1), atol=2e-15)
        np.testing.assert_allclose(
            actual, debiased_loss(name, phi, 1 - a, 1 - e1, scale[:, ::-1], offset[:, ::-1])
        )


def test_def6_fold_complements_and_equal_weight_sign_reversal():
    seed, n = 11, 9
    y = np.array([0.0, 1.0, 0.3, 0.0, 0.1, 0.8, 0.9, 0.0, 0.7])
    x = np.arange(n)[:, None]
    fold0, fold1 = np.array_split(np.random.default_rng(seed).permutation(n), 2)
    a = np.zeros(n, dtype=int)
    a[fold0[:2]] = 1
    a[fold1[:3]] = 1
    propensity_calls, dual_calls = [], []
    scale = [1.0, 2.0]

    def fit_propensity(x_train, a_train):
        propensity_calls.append(set(x_train[:, 0]))
        return lambda rows: np.full(len(rows), a_train.mean())

    def fit_dual(x_fold, a_fold, phi_fold, e1, name):
        dual_calls.append((set(x_fold[:, 0]), phi_fold.copy(), e1.copy()))
        # Minimize over a singleton parameter space to isolate fold wiring.
        return lambda rows: (np.tile(scale, (len(rows), 1)), np.full((len(rows), 2), 3.0))

    def fit_regression(x_fold, a_fold, z):
        means = np.array([z[a_fold == arm].mean() for arm in (0, 1)])
        return lambda rows, arms: means[arms]

    result = cross_fit_endpoints(
        y, a, x, query_a=1, query_x=[-1], fit_propensity=fit_propensity,
        fit_dual=fit_dual, fit_pseudo_outcome=fit_regression,
        divergences="KL", n_folds=2, seed=seed,
    )
    assert propensity_calls == [set(fold1), set(fold0)]
    expected = []
    for index, (held, train) in enumerate(((fold0, fold1), (fold1, fold0))):
        p = a[train].mean()
        endpoints = []
        for side, sign in enumerate((-1, 1)):
            held_rows, scores, fitted_p = dual_calls[2 * index + side]
            assert held_rows == set(held)
            np.testing.assert_array_equal(scores, sign * y[held])
            np.testing.assert_array_equal(fitted_p, np.full(held.size, p))
            m = (-1.0 - np.log((3.0 - scores[a[held] == 1]) / 2.0)).mean()
            endpoints.append(sign * (2.0 * (-np.log(p) + m) + 3.0))
        expected.append(endpoints)
    np.testing.assert_allclose(result[0], np.mean(expected, axis=0))


def test_marginal_unequal_arm_sizes_kl_analytic_oracle():
    y = np.array([0.0, 2.0, 0.0, 2.0, 1.0, 5.0])
    a = np.array([0, 0, 0, 0, 1, 1])

    def fit_marginal_dual(a_rows, scores, e1, name):
        assert name == "KL"
        assert e1 == pytest.approx(1 / 3)
        e = np.array([1 - e1, e1])
        low = np.array([scores[a_rows == arm].min() for arm in (0, 1)])
        high = np.array([scores[a_rows == arm].max() for arm in (0, 1)])
        distance = high - low
        root = np.sqrt(1 - e**2)
        return distance * e**2 / (2 * root), low + distance * (1 + root) / (2 * root)

    for arm, mid, half in ((0, 1.0, np.sqrt(5) / 3), (1, 3.0, 4 * np.sqrt(2) / 3)):
        actual = marginal_endpoints(
            y, a, query_a=arm, fit_marginal_dual=fit_marginal_dual, divergences=("KL",)
        )
        np.testing.assert_allclose(actual, [[mid - half, mid + half]])
    with pytest.raises(UndefinedFit, match="both arms"):
        marginal_endpoints(y, np.ones(6), query_a=1, fit_marginal_dual=fit_marginal_dual)


def test_def7_joint_signed_calibration_and_population_bootstrap_scales():
    y = np.arange(12, dtype=float)
    a = y.astype(int) % 2
    x = np.column_stack((y, -y))
    raw_fits = []

    def paired_fit(y_rows, a_rows, x_rows):
        np.testing.assert_array_equal(a_rows, y_rows.astype(int) % 2)
        np.testing.assert_array_equal(x_rows, np.column_stack((y_rows, -y_rows)))
        mean = y_rows.mean()
        fit = np.array([[mean + 0.1, mean - 0.1], [2 * mean - 10, 2 * mean + 10]])
        raw_fits.append(fit)
        return fit

    result = intersection(y, a, x, fit_endpoints=paired_fit, n_boot=16, n_gaussian=20000, seed=314)
    assert len(raw_fits) == 17
    assert raw_fits[0][0, 0] > raw_fits[0][0, 1]
    assert result.failure is None and not result.empty
    assert 1.90 < result.critical_value < 2.03  # max of the signed rank-one draws is |N(0,1)|.
    expected_margins = result.critical_value * np.std(raw_fits[1:], axis=0, ddof=0)
    np.testing.assert_allclose(result.margins, expected_margins)
    assert result.lower == pytest.approx(max(raw_fits[0][:, 0] - expected_margins[:, 0]))
    assert result.upper == pytest.approx(min(raw_fits[0][:, 1] + expected_margins[:, 1]))


def test_def7_undefined_nonfinite_zero_scale_and_wrong_shape():
    y = np.arange(4)

    def bad_fit(*args):
        raise UndefinedFit("single-class propensity")

    for fit in (bad_fit, lambda *args: [[np.nan, 0]], lambda *args: [[0.1, 0.3]]):
        result = intersection(y, y % 2, None, fit_endpoints=fit, n_boot=4, seed=6)
        assert (result.lower, result.upper) == (-np.inf, np.inf)
        assert result.failure is not None and result.margins is None
    with pytest.raises(ValueError, match="real"):
        intersection(y, y % 2, None, fit_endpoints=lambda *args: [[1j, 2]])
    with pytest.raises(ValueError, match="shape"):
        intersection(y, y % 2, None, fit_endpoints=lambda *args: [1, 2])
    with pytest.raises(ValueError, match="n_gaussian"):
        intersection(y, y % 2, None, fit_endpoints=bad_fit, n_gaussian=True)
    with pytest.raises(ValueError, match="n_boot"):
        intersection(y, y % 2, None, fit_endpoints=bad_fit, n_boot=np.bool_(True))


def test_full_cross_fit_and_calibration_all_five_divergences():
    rng = np.random.default_rng(212)
    x = rng.normal(size=(80, 2))
    a = rng.binomial(1, 0.5, size=80)
    y = np.tanh(0.2 * a + 0.3 * x[:, 0] + 0.1 * rng.normal(size=80))
    calls = []

    def fit_propensity(x_train, a_train):
        calls.append(len(a_train))
        return lambda rows: np.full(len(rows), a_train.mean())

    def fit_dual(x_fold, a_fold, phi_fold, e1, name):
        candidates = ((0.5, 1.25), (1.0, 1.5), (2.0, 2.0))
        risks = [
            debiased_loss(
                name, phi_fold, a_fold, e1,
                np.full((len(a_fold), 2), lam), np.full((len(a_fold), 2), offset),
            ).mean()
            for lam, offset in candidates
        ]
        lam, offset = candidates[np.argmin(risks)]
        return lambda rows: (np.full((len(rows), 2), lam), np.full((len(rows), 2), offset))

    def fit_regression(x_fold, a_fold, z):
        means = np.array([z[a_fold == arm].mean() for arm in (0, 1)])
        return lambda rows, arms: means[arms]

    def fit_endpoints(y_rows, a_rows, x_rows):
        endpoints = cross_fit_endpoints(
            y_rows, a_rows, x_rows, query_a=1, query_x=[0, 0], fit_propensity=fit_propensity,
            fit_dual=fit_dual, fit_pseudo_outcome=fit_regression, n_folds=2, seed=87,
        )
        assert endpoints.shape == (len(DIVERGENCES), 2) and np.isfinite(endpoints).all()
        return endpoints

    result = intersection(y, a, x, fit_endpoints=fit_endpoints, n_boot=20, n_gaussian=999, seed=13)
    assert calls == [40] * 42  # One propensity fit per fold, shared by both sides and all five generators.
    assert result.failure is None and not result.empty
    assert np.isfinite([result.lower, result.upper, result.critical_value]).all()
    assert result.margins.shape == (len(DIVERGENCES), 2) and (result.margins > 0).all()


def test_default_dual_optimizes_exact_loss_near_analytic_kl_endpoint():
    x = np.empty((40, 0))
    a = np.repeat([0, 1], 20)
    y = np.tile([0.0, 1.0], 20)
    e1 = np.full(len(a), 0.5)
    network = {"hidden_sizes": (8, 8)}
    initial = make_default_dual_solver(network, {"num_epochs": 1, "lr": 0.015}, seed=12)
    learner = make_default_dual_solver(network, {"num_epochs": 20, "lr": 0.015}, seed=12)
    loss1 = debiased_loss("KL", y, a, e1, *initial(x, a, y, e1, "KL")(x)).mean()
    scale, offset = learner(x, a, y, e1, "KL")(x)
    loss20 = debiased_loss("KL", y, a, e1, scale, offset).mean()
    expected = 0.5 * (1 + np.sqrt(0.75))
    assert loss20 < loss1
    assert loss20 == pytest.approx(expected, abs=3e-3)
    repeated = learner(x, a, y, e1, "KL")(x)
    np.testing.assert_array_equal(scale, repeated[0])
    np.testing.assert_array_equal(offset, repeated[1])


def test_multiquery_scores_replay_each_legacy_sign():
    y = np.zeros(4)
    a = np.array([0, 1, 0, 1])
    x = np.arange(4)[:, None]
    query = np.array([[-1.0], [-2.0]])
    calls = []
    propensity = {
        ("TV", -1): [(np.full(4, 0.4), np.array([0.2, 0.4]))],
        ("TV", 1): [(np.full(4, 0.6), np.array([0.25, 0.75]))],
    }

    def fit_dual(x_fold, a_fold, signed_phi, e1, name):
        calls.append(e1.mean())
        return lambda rows: (np.ones((len(rows), 2)), np.full((len(rows), 2), 0.4))

    def fit_regression(x_fold, a_fold, z):
        return lambda rows, arms: np.full(len(rows), z.mean())

    values = cross_fit_endpoints_many(
        y, a, x, query_a=1, query_x=query, divergences="TV",
        splits=[(np.array([], dtype=int), np.arange(4))],
        fold_propensities=propensity, fit_dual=fit_dual, fit_pseudo_outcome=fit_regression,
    )
    assert calls == [0.4, 0.6]
    np.testing.assert_allclose(values[:, 0, :], [[-0.8, 0.75], [-0.6, 0.25]])


def test_default_dual_is_feasible_for_all_five_in_cross_fit():
    x = np.linspace(-1.0, 1.0, 48)[:, None]
    a = np.tile([0, 1], 24)
    y = 0.2 * a + 0.3 * x[:, 0]
    learner = make_default_dual_solver(
        {"hidden_sizes": (8, 8)}, {"num_epochs": 3, "lr": 0.01}, seed=41,
    )

    def fit_propensity(x_train, a_train):
        return lambda rows: np.full(len(rows), a_train.mean())

    def fit_regression(x_fold, a_fold, z):
        assert np.isfinite(z).all()
        means = np.array([z[a_fold == arm].mean() for arm in (0, 1)])
        return lambda rows, arms: means[arms]

    values = cross_fit_endpoints_many(
        y, a, x, query_a=1, query_x=x[[8, 24, 40]], fit_propensity=fit_propensity,
        fit_dual=learner, fit_pseudo_outcome=fit_regression, seed=71,
    )
    assert values.shape == (3, 5, 2)
    assert np.isfinite(values).all()
    assert np.all(values[..., 0] <= values[..., 1])
