"""arXiv v4 arithmetic, fitted endpoint assembly, and intersection calibration.

Learner callbacks and a default feasible numerical conditional dual solver
support repeated cross-fitting and bootstrap refits.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from numbers import Integral

import numpy as np


DIVERGENCES = ("KL", "JS", "Hellinger", "TV", "Chi2")
_LOG2 = np.log(2.0)
_JS_LIMIT = 0.5 * _LOG2


def _finite_array(value, name):
    if np.iscomplexobj(value):
        raise ValueError(f"{name} must be real and finite")
    array = np.asarray(value, dtype=float)
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be real and finite")
    return array


def _propensity(e):
    e = _finite_array(e, "propensity")
    if np.any((e <= 0) | (e > 1)):
        raise ValueError("propensity must lie in (0, 1]")
    return e


def _radius(divergence, e):
    complement = 1.0 - e
    if divergence == "KL":
        return -np.log(e)
    if divergence == "JS":
        return 0.5 * (
            e * np.log(e) - (1.0 + e) * np.log1p(-0.5 * complement)
            + complement * _LOG2
        )
    if divergence == "Hellinger":
        return complement / (1.0 + np.sqrt(e))
    if divergence == "TV":
        return complement
    if divergence == "Chi2":
        return (0.5 * complement) / e
    raise ValueError(f"unknown divergence: {divergence!r}")


def radius(divergence, e):
    """Evaluate B_f on (0, 1], including the zero radius at propensity one."""
    with np.errstate(over="ignore"):
        return np.asarray(_radius(divergence, _propensity(e)))


def _radius_derivative(divergence, e):
    if divergence == "KL":
        return -1.0 / e
    if divergence == "JS":
        return 0.5 * (np.log(e) - np.log1p(e))
    if divergence == "Hellinger":
        return -0.5 / np.sqrt(e)
    if divergence == "TV":
        return np.full_like(e, -1.0)
    if divergence == "Chi2":
        return (-0.5 / e) / e
    raise ValueError(f"unknown divergence: {divergence!r}")


def radius_derivative(divergence, e):
    """Evaluate B'_f on (0, 1] using the left derivative at propensity one."""
    with np.errstate(over="ignore"):
        return np.asarray(_radius_derivative(divergence, _propensity(e)))


def conjugate(divergence, t):
    """Evaluate g* at real finite arguments, taking +inf outside its domain."""
    t = _finite_array(t, "conjugate argument")
    result = np.full(t.shape, np.inf)
    if divergence == "KL":
        inside = t < 0
        result[inside] = -1.0 - np.log(-t[inside])
    elif divergence == "JS":
        # Use log1p near zero and expm1 from the domain edge near the cap.
        near_zero = t <= 0.5 * _JS_LIMIT
        near_edge = (t > 0.5 * _JS_LIMIT) & (t < _JS_LIMIT)
        with np.errstate(over="ignore"):
            result[near_zero] = -0.5 * np.log1p(-np.expm1(2.0 * t[near_zero]))
        result[near_edge] = -0.5 * (
            _LOG2 + np.log(-np.expm1(2.0 * (t[near_edge] - _JS_LIMIT)))
        )
    elif divergence == "Hellinger":
        inside = t < 0.5
        result[inside] = 0.5 * (t[inside] / (0.5 - t[inside]))
    elif divergence == "TV":
        inside = t <= 0.5
        result[inside] = np.maximum(t[inside], -0.5)
    elif divergence == "Chi2":
        inside = t <= 0.5
        x = t[inside]
        result[inside] = x / (0.5 + np.sqrt(0.5) * np.sqrt(0.5 - x))
    else:
        raise ValueError(f"unknown divergence: {divergence!r}")
    return result


def debiased_loss(divergence, y_phi, a, e1, scale, offset):
    """Evaluate the per-observation debiased loss for binary treatment.

    `e1` is the probability of arm 1; columns of `scale` and `offset`
    are the fitted lambda and u in arms 0 and 1, respectively.
    """
    y_phi = _finite_array(y_phi, "transformed outcomes")
    a = _finite_array(a, "treatment")
    e1 = _propensity(e1)
    scale = _finite_array(scale, "scales")
    offset = _finite_array(offset, "offsets")
    if y_phi.ndim != 1 or a.shape != y_phi.shape or e1.shape != y_phi.shape:
        raise ValueError("transformed outcomes, treatment, and propensity must be length-n vectors")
    if scale.shape != (y_phi.size, 2) or offset.shape != scale.shape:
        raise ValueError("scales and offsets must be n-by-2 arrays")
    if np.any((a != 0) & (a != 1)):
        raise ValueError("treatment must be binary")
    if np.any(e1 == 1) or np.any(scale <= 0):
        raise ValueError("loss requires propensities in (0, 1) and positive scales")

    a = a.astype(np.intp)
    rows = np.arange(a.size)
    observed_scale = scale[rows, a]
    observed_offset = offset[rows, a]
    other_scale = scale[rows, 1 - a]
    with np.errstate(over="raise", invalid="raise"):
        z = conjugate(divergence, (y_phi - observed_offset) / observed_scale)
        if divergence == "Chi2":
            # B(e) + (1-e)e B'(e) = 0 and -e^2 B'(e) = 1/2.
            return observed_scale * z + observed_offset + 0.5 * other_scale
        observed_e = np.where(a == 1, e1, 1.0 - e1)
        other_e = np.where(a == 1, 1.0 - e1, e1)
        if divergence == "KL":
            adjusted_radius = -np.log(observed_e) - other_e
            other_correction = other_e
        else:
            adjusted_radius = _radius(divergence, observed_e) + (
                observed_e * _radius_derivative(divergence, observed_e) * other_e
            )
            other_correction = -(other_e * _radius_derivative(divergence, other_e)) * other_e
        return observed_scale * (z + adjusted_radius) + observed_offset + other_scale * other_correction


class UndefinedFit(RuntimeError):
    """The requested estimator is undefined for this sample or query."""


@dataclass(frozen=True)
class IntersectionResult:
    lower: float
    upper: float
    margins: np.ndarray | None
    critical_value: float | None
    failure: str | None = None

    @property
    def empty(self) -> bool:
        return self.lower > self.upper



def _observations(y, a, query_a, phi):
    y = np.asarray(y)
    a = np.asarray(a)
    if y.ndim == 0 or len(y) == 0 or a.shape != (len(y),):
        raise ValueError("outcomes and binary treatment must share a nonempty row axis")
    if not np.all(np.isin(a, (0, 1))) or np.iscomplexobj(a):
        raise ValueError("treatment must contain only 0 and 1")
    if np.ndim(query_a) != 0 or query_a not in (0, 1):
        raise ValueError("query_a must be 0 or 1")
    y_phi = _finite_array(y if phi is None else phi(y), "transformed outcomes")
    if y_phi.shape != a.shape:
        raise ValueError("phi must return one scalar per observation")
    return y_phi, a.astype(np.intp), int(query_a)


def _family(divergences):
    names = (divergences,) if isinstance(divergences, str) else tuple(divergences)
    if not names or len(names) != len(set(names)) or not set(names).issubset(DIVERGENCES):
        raise ValueError(f"divergences must be a nonempty family drawn from {DIVERGENCES}")
    return names


def _fitted(value, shape, name):
    if np.iscomplexobj(value):
        raise ValueError(f"{name} must be real")
    value = np.asarray(value, dtype=float)
    if value.shape != shape:
        raise ValueError(f"{name} must have shape {shape}, got {value.shape}")
    if not np.all(np.isfinite(value)):
        raise UndefinedFit(f"{name} must be finite")
    return value


def _fitted_dual(scale, offset, shape):
    scale = _fitted(scale, shape, "dual scales")
    offset = _fitted(offset, shape, "dual offsets")
    if np.any(scale <= 0):
        raise UndefinedFit("dual scales must be positive")
    return scale, offset


def make_default_dual_solver(dual_net_config=None, fit_config=None, *, seed=0, debiased=True):
    """Return a numerical conditional dual learner with the legacy MLP setup.

    Adam minimizes the exact loss on each feasible minibatch. A shared additive
    offset shift ensures conjugate feasibility and can be absorbed into the
    offset network's final bias. The fitted predictor uses the shift evaluated
    on the entire fitting fold. Finite outputs do not certify a global optimum.
    Pass the legacy network and optimizer dictionaries to match their shared
    settings. Set debiased=False for the uncorrected-risk experiment.
    """
    import torch
    from ..utils.models import TorchMLP
    from ..utils.utils import choose_batch_size

    net = dict(dual_net_config or {})
    fit = dict(fit_config or {})
    device = torch.device(net.get("device", "cpu"))
    hidden_sizes = tuple(net.get("hidden_sizes", (32, 32)))
    activation = net.get("activation", "relu")
    dropout = float(net.get("dropout", 0.0))
    h_clip = float(net.get("h_clip", 20.0))
    lambda_min = float(net.get("lambda_min", 1e-6))
    epochs = int(fit.get("num_epochs", 100))
    batch_size = fit.get("batch_size")
    batch_size = 0 if batch_size in (None, "auto") else int(batch_size)
    lr = float(fit.get("lr", 5e-4))
    decay = float(fit.get("weight_decay", 0.0))
    clip_grad = fit.get("max_grad_norm")
    patience = int(fit.get("early_stop_patience", 0))
    val_fraction = float(fit.get("early_stop_fraction", 0.2))
    min_delta = float(fit.get("early_stop_min_delta", 0.0))
    if epochs < 1 or not (0 < lr < np.inf) or not (0 < h_clip < np.inf):
        raise ValueError("num_epochs, lr and h_clip must be positive and finite")
    if not (0 < lambda_min < np.inf) or not 0 <= val_fraction < 1:
        raise ValueError("lambda_min must be positive and validation fraction in [0, 1)")

    def solve(x, a, scores, e1, divergence):
        if divergence not in DIVERGENCES:
            raise ValueError(f"unknown divergence: {divergence!r}")
        x = _finite_array(x, "covariates")
        a = np.asarray(a)
        scores = _finite_array(scores, "transformed outcomes")
        e1 = _propensity(e1)
        if (scores.ndim != 1 or a.shape != scores.shape or e1.shape != scores.shape
                or x.ndim != 2 or x.shape[0] != scores.size):
            raise ValueError("incompatible dual fitting arrays")
        if not scores.size or not np.all(np.isin(a, (0, 1))) or np.any(e1 == 1):
            raise UndefinedFit("dual fitting needs observations, binary arms and positive propensities")
        a = a.astype(np.intp)
        n, d = x.shape
        cap = 0.0 if divergence == "KL" else _JS_LIMIT if divergence == "JS" else 0.5
        margin = 1e-6
        p = np.column_stack((1.0 - e1, e1))
        indicators = np.eye(2)[a]
        if not debiased:
            coefficients = indicators * radius(divergence, p)
        elif divergence == "Chi2":
            coefficients = 0.5 * (1.0 - indicators)
        elif divergence == "KL":
            coefficients = p - indicators
            coefficients[np.arange(n), a] += radius(divergence, p[np.arange(n), a])
        else:
            coefficients = p * radius_derivative(divergence, p) * (indicators - p)
            coefficients[np.arange(n), a] += radius(divergence, p[np.arange(n), a])
        coefficients = torch.as_tensor(coefficients, dtype=torch.float64, device=device)
        y_t = torch.as_tensor(scores, dtype=torch.float64, device=device)
        a_t = torch.as_tensor(a, dtype=torch.long, device=device)

        def features(rows):
            rows = torch.as_tensor(rows, dtype=torch.float32, device=device)
            covariates = rows[:, None, :].expand(-1, 2, -1)
            arms = torch.arange(2, dtype=rows.dtype, device=device)
            return torch.cat((arms[None, :, None].expand(len(rows), -1, -1), covariates), dim=2)

        ax = features(x)

        def parameters(inputs):
            scale = h_net(inputs).double().clamp(-h_clip, h_clip).exp().clamp_min(lambda_min)
            offset = u_net(inputs).double()
            return scale, offset

        def selected(scale, offset, arms, y):
            column = arms[:, None]
            scale_a = scale.gather(1, column).squeeze(1)
            offset_a = offset.gather(1, column).squeeze(1)
            # Max over rows is the smallest common shift that keeps every t
            # strictly inside the cap, including singular boundary gradients.
            threshold = y - cap * scale_a
            roundoff = 8 * torch.finfo(scale_a.dtype).eps * (1 + threshold.abs() + offset_a.abs())
            slack = torch.maximum(margin * scale_a, roundoff)
            shift = (threshold + slack - offset_a).max().clamp_min(0)
            return scale_a, offset_a, shift

        def loss(rows):
            rows = torch.as_tensor(rows, dtype=torch.long, device=device)
            scale, offset = parameters(ax[rows])
            y, arms = y_t[rows], a_t[rows]
            scale_a, offset_a, shift = selected(scale, offset, arms, y)
            offset_a = offset_a + shift
            t = (y - offset_a) / scale_a
            if divergence == "KL":
                z = -1 - torch.log(-t)
            elif divergence == "TV":
                z = t.clamp_min(-0.5)
            elif divergence == "Hellinger":
                z = t / (1.0 - 2.0 * t)
            elif divergence == "Chi2":
                z = 2.0 * t / (1.0 + (1.0 - 2.0 * t).sqrt())
            else:
                z = -0.5 * (_LOG2 + (-torch.expm1(2.0 * (t - _JS_LIMIT))).log())
            return (scale_a * z + offset_a + (scale * coefficients[rows]).sum(dim=1)).mean()

        rng = np.random.default_rng(seed)
        use_validation = patience > 0 and val_fraction > 0 and n > 1
        if use_validation:
            order = rng.permutation(n)
            n_validation = min(n - 1, max(1, int(round(n * val_fraction))))
            validation, train = order[:n_validation], order[n_validation:]
        else:
            train = np.arange(n)
        batch_cap = min(choose_batch_size(len(train)), len(train))
        batch = min(batch_size, batch_cap) if batch_size > 0 else batch_cap
        rng_devices = [] if device.type == "cpu" else None
        with torch.random.fork_rng(devices=rng_devices):
            if device.type == "cpu":
                torch.random.default_generator.manual_seed(seed)
            else:
                torch.manual_seed(seed)
            h_net = TorchMLP(d + 1, hidden_sizes, activation, dropout).to(device)
            u_net = TorchMLP(d + 1, hidden_sizes, activation, dropout).to(device)
            params = list(h_net.parameters()) + list(u_net.parameters())
            optimizer = torch.optim.Adam(params, lr=lr, weight_decay=decay)
            with torch.no_grad():
                scale, offset = parameters(ax)
                _, _, shift = selected(scale, offset, a_t, y_t)
                # Start away from a steep open boundary without restricting
                # subsequent optimization or using a penalty objective.
                if shift > 0:
                    u_net.net[-1].bias.add_(shift + 0.1 * (y_t.max() - y_t.min()) + 0.1)
            best = float("inf")
            stale = 0
            for _ in range(epochs):
                order = rng.permutation(train)
                for start in range(0, len(train), batch):
                    objective = loss(order[start:start + batch])
                    optimizer.zero_grad(set_to_none=True)
                    objective.backward()
                    if clip_grad is not None:
                        torch.nn.utils.clip_grad_norm_(params, float(clip_grad))
                    optimizer.step()
                if use_validation:
                    h_net.eval()
                    u_net.eval()
                    with torch.no_grad():
                        value = float(loss(validation))
                    h_net.train()
                    u_net.train()
                    if value + min_delta < best:
                        best, stale = value, 0
                    else:
                        stale += 1
                    if stale >= patience:
                        break
            h_net.eval()
            u_net.eval()
            with torch.no_grad():
                scale, offset = parameters(ax)
                _, _, shift = selected(scale, offset, a_t, y_t)
                fitted_scale = scale.cpu().numpy()
                fitted_offset = (offset + shift).cpu().numpy()
                args = (scores - fitted_offset[np.arange(n), a]) / fitted_scale[np.arange(n), a]
                if not np.isfinite(args).all() or not np.isfinite(conjugate(divergence, args)).all():
                    raise UndefinedFit("default dual optimization did not return a finite feasible fold")

        def predict(rows):
            with torch.no_grad():
                scale, offset = parameters(features(rows))
                return scale.cpu().numpy(), (offset + shift).cpu().numpy()

        return predict

    return solve


def _cross_fit_splits(n, n_folds, seed, splits):
    if splits is None:
        if (isinstance(n_folds, (bool, np.bool_)) or not isinstance(n_folds, Integral)
                or not 1 <= n_folds <= n):
            raise ValueError("n_folds must be an integer between 1 and the sample size")
        folds = np.array_split(np.random.default_rng(seed).permutation(n), n_folds)
        result = []
        for held in folds:
            mask = np.ones(n, dtype=bool)
            mask[held] = False
            result.append((np.flatnonzero(mask), held))
        return result

    expected = np.arange(n)
    result = []
    for train, held in splits:
        train, held = np.asarray(train), np.asarray(held)
        if any(
            rows.ndim != 1 or not np.issubdtype(rows.dtype, np.integer)
            for rows in (train, held)
        ) or not held.size:
            raise ValueError("splits must contain nonempty held-out integer row sets")
        if not np.array_equal(np.sort(np.concatenate((train, held))), expected):
            raise ValueError("each training set must be the complement of its held-out fold")
        result.append((train, held))
    if not result or not np.array_equal(
        np.sort(np.concatenate([held for _, held in result])), expected
    ):
        raise ValueError("held-out folds must partition the data")
    return result


def cross_fit_endpoints(
    y, a, x, *, query_a, query_x, fit_propensity=None, fit_dual=None, fit_pseudo_outcome,
    divergences=DIVERGENCES, phi=None, n_folds=2, seed=0, splits=None,
    fold_propensities=None,
):
    """Return raw [lower, upper] endpoints by divergence at one fixed query.

    See `cross_fit_endpoints_many` for learner contracts and shared fold options.
    """
    query_x = _finite_array(query_x, "query covariates")
    if query_x.ndim != 1:
        raise ValueError("query_x must have shape (p,)")
    return cross_fit_endpoints_many(
        y, a, x, query_a=query_a, query_x=query_x[None, :],
        fit_propensity=fit_propensity, fit_dual=fit_dual,
        fit_pseudo_outcome=fit_pseudo_outcome, divergences=divergences, phi=phi,
        n_folds=n_folds, seed=seed, splits=splits, fold_propensities=fold_propensities,
    )[0]


def cross_fit_endpoints_many(
    y, a, x, *, query_a, query_x, fit_propensity=None, fit_dual=None, fit_pseudo_outcome,
    divergences=DIVERGENCES, phi=None, n_folds=2, seed=0, splits=None,
    fold_propensities=None,
):
    """Score multiple query rows using one set of fits. Return (Q, F, 2) endpoints.

    `fit_propensity(x_train, a_train)` returns a predictor of arm-1
    probabilities. Alternatively, `fold_propensities` supplies one pair of
    held-out and query vectors per fold, or maps (divergence, sign) to such
    pairs when replaying signed legacy scores. Explicit `splits` replace the
    default folds and use (train_indices, held_indices) pairs. One fold uses an
    empty complement, as for a known score.

    `fit_dual(x_fold, a_fold, signed_phi, e1, name)` returns a predictor of two
    (n, 2) arrays (scale, offset) with columns for arms 0 and 1. The default
    uses Adam and feasible MLP predictions. A custom solver is responsible for
    minimizing the fold's empirical debiased loss. Finite predictions alone
    do not certify empirical risk minimization.

    `fit_pseudo_outcome(x_fold, a_fold, z)` returns a predictor accepting
    (query rows, arm labels) and returning a length-Q vector. Supply a fresh
    fit per call and raise UndefinedFit when fitting fails. `phi` is a
    vectorized transformation, or None for scalar outcomes.
    """
    names = _family(divergences)
    y_phi, a, query_a = _observations(y, a, query_a, phi)
    x = _finite_array(x, "covariates")
    query_x = _finite_array(query_x, "query covariates")
    if (
        x.ndim != 2 or x.shape[0] != a.size or query_x.ndim != 2
        or not query_x.shape[0] or query_x.shape[1] != x.shape[1]
    ):
        raise ValueError("x must be n-by-p and query_x must be a nonempty q-by-p array")

    folds = _cross_fit_splits(a.size, n_folds, seed, splits)
    k_folds, n_query = len(folds), len(query_x)
    if (fit_propensity is None) == (fold_propensities is None):
        raise ValueError("provide either fit_propensity or fold_propensities")
    signed_propensities = isinstance(fold_propensities, Mapping)
    if signed_propensities:
        expected = {(name, sign) for name in names for sign in (-1, 1)}
        if set(fold_propensities) != expected:
            raise ValueError("signed propensities must cover every divergence and sign")
        score_sets = fold_propensities.values()
    else:
        score_sets = () if fold_propensities is None else (fold_propensities,)
    if any(len(scores) != k_folds for scores in score_sets):
        raise ValueError("fold_propensities must contain one score pair per split")
    if fit_dual is None:
        fit_dual = make_default_dual_solver(seed=seed)

    def evaluated_scores(pair, n_held):
        hold_e1, query_e1 = pair
        hold_e1 = _fitted(hold_e1, (n_held,), "held-out propensities")
        query_e1 = _fitted(query_e1, (n_query,), "query propensities")
        if np.any((hold_e1 <= 0) | (hold_e1 >= 1)) or np.any((query_e1 <= 0) | (query_e1 >= 1)):
            raise UndefinedFit("fitted probabilities in both arms must be positive")
        return hold_e1, query_e1 if query_a == 1 else 1.0 - query_e1

    fold_endpoints = np.empty((k_folds, n_query, len(names), 2))
    query_actions = np.full(n_query, query_a)
    for k, (train, held) in enumerate(folds):
        x_fold, a_fold = x[held], a[held]
        rows = np.arange(held.size)
        evaluation_x = np.concatenate((x_fold, query_x), axis=0)
        n_rows = held.size + n_query
        if fold_propensities is None:
            predict_propensity = fit_propensity(x[train], a[train])
            e1 = _fitted(predict_propensity(evaluation_x), (n_rows,), "propensity predictions")
            hold_e1, query_e = evaluated_scores((e1[:held.size], e1[held.size:]), held.size)
        elif not signed_propensities:
            hold_e1, query_e = evaluated_scores(fold_propensities[k], held.size)
        for j, name in enumerate(names):
            for side, sign in enumerate((-1, 1)):
                if signed_propensities:
                    hold_e1, query_e = evaluated_scores(fold_propensities[name, sign][k], held.size)
                eta = radius(name, query_e)
                signed_phi = sign * y_phi[held]
                predict_dual = fit_dual(x_fold, a_fold, signed_phi, hold_e1, name)
                scale, offset = _fitted_dual(*predict_dual(evaluation_x), (n_rows, 2))
                try:
                    with np.errstate(over="raise", invalid="raise", divide="raise"):
                        loss = debiased_loss(
                            name, signed_phi, a_fold, hold_e1, scale[:held.size], offset[:held.size]
                        )
                        arguments = (signed_phi - offset[rows, a_fold]) / scale[rows, a_fold]
                        z = conjugate(name, arguments)
                except FloatingPointError as error:
                    raise UndefinedFit("dual fold evaluation overflowed") from error
                if not np.all(np.isfinite(loss)) or not np.all(np.isfinite(z)):
                    raise UndefinedFit("every fold dual loss and pseudo-outcome must be finite")

                predict_m = fit_pseudo_outcome(x_fold, a_fold, z)
                m = _fitted(predict_m(query_x, query_actions), (n_query,), "pseudo-outcome prediction")
                with np.errstate(over="ignore", invalid="ignore"):
                    fold_endpoints[k, :, j, side] = sign * (
                        scale[held.size:, query_a] * (eta + m) + offset[held.size:, query_a]
                    )

    shape = (n_query, len(names), 2)
    return _fitted((fold_endpoints / k_folds).sum(axis=0), shape, "cross-fitted endpoints")


def marginal_endpoints(
    y, a, *, query_a, fit_marginal_dual, divergences=DIVERGENCES, phi=None,
):
    """Return raw [lower, upper] endpoints by divergence with no covariates.

    `fit_marginal_dual(a, signed_phi, e1, name)` minimizes the marginal
    empirical dual risk at sample arm-1 proportion `e1`. It returns a
    pair of length-2 arrays (scale, offset) indexed by treatment arm.
    An undefined fit should raise UndefinedFit. See cross_fit_endpoints
    for the transformation and result conventions.
    """
    names = _family(divergences)
    y_phi, a, query_a = _observations(y, a, query_a, phi)
    counts = np.bincount(a, minlength=2)
    if np.any(counts == 0):
        raise UndefinedFit("marginal estimation requires observations in both arms")
    e = counts / a.size
    query_rows = a == query_a
    endpoints = np.empty((len(names), 2))
    for j, name in enumerate(names):
        eta = radius(name, e)
        for side, sign in enumerate((-1, 1)):
            signed_phi = sign * y_phi
            scale, offset = _fitted_dual(*fit_marginal_dual(a, signed_phi, e[1], name), (2,))
            try:
                with np.errstate(over="raise", invalid="raise", divide="raise"):
                    z = conjugate(name, (signed_phi - offset[a]) / scale[a])
                    loss = scale[a] * (eta[a] + z) + offset[a]
                    upper = scale[query_a] * (eta[query_a] + z[query_rows].mean()) + offset[query_a]
            except FloatingPointError as error:
                raise UndefinedFit("marginal dual evaluation overflowed") from error
            if not np.all(np.isfinite(z)) or not np.all(np.isfinite(loss)):
                raise UndefinedFit("marginal loss and pseudo-outcomes must be finite in both arms")
            endpoints[j, side] = sign * upper
    return _fitted(endpoints, (len(names), 2), "marginal endpoints")


def intersection(
    y, a, x, *, fit_endpoints, alpha=0.05, n_boot=199, n_gaussian=9999, seed=None
) -> IntersectionResult:
    """Calibrate the intersection for a fixed query and divergence family.

    `fit_endpoints(y, a, x)` refits the same estimator and returns one row
    [lower, upper] per divergence in a fixed order. Raise `UndefinedFit` for
    expected fit failures. Both endpoints may be finite even if they cross.
    `x` may be None for marginal bounds. Lemma 2 gives pointwise coverage
    under its convergence conditions at the pre-specified query. Its
    Gaussian and covariance sufficient conditions require growing bootstrap
    and Gaussian simulation counts. An integer seed reproduces the draws.
    """
    if not 0 < alpha < 1:
        raise ValueError("alpha must lie strictly between 0 and 1")
    if isinstance(n_boot, (bool, np.bool_)) or not isinstance(n_boot, Integral) or n_boot < 2:
        raise ValueError("n_boot must be an integer of at least 2")
    if (isinstance(n_gaussian, (bool, np.bool_))
            or not isinstance(n_gaussian, Integral) or n_gaussian < 1):
        raise ValueError("n_gaussian must be a positive integer")

    y, a = np.asarray(y), np.asarray(a)
    x = None if x is None else np.asarray(x)
    if y.ndim == 0 or a.ndim == 0 or (x is not None and x.ndim == 0):
        raise ValueError("data arrays must have a row dimension")
    n = len(y)
    if n == 0 or len(a) != n or (x is not None and len(x) != n):
        raise ValueError("y, a and x must have the same nonzero row count")

    bootstrap_seed, gaussian_seed = np.random.SeedSequence(seed).spawn(2)
    bootstrap = np.random.default_rng(bootstrap_seed)
    gaussian = np.random.default_rng(gaussian_seed)

    def read_fit(y_rows, a_rows, x_rows, *, expected_shape=None):
        raw = fit_endpoints(y_rows, a_rows, x_rows)
        if np.iscomplexobj(raw):
            raise ValueError("fit_endpoints must return real estimates")
        endpoints = np.array(raw, dtype=float, copy=True)
        if endpoints.ndim != 2 or endpoints.shape[0] == 0 or endpoints.shape[1] != 2:
            raise ValueError("fit_endpoints must return a nonempty array of shape (F, 2)")
        if expected_shape is not None and endpoints.shape != expected_shape:
            raise ValueError("the divergence family size must be fixed across refits")
        if not np.all(np.isfinite(endpoints)):
            raise UndefinedFit("endpoint estimates must be finite")
        return endpoints

    try:
        estimates = read_fit(y, a, x)
        refits = np.empty((n_boot, estimates.size))
        for replicate in range(n_boot):
            rows = bootstrap.integers(n, size=n)
            endpoints = read_fit(
                y[rows], a[rows], None if x is None else x[rows], expected_shape=estimates.shape
            )
            endpoints[:, 1] *= -1
            refits[replicate] = endpoints.ravel()
    except UndefinedFit as failure:
        return IntersectionResult(-np.inf, np.inf, None, None, str(failure))

    # Shift before centering so exactly constant columns remain exactly zero.
    with np.errstate(over="ignore"):
        shifted = refits - refits[0]
    wide = ~np.all(np.isfinite(shifted), axis=0)
    unit = np.ones(estimates.size)
    unit[wide] = np.max(np.abs(refits[:, wide]), axis=0)
    shifted[:, wide] = refits[:, wide] / unit[wide]
    span = np.max(np.abs(shifted), axis=0)
    if np.any(span == 0):
        return IntersectionResult(-np.inf, np.inf, None, None, "zero bootstrap scale")

    centered = shifted / span
    centered -= centered.mean(axis=0)
    norms = np.sqrt(np.einsum("ij,ij->j", centered, centered))
    with np.errstate(over="ignore"):
        scales = (norms / np.sqrt(n_boot) * span) * unit
    if np.any(scales == 0):
        return IntersectionResult(-np.inf, np.inf, None, None, "zero bootstrap scale")
    standardized = centered / norms
    correlation = standardized.T @ standardized
    eigenvalues, eigenvectors = np.linalg.eigh(correlation)
    factor = eigenvectors * np.sqrt(np.maximum(eigenvalues, 0))
    draws = gaussian.standard_normal((n_gaussian, estimates.size)) @ factor.T
    maxima = draws.max(axis=1)
    cdf_target = 1 - alpha
    rank = int(np.ceil(n_gaussian * cdf_target)) - 1
    if (rank + 1) / n_gaussian < cdf_target:
        rank += 1
    elif rank > 0 and rank / n_gaussian >= cdf_target:
        rank -= 1
    maxima.partition(rank)
    critical = float(max(0.0, maxima[rank]))
    # A clamped quantile of zero entails zero margins, even beyond float scale.
    with np.errstate(over="ignore"):
        margins = np.zeros_like(estimates) if critical == 0 else (scales * critical).reshape(-1, 2)
        lower = float(np.max(estimates[:, 0] - margins[:, 0]))
        upper = float(np.min(estimates[:, 1] + margins[:, 1]))
    margins.setflags(write=False)
    return IntersectionResult(lower, upper, margins, critical)
