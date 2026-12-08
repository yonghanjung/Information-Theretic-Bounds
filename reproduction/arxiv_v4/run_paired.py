"""Re-run the three ITBound paper designs as paired old/v4 benchmarks.

Workers write resumable scratch checkpoints. The collect command derives exactly
one row per fit, replicate, and method from checkpoints, with score denominators
that include empty and undefined intervals.
"""
from __future__ import annotations

import argparse
import ast
import copy
import csv
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import hashlib
import importlib
import json
import multiprocessing as mp
import os
import platform
import shutil
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import xgboost
import torch

DIVERGENCES = ("KL", "TV", "Hellinger", "Chi2", "JS")
SIZES = {"ihdp": (500,), "t3": (10000,), "gaussian": (100, 200, 400, 800, 1600, 3200)}
SCRIPTS = {
    "ihdp": ("plot_idhp_ribbon", "plot_idhp_ribbon_summary_20260120_022728.json"),
    "t3": ("plot_x0_ribbon_mc_eval_fixed", "plot_x0_ribbon_mc_eval_fixed_propensity_summary_20260120_022708.json"),
    "gaussian": ("plot_n", "plot_n_debiased_summary_20260120_022747.json"),
}
REPO = Path(__file__).resolve().parents[2]
REFERENCE = Path(__file__).resolve().parent / "reference"
ARCHIVE_MODULES = {
    "estimators/causal_bound.py": "causal_bound.py",
    "utils/data_generating.py": "data_generating.py",
    "utils/divergences.py": "divergences.py",
    "utils/utils.py": "utils.py",
}


def archive_file(repo, name):
    for relative, historical in ARCHIVE_MODULES.items():
        if name == historical:
            return repo / "src/fbound" / relative
    return REFERENCE / name

BOOTSTRAP_SEED = 20261205
SCHEMA_VERSION = 2
EXPECTED_V4_SHA = "b585b011240cca13f391ec450907d07cae7c1e2f3e26e2a85bdd8e3d735cc0aa"
ALPHA = 0.05


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_archive_sources(repo):
    expected = json.loads((REFERENCE / "sha256.json").read_text())
    for name, digest in expected.items():
        source = archive_file(repo, name)
        if not source.is_file() or sha256(source) != digest:
            raise ValueError(f"Archive source mismatch: {source}")


def load_archived_inputs(repo, scratch):
    """Archived four experiment modules sit over unchanged shared public-package support."""
    verify_archive_sources(repo)
    legacy = scratch / "legacy"
    if not legacy.is_dir():
        with tempfile.TemporaryDirectory(dir=scratch) as tmp:
            tmp = Path(tmp)
            overlay = tmp / "legacy"
            shutil.copytree(repo / "src/fbound", overlay / "src/fbound")
            for name, summary in SCRIPTS.values():
                shutil.copyfile(REFERENCE / f"{name}.py", overlay / f"{name}.py")
                shutil.copyfile(REFERENCE / summary, overlay / summary)
            try:
                overlay.rename(legacy)
            except FileExistsError:
                pass
            except OSError:
                if not legacy.is_dir():
                    raise
    sys.path.insert(0, str(legacy / "src"))
    sys.path.insert(0, str(legacy))
    return legacy


def exact_configs(module, settings):
    wanted = {"dual_net_config", "fit_config"}
    tree = ast.parse(Path(module.__file__).read_text())
    scope = {"args": SimpleNamespace(**settings, device="cpu")}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign):
            continue
        name = getattr(node.targets[0], "id", None)
        if name in wanted:
            scope[name] = eval(compile(ast.Expression(node.value), module.__file__, "eval"), scope)
    if not wanted.issubset(scope):
        raise RuntimeError(f"Missing archived settings in {module.__file__}")
    return scope["dual_net_config"], scope["fit_config"]


class Design:
    def __init__(self, name, repo, legacy):
        self.name = name
        script, summary = SCRIPTS[name]
        self.module = importlib.import_module(script)
        self.settings = json.loads((legacy / summary).read_text())["args"]
        self.settings.update(torch_threads=1, xgb_n_jobs=1)
        self.settings.pop("device", None)
        self.net, self.fit = exact_configs(self.module, self.settings)
        self.dgp = importlib.import_module("fbound.utils.data_generating").generate_data
        a = self.settings
        if name == "ihdp":
            data = self.module.load_ihdp_csv(str(repo / "ihdp_data/ihdp_npci_1.csv"))
            self.ihdp = self.module.prepare_ihdp_arrays(data, d=a["d"])
            A, Y, truth, X = self.ihdp
            self.eval_rows = np.random.default_rng(a["base_seed"] + 10**6).choice(len(X), a["n_eval"], replace=False)
            self.xq = X[self.eval_rows]
            self.truth = truth[self.eval_rows]
        elif name == "t3":
            self.xq = self.synthetic(a["n_eval"], a["base_seed"] + 10**6)["X"].astype(np.float32)
        else:
            self.xq = self.module._make_X_eval(
                n_eval=a["n_eval"], d=a["d"], eval_mode=a["eval_mode"], eval_seed=a["eval_seed"],
                structural_type=a["structural_type"], x_range=a["x_range"], noise_dist=a["noise_dist"],
                x0_min=a["x0_min"], x0_max=a["x0_max"], x_fill=a["x_eval_fill"],
            )

    def synthetic(self, size, seed):
        a = self.settings
        common = dict(n=size, d=a["d"], seed=seed, structural_type=a["structural_type"], noise_dist=a["noise_dist"])
        if self.name == "gaussian":
            return self.module._call_generate_data_compat(x_range=a["x_range"], _warn_state={}, **common)
        return self.dgp(**common)

    def case(self, size, replicate):
        seed = self.settings["base_seed"] + replicate
        noise_seed = None
        if self.name == "ihdp":
            A, Y, truths, X = self.ihdp
            rows = np.random.default_rng(seed).permutation(len(X))[:size]
            return X[rows], A[rows], Y[rows], self.truth, seed, noise_seed
        data = self.synthetic(max(SIZES[self.name]) if self.name == "gaussian" else size, seed)
        truth = np.asarray(data["GroundTruth"](1, self.xq), dtype=np.float32)
        X, A, Y = (np.asarray(data[k], dtype=np.float32)[:size] for k in ("X", "A", "Y"))
        if self.name == "gaussian":
            seed += self.module.stable_hash_n(size) % 100000
            noise_seed = seed + 4242
        return X, A, Y, truth, seed, noise_seed

    def propensity(self, x, a, seed, noise_seed):
        cache = self.module.prefit_propensity_cache(
            X=x, A=a, propensity_model="xgboost", propensity_config=self.fit["propensity_config"],
            n_folds=self.fit["n_folds"], seed=seed, eps_propensity=self.fit["eps_propensity"],
        )
        if self.name == "gaussian":
            cache = self.module._apply_propensity_noise(
                cache, len(x), self.fit["eps_propensity"], self.settings["propensity_noise_beta"],
                self.settings["propensity_noise"], noise_seed,
            )
            # The archived workflow consumes one query noise vector per fold for propensity RMSE.
            self.module._predict_propensity_mean(cache["models"], self.xq, self.fit["eps_propensity"])
        elif self.name == "t3":
            self.module._predict_propensity_eval(cache, self.xq, self.fit["eps_propensity"])
        return cache


class Timer:
    def __enter__(self):
        self.start = time.perf_counter(), time.process_time()
        return self

    def __exit__(self, *_):
        self.elapsed = np.array((time.perf_counter(), time.process_time())) - self.start


def query_fold_scores(design, cache, *, shadow=False):
    from fbound.estimators.causal_bound import _predict_proba_class1
    query = design.xq.astype(np.float64)
    result = []
    for model, (_, holdout) in zip(cache["models"], cache["splits"], strict=True):
        if shadow and hasattr(model, "rng"):
            model = copy.copy(model)
            model.rng = copy.deepcopy(model.rng)
        query_e = np.clip(_predict_proba_class1(model, query), design.fit["eps_propensity"],
                          1 - design.fit["eps_propensity"])
        result.append((cache["e1_oof"][holdout], query_e))
    return result


def historical_fit(design, x, a, y, seed, cache, *, debiased):
    module = design.module
    estimator_class = module.DebiasedCausalBoundEstimator if debiased else module.NaiveCausalBoundEstimator
    endpoints, timings, matched = [], [], []
    for divergence in DIVERGENCES:
        with Timer() as timer:
            estimators = [
                estimator_class(
                    divergence=divergence, phi=phi, propensity_model="xgboost", m_model="xgboost",
                    dual_net_config=design.net, fit_config=design.fit, seed=seed,
                ).fit(x, a, y, propensity_cache=cache)
                for phi in (module.phi_identity, module.phi_neg)
            ]
            scores, signed = [], []
            for est in estimators:
                scores.append(query_fold_scores(design, cache, shadow=True))
                signed.append(est.predict_bound(a=1, X=design.xq))
        endpoints.append(np.column_stack((-signed[1], signed[0])))
        matched.append(scores)
        timings.append(timer.elapsed)
    return np.stack(endpoints, axis=1), np.stack(timings), matched


def legacy_aggregate(endpoints):
    from fbound.estimators.causal_bound import aggregate_endpointwise
    lower, upper = endpoints[..., 0].T, endpoints[..., 1].T
    agg = aggregate_endpointwise(lower, upper, np.isfinite(upper), np.isfinite(lower), k_up=1, k_lo=1)
    return np.column_stack((agg["lower"], agg["upper"]))


def raw_intersection(endpoints):
    return np.column_stack((np.max(endpoints[..., 0], axis=1), np.min(endpoints[..., 1], axis=1)))


def atomic_npz(path, **payload):
    with tempfile.NamedTemporaryFile(mode="wb", dir=path.parent, prefix=".checkpoint-", delete=False) as f:
        temp = Path(f.name)
        np.savez_compressed(f, **payload)
    temp.replace(path)


def atomic_text(path, text):
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, prefix=".output-", delete=False) as f:
        temp = Path(f.name)
        f.write(text)
    temp.replace(path)


def checkpoint(scratch, design, size, rep, kind):
    root = scratch / "checkpoints" / design
    root.mkdir(parents=True, exist_ok=True)
    return root / f"{size}-{rep:03d}-{kind}.npz"


def input_digest(x, a, y, xq, truth):
    h = hashlib.sha256()
    for arr in (x, a, y, xq, truth):
        h.update(np.ascontiguousarray(arr).tobytes())
    return h.hexdigest()


def archive_case(design, size, rep, scratch):
    path = checkpoint(scratch, design.name, size, rep, "archive")
    if path.exists():
        return
    x, a, y, truth, seed, noise_seed = design.case(size, rep)
    digest = input_digest(x, a, y, design.xq, truth)
    with Timer() as total:
        with Timer() as propensity:
            cache = design.propensity(x, a, seed, noise_seed)
        modes = ("debiased", "naive") if design.name == "gaussian" else ("debiased",)
        result = {}
        for mode in modes:
            with Timer() as mode_timer:
                endpoints, timings, matched = historical_fit(
                    design, x, a, y, seed, cache, debiased=(mode == "debiased")
                )
                with Timer() as aggregate:
                    intersection = legacy_aggregate(endpoints)
            result[f"{mode}_raw"] = endpoints
            result[f"{mode}_time"] = timings
            result[f"{mode}_intersection"] = intersection
            result[f"{mode}_aggregate_time"] = aggregate.elapsed
            result[f"{mode}_elapsed"] = mode_timer.elapsed
            result[f"{mode}_query_scores"] = np.stack(
                [[[query for _, query in signed] for signed in div] for div in matched]
            )
    atomic_npz(path, **result, truth=truth, propensity_time=propensity.elapsed,
               total_time=total.elapsed, seed=seed, input_digest=digest)
    print(design.name, size, rep, "archive completed", round(total.elapsed[0], 2), flush=True)


def load_v4(source):
    import importlib.util

    if source is None:
        raise ValueError("Provide --v4-source pinned to the candidate estimator source")
    if sha256(source) != EXPECTED_V4_SHA:
        raise ValueError(f"Wrong v4 revision: {source}")
    spec = importlib.util.spec_from_file_location("fbound.estimators.v4", source)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def v4_fit(v4, design, x, a, y, seed, cache, scores, *, debiased):
    from fbound.utils.models import make_regressor

    net = dict(design.net, lambda_min=0.01)
    fit = dict(design.fit)
    fit.setdefault("early_stop_patience", 15)
    endpoints = np.full((len(design.xq), len(DIVERGENCES), 2), np.nan)
    timings = np.zeros((len(DIVERGENCES), 2))
    errors = [""] * len(DIVERGENCES)
    for j, divergence in enumerate(DIVERGENCES):
        dual_calls = 0
        pseudo_calls = 0

        def fit_dual(x_fold, a_fold, signed_phi, e1, name):
            nonlocal dual_calls
            fold = dual_calls // 2
            dual_calls += 1
            solver = v4.make_default_dual_solver(net, fit, seed=seed + 20_000 + fold, debiased=debiased)
            return solver(x_fold, a_fold, signed_phi, e1, name)

        def fit_pseudo(x_fold, a_fold, z):
            nonlocal pseudo_calls
            fold = pseudo_calls // 2
            pseudo_calls += 1
            if np.bincount(a_fold, minlength=2).min() < fit.get("min_valid_per_action", 5):
                raise v4.UndefinedFit("too few fitting rows in a treatment arm")
            reg = make_regressor("xgboost", config=fit["m_config"], seed=seed + 30_000 + fold)
            reg.fit(np.column_stack((a_fold, x_fold)), z)
            return lambda xq, aq: reg.predict(np.column_stack((aq, xq)))

        signed_scores = {
            (divergence, sign): [
                (cache["e1_oof"][held], query)
                for (_, held), query in zip(cache["splits"], scores[j, side], strict=True)
            ]
            for side, sign in enumerate((1, -1))
        }
        with Timer() as timer:
            try:
                result = v4.cross_fit_endpoints_many(
                    y, a, x, query_a=1, query_x=design.xq, fit_dual=fit_dual, fit_pseudo_outcome=fit_pseudo,
                    divergences=(divergence,), seed=seed, splits=cache["splits"],
                    fold_propensities=signed_scores,
                )
                endpoints[:, j, :] = result[:, 0, :]
            except v4.UndefinedFit as error:
                errors[j] = str(error)
        timings[j] = timer.elapsed
        print(design.name, len(x), "v4", debiased, divergence, round(timer.elapsed[0], 2), errors[j], flush=True)
    return endpoints, timings, errors


def modes_for(design):
    return ("debiased", "naive") if design == "gaussian" else ("debiased",)


def calibration_seed(design, size, rep):
    tuple_seed = (BOOTSTRAP_SEED, tuple(SIZES).index(design), size, rep)
    return int(np.random.SeedSequence(tuple_seed).generate_state(1, dtype=np.uint64)[0])


def bootstrap_rows(size, count, seed):
    seq, _ = np.random.SeedSequence(seed).spawn(2)
    rng = np.random.default_rng(seq)
    return [rng.integers(size, size=size) for _ in range(count)]


def fresh_query_scores(design, cache):
    # Reserve every historical +/− endpoint slot even if a fit later proves
    # undefined. This makes the noisy-propensity estimator the same operator on
    # original data and on each bootstrap resample.
    modes = modes_for(design.name)
    if design.name != "gaussian":
        queries = np.stack([query for _, query in query_fold_scores(design, cache)])
        shared = np.broadcast_to(queries, (len(DIVERGENCES), 2, *queries.shape))
        return {mode: shared for mode in modes}
    return {
        mode: np.stack([
            [[query for _, query in query_fold_scores(design, cache)] for _sign in (1, -1)]
            for _divergence in DIVERGENCES
        ])
        for mode in modes
    }


def v4_checkpoint(scratch, design, size, rep, draw):
    root = scratch / "v4-fixed-query-slots-v1" / design / f"{size}-{rep:03d}"
    root.mkdir(parents=True, exist_ok=True)
    return root / f"{draw:03d}.npz"


def v4_case(design, size, rep, scratch, v4, draw=0, rows=None):
    path = v4_checkpoint(scratch, design.name, size, rep, draw)
    x, a, y, truth, seed, noise_seed = design.case(size, rep)
    digest = input_digest(x, a, y, design.xq, truth)
    if path.is_file():
        with np.load(path) as saved:
            verify_fit_checkpoint(saved, (*case_key(design, size, rep), draw), digest, rows)
        return
    if draw:
        x, a, y = x[rows], a[rows], y[rows]
    result = {}
    with Timer() as total:
        with Timer() as propensity:
            cache = design.propensity(x, a, seed, noise_seed)
            scores = fresh_query_scores(design, cache)
        for mode in modes_for(design.name):
            with Timer() as mode_timer:
                endpoints, timings, errors = v4_fit(v4, design, x, a, y, seed, cache, scores[mode],
                                                    debiased=(mode == "debiased"))
                with Timer() as aggregate:
                    intersection = raw_intersection(endpoints)
            result[f"{mode}_raw"] = endpoints
            result[f"{mode}_time"] = timings
            result[f"{mode}_intersection"] = intersection
            result[f"{mode}_aggregate_time"] = aggregate.elapsed
            result[f"{mode}_elapsed"] = mode_timer.elapsed
            result[f"{mode}_errors"] = errors
    atomic_npz(path, **result, truth=truth, propensity_time=propensity.elapsed,
               total_time=total.elapsed, seed=seed, input_digest=digest, draw=draw,
               resample_digest=resample_digest(rows),
               v4_sha=EXPECTED_V4_SHA)
    print(design.name, size, rep, "v4", draw, "completed", round(total.elapsed[0], 2), flush=True)


_WORKER_DESIGNS = {}
_WORKER_SETTINGS = None
_WORKER_V4 = None


def resample_digest(rows):
    return "" if rows is None else hashlib.sha256(rows.tobytes()).hexdigest()


def case_key(design, size, rep):
    return design.name, size, rep


def verify_fit_checkpoint(saved, key, digest, rows):
    if (
        str(saved["input_digest"]) != digest or int(saved["draw"]) != key[-1]
        or str(saved["resample_digest"]) != resample_digest(rows)
        or str(saved["v4_sha"]) != EXPECTED_V4_SHA
    ):
        raise ValueError(f"Fit checkpoint provenance mismatch: {key}")


def source_contract(args):
    src = args.repo / "src/fbound"
    paths = [
        args.repo / "ihdp_data/ihdp_npci_1.csv",
        *(archive_file(args.repo, f"{name}.py")
          for name in ("causal_bound", "data_generating", "divergences", "utils", *(stem for stem, _ in SCRIPTS.values()))),
        *(REFERENCE / filename for _, filename in SCRIPTS.values()),
        *(src / name for name in ("__init__.py", "estimators/__init__.py", "utils/__init__.py",
                                   "utils/models.py", "utils/plotting.py", "utils/result.py")),
    ]
    return {
        "fit_contract": "r25-fixed-query-slots-v1",
        "input_sha256": {str(p.relative_to(args.repo)): sha256(p) for p in paths},
        "v4_solver_sha256": EXPECTED_V4_SHA,
        "seed_root": BOOTSTRAP_SEED,
        "threads_per_fit": 1,
        "python": platform.python_version(), "numpy": np.__version__,
        "torch": torch.__version__, "xgboost": xgboost.__version__,
    }


def ensure_contract(args):
    expected = source_contract(args)
    path = args.scratch / "run-source-contract-v1.json"
    if path.exists():
        if json.loads(path.read_text()) != expected:
            raise ValueError(f"Run-source contract has changed; inspect {path} before resuming")
    else:
        atomic_text(path, json.dumps(expected, indent=2, sort_keys=True) + "\n")
    return expected


def initialize_worker(repo, scratch, source):
    global _WORKER_SETTINGS, _WORKER_V4
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    legacy = load_archived_inputs(repo, scratch)
    _WORKER_SETTINGS = (repo, scratch, legacy)
    _WORKER_V4 = load_v4(source)


def run_v4_job(job):
    name, size, rep, draw, rows = job
    repo, scratch, legacy = _WORKER_SETTINGS
    if name not in _WORKER_DESIGNS:
        _WORKER_DESIGNS[name] = Design(name, repo, legacy)
    v4_case(_WORKER_DESIGNS[name], size, rep, scratch, _WORKER_V4, draw, rows)
    return name, size, rep, draw


def cases(args):
    designs = (args.design,) if args.design is not None else tuple(SIZES)
    for name in designs:
        sizes = args.sizes if args.sizes is not None else SIZES[name]
        if not set(sizes).issubset(SIZES[name]):
            raise ValueError(f"Invalid size for {name}")
        for i, size in enumerate(sizes):
            for rep in range(args.rep_start, args.rep_stop):
                if (rep * len(sizes) + i) % args.shards == args.shard:
                    yield name, size, rep


def dispatch_v4(args):
    args.scratch.mkdir(parents=True, exist_ok=True)
    source = args.v4_source or args.repo / "src/fbound/estimators/v4.py"
    if sha256(source) != EXPECTED_V4_SHA:
        raise ValueError(f"Wrong v4 revision: {source}")
    ensure_contract(args)
    # Larger cells start first. Complete all originals before queued refits to
    # expose paired diagnostics early. Independent row draws are then queued in
    # wave order so one long cell can't leave workers idle near completion.
    selected = sorted(cases(args), key=lambda t: (-t[1], t[2], t[0]))
    original = [(*key, 0, None) for key in selected
                if not v4_checkpoint(args.scratch, *key, 0).is_file()]
    banks = ({key: bootstrap_rows(key[1], args.bootstrap, calibration_seed(*key))
              for key in selected} if args.stage != "v4" else {})
    if args.stage == "run":
        draw_stop = args.bootstrap if args.draw_stop is None else args.draw_stop
        original += [
            (*key, draw, banks[key][draw - 1])
            for key in selected
            for draw in range(1, draw_stop + 1)
            if not v4_checkpoint(args.scratch, *key, draw).is_file()
        ]
    jobs = iter(original)
    finished_count = 0
    with ProcessPoolExecutor(
        max_workers=args.workers, mp_context=mp.get_context("spawn"),
        initializer=initialize_worker, initargs=(args.repo, args.scratch, source),
    ) as pool:
        futures = {}

        def schedule():
            job = next(jobs, None)
            if job is not None:
                futures[pool.submit(run_v4_job, job)] = job[:4]

        for _ in range(args.workers):
            schedule()
        while futures:
            finished, _ = wait(futures, return_when=FIRST_COMPLETED)
            for f in finished:
                key = futures.pop(f)
                try:
                    f.result()
                except Exception as exc:
                    raise RuntimeError(f"v4 fit job failed: {key}") from exc
                finished_count += 1
                print(f"v4 durable scratch checkpoints {finished_count}/{len(original)}", flush=True)
                schedule()


def certify_input(archived, v4_record):
    if str(v4_record["v4_sha"]) != EXPECTED_V4_SHA:
        raise ValueError("Checkpoint v4 revision does not match this run")
    if str(archived["input_digest"]) != str(v4_record["input_digest"]):
        raise ValueError("Checkpoint samples or evaluation targets differ")
    if not np.array_equal(archived["truth"], v4_record["truth"]):
        raise ValueError("Checkpoint evaluation targets differ")


def calibrate(v4, estimates, size, seed, draws, replicas):
    """Pass cached multiquery fits to the public pointwise intersection."""
    stack = np.asarray(estimates)
    n_boot = replicas.shape[0]
    fit_bank = np.concatenate((stack[None], replicas), axis=0)
    if fit_bank.shape[1:] != stack.shape or stack.ndim != 3:
        raise ValueError("Original and bootstrap endpoint shapes must agree")
    indices = [np.arange(size), *bootstrap_rows(size, n_boot, seed)]
    endpoints = np.empty((stack.shape[0], 2))
    adjusted = np.full(stack.shape, np.nan)
    failures = {}
    for q, bank in enumerate(np.moveaxis(fit_bank, 1, 0)):
        entries = iter(zip(indices, bank, strict=True))

        def fit_endpoints(row_ids, _a, _x):
            expected, endpoints = next(entries)
            if not np.array_equal(row_ids, expected):
                raise AssertionError("Cached and canonical bootstrap row orders differ")
            return endpoints

        report = v4.intersection(indices[0], indices[0], None, fit_endpoints=fit_endpoints,
                                 alpha=ALPHA, n_boot=n_boot, n_gaussian=draws, seed=seed)
        endpoints[q] = report.lower, report.upper
        if report.margins is not None:
            adjusted[q, :, 0] = stack[q, :, 0] - report.margins[:, 0]
            adjusted[q, :, 1] = stack[q, :, 1] + report.margins[:, 1]
        else:
            reason = report.failure or "undefined Gaussian calibration"
            failures[reason] = failures.get(reason, 0) + 1
            # The family calibration has no finite margins. Keep per-generator
            # adjusted endpoints undefined; the intersection follows the full-line rule.
    return endpoints, adjusted, failures


def metrics(bounds, truth, reference=None):
    lo, hi = bounds.T.astype(float)
    undefined = np.isnan(lo) | np.isnan(hi) | np.isposinf(lo) | np.isneginf(hi)
    empty = ~undefined & (lo > hi)
    valid = ~(undefined | empty)
    finite = valid & np.isfinite(lo) & np.isfinite(hi)
    infinite = valid & ~finite
    whole = valid & np.isneginf(lo) & np.isposinf(hi)
    width = np.full(truth.shape, np.nan)
    width[finite] = hi[finite] - lo[finite]
    width[empty] = 0.0
    width[infinite] = np.inf
    covered = valid & (lo <= truth) & (truth <= hi)
    match_count = 0
    match_new = match_old = paired_legacy_covered = None
    if reference is not None:
        old_l, old_u = reference.T
        paired_legacy_covered = int((np.isfinite(reference).all(axis=1) & (old_l <= truth) & (truth <= old_u)).sum())
        paired = finite & np.isfinite(reference).all(axis=1) & (reference[:, 0] <= reference[:, 1])
        match_count = int(paired.sum())
        if match_count:
            match_new = float(width[paired].sum())
            match_old = float((reference[paired, 1].astype(float) - reference[paired, 0]).sum())
    return {
        "evaluation_count": len(truth), "covered_count": int(covered.sum()),
        "finite_count": int(finite.sum()), "empty_count": int(empty.sum()),
        "undefined_count": int(undefined.sum()), "whole_line_count": int(whole.sum()),
        "infinite_width_count": int(infinite.sum()), "finite_width_sum": float(width[finite].sum()),
        "matched_finite_count": match_count, "matched_new_width_sum": match_new,
        "matched_legacy_width_sum": match_old,
        "paired_legacy_covered_count": paired_legacy_covered,
        "coverage": float(covered.mean()),
        "mean_finite_width": float(width[finite].mean()) if finite.any() else None,
        "mean_width_all_queries": float(width.mean()) if not undefined.any() else None,
    }


def result_row(key, mode, version, method, bounds, truth, fit, prop, aggregate,
               bootstrap=None, calibration=None, reference=None, failures=None):
    design, size, rep = key
    boot = np.zeros(2) if bootstrap is None else np.asarray(bootstrap)
    calibr = np.zeros(2) if calibration is None else np.asarray(calibration)
    total = fit + prop + aggregate + boot + calibr
    return {
        "design": design, "n": size, "replicate": rep, "mode": mode,
        "implementation": version, "method": method,
        **metrics(bounds, truth, reference),
        "fit_wall_s": float(fit[0]), "fit_cpu_s": float(fit[1]),
        "propensity_wall_s": float(prop[0]), "propensity_cpu_s": float(prop[1]),
        "aggregation_wall_s": float(aggregate[0]), "aggregation_cpu_s": float(aggregate[1]),
        "bootstrap_wall_s": float(boot[0]), "bootstrap_cpu_s": float(boot[1]),
        "calibration_wall_s": float(calibr[0]), "calibration_cpu_s": float(calibr[1]),
        "standalone_wall_s": float(total[0]), "standalone_cpu_s": float(total[1]),
        "failure_notes": json.dumps(failures, sort_keys=True, separators=(",", ":")) if failures else "",
    }


def collect_case(args, key, archived, original, n_ready, v4):
    name, size, replicate = key
    truth = archived["truth"]
    records = []
    if original is not None:
        certify_input(archived, original)
    zero = np.zeros(2)
    for mode in modes_for(name):
        old = archived[f"{mode}_raw"]
        old_cap = archived[f"{mode}_intersection"]
        for j, name_f in enumerate(DIVERGENCES):
            records.append(result_row(
                key, mode, "legacy", name_f, old[:, j], truth, archived[f"{mode}_time"][j],
                archived["propensity_time"], zero,
            ))
        records.append(result_row(
            key, mode, "legacy", "intersection:rank_one", old_cap, truth,
            archived[f"{mode}_time"].sum(axis=0), archived["propensity_time"],
            archived[f"{mode}_aggregate_time"],
        ))
        if original is None:
            continue
        estimates = original[f"{mode}_raw"]
        fit_time = original[f"{mode}_time"]
        prop = original["propensity_time"]
        for j, name_f in enumerate(DIVERGENCES):
            records.append(result_row(
                key, mode, "v4_raw", name_f, estimates[:, j], truth, fit_time[j], prop,
                zero, reference=old[:, j], failures=original[f"{mode}_errors"][j].item(),
            ))
        records.append(result_row(
            key, mode, "v4_raw", "intersection:raw", original[f"{mode}_intersection"], truth,
            fit_time.sum(axis=0), prop, original[f"{mode}_aggregate_time"], reference=old_cap,
        ))
        if n_ready != args.bootstrap:
            continue
        cal = collect_calibration(args, key, original, mode, v4)
        common = dict(bootstrap=cal["bootstrap"], calibration=cal["elapsed"], failures=cal["failures"])
        for j, name_f in enumerate(DIVERGENCES):
            records.append(result_row(
                key, mode, "v4_adjusted", name_f, cal["adjusted"][:, j], truth,
                fit_time.sum(axis=0), prop, zero, reference=old[:, j], **common,
            ))
        records.append(result_row(
            key, mode, "v4_adjusted", "intersection:calibrated", cal["endpoints"], truth,
            fit_time.sum(axis=0), prop, zero, reference=old_cap, **common,
        ))
    return records


def collect_calibration(args, key, original, mode, v4):
    _, size, _ = key
    seed = calibration_seed(*key)
    cache_key = f"cal-{mode}-B{args.bootstrap}-M{args.gaussian}-a{ALPHA}-{seed}.npz"
    path = v4_checkpoint(args.scratch, *key, 0).parent / cache_key
    if path.exists():
        with np.load(path) as loaded:
            result = dict(loaded)
    else:
        rows = bootstrap_rows(size, args.bootstrap, seed)
        replicas = []
        refits_time = np.zeros(2)
        for index, indices in enumerate(rows, start=1):
            with np.load(v4_checkpoint(args.scratch, *key, index)) as refit:
                certify_input(original, refit)
                verify_fit_checkpoint(refit, (*key, index), str(original["input_digest"]), indices)
                replicas.append(refit[f"{mode}_raw"])
                refits_time += refit[f"{mode}_time"].sum(axis=0) + refit["propensity_time"]
        fit_bank = np.array(replicas)
        with Timer() as timer:
            interval, adjusted, failures = calibrate(v4, original[f"{mode}_raw"], size, seed,
                                                     args.gaussian, fit_bank)
        result = dict(endpoints=interval, adjusted=adjusted, bootstrap=refits_time,
                      elapsed=timer.elapsed, failures=json.dumps(failures),
                      input_digest=original["input_digest"], v4_sha=EXPECTED_V4_SHA)
        atomic_npz(path, **result)
    if str(result["v4_sha"]) != EXPECTED_V4_SHA or str(result["input_digest"]) != str(original["input_digest"]):
        raise ValueError(f"Cached calibration provenance mismatch: {key}, {mode}")
    result["failures"] = json.loads(str(result["failures"]))
    return result


def summarize(records):
    from collections import defaultdict

    groups = defaultdict(list)
    for row in records:
        key = tuple(row[k] for k in ("design", "n", "mode", "implementation", "method"))
        groups[key].append(row)
    summaries = []
    for key, rows in sorted(groups.items()):
        n_eval = sum(r["evaluation_count"] for r in rows)
        n_fin = sum(r["finite_count"] for r in rows)
        n_und = sum(r["undefined_count"] for r in rows)
        n_empty = sum(r["empty_count"] for r in rows)
        n_inf = sum(r["infinite_width_count"] for r in rows)
        n_whole = sum(r["whole_line_count"] for r in rows)
        n_matched = sum(r["matched_finite_count"] for r in rows)
        finite_width_sum = sum(r["finite_width_sum"] for r in rows)
        match_new = None if not n_matched else sum(r["matched_new_width_sum"] or 0 for r in rows) / n_matched
        match_old = None if not n_matched else sum(r["matched_legacy_width_sum"] or 0 for r in rows) / n_matched
        summaries.append({
            **dict(zip(("design", "n", "mode", "implementation", "method"), key, strict=True)),
            "replicates": len(rows), "evaluation_count": n_eval,
            "coverage": sum(r["covered_count"] for r in rows) / n_eval,
            "mean_finite_width": finite_width_sum / n_fin if n_fin else None,
            "mean_width_all_queries": None if n_und else np.inf if n_inf else finite_width_sum / n_eval,
            "finite_rate": n_fin / n_eval, "whole_line_rate": n_whole / n_eval,
            "empty_rate": n_empty / n_eval, "undefined_rate": n_und / n_eval,
            "infinite_width_rate": n_inf / n_eval,
            "matched_finite_count": n_matched, "matched_finite_width_v4": match_new,
            "matched_finite_width_legacy": match_old,
            "paired_coverage_difference": None if key[3] == "legacy" else
                sum(r["covered_count"] - r["paired_legacy_covered_count"] for r in rows) / n_eval,
            **{f"mean_{metric}": sum(r[metric] for r in rows) / len(rows)
               for metric in (
                   "fit_wall_s", "fit_cpu_s", "propensity_wall_s", "propensity_cpu_s",
                   "aggregation_wall_s", "aggregation_cpu_s", "bootstrap_wall_s", "bootstrap_cpu_s",
                   "calibration_wall_s", "calibration_cpu_s", "standalone_wall_s", "standalone_cpu_s",
               )},
        })
    return summaries


def csv_string(records):
    import io

    buffer = io.StringIO()
    if not records:
        return ""
    writer = csv.DictWriter(buffer, fieldnames=list(records[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(records)
    return buffer.getvalue()


def collect(args):
    source = args.v4_source or args.repo / "src/fbound/estimators/v4.py"
    v4 = load_v4(source)
    contract = ensure_contract(args)
    if args.output is None:
        raise ValueError("Provide the approved output directory or an explicit scratch review directory")
    selected = list(cases(args))
    records, progress = [], {}
    for key in selected:
        name, size, rep = key
        cell = progress.setdefault(f"{name}:{size}", dict(archive=0, v4_original=0, refits=0, calibrated_cases=0))
        old_path = checkpoint(args.scratch, name, size, rep, "archive")
        original_path = v4_checkpoint(args.scratch, *key, 0)
        n_ready = sum(v4_checkpoint(args.scratch, *key, i).is_file() for i in range(1, args.bootstrap + 1))
        cell["refits"] += n_ready
        cell["v4_original"] += original_path.is_file()
        if not old_path.is_file():
            continue
        cell["archive"] += 1
        with np.load(old_path) as archive:
            if original_path.is_file():
                with np.load(original_path) as original:
                    records.extend(collect_case(args, key, archive, original, n_ready, v4))
                    cell["calibrated_cases"] += n_ready == args.bootstrap
            else:
                records.extend(collect_case(args, key, archive, None, 0, v4))
    completed_count = sum(v["calibrated_cases"] for v in progress.values())
    all_completed = completed_count == len(selected)
    result_csv = csv_string(records)
    summary_csv = csv_string(summarize(records))
    manifest = {
        "schema_version": SCHEMA_VERSION, "status": "complete" if all_completed else "running",
        "archive_revision": "archived January 20, 2026 exact code and settings; local software versions below",
        "archive_settings": {d: json.loads((REFERENCE / filename).read_text())["args"]
                             for d, (_, filename) in SCRIPTS.items()},
        "replicates": list(range(args.rep_start, args.rep_stop)),
        "bootstrap": args.bootstrap, "gaussian_draws": args.gaussian,
        "alpha": ALPHA, "bootstrap_seed": BOOTSTRAP_SEED, "query_treatment": 1,
        "progress": progress, "result_rows": len(records),
        "expected_sample_cases": len(selected),
        "expected_refits": len(selected) * args.bootstrap,
        "completed_calibrated_cases": completed_count,
        "v4_solver_sha256": EXPECTED_V4_SHA, "runner_sha256": sha256(Path(__file__)),
        "software": {"python": platform.python_version(), "numpy": np.__version__,
                     "torch": torch.__version__, "xgboost": xgboost.__version__, "machine": platform.machine()},
        "scope": {
            "query_points": 200,
            "individual_adjustment": "Adjusted using the same common critical value. Undefined if family calibration fails.",
            "legacy_intersection": "Archive rank-one with its original missing/crossed-pair handling.",
            "v4_raw_intersection": "max lower/min upper; all five divergences required.",
            "whole_line": "The calibrated intersection returns the real line on an undefined fit or zero bootstrap scale.",
            "gaussian_query_noise": "Both use the same original held-out perturbations and query noise law. v4 reserves every canonical query slot so an old solver failure cannot alter later v4 refits.",
            "coverage": "Fraction of all 200 targets contained. Missing and empty do not cover; real-line fallback covers finite targets. This is empirical pointwise coverage at fixed queries.",
            "finite_width": "Mean width on ordered finite intervals. Matched width uses the same finite valid rows for both methods.",
            "unconditional_width": "Empty has width zero; any unbounded interval yields infinity unless some intervals are undefined, which leaves unconditional width undefined.",
            "timing": "Single-thread wall/CPU, shared propensity included once per stand-alone method. All B refits counted even when the estimator could short-circuit to its fallback. Adjusted f results share family calibration cost.",
        },
        "input_sha256": contract["input_sha256"],
        "outputs_sha256": {"results.csv": hashlib.sha256(result_csv.encode()).hexdigest(),
                           "summary.csv": hashlib.sha256(summary_csv.encode()).hexdigest()},
        "checkpoints": str(args.scratch.resolve()),
    }
    args.output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output) as tmp:
        temp = Path(tmp)
        text_files = {"results.csv": result_csv, "summary.csv": summary_csv,
                      "run_manifest.json": json.dumps(manifest, indent=2, sort_keys=True) + "\n"}
        for name, data in text_files.items():
            (temp / name).write_text(data, encoding="utf-8")
        for name in text_files:
            (temp / name).replace(args.output / name)
    print(json.dumps({"status": manifest["status"], "progress": progress,
                      "result_rows": len(records)}, sort_keys=True), flush=True)


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, default=REPO)
    p.add_argument("--scratch", type=Path, required=True)
    p.add_argument("--stage", choices=("archive", "v4", "run", "collect"), required=True)
    p.add_argument("--design", choices=tuple(SIZES))
    p.add_argument("--sizes", type=int, nargs="+")
    p.add_argument("--rep-start", type=int, default=0)
    p.add_argument("--rep-stop", type=int, default=25)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--bootstrap", type=int, default=50)
    p.add_argument("--gaussian", type=int, default=4096)
    p.add_argument("--draw-stop", type=int)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--v4-source", type=Path)
    p.add_argument("--output", type=Path)
    return p.parse_args()


def main():
    args = arguments()
    torch.set_num_threads(1)
    if args.stage == "collect":
        collect(args)
        return
    if not 0 <= args.rep_start < args.rep_stop <= 100:
        raise ValueError("Require 0 <= rep-start < rep-stop <= 100 for archived replicate IDs")
    if not 0 <= args.shard < args.shards:
        raise ValueError("Invalid worker shard")
    if not 1 <= args.workers <= 6:
        raise ValueError("Require 1–6 one-thread worker processes")
    if args.draw_stop is not None and not 1 <= args.draw_stop <= args.bootstrap:
        raise ValueError("Require 1 <= draw-stop <= bootstrap")
    if args.stage == "v4":
        dispatch_v4(args)
        return
    run_archive(args)
    if args.stage == "run":
        dispatch_v4(args)


def run_archive(args):
    args.scratch.mkdir(parents=True, exist_ok=True)
    ensure_contract(args)
    legacy = load_archived_inputs(args.repo, args.scratch)
    for design_name in (args.design,) if args.design is not None else tuple(SIZES):
        design = Design(design_name, args.repo, legacy)
        sizes = args.sizes if args.sizes is not None else SIZES[design_name]
        if not set(sizes).issubset(SIZES[design_name]):
            raise ValueError(f"Invalid size for {design_name}")
        for rep in range(args.rep_start, args.rep_stop):
            for i, size in enumerate(sizes):
                if (rep * len(sizes) + i) % args.shards != args.shard:
                    continue
                archive_case(design, size, rep, args.scratch)


if __name__ == "__main__":
    main()
