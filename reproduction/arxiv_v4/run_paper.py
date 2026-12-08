"""Regenerate the paper's numeric plot inputs from the archived estimator."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

import run_paired as paired


def fit_oracle(args):
    project = args.project.resolve()
    out = args.outdir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    archive = paired.load_archived_inputs(project, out)
    gaussian = paired.Design("gaussian", project, archive)
    module, settings = gaussian.module, gaussian.settings
    n_oracle = settings["n_oracle"]
    seed = settings["oracle_seed"] if settings["oracle_seed"] >= 0 else settings["base_seed"]
    oracle = gaussian.synthetic(n_oracle, seed)
    x, a, y = (np.asarray(oracle[k], dtype=np.float32) for k in ("X", "A", "Y"))
    settings_fit = dict(gaussian.fit)
    settings_fit["propensity_config"] = dict(gaussian.fit["propensity_config"])
    for field in ("n_estimators", "max_depth"):
        if settings[f"oracle_propensity_{field}"] > 0:
            settings_fit["propensity_config"][field] = settings[f"oracle_propensity_{field}"]
    if settings["oracle_num_epochs"] > 0:
        settings_fit["num_epochs"] = settings["oracle_num_epochs"]
    settings_fit["batch_size"] = None if settings["oracle_batch_size"] <= 0 else settings["oracle_batch_size"]
    truth_fn = oracle["propensity_true"]
    e1 = np.asarray(truth_fn(x), dtype=np.float32).reshape(-1)
    e1_eval = np.asarray(truth_fn(gaussian.xq), dtype=np.float32).reshape(-1)
    if (n_oracle != 20_000 or seed != 12345 or len(gaussian.xq) != 200 or len(e1) != len(a)
            or settings_fit["num_epochs"] != 2000):
        raise ValueError("Archived oracle configuration differs from the paper protocol")
    provenance = {
        "oracle_n": n_oracle, "oracle_seed": seed, "query_n": len(gaussian.xq),
        "query_seed": settings["eval_seed"], "n_folds": settings_fit["n_folds"],
        "num_epochs": settings_fit["num_epochs"], "batch_size": settings_fit["batch_size"],
        "archived_reference": "True propensity for training and evaluation; debiased rank-one endpoint",
        "source_sha256": {k: paired.sha256(paired.archive_file(project,k)) for k in
                          ("plot_n.py", "plot_n_debiased_summary_20260120_022747.json", "causal_bound.py",
                           "data_generating.py", "divergences.py", "utils.py")},
        "oracle_rows_sha256": paired.input_digest(x, a, y, gaussian.xq, e1),
    }
    print(json.dumps(provenance), flush=True)
    if args.preflight:
        return
    timer_wall, timer_cpu = time.perf_counter(), time.process_time()
    original_fit = module.fit_two_pass_do1_cached

    def report_fit(*args, **kwargs):
        start = time.process_time()
        result = original_fit(*args, **kwargs)
        print(f"Oracle {args[1]} complete, CPU seconds {time.process_time() - start:.1f}", flush=True)
        return result

    module.fit_two_pass_do1_cached = report_fit
    values = module._fit_bounds_for_divs(
        module.DebiasedCausalBoundEstimator, ["tight_kth"], list(paired.DIVERGENCES),
        x, a, y, gaussian.xq, gaussian.net, settings_fit, seed, "xgboost", "xgboost",
        prop_cache=None, e_eval=e1_eval, e_train_true=e1,
    )
    lo, up = values["tight_kth"]
    if np.shape(up) != (len(gaussian.xq),) or not np.any(np.isfinite(up)):
        raise ValueError("The archived oracle produced no usable upper endpoints")
    paired.atomic_npz(out / "archived_gaussian_oracle.npz",
                      lower=lo, upper=up, query=gaussian.xq, eval_true_propensity=e1_eval)
    provenance |= {
        "finite_upper_endpoints": int(np.sum(np.isfinite(up))),
        "elapsed_wall_s": time.perf_counter() - timer_wall,
        "elapsed_cpu_s": time.process_time() - timer_cpu,
        "oracle_sha256": paired.sha256(out / "archived_gaussian_oracle.npz"),
    }
    paired.atomic_text(out / "archived_gaussian_oracle.json", json.dumps(provenance, indent=2) + "\n")
    print(json.dumps(provenance), flush=True)


CAPTIONS = {
    "synthetic_ribbon": "Treated-arm conditional mean on a fixed set of 200 covariate points under Student's t₃ outcome noise. The ribbon gives mean fitted unadjusted intersection endpoints across 25 replicates with n=10,000, smoothed by the archived LOWESS procedure. The display uses covariate points with finite, ordered fitted endpoints in every replicate. The horizontal coordinate is the average estimated propensity.",
    "gaussian_sample_size": "Unadjusted intersection outcomes under Gaussian noise, from 25 paired replicates at each sample size. Penalized width uses mean width over finite positive-width intervals and empirical inclusion on all 200 fixed evaluation points. Upper-endpoint root mean squared error uses a common reference fit with n=20,000 and the true propensity. Curves give replicate means. The data record also retains the 2.5th and 97.5th percentiles.",
    "ihdp_ribbon": "Fitted treated-arm means on 200 fixed IHDP dataset rows. The ribbon gives the unadjusted intersection averaged over 25 fits with 500 training rows and five observed features. The dots are the benchmark-provided treated-arm mean on the original 25-feature data. Propensity is the out-of-fold estimate from the 747-row dataset.",
}
MODES = ("debiased", "naive")


def source_receipt(path, paired):
    manifest_path = path / "run_manifest.json"
    obj = json.loads(manifest_path.read_text())
    if (obj["status"], obj["query_treatment"], obj["replicates"]) != ("complete", 1, list(range(25))):
        raise ValueError("The prior paired rerun must be complete and use the manuscript's treated arm")
    return {"paired_manifest_sha256": paired.sha256(manifest_path), "paired_case_count": 200}


def archive_checkpoints(paired, source, design, size):
    for rep in range(25):
        p = source / "checkpoints" / design.name / f"{size}-{rep:03d}-archive.npz"
        x, a, y, truth, seed, _ = design.case(size, rep)
        with np.load(p) as checkpoint:
            recorded = str(checkpoint["input_digest"])
            rebuilt = paired.input_digest(x, a, y, design.xq, truth)
            if recorded != rebuilt or int(checkpoint["seed"]) != seed or not np.array_equal(checkpoint["truth"], truth):
                raise ValueError(f"Archive and release input mismatch at {p}")
            yield ({k: checkpoint[k] for k in checkpoint.files if k.endswith(("_intersection", "_query_scores"))},
                   {"replicate": rep, "size": size, "input_digest": rebuilt, "archive_sha256": paired.sha256(p)})


def ribbon(design, measurements, axis, *, smooth):
    truth = design.ihdp[2][design.eval_rows] if design.name == "ihdp" else design.case(10000, 0)[3]
    fitted = np.stack([item["debiased_intersection"] for item, _ in measurements]).astype(np.float64)
    valid = (np.isfinite(fitted).all(axis=-1) & (fitted[..., 0] < fitted[..., 1])).all(axis=0)
    subset = np.where(valid)[0]
    if not len(subset):
        raise ValueError(f"No fully eligible ribbon locations for {design.name}")
    order = subset[np.argsort(axis[subset])]
    x = axis[order]
    low, high = fitted[:, order].mean(axis=0).T
    reference = truth[order]
    output = {
        "raw_x": x.tolist(), "raw_lower": low.tolist(), "raw_upper": high.tolist(),
        "raw_reference": reference.tolist(), "eligible_queries": len(order),
        "mean_band_covered": int(np.sum((low <= reference) & (reference <= high))),
        "mean_width_first_quarter": float(np.mean((high - low)[:max(1, len(order)//4)])),
        "mean_width_last_quarter": float(np.mean((high - low)[-max(1, len(order)//4):])),
    }
    if smooth:
        settings = design.settings
        kwargs = dict(method=settings["smooth_method"], smooth_grid_n=settings["smooth_grid_n"],
                      window=settings["smooth_window"], spline_k=settings["spline_k"],
                      spline_s=settings["spline_s"], lowess_frac=settings["lowess_frac"],
                      lowess_it=settings["lowess_it"])
        xmid, mid = design.module.smooth_xy(x, (low + high) / 2, **kwargs)
        xhalf, log_half = design.module.smooth_xy(x, np.log(np.clip((high - low) / 2, 1e-6, None)), **kwargs)
        xref, ref = design.module.smooth_xy(x, reference, **kwargs)
        half = np.exp(np.interp(xmid, xhalf, log_half))
        xs, lo, hi, tr = xmid, mid-half, mid+half, np.interp(xmid, xref, ref)
    else:
        xs, lo, hi, tr = x, low, high, reference
    output.update(x=xs.tolist(), lower=lo.tolist(), upper=hi.tolist(), reference=tr.tolist())
    output["plot_reference_in_band"] = int(np.sum((lo <= tr) & (tr <= hi)))
    return output


def measure_curves(paired, source, design, oracle=None):
    output = {mode: [] for mode in MODES}
    provenance = []
    for size in paired.SIZES["gaussian"]:
        groups = {mode: [] for mode in MODES}
        for data, receipt in archive_checkpoints(paired, source, design, size):
            provenance.append(receipt)
            *_, truth, _, _ = design.case(size, receipt["replicate"])
            for mode in MODES:
                low, high = data[mode+"_intersection"].astype(np.float64).T
                valid = np.isfinite(low) & np.isfinite(high) & (low < high)
                measures = design.module.compute_v2_metrics(low, high, valid, truth, "mean", .05)
                row = {"penalized_width": measures["score"], "coverage": measures["coverage_uncond"],
                       "finite_interval_fraction": measures["valid_rate"]}
                if oracle is not None:
                    row["rmse"] = design.module._rmse(high, oracle)
                    row["rmse_common_finite_query_count"] = int(np.sum(np.isfinite(high) & np.isfinite(oracle)))
                groups[mode].append(row)
        for mode, group in groups.items():
            aggregate = {"n": size}
            for metric in group[0]:
                vals = np.array([row[metric] for row in group])
                usable = vals[np.isfinite(vals)]
                if not len(usable):
                    raise ValueError(f"No finite {metric} values for n={size}, {mode}")
                p025, p975 = np.quantile(usable, [.025, .975])
                aggregate[metric] = {"mean":float(np.mean(usable)), "lower_percentile":float(p025),
                                     "upper_percentile":float(p975), "reps_used":len(usable)}
            output[mode].append(aggregate)
    return output, provenance


def collect_points(args):
    project, out = args.project.resolve(), args.outdir.resolve()
    receipt = source_receipt(args.paired_results, paired) if args.paired_results else {"paired_case_count": 200}
    out.mkdir(parents=True,exist_ok=True)
    archive = paired.load_archived_inputs(project, out)
    gaussian, t3, ihdp = [paired.Design(n, project, archive) for n in ("gaussian", "t3", "ihdp")]
    oracle_path = out / "archived_gaussian_oracle.npz"
    oracle_metrics = None
    if not args.prepare_without_rmse:
        oracle_metrics = json.loads((out / "archived_gaussian_oracle.json").read_text())
        if paired.sha256(oracle_path) != oracle_metrics["oracle_sha256"]:
            raise ValueError("Oracle output differs from its recorded provenance")
        with np.load(oracle_path) as model:
            if not np.array_equal(model["query"], gaussian.xq):
                raise ValueError("Oracle and experiment evaluation arrays do not match")
            oracle = model["upper"]
    else:
        oracle = None
    sample_size, case_receipts = measure_curves(paired, args.archive_workspace, gaussian, oracle)
    t3_cases = list(archive_checkpoints(paired, args.archive_workspace, t3, 10000))
    t3_scores = []
    for row, _ in t3_cases:
        values = row["debiased_query_scores"]
        if (not np.all(values == values[0,0]) or np.min(values) <= t3.fit["eps_propensity"]
                or np.max(values) >= 1 - t3.fit["eps_propensity"]):
            raise ValueError("Recreating the t3 axis requires unaltered, shared fold propensity predictions")
        t3_scores.append(values[0,0].mean(axis=0))
    t3_propensity = np.mean(t3_scores, axis=0)
    ihdp_cases = list(archive_checkpoints(paired, args.archive_workspace, ihdp, 500))
    a, _, _, x = ihdp.ihdp
    cache = ihdp.module.prefit_propensity_cache(
        X=x, A=a, propensity_model="xgboost", propensity_config=ihdp.fit["propensity_config"],
        n_folds=ihdp.fit["n_folds"], seed=ihdp.settings["base_seed"] + 10**6 + 777,
        eps_propensity=ihdp.fit["eps_propensity"],
    )
    ihdp_propensity = cache["e1_oof"][ihdp.eval_rows]
    t3_chart = ribbon(t3, t3_cases, t3_propensity, smooth=True)
    ihdp_chart = ribbon(ihdp, ihdp_cases, ihdp_propensity, smooth=False)
    metadata = {
        "status": "paper-preview" if oracle is None else "complete",
        "replicates_per_condition": 25,
        "query_n": 200,
        "method": "unadjusted eligible rank-one intersection of five f-divergence fits",
        "data_origin": "25 rerun seeds per condition using archived source and settings; original R100 numerical tabulations are unavailable",
        "paper_caption": CAPTIONS,
        "gaussian_sample_size": sample_size, "synthetic_ribbon": t3_chart, "ihdp_ribbon": ihdp_chart,
        "provenance": receipt | {
            "oracle": oracle_metrics, "gaussian_checkpoints": case_receipts,
            "student_t3_checkpoints": [r for _, r in t3_cases],
            "ihdp_checkpoints": [r for _, r in ihdp_cases],
            "ihdp_data_sha256": paired.sha256(project / "ihdp_data/ihdp_npci_1.csv"),
            "source_sha256": {k: paired.sha256(paired.archive_file(project,k)) for k in
                (name for script, summary in paired.SCRIPTS.values() for name in (script + '.py', summary))},
        },
    }
    paired.atomic_text(out / "manuscript-plot-points.json",
                       json.dumps(metadata, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
    for name,d in (("synthetic",t3_chart),("ihdp",ihdp_chart)):
        print(name, d["eligible_queries"], d["mean_band_covered"], d["plot_reference_in_band"],
              d["mean_width_first_quarter"], d["mean_width_last_quarter"])
    for mode, rows in sample_size.items():
        print(mode, [(row["n"], round(row["penalized_width"]["mean"], 4),
                      None if "rmse" not in row else round(row["rmse"]["mean"], 4)) for row in rows])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project", default=paired.REPO, type=Path)
    p.add_argument("--outdir", type=Path, required=True)
    sub = p.add_subparsers(dest="command", required=True)
    oracle = sub.add_parser("oracle", help="Fit the large reference using true propensities")
    oracle.add_argument("--preflight", action="store_true")
    collect = sub.add_parser("collect", help="Verify and reconstruct figure coordinates from all 200 archival-fit cases")
    collect.add_argument("--archive-workspace", required=True, type=Path, help="Checkpoint directory from run_paired.py --stage archive")
    collect.add_argument("--paired-results", type=Path, help="Optional provenance for a completed paired solver comparison")
    collect.add_argument("--prepare-without-rmse", action="store_true", help="Make a fitted-interval preview before the oracle is ready")
    args = p.parse_args()
    if args.command == "oracle":
        fit_oracle(args)
    else:
        collect_points(args)


if __name__ == "__main__":
    main()
