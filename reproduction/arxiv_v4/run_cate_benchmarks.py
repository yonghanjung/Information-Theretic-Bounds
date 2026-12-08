"""Two-arm CATE intervals and shared bootstrap for known-truth benchmarks."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
import sys
import time
import os
import subprocess
from datetime import datetime, timezone
from zipfile import ZipFile
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import run_paired as paired

def configure(args):
    global project, ORACLE_DATA, OUTPUT, PUBLIC_CACHE
    project = args.project.resolve()
    ORACLE_DATA = args.data_dir.resolve()
    OUTPUT = args.outdir.resolve()
    PUBLIC_CACHE = args.public_cache.resolve() if args.public_cache else ORACLE_DATA
    OUTPUT.mkdir(parents=True, exist_ok=True)


runfile = Path(paired.__file__).resolve()
DIVERGENCES = paired.DIVERGENCES
SEED = 284317
DATASETS = (
    "bounded_bernoulli", "probit_sine", "ihdp", "ihdp_official", "acic2016",
    "csuite_backdoor", "csuite_weak", "csuite_mixed", "twins_strata", "income_strata", "news",
)
CSUITE_DATA = {
    "csuite_backdoor": ("csuite.zip", "large_backdoor_binary_t"),
    "csuite_weak": ("csuite-weak.zip", "weak_arrows_binary_t"),
    "csuite_mixed": ("csuite-mixed.zip", "mixed_confounding"),
}
CSUITE_GENERATOR = "https://github.com/microsoft/causica/blob/b3c79a01f30f44ed36c582ffe2b4522058d82a73/causica/data_generation/csuite/simulate.py"


def sigmoid(t):
    return (1 + np.exp(-t)) ** -1


def sample_indices(n, seed, train_n, query_n):
    if train_n + query_n > n:
        raise ValueError("Insufficient disjoint observations")
    perm = np.random.default_rng(seed).permutation(n)
    return perm[:train_n], perm[train_n:train_n + query_n]


def array_hash(*arrays):
    h = hashlib.sha256()
    for a in arrays:
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def verify_public_data(sources):
    """Require the recorded release bytes for each benchmark input."""
    registry = json.loads(Path(__file__).with_name("data-sources.json").read_text())
    expected = {Path(item["path"]).name: item["sha256"] for item in registry}
    for name, digest in sources.items():
        base = Path(name).name
        if base in expected and digest != expected[base]:
            raise ValueError(f"Public release checksum mismatch: {name}")


def load_news(rep,n,q,seed):
    local=ORACLE_DATA/"news.zip"
    digest=paired.sha256(local)
    if digest!="d789befee375d88fee22207dab1439b09d2656809008cca429a9fe1ee619bca0":
        raise ValueError("Unexpected NEWS archive")
    stem=f"csv/topic_doc_mean_n5000_k3477_seed_{rep+1}.csv"
    with ZipFile(local) as z:
        with z.open(stem+".x") as fx:
            nrow,ncol,sentinel=map(int,fx.readline().decode().strip().split(","))
            rows,columns,values=np.loadtxt(fx,delimiter=",",unpack=True)
        with z.open(stem+".y") as fy:
            row_data=np.loadtxt(fy,delimiter=",")
    if nrow!=5000 or ncol!=3477 or row_data.shape!=(nrow,5):
        raise ValueError("Unexpected NEWS schema")
    train, query=sample_indices(nrow,seed,n,q)
    from scipy.sparse import coo_matrix
    sparse=coo_matrix((values,(rows.astype(int)-1,columns.astype(int)-1)),shape=(nrow,ncol)).tocsr()
    return sparse[train].toarray(),row_data[train,0],row_data[train,1],sparse[query].toarray(),row_data[query,3:5],{
        "target":"released noise-free conditional potential outcome mean surfaces on all 3477 count features",
        "source":{str(local):digest},"source_url":"https://www.fredjo.com/files/NEWS_csv.zip",
        "official_world":rep+1,"train_indices_sha256":array_hash(train),
        "query_indices_sha256":array_hash(query),"feature_dimension":ncol,
    }


def load_csuite(name, n, q, seed):
    local, official = CSUITE_DATA[name]
    source = ORACLE_DATA / local
    with ZipFile(source) as archive:
        with archive.open("train.csv") as f:
            train = np.loadtxt(f, delimiter=",")
        with archive.open("test.csv") as f:
            query = np.loadtxt(f, delimiter=",")
    rng = np.random.default_rng(seed)
    train_ids = rng.permutation(len(train))[:n]
    query_ids = rng.permutation(len(query))[:q]
    train, query = train[train_ids], query[query_ids]
    if name == "csuite_mixed":
        a, y, covars = 0, 1, slice(2,9)
        base = -1.5-query[:,2]+1-query[:,3]-query[:,4]+.5+query[:,7]-1+query[:,8]
        means = np.column_stack([np.tanh(3*t+base)-.12 for t in (0,1)])
        generator_lines = "L972-L1050"
    elif name == "csuite_weak":
        a, y, covars = 7, 8, slice(0,7)
        base = .1*query[:,:6].sum(axis=1)+.5*query[:,6]+1
        means = np.column_stack([np.logaddexp(0,base+.7*t)-2 for t in (0,1)])
        generator_lines = "L655-L733"
    else:
        a, y, covars = 7, 8, slice(0,7)
        means = np.column_stack([-np.logaddexp(0,(-query[:,6]*1.3+t)/3+1)+2 for t in (0,1)])
        generator_lines = "L559-L653"
    return train[:,covars],train[:,a],train[:,y],query[:,covars],means,{
        "target":"analytic conditional mean surfaces from the official released SCM",
        "split":"independently selected rows from official observational train and test sets",
        "release":f"https://github.com/microsoft/csuite/releases/download/v0.1/csuite_{official}.zip",
        "generator":f"{CSUITE_GENERATOR}#{generator_lines}","source":{str(source):paired.sha256(source)},
        "train_indices_sha256":array_hash(train_ids),"query_indices_sha256":array_hash(query_ids),
    }


def load_strata(name, n, seed):
    rng=np.random.default_rng(seed)
    data=ORACLE_DATA
    if name=="twins_strata":
        source=data/"twins.csv"
        df=pd.read_csv(source)
        a=df["T"].to_numpy()
        means=df[["y0","y1"]].to_numpy()
        x=df["data_year"].to_numpy(int)
        assignment="published binary observational construction"
        labels=["Birth year code 0","Birth year code 1","Birth year code 2"]
        public="https://raw.githubusercontent.com/shalit-lab/Benchmarks/master/Twins/Final_data_twins.csv"
    else:
        source=data/"income.zip"
        basenames=["IncomeSCM-1.0.CATE_no.csv","IncomeSCM-1.0.CATE_full.csv"]
        with ZipFile(source) as zipfile:
            with zipfile.open(basenames[0]) as f0, zipfile.open(basenames[1]) as f1:
                d0,d1=pd.read_csv(f0),pd.read_csv(f1)
        pre=[c for c in d0 if c not in ("studies","income")]
        if not d0[pre].equals(d1[pre]):
            raise ValueError("IncomeSCM intervention cohorts do not pair")
        x=np.digitize(d0["education-num"].to_numpy(),[10,13])
        means=np.column_stack([d0["income"]/10000,d1["income"]/10000])
        a=rng.binomial(1,np.array([.30,.50,.70])[x])
        assignment="new binary observational assignment on matched released intervention cohorts"
        labels=["Education years ≤9","Education years 10–12","Education years ≥13"]
        public="https://github.com/Healthy-AI/IncomeSCM"
    train=rng.permutation(len(a))[:n]
    reference=np.ones(len(a),bool)
    reference[train]=False
    strata=np.arange(3)
    pairs=np.column_stack([np.asarray([(means[reference & (x==s),t]).mean() for s in strata]) for t in (0,1)])
    y=means[np.arange(len(a)),a.astype(int)]
    return x[train,None],a[train],y[train],strata[:,None],pairs,{
      "target":"held-out empirical stratum mean contrast from paired potential outcome records",
      "reference_type":"paired-outcome stratum reference; distinct from oracle conditional risk",
      "strata":labels,"reference_counts":[int((reference & (x==s)).sum()) for s in strata],
      "assignment":assignment,"public_source":public,"source":{str(source):paired.sha256(source)},
      "train_indices_sha256":array_hash(train),
    }


def design_data(name, rep, n, q, design):
    seed = SEED + rep
    if name == "bounded_bernoulli":
        rng = np.random.default_rng(seed)
        x = rng.uniform(-2, 2, size=(n + q, 3))
        u = rng.binomial(1, .5, n + q)
        a = rng.binomial(1, sigmoid(-.15 + .48*x[:, 0] + .35*x[:, 1] + 1.1*u))
        reg = lambda v,t: -.45 + .5*x[:, 0] - .25*x[:, 1] + .7*v + t*(.15 + .8*x[:, 0])
        y = rng.binomial(1, sigmoid(reg(u, a)))
        truth = np.column_stack([.5 * (sigmoid(reg(0,t)) + sigmoid(reg(1,t))) for t in (0,1)])
        return x[:n], a[:n], y[:n], x[n:], truth[n:], {"target": "analytic conditional Bernoulli means", "bounded_support": [0,1]}
    if name == "probit_sine":
        source = design.synthetic(n, seed)
        query = design.synthetic(q, seed + 1_000_000)["X"]
        truth = np.column_stack([source["GroundTruth"](arm,query) for arm in (0,1)])
        return source["X"], source["A"], source["Y"], query, truth, {"target": "analytic conditional potential outcome means"}
    if name == "news":
        return load_news(rep,n,q,seed)
    if name in CSUITE_DATA:
        return load_csuite(name,n,q,seed)
    if name in ("twins_strata","income_strata"):
        return load_strata(name,n,seed)
    if name == "ihdp_official":
        root=PUBLIC_CACHE
        train_file=root/"ihdp_npci_1-100.train.npz"
        test_file=root/"ihdp_npci_1-100.test.npz"
        with np.load(train_file) as tr, np.load(test_file) as te:
            idx=np.random.default_rng(seed).permutation(tr["x"].shape[0])[:n]
            rows=np.arange(te["x"].shape[0])
            t=tr["t"][idx,rep]
            y=tr["yf"][idx,rep]
            x=tr["x"][idx,:,rep]
            xq=te["x"][rows,:,rep]
            expected=np.column_stack((te["mu0"][rows,rep],te["mu1"][rows,rep]))
        return x,t,y,xq,expected,{
          "target":"official semi-synthetic conditional mean surfaces on all 25 covariates",
          "official_replication":rep+1,"split":"500 of 672 official training, all 75 official held-out",
          "source":{str(p):paired.sha256(p) for p in (train_file,test_file)},
          "train_indices_sha256":array_hash(idx),"query_indices_sha256":array_hash(rows),
        }
    if name == "ihdp":
        path = project / "ihdp_data" / f"ihdp_npci_{[1,10][rep%2]}.csv"
        frame = design.module.load_ihdp_csv(str(path))
        x = frame[[f"x{k}" for k in range(1,26)]].to_numpy(float)
        a, y = frame["treatment"].to_numpy(), frame["y_factual"].to_numpy()
        means = frame[["mu0","mu1"]].to_numpy()
        files = [path]
        target = "benchmark conditional mean surfaces on all 25 covariates"
    elif name == "acic2016":
        root = PUBLIC_CACHE / "acic2016"
        files = [root/"x.csv", root/f"zymu_{rep%10+1}.csv"]
        observed, z = (pd.read_csv(p) for p in files)
        if len(observed)!=len(z):
            raise ValueError("ACIC observations and reference rows do not align")
        x = pd.get_dummies(observed, dummy_na=True).to_numpy(float)
        a = z["z"].to_numpy()
        y = np.where(a==1,z["y1"],z["y0"])
        means = z[["mu0","mu1"]].to_numpy()
        target = "benchmark conditional mean surfaces on all pre-treatment covariates"
    else:
        raise ValueError(name)
    train, query = sample_indices(len(a),seed,n,q)
    med = np.nanmedian(x[train],axis=0)
    med = np.where(np.isfinite(med),med,0)
    x = np.where(np.isnan(x),med[None,:],x)
    return x[train], a[train], y[train], x[query], means[query], {
        "target": target, "source": {str(p): paired.sha256(p) for p in files},
        "train_indices_sha256": array_hash(train), "query_indices_sha256": array_hash(query),
    }


def v4_arm_endpoints(v4, design, x, a, y, query, seed):
    from fbound.estimators.causal_bound import prefit_propensity_cache, _predict_proba_class1
    from fbound.utils.models import make_regressor

    fit, net = dict(design.fit), dict(design.net, lambda_min=.01)
    fit.setdefault("early_stop_patience", 15)
    cache = prefit_propensity_cache(x,a,"xgboost",fit["propensity_config"], fit["n_folds"],seed,fit["eps_propensity"])
    splits = cache["splits"]
    score_pairs = [(cache["e1_oof"][held],
                    np.clip(_predict_proba_class1(model,query.astype(np.float64)),
                            fit["eps_propensity"], 1-fit["eps_propensity"]))
                   for (_,held),model in zip(splits,cache["models"],strict=True)]
    out = np.full((len(query),2,len(DIVERGENCES),2), np.nan)
    errors = {}
    for j,divergence in enumerate(DIVERGENCES):
        seen_dual, seen_pseudo = {}, {}
        for arm in (1,0):
            dual_counter = pseudo_counter = 0
            def fit_joint_dual(xx, aa, yy, ee, which):
                nonlocal dual_counter
                k = dual_counter
                dual_counter += 1
                key = (k, which, array_hash(xx,aa,yy,ee))
                if key not in seen_dual:
                    function = v4.make_default_dual_solver(net,fit,seed=seed+20_000+k//2)
                    seen_dual[key] = function(xx,aa,yy,ee,which)
                return seen_dual[key]
            def fit_pseudo(xx, aa, z):
                nonlocal pseudo_counter
                k = pseudo_counter
                pseudo_counter += 1
                key = (k,array_hash(xx,aa,z))
                if key in seen_pseudo:
                    return seen_pseudo[key]
                if np.bincount(aa,minlength=2).min()<fit.get("min_valid_per_action",5):
                    raise v4.UndefinedFit("insufficient held-out treatment data")
                model=make_regressor("xgboost",config=fit["m_config"],seed=seed+30_000+k//2)
                model.fit(np.column_stack((aa,xx)),z)
                def predict(xq, aq):
                    return model.predict(np.column_stack((aq,xq)))
                seen_pseudo[key]=predict
                return predict
            try:
                out[:,arm,j] = v4.cross_fit_endpoints_many(
                   y,a,x,query_a=arm,query_x=query,fit_dual=fit_joint_dual,fit_pseudo_outcome=fit_pseudo,
                   divergences=(divergence,), seed=seed, splits=splits, fold_propensities=score_pairs,
                )[:,0]
            except v4.UndefinedFit as exc:
                errors[f"{divergence}:{arm}"]=str(exc)
    return out,errors


def cate_interval(arms):
    """Map (.., arm 0/1, endpoint L/U) to the CATE interval."""
    control, treated = arms[..., 0, :], arms[..., 1, :]
    valid = np.isfinite(arms).all(axis=(-2,-1))
    empty = valid & ((control[...,0]>control[...,1]) | (treated[...,0]>treated[...,1]))
    lower,upper = treated[...,0]-control[...,1], treated[...,1]-control[...,0]
    extra = empty & (lower<=upper)
    lower[extra]=1
    upper[extra]=0
    return np.column_stack((np.where(valid,lower,np.nan),np.where(valid,upper,np.nan)))


def arm_intersection(bands):
    return np.stack((bands[...,0].max(axis=-1),bands[...,1].min(axis=-1)),axis=-1)


def metrics_and_rows(records, truth, name, rep, seconds, truth_arms, x, fit_elapsed):
    out=[]; qout=[]
    for method, bounds in records.items():
        valid=np.isfinite(bounds).all(axis=1)&(bounds[:,0]<=bounds[:,1])
        width=bounds[valid,1]-bounds[valid,0]
        covered=(bounds[:,0]<=truth)&(truth<=bounds[:,1])
        whole=np.isneginf(bounds[:,0])&np.isposinf(bounds[:,1])
        empty=np.isfinite(bounds).all(axis=1)&(bounds[:,0]>bounds[:,1])
        undefined=np.isnan(bounds).any(axis=1)
        out.append(dict(dataset=name,replicate=rep,method=method,queries=len(truth),
            coverage=float(covered.mean()),mean_finite_width=float(width.mean()) if valid.any() else None,
            finite_share=float(valid.mean()),empty_share=float(empty.mean()),whole_line_share=float(whole.mean()),
            undefined_share=float(undefined.mean()),cpu_s_fit=fit_elapsed,
            cpu_s_joint_family_calibration=seconds if method.startswith("calibrated") else 0.0))
        for i in range(len(truth)):
            qout.append(dict(dataset=name,replicate=rep,method=method,query=i,x0=x[i,0],truth=truth[i],
                truth_arm0=truth_arms[i,0],truth_arm1=truth_arms[i,1],lower=bounds[i,0],upper=bounds[i,1],
                covered=int(covered[i]),finite=int(valid[i]),whole_line=int(whole[i]),empty=int(empty[i]),undefined=int(undefined[i])))
    return out,qout


def run(args):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    overlay_dir=OUTPUT/"archived-inputs"
    overlay_dir.mkdir(exist_ok=True)
    legacy=paired.load_archived_inputs(project,overlay_dir)
    v4=paired.load_v4(project/"src/fbound/estimators/v4.py")
    fit_design=paired.Design("ihdp" if args.dataset in ("ihdp","ihdp_official") else "gaussian",project,legacy)
    x,a,y,q,truth_arms,source=design_data(args.dataset,args.rep,args.n,args.q,fit_design)
    verify_public_data(source.get("source", {}))
    a=a.astype(np.int32)
    truth=truth_arms[:,1]-truth_arms[:,0]
    signature=array_hash(x,a,y,q,truth_arms)
    fit_identity=fit_fingerprint()
    output=OUTPUT/f"{args.dataset}-{args.rep:02d}-n{len(a)}-q{len(q)}"
    output.mkdir(exist_ok=True)
    seed=int(np.random.SeedSequence((SEED,args.rep,args.n,len(q))).generate_state(1)[0])
    schedule=[np.arange(len(a)),*paired.bootstrap_rows(len(a),args.bootstrap,seed)]
    modalities=[]
    individual_cpu=[]
    if len(a)!=args.n or len(q)==0 or not np.isin(a,[0,1]).all() or np.min(np.bincount(a,minlength=2))<10:
        raise ValueError("Invalid observational sample or insufficient treatment support")
    if not np.isfinite(truth_arms).all() or truth_arms.shape!=(len(q),2):
        raise ValueError("Two finite reference arm means required at each validation query")
    wall_start=time.perf_counter()
    for draw,rows in enumerate(schedule):
        checkpoint=output/f"draw-{draw:03d}.npz"
        row_hash=array_hash(rows)
        if checkpoint.is_file():
            with np.load(checkpoint) as d:
                if (str(d["signature"])!=signature or str(d["row_hash"])!=row_hash
                        or str(d["fit_identity"])!=fit_identity):
                    raise ValueError("Data/checkpoint mismatch")
                b,t=d["bounds"],float(d["cpu"])
        else:
            cpu=time.process_time()
            b,fail=v4_arm_endpoints(v4,fit_design,x[rows],a[rows],y[rows],q,seed)
            t=time.process_time()-cpu
            paired.atomic_npz(checkpoint,bounds=b,cpu=t,failures=json.dumps(fail),signature=signature,row_hash=row_hash,fit_identity=fit_identity)
            print(args.dataset,args.rep,"draw",draw,"CPU s",round(t,2),fail,flush=True)
        modalities.append(b)
        individual_cpu.append(t)
    if args.bootstrap==0:
        return
    stack=np.asarray(modalities)
    original=stack[0]
    extended=original.copy()
    whole=np.zeros(len(q),bool)
    fallback={}
    cpu=time.process_time()
    for j in range(len(q)):
        entries=iter(zip(schedule,stack[:,j].reshape(len(schedule),-1,2),strict=True))
        def replay(rows,_a,_x):
            expected,value=next(entries)
            if not np.array_equal(rows,expected):
                raise ValueError("Bootstrap replay differs")
            return value
        report=v4.intersection(schedule[0],schedule[0],None,fit_endpoints=replay,alpha=.05,
                               n_boot=args.bootstrap,n_gaussian=args.mc,seed=seed)
        if report.margins is None:
            whole[j]=True
            fallback[report.failure]=fallback.get(report.failure,0)+1
        else:
            margins=report.margins.reshape(2,len(DIVERGENCES),2)
            extended[j,...,0]-=margins[...,0]
            extended[j,...,1]+=margins[...,1]
    family_cpu=sum(individual_cpu[1:])+(time.process_time()-cpu)
    records={}
    for k,div in enumerate(DIVERGENCES):
        records[f"raw:{div}"]=cate_interval(original[:,:,k])
        adjusted=cate_interval(extended[:,:,k])
        adjusted[whole]=np.nan
        records[f"calibrated:{div}"]=adjusted
    records["raw:intersection"]=cate_interval(arm_intersection(original))
    aggregated=cate_interval(arm_intersection(extended))
    aggregated[whole]=[-np.inf,np.inf]
    records["calibrated:intersection"]=aggregated
    result,querydata=metrics_and_rows(records,truth,args.dataset,args.rep,family_cpu,truth_arms,q,individual_cpu[0])
    paired.atomic_text(output/f"metrics-B{args.bootstrap}.csv",paired.csv_string(result))
    paired.atomic_text(output/f"queries-B{args.bootstrap}.csv",paired.csv_string(querydata))
    paired.atomic_text(output/f"manifest-B{args.bootstrap}.json",json.dumps({
       "design":args.dataset,"replicate":args.rep,"n":len(a),"q":len(q),"bootstrap":args.bootstrap,"mc":args.mc,
       "seed":seed,"target_and_inputs":source,"fallback":fallback,"data_sha256":signature,
       "training_arm_counts":np.bincount(a,minlength=2).tolist(),
       "fit_identity":fit_identity,
       "network":dict(fit_design.net,lambda_min=.01),
       "fit_config":dict({"early_stop_patience":15},**fit_design.fit),
       "coverage_scope":{
           "nominal_level":.95,"calibration":"pointwise at each fixed query",
           "measured":"empirical containment of the supplied held-out reference",
           "bounded_target_scope": "Only outcomes with a bounded theoretical support meet that condition by construction",
       },
       "family_cpu_s":family_cpu,"wall_since_this_invocation":time.perf_counter()-wall_start,
       "solver_sha256":paired.EXPECTED_V4_SHA,
       "calibration":"One common one-sided Gaussian quantile across 20 signed coordinates at each query. CATE obtained by subtracting arm-specific intervals.",
    },indent=2,sort_keys=True)+"\n")
    print(json.dumps(result[-2:]),flush=True)



SUITE = {
    "bounded_bernoulli": ("analytic",200),
    "probit_sine": ("analytic",200),
    "ihdp_official": ("benchmark_surface",75),
    "acic2016": ("benchmark_surface",200),
    "csuite_backdoor": ("analytic",200),
    "csuite_weak": ("analytic",200),
    "csuite_mixed": ("analytic",200),
    "twins_strata": ("empirical_stratum",3),
    "income_strata": ("empirical_stratum",3),
    "news": ("benchmark_surface",200),
}
def now():
    return datetime.now(timezone.utc).isoformat()


def fingerprint(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def build_plan(args):
    selected = list(SUITE)
    if args.dataset:
        selected = args.dataset
    if len(set(selected)) != len(selected):
        raise ValueError("Dataset must appear once")
    v4 = project/"src/fbound/estimators/v4.py"
    if fingerprint(v4) != paired.EXPECTED_V4_SHA:
        raise ValueError("The frozen v4 source changed")
    source_files = [runfile, v4]
    context_files = ("causal_bound.py", "data_generating.py", "divergences.py", "utils.py",
                     "plot_n.py", "plot_idhp_ribbon.py")
    source_files.extend(paired.archive_file(project,f) for f in context_files)
    for dataset in selected:
        if dataset in CSUITE_DATA:
            source_files.append(ORACLE_DATA/CSUITE_DATA[dataset][0])
        elif dataset=="news":
            source_files.append(ORACLE_DATA/"news.zip")
        elif dataset=="twins_strata":
            source_files.append(ORACLE_DATA/"twins.csv")
        elif dataset=="income_strata":
            source_files.append(ORACLE_DATA/"income.zip")
        elif dataset=="ihdp_official":
            source_files.extend(PUBLIC_CACHE/f"ihdp_npci_1-100.{side}.npz" for side in ("train","test"))
        elif dataset=="acic2016":
            source_files.append(PUBLIC_CACHE/"acic2016/x.csv")
            source_files.extend(PUBLIC_CACHE/"acic2016"/f"zymu_{j}.csv"
                                for j in range(1,min(10,args.repetitions)+1))
    sources = {str(path):fingerprint(path) for path in source_files}
    verify_public_data(sources)
    plan = {
        "runner_sha256": fingerprint(Path(__file__)),
        "sources": sources,
        "seed_root": SEED,"n":500,"repetitions":args.repetitions,"bootstrap":args.bootstrap,"gaussian_draws":4096,"alpha":.05,
        "datasets":[{"id":d,"reference_type":SUITE[d][0],"queries":SUITE[d][1]} for d in selected],
        "ihdp":"Distinct official NPZ worlds, 500 of their 672 training rows, 75 official test rows",
        "acic2016":"10 released worlds rotated over repeat IDs; training/query sets are disjoint within each split",
        "strata":"Twins and IncomeSCM empirical targets are reported in their own table, not pooled with conditional mean surfaces",
    }
    expected = json.dumps(plan,indent=2,sort_keys=True)+"\n"
    plan_path=OUTPUT/"suite-plan.json"
    if plan_path.is_file() and plan_path.read_text()!=expected:
        raise ValueError("Existing plan differs from requested immutable suite")
    if not plan_path.is_file():
        paired.atomic_text(plan_path,expected)
    return plan


def read_case(dataset,rep,q,bootstrap):
    case=OUTPUT/f"{dataset}-{rep:02d}-n500-q{q}"
    paths={k:case/f"{k}-B{bootstrap}.{extension}"
           for k,extension in (("manifest","json"),("metrics","csv"),("queries","csv"))}
    if not all(path.is_file() for path in paths.values()):
        return None
    spec=json.loads(paths["manifest"].read_text())
    for key,value in (("design",dataset),("replicate",rep),("n",500),("q",q),("bootstrap",bootstrap),
                      ("mc",4096),("solver_sha256",paired.EXPECTED_V4_SHA)):
        if spec[key]!=value:
            raise ValueError(f"{case} has invalid identity for {key}")
    if spec.get("fit_identity") != fit_fingerprint():
        raise ValueError(f"{case} has a stale fit fingerprint")
    if not all((case/f"draw-{i:03d}.npz").is_file() for i in range(bootstrap+1)):
        raise ValueError(f"{case} lacks verified draw banks")
    with paths["metrics"].open() as f:
        rows=list(csv.DictReader(f))
    if len(rows)!=12 or {r["method"] for r in rows}!={f"{s}:{d}" for s in ("raw","calibrated") for d in (*DIVERGENCES,"intersection")}:
        raise ValueError(f"{case} does not have expected methods")
    for r in rows:
        if r["dataset"]!=dataset or int(r["replicate"])!=rep or int(r["queries"])!=q:
            raise ValueError(f"{case} has inconsistent observation counts")
        classes=[float(r[k]) for k in ("finite_share","empty_share","whole_line_share","undefined_share")]
        if any(not 0<=x<=1 for x in classes) or abs(sum(classes)-1)>1e-9:
            raise ValueError(f"{case} has inconsistent interval classification")
    return rows


def summarize(rows):
    from collections import defaultdict
    grouped=defaultdict(list)
    for row in rows:
        grouped[(row["dataset"],row["method"])].append(row)
    result=[]
    for (dataset,method),rs in sorted(grouped.items()):
        q=sum(int(r["queries"]) for r in rs)
        total_finite=sum(float(r["finite_share"])*int(r["queries"]) for r in rs)
        width=sum(float(r["finite_share"])*int(r["queries"])*float(r["mean_finite_width"] or 0) for r in rs)
        row={
            "dataset":dataset,"reference_type":SUITE[dataset][0],"method":method,
            "replicates":len(rs),"total_queries":q,
            "mean_finite_width":width/total_finite if total_finite else None,
        }
        for k in ("coverage","finite_share","empty_share","whole_line_share","undefined_share"):
            row[k]=sum(int(r["queries"])*float(r[k]) for r in rs)/q
        row["mean_cpu_s_fit_all_divergences_both_arms"]=sum(float(r["cpu_s_fit"]) for r in rs)/len(rs)
        row["mean_cpu_s_joint_bootstrap_and_calibration"]=sum(float(r["cpu_s_joint_family_calibration"]) for r in rs)/len(rs)
        result.append(row)
    return result


def publish(plan, failures, started):
    rows=[];completed={}
    for cell in plan["datasets"]:
        dataset,q=cell["id"],cell["queries"]
        complete=0
        for rep in range(plan["repetitions"]):
            subset=read_case(dataset,rep,q,plan["bootstrap"])
            if subset is not None:
                rows.extend(subset)
                complete+=1
        completed[dataset]=complete
    expected=len(completed)*plan["repetitions"]
    total=sum(completed.values())
    status="complete" if total==expected else "incomplete" if failures else "running"
    live=OUTPUT/"published"
    live.mkdir(exist_ok=True)
    by_rep=paired.csv_string(rows)
    aggregate=paired.csv_string(summarize(rows))
    paired.atomic_text(live/"cate_results.csv",by_rep)
    paired.atomic_text(live/"cate_summary.csv",aggregate)
    metadata=plan|{"status":status,"started_utc":started,"updated_utc":now(),"expected":expected,
       "completed":total,"completed_by_dataset":completed,"record_rows":len(rows),"failures":failures,
       "manifest_sha256":fingerprint(OUTPUT/"suite-plan.json"),
       "output_sha256":{"cate_results.csv":fingerprint(live/"cate_results.csv"),
                        "cate_summary.csv":fingerprint(live/"cate_summary.csv")}}
    paired.atomic_text(live/"cate_manifest.json",json.dumps(metadata,indent=2,sort_keys=True)+"\n")
    print(metadata["updated_utc"],status,total,expected,completed,flush=True)



def fit_fingerprint():
    import inspect
    source=inspect.getsource(v4_arm_endpoints).encode()
    all_inputs=[project/"src/fbound/estimators/v4.py", project/"src/fbound/utils/models.py", runfile]
    all_inputs.extend(paired.archive_file(project,f) for f in ("causal_bound.py","utils.py","divergences.py","plot_n.py","plot_idhp_ribbon.py"))
    import platform
    tagged=":".join(fingerprint(x) for x in all_inputs)+" "+":".join((
        platform.python_version(),np.__version__,torch.__version__,paired.xgboost.__version__,platform.machine()))
    return hashlib.sha256(source+tagged.encode()).hexdigest()


def launch(args,dataset,rep,logs):
    output=logs/f"{dataset}-{rep:02d}-B{args.bootstrap}.log"
    argv=[sys.executable,"-u",str(Path(__file__).resolve()),"--project",str(project),
          "--data-dir",str(ORACLE_DATA),"--public-cache",str(PUBLIC_CACHE),"--outdir",str(OUTPUT),
          "fit",dataset,"--n","500","--q","200","--rep",str(rep),"--bootstrap",str(args.bootstrap)]
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE="1",OMP_NUM_THREADS="1",
             OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",MPLBACKEND="Agg")
    with output.open("a",encoding="utf8") as f:
        worker=subprocess.Popen(argv,cwd=OUTPUT,stdout=f,stderr=subprocess.STDOUT,env=env)
    return worker,output


def run_suite(args):
    if not 1<=args.workers<=6 or not 1<=args.repetitions<=50 or args.bootstrap<2:
        raise ValueError("Invalid worker, repetition or bootstrap count")
    plan=build_plan(args)
    started=now()
    failures=[]
    logs=OUTPUT/"logs"
    logs.mkdir(exist_ok=True)
    active={}
    cases=iter((cell["id"],rep,cell["queries"]) for rep in range(plan["repetitions"]) for cell in plan["datasets"])
    remaining=True
    collected=0
    while active or remaining:
        for key,(worker,output,attempt) in list(active.items()):
            d,rep,q=key
            code=worker.poll()
            if code is None:
                continue
            del active[key]
            if code!=0 or read_case(d,rep,q,args.bootstrap) is None:
                if attempt==0:
                    proc,log=launch(args,d,rep,logs)
                    active[key]=(proc,log,1)
                else:
                    failures.append({"dataset":d,"replicate":rep,"exit_status":code,"log":str(output)})
        while remaining and len(active)<args.workers:
            key=next(cases,None)
            if key is None:
                remaining=False
                break
            d,rep,q=key
            if read_case(d,rep,q,args.bootstrap) is None:
                worker,output=launch(args,d,rep,logs)
                active[key]=(worker,output,0)
        if time.monotonic()-collected>120 or not active and not remaining:
            publish(plan,failures,started)
            collected=time.monotonic()
        if active:
            time.sleep(5)
    if failures:
        raise RuntimeError(f"Incomplete suite: {len(failures)} cases failed")


KINDS={
 "bounded_bernoulli":("Bernoulli SCM","analytic",200,"risk difference"),
 "probit_sine":("Probit-sine SCM","analytic",200,"outcome units"),
 "ihdp_official":("IHDP","benchmark_surface",75,"outcome units"),
 "acic2016":("ACIC 2016","benchmark_surface",200,"outcome units"),
 "csuite_backdoor":("CSuite Backdoor","analytic",200,"outcome units"),
 "csuite_weak":("CSuite Weak Arrows","analytic",200,"outcome units"),
 "csuite_mixed":("CSuite Mixed Confounding","analytic",200,"outcome units"),
 "twins_strata":("Twins","empirical_stratum",3,"mortality risk difference"),
 "income_strata":("IncomeSCM","empirical_stratum",3,"10,000 USD"),
 "news":("NEWS","benchmark_surface",200,"outcome units"),
}
KIND_LABEL={
  "analytic":"Analytic CATE",
  "benchmark_surface":"Semi-synthetic CATE",
  "empirical_stratum":"Empirical stratum",
}

def figure_captions(bootstrap: int, gaussian_draws: int):
    """Return manuscript captions for the PDF pages, outside the plot artwork."""
    return {
        "paired-coverage": (
            "Intersection bounds for the treated-arm mean in the Gaussian design. "
            "Each size uses 25 paired replicates of the debiased estimators, with 200 fixed evaluation "
            "points per replicate. The dotted line marks 95% and the band spans the 10th–90th percentiles "
            "of calibrated replicate coverage. All evaluation points enter coverage, and width uses "
            "queries with finite intervals from both methods. Width and mean standalone CPU time use log "
            "scales. Calibrated CPU time includes 50 bootstrap refits per replicate."
        ),
        "divergence-diagnostics": (
            "Comparisons for the treated-arm mean across debiased runs. Divergence rows compare "
            "v4 raw intervals with legacy intervals. The intersection row compares v4 joint calibration "
            "with the legacy rank-one plug-in rule. Numbered columns give Gaussian training sample sizes. "
            "IHDP uses 500 and Student-t₃ uses 10,000 training observations. Each condition uses "
            "25 paired replicates and 200 evaluation points per replicate. Coverage differences are "
            "percentage points. Width ratios use common finite queries and a compressed log color scale. "
            "CPU-time ratios include propensity fitting and 50 bootstrap refits for v4 calibration."
        ),
        "cate-validation": (
            "Held-out conditional average treatment effect (CATE) intervals from the intersection of "
            "five divergences. The interval subtracts the control-arm interval from the treated-arm "
            "interval. Joint calibration uses "
            f"{bootstrap} bootstrap refits and {gaussian_draws:,} Gaussian draws per replicate. "
            "The dotted 95% guide applies to known CATE, including supplied semi-synthetic conditional "
            "means. Empirical strata use held-out stratum mean contrasts as references. Coverage includes "
            "all evaluation rows, and whole-line intervals count as covered. The width ratio is calibrated "
            "over raw on queries with both intervals finite. The benchmark manifest records sizes and repeats."
        ),
    }

FIELDS=("dataset","replicate","method","query","x0","truth","truth_arm0","truth_arm1","lower","upper",
        "covered","finite","whole_line","empty","undefined")
def release_methods():
    return (*DIVERGENCES, "intersection")

def expected_metrics():
    return {f"{stage}:{name}" for name in release_methods() for stage in ("raw", "calibrated")}



def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def actual_source(whence, bootstrap):
    manifest=json.loads(whence.read_text())
    if manifest["status"]!="complete" or manifest["bootstrap"]!=bootstrap:
        raise ValueError(f"Benchmark not complete: {whence}")
    for name,expected in manifest["output_sha256"].items():
        if digest(whence.parent/name)!=expected:
            raise ValueError(f"Output provenance mismatch: {name}")
    return manifest


def validate_case(case,B,rep,n,q,kind):
    manifesto=case/f"manifest-B{B}.json"
    queryfile=case/f"queries-B{B}.csv"
    metricfile=case/f"metrics-B{B}.csv"
    info=json.loads(manifesto.read_text())
    assert info["bootstrap"]==B and info["replicate"]==rep
    assert info["n"]==500 and info["q"]==q and info["design"]==n
    assert info["mc"]==4096
    assert info["solver_sha256"] == paired.EXPECTED_V4_SHA
    recorded_fit = info.get("fit_identity")
    if recorded_fit is not None and recorded_fit != fit_fingerprint():
        raise ValueError(f"Execution libraries or fitting source differ from {case}")
    schedule = [np.arange(info["n"]), *paired.bootstrap_rows(info["n"], B, info["seed"])]
    rows_digest = hashlib.sha256()
    bank_digest = hashlib.sha256()
    for i, indices in enumerate(schedule):
        path = case / f"draw-{i:03d}.npz"
        row_digest = array_hash(indices)
        with np.load(path) as draw:
            assert str(draw["signature"]) == info["data_sha256"]
            assert str(draw["row_hash"]) == row_digest
            assert draw["bounds"].shape == (q, 2, len(DIVERGENCES), 2)
            assert np.isfinite(float(draw["cpu"])) and float(draw["cpu"]) >= 0
            if recorded_fit is not None:
                assert str(draw["fit_identity"]) == recorded_fit
        rows_digest.update(bytes.fromhex(row_digest))
        bank_digest.update(bytes.fromhex(digest(path)))
    for path,old in info["target_and_inputs"].get("source",{}).items():
        if digest(Path(path))!=old:
            raise ValueError(f"Datastore changed after fit: {path}")
    summaries={}
    with metricfile.open() as f:
        for row in csv.DictReader(f):
            assert row["method"] not in summaries
            summaries[row["method"]]=row
    assert set(summaries)==expected_metrics()
    rows = []
    groups = defaultdict(dict)
    with queryfile.open() as f:
        reader=csv.DictReader(f)
        assert tuple(reader.fieldnames)==FIELDS
        for row in reader:
            assert row["dataset"]==n and int(row["replicate"])==rep
            target=float(row["truth"])
            assert math.isclose(target,float(row["truth_arm1"])-float(row["truth_arm0"]),rel_tol=1e-7,abs_tol=1e-12)
            lo,hi=float(row["lower"]),float(row["upper"])
            finite=math.isfinite(lo) and math.isfinite(hi) and lo<=hi
            whole=lo==-math.inf and hi==math.inf
            empty=lo>hi
            invalid=math.isnan(lo) or math.isnan(hi)
            cover=(lo<=target<=hi)
            assert sum((finite,whole,empty,invalid))==1
            assert int(row["covered"])==int(cover)
            assert [int(row[k]) for k in ("finite","whole_line","empty","undefined")]==[finite,whole,empty,invalid]
            assert int(row["query"]) not in groups[row["method"]]
            groups[row["method"]][int(row["query"])]=row
            rows.append(row)
    assert len(rows)==12*q and set(groups)==expected_metrics()
    summary=[]
    for method,items in groups.items():
        assert set(items)==set(range(q))
        by_q=[items[i] for i in range(q)]
        widths=[float(r["upper"])-float(r["lower"]) for r in by_q if int(r["finite"])]
        row=summaries[method]
        assert math.isclose(float(row["coverage"]),sum(int(r["covered"]) for r in by_q)/q)
        if widths:
            assert math.isclose(float(row["mean_finite_width"]),sum(widths)/len(widths))
        row["reference_type"]=kind
        row["width_units"]=KINDS[n][3]
        summary.append(row)
    for name in release_methods():
        matched_raw=matched_adjusted=0.0
        matched=0
        for qid,raw in groups[f"raw:{name}"].items():
            adjusted=groups[f"calibrated:{name}"][qid]
            if name=="intersection":
                assert int(adjusted["covered"])>=int(raw["covered"])
            if int(raw["finite"]) and int(adjusted["finite"]):
                raw_width=float(raw["upper"])-float(raw["lower"])
                adjusted_width=float(adjusted["upper"])-float(adjusted["lower"])
                assert adjusted_width>=raw_width-1e-9
                matched+=1
                matched_raw+=raw_width
                matched_adjusted+=adjusted_width
        for stage in ("raw","calibrated"):
            row=summaries[f"{stage}:{name}"]
            row["matched_finite_count"]=matched
            row["matched_raw_width_sum"]=matched_raw
            row["matched_adjusted_width_sum"]=matched_adjusted
    return {"design":n,"replicate":rep,"n":500,"q":q,"bootstrap":B,"reference_type":kind,
      "reference_kind":KIND_LABEL[kind],"display_name":KINDS[n][0],"width_units":KINDS[n][3],
      "source":info["target_and_inputs"],"data_sha256":info["data_sha256"],
      "fallback":info["fallback"],
      "row_schedule_sha256":rows_digest.hexdigest(),
      "ordered_bank_sha256":bank_digest.hexdigest(),
      "metrics_sha256":digest(metricfile),"queries_sha256":digest(queryfile),
      "fit_identity":recorded_fit},rows,summary


def aggregate_metrics(rows):
    groups=defaultdict(list)
    for row in rows:
        groups[(row["dataset"],row["method"])].append(row)
    output=[]
    for (dataset,method), rows in sorted(groups.items()):
        n=sum(int(r["queries"]) for r in rows)
        finite=sum(round(float(r["finite_share"])*int(r["queries"])) for r in rows)
        finite_width=sum(round(float(r["finite_share"])*int(r["queries"]))*float(r["mean_finite_width"] or 0.0) for r in rows)
        match=sum(int(r["matched_finite_count"]) for r in rows)
        raw=sum(float(r["matched_raw_width_sum"]) for r in rows)
        adjusted=sum(float(r["matched_adjusted_width_sum"]) for r in rows)
        line={"dataset":dataset,"reference_type":rows[0]["reference_type"],"method":method,
              "replicates":len(rows),"queries":n,"outcome_units":rows[0]["width_units"]}
        for key in ("coverage","finite_share","empty_share","whole_line_share","undefined_share"):
            line[key]=sum(int(r["queries"])*float(r[key]) for r in rows)/n
        line.update({
            "mean_finite_width":finite_width/finite if finite else None,
            "matched_finite_count":match,"matched_raw_mean_width":raw/match if match else None,
            "matched_adjusted_mean_width":adjusted/match if match else None,
            "paired_width_ratio":adjusted/raw if raw>0 else None,
            "mean_cpu_s_original_fit_all_divergences":sum(float(r["cpu_s_fit"]) for r in rows)/len(rows),
            "mean_cpu_s_shared_bootstrap_and_calibration":sum(float(r["cpu_s_joint_family_calibration"]) for r in rows)/len(rows),
        })
        output.append(line)
    return output


def write_csv(path,data,fields=None):
    with path.open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=fields or list(data[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)


def collect(args):
    out = args.outdir.resolve()
    if args.bootstrap < 2 or not 1 <= args.repetitions <= 50:
        raise ValueError("Expected at least two refits and between 1 and 50 repeats")
    selected = args.dataset or list(KINDS)
    if len(set(selected)) != len(selected):
        raise ValueError("Each benchmark can be selected once")
    if not args.preview and (set(selected) != set(KINDS) or args.repetitions != 25
                             or args.bootstrap != 50):
        raise ValueError("A full release requires all datasets, 25 repeats and 50 bootstrap refits")
    roots = [p.resolve() for p in args.case_dir]
    if len(set(roots)) != len(roots):
        raise ValueError("Each checkpoint directory can be selected once")
    bootstrap, reps = args.bootstrap, args.repetitions
    sources = {str(p.resolve()): actual_source(p, bootstrap) for p in args.receipt}
    case_info, query_records, rep_metrics = [], [], []
    for name in selected:
        _, kind, q, _ = KINDS[name]
        for rep in range(reps):
            relative = f"{name}-{rep:02d}-n500-q{q}"
            candidates = [base / relative for base in roots
                          if (base / relative / f"manifest-B{bootstrap}.json").is_file()]
            if len(candidates) != 1:
                raise ValueError(f"Expected exactly one completed checkpoint for {relative}")
            descriptor, rows, metrics = validate_case(candidates[0], bootstrap, rep, name, q, kind)
            case_info.append(descriptor)
            query_records.extend(rows)
            rep_metrics.extend(metrics)
    if not args.preview:
        assert len(case_info) == 250 and len(rep_metrics) == 3000
    out.mkdir(parents=True, exist_ok=True)
    results=out/"cate-results.csv"
    summary=out/"cate-summary.csv"
    write_csv(results,query_records,FIELDS)
    aggregate=aggregate_metrics(rep_metrics)
    write_csv(summary,aggregate)
    manifest={
       "status":"pilot" if args.preview else "complete",
       "bootstrap":bootstrap,"mc":4096,"gaussian_draws":4096,"repetitions":reps,
       "cases":case_info,"num_queries":sum(row["q"] for row in case_info),
       "case_count":len(case_info),"query_rows":len(query_records),"summary_rows":len(aggregate),"replicate_metric_rows":len(rep_metrics),
       "coverage_scope":{
         "nominal_pointwise":.95,
         "metric":"fraction of prespecified held-out quantities contained",
         "calibration":"one shared pairs bootstrap and Gaussian maximum across 20 signed endpoint coordinates at each query",
         "outcome":"phi(y)=y; outcomes unbounded in several simulations and released cohorts",
         "inferential_scope":"individual fixed queries; empirical figures do not establish global argmin or the asymptotic CDF conditions",
       },
       "eligibility":{
         "CausalBench+":"Public task listings examined; catalog primarily graph/discovery, no verified compatible direct pointwise CATE oracle identified. Package requires registration.",
         "RealCause":"Precomputed samples store realized potential outcomes; oracle conditional means would require a suitable generator or a separate reference-estimation protocol.",
         "ACIC2017":"Official generator is public (vdorie/aciccomp/2017). A ready labeled dataset and R interpreter were unavailable in this execution environment.",
         "ACIC2016":"25 splits over 10 released worlds; disjoint training/queries within each split.",
         "IHDP":"25 distinct official simulation worlds; 500 of 672 official training rows plus the corresponding 75 official test rows.",
       },
       "datasets":[{"id":d,"reference_type":kind,"display_name":label,"queries":q,"width_units":units}
                              for d,(label,kind,q,units) in KINDS.items() if d in selected],
       "captions":figure_captions(bootstrap, 4096),
       "collection_runner_sha256":fingerprint(Path(__file__)),
       "solver_sha256":paired.EXPECTED_V4_SHA,
       "stage_manifests":sources,
       "outputs_sha256":{p.name:digest(p) for p in (results,summary)},
    }
    existing_manifest = args.paper_manifest or (out / "benchmark-manifest.json")
    if existing_manifest.is_file():
        snapshot = json.loads(existing_manifest.read_text())
        if "paper_figures" in snapshot:
            paper = snapshot["paper_figures"]
            if paper["status"] != "complete":
                raise ValueError("The published paper figures require verified RMSE inputs")
            manifest["paper_figures"] = paper
            for key in ("paper_source_input_sha256", "paper_outputs_sha256"):
                if key in snapshot:
                    manifest[key] = snapshot[key]
    paired.atomic_text(out/"benchmark-manifest.json", json.dumps(manifest,indent=2,sort_keys=True)+"\n")
    print(manifest["status"],manifest["case_count"],manifest["query_rows"])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project",type=Path,default=paired.REPO,help="Public repository checkout")
    parser.add_argument("--data-dir",type=Path,default=paired.REFERENCE.parent/"data",
                        help="Directory containing the public benchmark files")
    parser.add_argument("--public-cache",type=Path,
                        help="Optional separate directory for official IHDP NPZs and ACIC 2016 CSVs")
    parser.add_argument("--outdir",type=Path,required=True,help="Writable directory for checkpoints and outputs")
    sub=parser.add_subparsers(dest="command",required=True)
    fit=sub.add_parser("fit",help="Fit one split and bootstrap replicate set")
    fit.add_argument("dataset",choices=DATASETS)
    fit.add_argument("--n",type=int,default=500)
    fit.add_argument("--q",type=int,default=200)
    fit.add_argument("--rep",type=int,default=0)
    fit.add_argument("--bootstrap",type=int,default=50)
    fit.add_argument("--mc",type=int,default=4096)
    suite=sub.add_parser("suite",help="Run the fixed N500 dataset suite")
    suite.add_argument("--dataset",choices=tuple(SUITE),nargs="+")
    suite.add_argument("--workers",type=int,default=6)
    suite.add_argument("--repetitions",type=int,default=25)
    suite.add_argument("--bootstrap",type=int,default=50)
    release=sub.add_parser("collect",help="Validate fit checkpoints and create plot-ready data")
    release.add_argument("--case-dir",type=Path,action="append",required=True,help="Directory containing case checkpoints")
    release.add_argument("--receipt",type=Path,action="append",default=[],help="Completed fit manifest whose aggregate CSV hashes are verified")
    release.add_argument("--dataset",choices=tuple(SUITE),nargs="+")
    release.add_argument("--repetitions",type=int,default=25)
    release.add_argument("--bootstrap",type=int,default=50)
    release.add_argument("--preview",action="store_true",help="Explicitly mark an incomplete benchmark grid as a pilot")
    release.add_argument("--paper-manifest", type=Path,
                         help="Retain the verified manuscript figure package in the CATE release manifest")
    args=parser.parse_args()
    configure(args)
    if args.command=="fit":
        run(args)
    elif args.command=="suite":
        run_suite(args)
    else:
        collect(args)


if __name__=="__main__":
    main()
