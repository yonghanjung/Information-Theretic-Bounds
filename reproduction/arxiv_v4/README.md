# arXiv v4 experiments

Run the commands from the repository root. `itbound reproduce --outdir reproduced` draws both paper pages from the bundled numeric coordinates. This command needs no training data or model fits.

The paper figures show bounds on the treated-arm conditional causal mean. The fits intersect the eligible lower and upper endpoints from five divergences. The first page shows the mean fitted endpoints across 25 fits on fixed Student-t₃ and IHDP evaluation sets. The second page uses 25 paired fits at each of six Gaussian sample sizes. It compares penalized widths and upper-endpoint root mean squared error (RMSE). The RMSE reference uses 20,000 simulated rows and the true propensity scores.

## Fit the paper experiments again

The recorded CPU runs used Python 3.12.12 on arm64 macOS and one thread per fit. Install the recorded experiment libraries with `python -m pip install -r reproduction/arxiv_v4/requirements.txt`. Install the repository package with `python -m pip install -e .` for the plotting command.

The scripts preserve the archived configurations and seeds. CPU timings and last-digit results can vary with the hardware and numeric libraries. The historical estimator modules match the SHA-256 checksums in `reference/sha256.json`.

```sh
python reproduction/arxiv_v4/run_paired.py --stage archive --scratch output/fit-banks
python reproduction/arxiv_v4/run_paper.py --outdir output/paper oracle
python reproduction/arxiv_v4/run_paper.py --outdir output/paper collect \
  --archive-workspace output/fit-banks
python -m itbound.reproduce_arxiv_v4 \
  --paper-points output/paper/manuscript-plot-points.json --outdir output/paper
```

The paper rerun uses the archived IHDP CSV already in this repository. The first command does 200 fits by default. Use distinct `--shard` values with a common `--shards` to divide the cases over processes. Each process writes a checkpoint after each completed case.

## Compare the two solver implementations

The comparison uses the same cases, target quantities and evaluation rows. It retains the archived rank-one intersection and reports the v4 unadjusted and jointly adjusted intervals. Joint adjustment uses 50 pairs-bootstrap refits and 4,096 Gaussian draws per case. The summaries include empirical coverage, width among finite intervals, and CPU and wall time.

```sh
python reproduction/arxiv_v4/run_paired.py --stage run \
  --scratch output/fit-banks --workers 6
python reproduction/arxiv_v4/run_paired.py --stage collect \
  --scratch output/fit-banks --output output/paired
```

For a smoke test, add `--design gaussian --sizes 100 --rep-stop 1 --bootstrap 2` to both commands and use a fresh checkpoint directory.

## Benchmark two-arm conditional average treatment effects

The benchmark fits both treatment arms. It subtracts the control-arm interval from the treated-arm interval. The joint adjustment uses a common Gaussian maximum over the 20 signed endpoints at each evaluation point. Its nominal level is 95% at a fixed point. The reported coverage is the fraction of evaluation targets contained across the runs.

The eight known-reference designs use analytic or supplied noise-free conditional mean differences. Twins and IncomeSCM use held-out empirical stratum mean differences. IHDP uses the official training and test partitions with all 25 features in this benchmark. The paper's treated-arm IHDP plot uses its own five-feature design. Each benchmark design uses 25 fits with 500 training observations and 50 pairs-bootstrap refits per fit. It evaluates up to 200 targets per fit.

```sh
python reproduction/arxiv_v4/fetch_benchmark_data.py --data-dir output/benchmarks
python reproduction/arxiv_v4/run_cate_benchmarks.py --data-dir output/benchmarks \
  --outdir output/cate-fits suite --workers 6
python reproduction/arxiv_v4/run_cate_benchmarks.py --data-dir output/benchmarks \
  --outdir output/cate collect --case-dir output/cate-fits \
  --receipt output/cate-fits/published/cate_manifest.json
python -m itbound.reproduce_arxiv_v4 --cate-dir output/cate --cate-only --outdir output/cate
```

The download command uses the public source URLs and checksums in `data-sources.json`. Use `--check` to verify files downloaded separately. For a smoke test without downloaded data, select `--dataset bounded_bernoulli --repetitions 1 --bootstrap 2` for both benchmark commands and add `--preview` to the collect command.

The numerical fits use early-stopped Adam. The benchmark records empirical performance of those fits. The formal guarantees in the paper use the assumptions stated for each result.

## Recorded results

[Solver comparison](results/paired-summary.csv) and [CATE benchmark](results/cate-summary.csv) contain the complete condition-level summaries. [Verification](results/verification.json) records the counts, source identifiers, reference types, and output checksums. The runners produce per-replicate or per-query tables when rerun.
