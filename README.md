# ITBound

**Information-Theoretic Causal Bounds under Unmeasured Confounding**

[Paper on arXiv](https://arxiv.org/abs/2601.17160) · [Experiment figures](docs/media/itbound-arxiv-v4-figures.pdf) · [Reproduce the experiments](#reproduce-the-v4-experiments) · [Quickstart](docs/quickstart.md) · [PyPI](https://pypi.org/project/itbound/)

ITBound uses the propensity score to give an $f$-divergence radius from the observational outcome distribution to the interventional outcome distribution. Under the paper's assumptions, this gives outer bounds on interventional expectations of an essentially bounded outcome function.

## Experiments for the v4 revision

The treated-arm experiments fit lower and upper bounds using two-fold cross-fitting and five divergences. The plots combine the fitted intervals using their unadjusted intersection.

### Fitted intervals

![Fitted bounds and reference means under treatment in the Student’s t simulation and at the displayed IHDP units](https://raw.githubusercontent.com/yonghanjung/Information-Theretic-Bounds/main/docs/media/arxiv-v4-fitted-intervals.png)

Each panel summarizes 25 fits. The mean fitted intervals contain the reference means at 198 eligible simulation points and all 200 displayed Infant Health and Development Program (IHDP) units.

### Debiasing and sample size

![Debiased and non-debiased fits across six sample sizes, comparing penalized width and upper-endpoint error](https://raw.githubusercontent.com/yonghanjung/Information-Theretic-Bounds/main/docs/media/arxiv-v4-sample-size.png)

At a training sample size of 3,200 in the Gaussian simulation, mean penalized width was 19.74 with debiasing and 20.82 without it. The upper-endpoint root mean squared error was 4.24 and 4.43, respectively, against a reference endpoint fitted on 20,000 observations using the true propensity scores. The width metric penalizes coverage below 95%. Each plotted point averages 25 paired repetitions.

### Two-arm evaluation

The conditional average treatment effect (CATE) is the difference between the two conditional means under treatment and control. Across eight designs with known CATE, the jointly adjusted intervals contained 98.02%–99.92% of evaluation targets. The mean adjusted widths were 1.68–2.43 times the unadjusted widths on points where both intervals were finite and nonempty. Twins and IncomeSCM used held-out group means of paired outcome differences as their references. The reported coverage is empirical on the evaluation sets. [CATE results](reproduction/arxiv_v4/results/cate-summary.csv)

## Reproduce the v4 experiments

From a checkout containing the v4 source, render the two paper figures from the bundled fitted coordinates.

```bash
git clone https://github.com/yonghanjung/Information-Theretic-Bounds.git
cd Information-Theretic-Bounds
python -m pip install '.[experiments]'
itbound reproduce --outdir itbound-paper-figures
```

To refit the models, follow the [experimental settings and commands](reproduction/arxiv_v4/README.md). They cover the paper figures, the [paired solver comparison](reproduction/arxiv_v4/results/paired-summary.csv), and the two-arm evaluation. The [data source record](reproduction/arxiv_v4/data-sources.json) lists the public inputs and their checksums. The [verification record](reproduction/arxiv_v4/results/verification.json) gives the evaluation settings and output checksums.

## Use the released package

```bash
python -m pip install itbound
itbound example --out /tmp/itbound_example.csv
itbound quick --data /tmp/itbound_example.csv --treatment a --outcome y --covariates x1,x2 --outdir /tmp/itbound_quick
```

The [quickstart](docs/quickstart.md) explains how to fit bounds on your own data and interpret the outputs. [Try the interactive demo](https://huggingface.co/spaces/yonghanjung/itbound-demo).

## Citation

Use the associated [paper](https://arxiv.org/abs/2601.17160) and [software citation](CITATION.cff).
