# ITBound arXiv v4 formalization

Lean companion to the v4 revision of *Information-Theoretic Causal Bounds under Unmeasured Confounding* by Yonghan Jung and Bogyeong Kang. [Paper on arXiv](https://arxiv.org/abs/2601.17160)

## Check the proofs

With [Elan](https://github.com/leanprover/elan) installed, run these commands from the repository root.

```sh
cd formalization/arxiv_v4
lake exe cache get
lake build
```

The toolchain is Lean 4.36.0. The Lake configuration pins Mathlib to commit `fc4f59e577feb1a4956671bc04ac18aaaf8cd842`, and the lock file records its transitive dependencies. The initial dependency download is separate from the four Lean source files in this directory.

## Source modules

- [ITBoundArxivV3Terms.lean](ITBoundArxivV3Terms.lean) defines the objects and statements used by the earlier audit.
- [ITBoundArxivV3ProofAudit.lean](ITBoundArxivV3ProofAudit.lean) adds proofs for the v3 results used in the revision.
- [ITBoundArxivV4SharpRadius.lean](ITBoundArxivV4SharpRadius.lean) proves sharpness of the propensity-only radius and related constructions.
- [ITBoundArxivV4Formal.lean](ITBoundArxivV4Formal.lean) builds on these files to formalize the v4 results, including causal bounds, duality, and intersection coverage under the hypotheses in its statements.

The [experimental reproduction instructions](../../reproduction/arxiv_v4/README.md) cover the numerical experiments and figures.
