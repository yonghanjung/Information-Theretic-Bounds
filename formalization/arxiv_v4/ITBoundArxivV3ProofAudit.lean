import ITBoundArxivV3Terms

/-!
# Proof checks for the arXiv v3 errata

Baseline: https://arxiv.org/src/2601.17160v3
SHA-256: 57b0a9ea70ef744aa91396f22355124bd08b027d87a7e21df0baa64ba08973d7

These proofs use the v3 definitions in `ITBoundArxivV3Terms`. They cover local
identities, counterexamples, and proof steps of the original or corrected
claims. Identification of the SCM conditional laws with the event pushforwards,
full analytic strong duality, and the complete stochastic rate derivations
are outside this machine-checked file. See the accompanying verification record
for the scope of the analytical review.
-/

namespace ITBoundArxivV3Terms.ProofAudit

open MeasureTheory Set
open scoped ENNReal NNReal BigOperators

/-- A constant causal target is point identified whenever the compatible
model class is nonempty. This refutes the universal wording in Section 2. -/
theorem constant_target_point_identified {Model Obs Target : Type*}
    (obs : Model → Obs) (admissible : Set Model) (p : Obs) (c : Target)
    (h : (CausalV3.compatibleModels obs admissible p).Nonempty) :
    CausalV3.PointIdentified (CausalV3.identifiedSet obs (fun _ => c) admissible p) := by
  obtain ⟨m, hm⟩ := h
  refine ⟨c, ?_⟩
  ext x
  constructor
  · rintro ⟨_, _, rfl⟩
    exact Set.mem_singleton c
  · intro hx
    exact ⟨m, hm, (Set.mem_singleton_iff.mp hx).symm⟩

/-- Reverse absolute continuity excludes a positive mass at a P-null point.
This checks the effect of the additional condition in Eq. (28). -/
theorem corrected_excludes_singular_atom {Y : Type*} [MeasurableSpace Y]
    (P Q : Measure Y) (f : ℝ → ℝ) (η : ℝ) (y : Y)
    (hP : P {y} = 0) (hQ : Q {y} ≠ 0) :
    Q ∉ BoundsV3.correctedAmbiguity Set.univ P f η := by
  intro h
  exact hQ (h.2 hP)

/-- A finite-support calculation using the same half-normalized chi-squared
generator as Definition 1. Here p and q denote mass at the same outcome. -/
noncomputable def bernoulliChiSquared (p q : ℝ) : ℝ :=
  q * DivergenceV3.chiSquared (p / q) +
    (1 - q) * DivergenceV3.chiSquared ((1 - p) / (1 - q))

theorem binary_chi_squared_relaxation_gap :
    bernoulliChiSquared (1/2) (1/5) < DivergenceV3.radius DivergenceV3.chiSquared (1/2) ∧
      (1/5 : ℝ) < (1/2) * (1/2) := by
  norm_num [bernoulliChiSquared, DivergenceV3.radius, DivergenceV3.chiSquared]

/-- An invariant reparameterization transfers a risk minimizer. This is the
deterministic argument in the periodic-parameterization counterexample to
local curvature implying localization in Theorem 3. -/
theorem invariant_reparameterization_minimizer {Θ : Type*}
    (D : Set Θ) (risk : Θ → ℝ) (σ : Θ → Θ) (θ : Θ)
    (hσ : ∀ x ∈ D, σ x ∈ D) (hinv : ∀ x ∈ D, risk (σ x) = risk x)
    (hθ : RatesV3.IsRiskMin D risk θ) :
    RatesV3.IsRiskMin D risk (σ θ) := by
  refine ⟨hσ θ hθ.1, ?_⟩
  intro θ' hθ'
  rw [hinv θ hθ.1]
  exact hθ.2 θ' hθ'

/-- The TV objective on the finite branch of the conjugate, for a constant outcome. -/
noncomputable def tvConstantObjective (z η lam u : ℝ) : ℝ :=
  lam * (η + max (-1/2) ((z - u) / lam)) + u

theorem tvConstantObjective_gt (z η lam u : ℝ) (hη : 0 < η) (hLam : 0 < lam) :
    z < tvConstantObjective z η lam u := by
  have hm := mul_le_mul_of_nonneg_left (le_max_right (-1/2 : ℝ) ((z-u)/lam)) hLam.le
  rw [mul_div_cancel₀ _ hLam.ne'] at hm
  have hpos := mul_pos hLam hη
  unfold tvConstantObjective
  rw [mul_add]
  linarith

theorem tvConstantObjective_at_center (z η lam : ℝ) :
    tvConstantObjective z η lam z = z + lam * η := by
  unfold tvConstantObjective
  rw [sub_self, zero_div, max_eq_right (by norm_num : (-1/2 : ℝ) ≤ 0), add_zero, add_comm]

def tvConstantValues (z η : ℝ) : Set ℝ :=
  {v | ∃ lam u : ℝ, 0 < lam ∧ (z-u)/lam ≤ 1/2 ∧ v = tvConstantObjective z η lam u}

/-- The infimum of finite TV values is z. No positive lambda achieves it.
This is an optimizer-existence check relevant to Sections 4 and 5.2. -/
theorem tvConstant_infimum_not_attained (z η : ℝ) (hη : 0 < η) :
    IsGLB (tvConstantValues z η) z ∧ z ∉ tvConstantValues z η := by
  constructor
  · constructor
    · rintro v ⟨lam, u, hLam, _, rfl⟩
      exact (tvConstantObjective_gt z η lam u hη hLam).le
    · intro w hw
      by_contra! hzw
      let lam := (w-z)/(2*η)
      have hLam : 0 < lam := div_pos (sub_pos.mpr hzw) (by positivity)
      have hv : tvConstantObjective z η lam z ∈ tvConstantValues z η :=
        ⟨lam, z, hLam, by rw [sub_self, zero_div]; norm_num, rfl⟩
      have hh := hw hv
      rw [tvConstantObjective_at_center] at hh
      dsimp [lam] at hh
      have hhalf : (w-z)/(2*η)*η = (w-z)/2 := by
        field_simp
      rw [hhalf] at hh
      linarith
  · rintro ⟨lam, u, hLam, _, heq⟩
    exact (ne_of_lt (tvConstantObjective_gt z η lam u hη hLam)) heq

/-- At 80% coverage and unit width, the printed and documented Fig. 2(b)
penalties differ because their cutoffs differ. This is a formula check. -/
theorem penalty_discrepancy_at_80_percent :
    ExperimentsV3.penalizedWidth 1 (4/5) = 1 ∧
      ExperimentsV3.penalizedWidthTarget95 1 (4/5) = 5/2 := by
  norm_num [ExperimentsV3.penalizedWidth, ExperimentsV3.penalizedWidthTarget95, max_def]

end ITBoundArxivV3Terms.ProofAudit

namespace ITBoundArxivV3Terms.ProofAudit

open MeasureTheory ProbabilityTheory
open scoped ENNReal NNReal BigOperators

/-! ## Theorem 1. Event decomposition and the structural mixture. -/

/-- Conditioning on an event and its complement then mapping the outcome splits
the unconditional outcome law, including zero-mass events. -/
theorem outcome_event_mixture {W Y : Type*} [MeasurableSpace W] [MeasurableSpace Y]
    (μ : Measure W) [IsFiniteMeasure μ] {E : Set W} (hE : MeasurableSet E)
    {y : W → Y} (hy : Measurable y) :
    Measure.map y μ =
      μ E • Measure.map y (cond μ E) + μ Eᶜ • Measure.map y (cond μ Eᶜ) := by
  ext T hT
  simp only [Measure.map_apply hy hT, add_apply, smul_apply, smul_eq_mul]
  simpa only [mul_comm] using
    (ProbabilityTheory.cond_add_cond_compl_eq (t := y ⁻¹' T) hE μ).symm

theorem outcome_structural_mixture {W Y : Type*} [MeasurableSpace W] [MeasurableSpace Y]
    (μ : Measure W) [IsProbabilityMeasure μ] {E : Set W} (hE : MeasurableSet E)
    (hne : μ Eᶜ ≠ 0) {y : W → Y} (hy : Measurable y) :
    DivergenceV3.StructuralMixture (μ E).toNNReal
      (Measure.map y (cond μ E)) (Measure.map y μ) := by
  have hefin : μ E ≠ ∞ := measure_ne_top μ E
  have hcoe : ((μ E).toNNReal : ℝ≥0∞) = μ E := ENNReal.coe_toNNReal hefin
  have hle : (μ E).toNNReal ≤ 1 := by
    have hE_le : μ E ≤ 1 := by
      rw [← measure_univ (μ := μ)]
      exact measure_mono (Set.subset_univ _)
    exact_mod_cast (show ((μ E).toNNReal : ℝ≥0∞) ≤ (1 : ℝ≥0∞) by rwa [hcoe])
  have hCond : IsProbabilityMeasure (cond μ Eᶜ) := cond_isProbabilityMeasure hne
  have hR : IsProbabilityMeasure (Measure.map y (cond μ Eᶜ)) := ⟨by
    rw [Measure.map_apply hy MeasurableSet.univ, Set.preimage_univ]
    exact hCond.measure_univ⟩
  refine ⟨hle, Measure.map y (cond μ Eᶜ), hR, ?_⟩
  unfold DivergenceV3.mixture
  rw [hcoe, ENNReal.coe_sub, ENNReal.coe_one, hcoe,
    ← measure_univ (μ := μ), ← measure_compl hE hefin]
  exact outcome_event_mixture μ hE hy

/-! ## Theorem 2. Target domain and original primal equality. -/

/-- Corrected ambiguity-set candidates inherit a bound on the target. -/
theorem bounded_target_transfer {Y : Type*} [MeasurableSpace Y]
    {P Q : Measure Y} [IsProbabilityMeasure Q] {φ : Y → ℝ}
    (hAC : Q ≪ P) (hφ : Measurable φ) {M : ℝ}
    (hbound : ∀ᵐ y ∂P, |φ y| ≤ M) :
    Integrable φ Q ∧ -(M) ≤ BoundsV3.expect Q φ ∧ BoundsV3.expect Q φ ≤ M := by
  have hAbsQ : ∀ᵐ y ∂Q, |φ y| ≤ M := hbound.filter_mono hAC.ae_le
  have hQ : ∀ᵐ y ∂Q, ‖φ y‖ ≤ M := by simpa only [Real.norm_eq_abs] using hAbsQ
  refine ⟨(integrable_const M).mono' hφ.aestronglyMeasurable hQ, ?_⟩
  have hh := norm_integral_le_of_norm_le_const hQ
  have hAbs : |BoundsV3.expect Q φ| ≤ M := by
    simpa [BoundsV3.expect, Real.norm_eq_abs, measureReal_def] using hh
  exact abs_le.mp hAbs

namespace PublishedPrimal

noncomputable section

def halfI : ↑unitInterval := ⟨1 / 2, by constructor <;> norm_num⟩
def P : Measure Bool := Measure.dirac false
def Q : Measure Bool := bernoulliMeasure false true halfI
def R : Measure Bool := Measure.dirac true
def φ (b : Bool) : ℝ := if b then 1 else 0

instance : IsProbabilityMeasure P := by unfold P; infer_instance
instance : IsProbabilityMeasure Q := by unfold Q; infer_instance
instance : IsProbabilityMeasure R := by unfold R; infer_instance

lemma Q_mix : Q = DivergenceV3.mixture (1 / 2) P R := by
  have h₁ : unitInterval.toNNReal halfI = (1/2 : ℝ≥0) := by rfl
  have h₂ : unitInterval.toNNReal (unitInterval.symm halfI) = (1/2 : ℝ≥0) := by
    ext
    change 1 - (1/2 : ℝ) = 1/2
    norm_num
  have h₃ : 1 - (1/2 : ℝ≥0) = 1/2 := by
    ext
    rw [NNReal.coe_sub (by norm_num : (1/2 : ℝ≥0) ≤ 1)]
    norm_num
  ext s hs
  rw [Q, bernoulliMeasure_def, h₁, h₂, DivergenceV3.mixture, h₃]
  simp only [P, R, add_apply, smul_apply, Measure.nnreal_smul_coe_apply, smul_eq_mul]

lemma Q_structural : DivergenceV3.StructuralMixture (1 / 2) P Q := by
  exact ⟨by norm_num, R, inferInstance, Q_mix⟩

lemma Q_published : Q ∈ BoundsV3.publishedAmbiguity Set.univ P DivergenceV3.kl
    (DivergenceV3.radius DivergenceV3.kl (1 / 2)) := by
  have ac : P ≪ Q := DivergenceV3.structural_ac (by norm_num) Q_structural
  have hi : Integrable (fun y => DivergenceV3.kl (DivergenceV3.density P Q y)) Q :=
    Integrable.of_finite
  refine ⟨Set.mem_univ Q, inferInstance, ac, hi, ?_⟩
  simpa [BoundsV3.divergence, BoundsV3.expect, BoundsV3.density,
    DivergenceV3.fDivergence, DivergenceV3.density] using
    DivergenceV3.radius_bound DivergenceV3.kl DivergenceV3.kl_isGenerator
      (by norm_num) Q_structural ⟨ac, hi⟩

lemma Q_not_reverse : ¬ Q ≪ P := by
  intro ac
  have hP : P {true} = 0 := by simp [P]
  have h := ac hP
  rw [Q_mix] at h
  simp [DivergenceV3.mixture, P, R, smul_eq_mul] at h

lemma Q_target : BoundsV3.expect Q φ = 1 / 2 := by
  have h₃ : 1 - (1/2 : ℝ≥0) = 1/2 := by
    ext
    rw [NNReal.coe_sub (by norm_num : (1/2 : ℝ≥0) ≤ 1)]
    norm_num
  rw [Q_mix]
  simp only [BoundsV3.expect, DivergenceV3.mixture, h₃]
  rw [integral_add_measure
    ((Integrable.of_finite (μ := P) (f := φ)).smul_measure ENNReal.coe_ne_top)
    ((Integrable.of_finite (μ := R) (f := φ)).smul_measure ENNReal.coe_ne_top)]
  simp [integral_smul_measure, P, R, φ]

/-- With the full outcome space as the ambient candidate class, the primal
in Theorem 2 is strictly smaller than the upper endpoint of published Eq. (28). -/
theorem published_primal_counterexample :
    BoundsV3.primal Set.univ P DivergenceV3.kl
      (DivergenceV3.radius DivergenceV3.kl (1/2)) φ <
    BoundsV3.upper (BoundsV3.publishedAmbiguity Set.univ P DivergenceV3.kl
      (DivergenceV3.radius DivergenceV3.kl (1/2))) φ := by
  have lo : BoundsV3.primal Set.univ P DivergenceV3.kl
      (DivergenceV3.radius DivergenceV3.kl (1/2)) φ ≤ 0 := by
    apply sSup_le
    rintro z ⟨s, _, _, rfl⟩
    simp [BoundsV3.expect, P, φ]
  have hi : ((1 / 2 : ℝ) : EReal) ≤
      BoundsV3.upper (BoundsV3.publishedAmbiguity Set.univ P DivergenceV3.kl
        (DivergenceV3.radius DivergenceV3.kl (1/2))) φ := by
    exact le_sSup ⟨Q, Q_published, Integrable.of_finite, by rw [Q_target]⟩
  exact lt_of_le_of_lt lo (lt_of_lt_of_le (by norm_num) hi)

end

end PublishedPrimal

/-! ## Proposition 4. Loss-level measurable pasting. -/

theorem minimizer_iff_ae_per_fixed_comparator
    {Z Θ : Type*} [MeasurableSpace Z] (μ : Measure Z) (F : Set Θ)
    (loss : Θ → Z → ℝ) (θ : Θ) (hθ : θ ∈ F)
    (hMeas : ∀ ψ ∈ F, Measurable (loss ψ))
    (hInt : ∀ ψ ∈ F, Integrable (loss ψ) μ)
    (hPaste : ∀ (ψ₁ ψ₂ : Θ), ψ₁ ∈ F → ψ₂ ∈ F →
      ∀ (B : Set Z) [DecidablePred (· ∈ B)], MeasurableSet B →
        ∃ ψ ∈ F, ∀ z, loss ψ z = if z ∈ B then loss ψ₁ z else loss ψ₂ z) :
    (∀ ψ ∈ F, (∫ z, loss θ z ∂μ) ≤ (∫ z, loss ψ z ∂μ)) ↔
    (∀ ψ ∈ F, ∀ᵐ z ∂μ, loss θ z ≤ loss ψ z) := by
  classical
  constructor
  · intro h ψ hψ
    let B : Set Z := {z | loss ψ z < loss θ z}
    have hB : MeasurableSet B := measurableSet_lt (hMeas ψ hψ) (hMeas θ hθ)
    obtain ⟨η, hη, heq⟩ := hPaste ψ θ hψ hθ B hB
    have hle : loss η ≤ᵐ[μ] loss θ := Filter.Eventually.of_forall fun z ↦ by
      rw [heq z]
      by_cases hz : z ∈ B
      · simp only [ite_true, hz]
        exact (show loss ψ z < loss θ z from hz).le
      · simp [hz]
    have hEq : loss η =ᵐ[μ] loss θ :=
      (integral_eq_iff_of_ae_le (hInt η hη) (hInt θ hθ) hle).mp
        (le_antisymm (integral_mono_ae (hInt η hη) (hInt θ hθ) hle) (h η hη))
    filter_upwards [hEq] with z hz
    by_contra hbad
    have hzB : z ∈ B := lt_of_not_ge hbad
    have hηψ : loss η z = loss ψ z := by simpa [hzB] using heq z
    exact (ne_of_lt (show loss ψ z < loss θ z from hzB)) (hηψ.symm.trans hz)
  · intro h ψ hψ
    exact integral_mono_ae (hInt θ hθ) (hInt ψ hψ) (h ψ hψ)

/-! ## Aggregation. Rank one can be ordered without covering the target. -/

section Aggregation

open EstimatorV3

private def aggregateLower : List ℕ := [3, 1, 0]
private def aggregateUpper : List ℕ := [4, 5, 6]

theorem ordered_rank_one : (aggregate aggregateLower aggregateUpper 0 (by decide) (by decide)).1 ≤
    (aggregate aggregateLower aggregateUpper 0 (by decide) (by decide)).2 := by
  have h := (aggregate_includes_iff aggregateLower aggregateUpper 0 (by decide) (by decide) 3).2
    (by change 3 ≤ 3 ∧ 3 ≤ 3; decide)
  exact h.1.trans h.2

theorem rank_one_misses_target :
    ¬ ((aggregate aggregateLower aggregateUpper 0 (by decide) (by decide)).1 ≤ 2 ∧
       2 ≤ (aggregate aggregateLower aggregateUpper 0 (by decide) (by decide)).2) := by
  intro h
  have hc := (aggregate_includes_iff aggregateLower aggregateUpper 0 (by decide) (by decide) 2).1 h
  have hbad : 3 ≤ 2 := hc.1
  omega

theorem rank_two_includes_target :
    (aggregate aggregateLower aggregateUpper 1 (by decide) (by decide)).1 ≤ 2 ∧
      2 ≤ (aggregate aggregateLower aggregateUpper 1 (by decide) (by decide)).2 := by
  apply (aggregate_includes_iff aggregateLower aggregateUpper 1 (by decide) (by decide) 2).2
  change 2 ≤ 2 ∧ 2 ≤ 3
  decide

end Aggregation

/-! ## Theorem 4. Exact local algebra for the marginal endpoint. -/

theorem marginal_two_term_identity
    {ι : Type*} (s : Finset ι) (zFit zTrue : ι → ℝ) (mZero : ℝ) :
    (∑ i ∈ s, zFit i) / (s.card : ℝ) - mZero =
      (∑ i ∈ s, (zFit i - zTrue i)) / (s.card : ℝ) +
        ((∑ i ∈ s, zTrue i) / (s.card : ℝ) - mZero) := by
  rw [Finset.sum_sub_distrib, sub_div]
  ring

theorem marginal_endpoint_identity
    (lh l0 eh e0 mh m0 uh u0 : ℝ) :
    lh * (eh + mh) + uh - (l0 * (e0 + m0) + u0) =
      (lh - l0) * (e0 + m0) + lh * (eh - e0) + lh * (mh - m0) + (uh - u0) := by
  ring

end ITBoundArxivV3Terms.ProofAudit

namespace ITBoundArxivV3Terms.ProofAudit

open MeasureTheory ProbabilityTheory
open scoped ENNReal BigOperators

/-! ## Corollary T1.2. The common policy margin and the weighted joint divergence. -/

theorem policy_covariate_action_marginals_agree
    {X A Y : Type*} [MeasurableSpace X] [MeasurableSpace A] [MeasurableSpace Y]
    (μ : Measure X) [IsProbabilityMeasure μ] (π : Kernel X A) [IsMarkovKernel π]
    (P Q : Kernel (X × A) Y) [IsMarkovKernel P] [IsMarkovKernel Q] :
    (PolicyMetricsV3.policyJoint μ π P).fst =
      (PolicyMetricsV3.policyJoint μ π Q).fst := by
  simp [PolicyMetricsV3.policyJoint]

theorem policy_joint_integral_of_rnDeriv
    {B Y : Type*} [MeasurableSpace B] [MeasurableSpace Y]
    [MeasurableSpace.CountableOrCountablyGenerated B Y]
    (μ : Measure B) [IsProbabilityMeasure μ]
    (P Q : Kernel B Y) [IsMarkovKernel P] [IsMarkovKernel Q]
    (f : ℝ → ℝ)
    (hf : Integrable (fun z => f (((μ.compProd P).rnDeriv (μ.compProd Q) z).toReal))
      (μ.compProd Q)) :
    (∫ z, f (((μ.compProd P).rnDeriv (μ.compProd Q) z).toReal) ∂(μ.compProd Q)) =
      ∫ b, ∫ y, f (((P b).rnDeriv (Q b) y).toReal) ∂(Q b) ∂μ := by
  have hae : (fun z => f (((μ.compProd P).rnDeriv (μ.compProd Q) z).toReal)) =ᵐ[μ.compProd Q]
      (fun z => f ((P.rnDeriv Q z.1 z.2).toReal)) :=
    (rnDeriv_measure_compProd_right μ P Q).mono fun z hz => congrArg (fun v : ℝ≥0∞ => f v.toReal) hz
  rw [integral_congr_ae hae, Measure.integral_compProd (hf.congr hae)]
  apply integral_congr_ae
  exact Filter.Eventually.of_forall fun b =>
    integral_congr_ae ((Kernel.rnDeriv_eq_rnDeriv_measure (κ := P) (η := Q) (a := b)).mono
      fun y hy => congrArg (fun v : ℝ≥0∞ => f v.toReal) hy)

/-- The finite-integral premises isolate the Fubini conditions. -/
theorem policy_joint_weighted_identity
    {X A Y : Type*} [MeasurableSpace X] [MeasurableSpace A] [MeasurableSpace Y]
    [Fintype A] [MeasurableSingletonClass A]
    [MeasurableSpace.CountableOrCountablyGenerated (X × A) Y]
    (μ : Measure X) [IsProbabilityMeasure μ] (π : Kernel X A) [IsMarkovKernel π]
    (P Q : Kernel (X × A) Y) [IsMarkovKernel P] [IsMarkovKernel Q] (f : ℝ → ℝ)
    (hf : Integrable (fun z => f ((((μ.compProd π).compProd P).rnDeriv
        ((μ.compProd π).compProd Q) z).toReal)) ((μ.compProd π).compProd Q))
    (hCell : Integrable (fun b => ∫ y, f (((P b).rnDeriv (Q b) y).toReal) ∂(Q b))
      (μ.compProd π)) :
    (∫ z, f ((((μ.compProd π).compProd P).rnDeriv
        ((μ.compProd π).compProd Q) z).toReal) ∂((μ.compProd π).compProd Q)) =
      ∫ x, ∑ a, (π x).real {a} * (∫ y, f (((P (x, a)).rnDeriv
        (Q (x, a)) y).toReal) ∂(Q (x, a))) ∂μ := by
  rw [policy_joint_integral_of_rnDeriv (μ.compProd π) P Q f hf, Measure.integral_compProd hCell]
  apply integral_congr_ae
  filter_upwards [(Measure.integrable_compProd_iff hCell.aestronglyMeasurable).mp hCell |>.1]
    with x hx
  exact integral_fintype hx

/-! ## Proposition 2 and Corollary P1. Checks at the conjugate boundaries. -/

section Conjugates

open ConvexDualV3 DivergenceV3

private theorem chi_square_obj (t s : ℝ) (hs : 0 < s) :
    s * t - perspective chiSquared s =
      1 + s * (t - 1 / 2) - 1 / (2 * s) := by
  unfold perspective chiSquared
  field_simp
  ring

theorem chi_square_boundary_value : conjugate chiSquared (1 / 2) = (1 : EReal) := by
  change (⨆ s : PosReal, ((s.val * (1 / 2) : ℝ) : EReal) -
                  (perspective chiSquared s.val : EReal)) = (1 : EReal)
  apply le_antisymm
  · apply iSup_le
    intro s
    rw [← EReal.coe_sub, ← EReal.coe_one, EReal.coe_le_coe_iff, chi_square_obj _ _ s.property]
    have hp : 0 < 1 / (2 * s.val) := div_pos zero_lt_one (mul_pos (by norm_num) s.property)
    linarith
  · apply EReal.le_of_forall_ratCast_lt_imp_le
    intro q hq
    have h : (q : ℝ) < 1 := by
      exact EReal.coe_lt_coe_iff.mp (by simpa only [EReal.coe_one] using hq)
    let s : PosReal := ⟨1 / (1 - (q : ℝ)), by positivity⟩
    refine le_iSup_of_le s ?_
    rw [← EReal.coe_sub, EReal.coe_le_coe_iff, chi_square_obj _ _ s.property]
    have he : 1 / (2 * s.val) = (1 - (q : ℝ)) / 2 := by
      dsimp [s]
      field_simp
    rw [he]
    linarith

theorem chi_square_boundary_no_attainment (s : PosReal) :
    s.val * (1 / 2) - perspective chiSquared s.val < 1 := by
  rw [chi_square_obj _ _ s.property]
  have hp : 0 < 1 / (2 * s.val) := div_pos zero_lt_one (mul_pos (by norm_num) s.property)
  linarith

private theorem tv_perspective (s : ℝ) (hs : 0 < s) :
    perspective tv s = |1 - s| / 2 := by
  unfold perspective tv
  have he : s * (1 / s - 1) = 1 - s := by
    field_simp
  rw [← he, abs_mul, abs_of_pos hs]
  ring

theorem tv_low_no_attainment (t : ℝ) (ht : t < -(1 / 2)) (s : PosReal) :
    s.val * t - perspective tv s.val < -(1 / 2) := by
  rw [tv_perspective _ s.property]
  by_cases hs : s.val ≤ 1
  · rw [abs_of_nonneg (sub_nonneg.mpr hs)]
    have hm : s.val * (t + 1 / 2) < 0 := mul_neg_of_pos_of_neg s.property (by linarith)
    linarith
  · rw [abs_of_nonpos (by linarith : 1 - s.val ≤ 0)]
    have hp := mul_lt_mul_of_pos_left ht s.property
    have hs' : 1 < s.val := lt_of_not_ge hs
    linarith

theorem tv_low_value (t : ℝ) (ht : t < -(1 / 2)) :
    conjugate tv t = ((-(1 / 2) : ℝ) : EReal) := by
  change (⨆ s : PosReal, ((s.val * t : ℝ) : EReal) -
    (perspective tv s.val : EReal)) = ((-(1 / 2) : ℝ) : EReal)
  apply le_antisymm
  · apply iSup_le
    intro s
    rw [← EReal.coe_sub, EReal.coe_le_coe_iff]
    exact (tv_low_no_attainment t ht s).le
  · apply EReal.le_of_forall_ratCast_lt_imp_le
    intro q hq
    have hq' := EReal.coe_lt_coe_iff.mp hq
    let d : ℝ := -(t + 1 / 2)
    have hd : 0 < d := by dsimp [d]; linarith
    let s : PosReal := ⟨min 1 ((-(1 / 2) - (q : ℝ)) / d), lt_min zero_lt_one (by
      exact div_pos (sub_pos.mpr hq') hd)⟩
    refine le_iSup_of_le s ?_
    rw [← EReal.coe_sub, EReal.coe_le_coe_iff, tv_perspective _ s.property]
    have hs₁ : s.val ≤ 1 := min_le_left _ _
    have hs₂ : s.val * d ≤ -(1 / 2) - (q : ℝ) :=
      (le_div_iff₀ hd).mp (min_le_right _ _)
    rw [abs_of_nonneg (sub_nonneg.mpr hs₁)]
    dsimp [d] at hs₂
    linarith only [hs₂]

private theorem js_critical_obj (s : ℝ) (hs : 0 < s) :
    s * (Real.log 2 / 2) - perspective js s =
      (Real.log (1 + s) - Real.log 2 + s * Real.log (1 + 1 / s)) / 2 := by
  unfold perspective js
  have hss : (1 + s) ≠ 0 := by positivity
  have h₂ : (2 * s) ≠ 0 := by positivity
  have hratio : (1 / s + 1) / 2 = (1 + s) / (2 * s) := by
    field_simp
  have hplus : 1 + 1 / s = (1 + s) / s := by
    field_simp
    ring
  rw [hratio, Real.log_div hss h₂, Real.log_mul (by norm_num : (2 : ℝ) ≠ 0) hs.ne',
    hplus, Real.log_div hss hs.ne', one_div, Real.log_inv]
  field_simp
  ring

theorem js_critical_value : conjugate js (Real.log 2 / 2) = ⊤ := by
  change (⨆ s : PosReal, ((s.val * (Real.log 2 / 2) : ℝ) : EReal) -
    (perspective js s.val : EReal)) = ⊤
  apply top_unique
  apply EReal.le_of_forall_ratCast_lt_imp_le
  intro q _
  let s : PosReal := ⟨2 * Real.exp (2 * (q : ℝ)), by positivity⟩
  refine le_iSup_of_le s ?_
  rw [← EReal.coe_sub, EReal.coe_le_coe_iff, js_critical_obj _ s.property]
  have h₁ : Real.log s.val ≤ Real.log (1 + s.val) :=
    Real.log_le_log s.property (by linarith)
  have he : Real.log s.val = Real.log 2 + 2 * (q : ℝ) := by
    dsimp [s]
    rw [Real.log_mul (by norm_num) (Real.exp_ne_zero _), Real.log_exp]
  have h₂ : 0 ≤ s.val * Real.log (1 + 1 / s.val) :=
    mul_nonneg s.property.le (Real.log_nonneg (by
      have h : 0 ≤ 1 / s.val := div_nonneg zero_le_one s.property.le
      linarith))
  linarith

end Conjugates

end ITBoundArxivV3Terms.ProofAudit

namespace ITBoundArxivV3Terms.ProofAudit

open MeasureTheory ProbabilityTheory
open scoped ENNReal NNReal

/-! ## Section 4. An unbounded target even within the corrected ambiguity set. -/

theorem chiSquared_isGenerator : DivergenceV3.IsGenerator DivergenceV3.chiSquared := by
  refine ⟨⟨convex_Ici _, ?_⟩, by norm_num [DivergenceV3.chiSquared]⟩
  intro x _ y _ a b ha hb hab
  obtain rfl : b = 1 - a := by linarith
  simp only [smul_eq_mul]
  apply sub_nonneg.mp
  rw [show a * DivergenceV3.chiSquared x + (1-a) * DivergenceV3.chiSquared y
      - DivergenceV3.chiSquared (a*x+(1-a)*y)
      = a*(1-a)*(x-y)^2/2 by unfold DivergenceV3.chiSquared; ring]
  positivity

/-- For an integrable target with an unbounded essential upper tail, every
real threshold is achieved or exceeded by a mutually absolutely continuous
candidate in the chi-squared ambiguity set at propensity one-half. -/
theorem unbounded_target_half_chiSquared {Y : Type*} [MeasurableSpace Y]
    (P : Measure Y) [IsProbabilityMeasure P] {φ : Y → ℝ}
    (hφ : Measurable φ) (hI : Integrable φ P)
    (htail : ∀ t : ℝ, P {y | t ≤ φ y} ≠ 0) (t : ℝ) :
    ∃ Q ∈ BoundsV3.correctedAmbiguity Set.univ P DivergenceV3.chiSquared
        (DivergenceV3.radius DivergenceV3.chiSquared (1/2)),
        Integrable φ Q ∧ t ≤ BoundsV3.expect Q φ := by
  let M := 2*t - BoundsV3.expect P φ
  let E : Set Y := {y | M ≤ φ y}
  have hE : MeasurableSet E := measurableSet_le measurable_const hφ
  let R : Measure Y := cond P E
  let e : ℝ≥0 := 1/2
  let Q := DivergenceV3.mixture e P R
  have hR : IsProbabilityMeasure R := cond_isProbabilityMeasure (htail M)
  have hMixture : DivergenceV3.StructuralMixture e P Q :=
    ⟨by norm_num [e], R, hR, rfl⟩
  have hQ : IsProbabilityMeasure Q := ⟨by
    unfold Q DivergenceV3.mixture
    simp only [add_apply, smul_apply, measure_univ, smul_eq_mul, mul_one,
      ← ENNReal.coe_add]
    exact_mod_cast (show e + (1-e) = 1 by norm_num [e])⟩
  have hFwd := DivergenceV3.structural_ac (show e ≠ 0 by norm_num [e]) hMixture
  have hRrev : R ≪ P := cond_absolutelyContinuous
  have hRev : Q ≪ P := Measure.AbsolutelyContinuous.add_left
    (Measure.AbsolutelyContinuous.rfl.smul_left _) (hRrev.smul_left _)
  have hDensity := DivergenceV3.structural_density_le
    (show 0 < e by norm_num [e]) hMixture
  have hBound : ∀ᵐ y ∂Q,
      ‖DivergenceV3.chiSquared (DivergenceV3.density P Q y)‖ ≤ (1/2 : ℝ) := by
    filter_upwards [hDensity] with y hy
    have hr0 : 0 ≤ DivergenceV3.density P Q y := ENNReal.toReal_nonneg
    have hr2 : DivergenceV3.density P Q y ≤ 2 := by simpa [e] using hy
    rw [Real.norm_eq_abs, abs_of_nonneg (by unfold DivergenceV3.chiSquared; positivity)]
    unfold DivergenceV3.chiSquared
    nlinarith [mul_nonneg hr0 (sub_nonneg.mpr hr2)]
  have hCan : DivergenceV3.CanIntegrate P Q DivergenceV3.chiSquared :=
    ⟨hFwd, (integrable_const (1/2 : ℝ)).mono'
      ((by unfold DivergenceV3.chiSquared DivergenceV3.density
           fun_prop : Measurable (fun y => DivergenceV3.chiSquared
             (DivergenceV3.density P Q y))).aestronglyMeasurable) hBound⟩
  have hBall := DivergenceV3.radius_bound DivergenceV3.chiSquared
    chiSquared_isGenerator (show 0 < e by norm_num [e]) hMixture hCan
  have hMember : Q ∈ BoundsV3.correctedAmbiguity Set.univ P DivergenceV3.chiSquared
      (DivergenceV3.radius DivergenceV3.chiSquared (1/2)) := by
    refine ⟨⟨Set.mem_univ _, hQ, hFwd, hCan.2, ?_⟩, hRev⟩
    simpa [DivergenceV3.fDivergence, BoundsV3.divergence,
      BoundsV3.expect, BoundsV3.density, DivergenceV3.density, e] using hBall
  have hRφ : Integrable φ R := by
    change Integrable φ ((P E)⁻¹ • P.restrict E)
    exact (hI.mono_measure Measure.restrict_le_self).smul_measure
      (ENNReal.inv_ne_top.mpr (htail M))
  have hIR₁ := hI.smul_measure (c := (e : ℝ≥0∞)) ENNReal.coe_ne_top
  have hIR₂ := hRφ.smul_measure (c := ((1 - e : ℝ≥0) : ℝ≥0∞)) ENNReal.coe_ne_top
  have hQφ : Integrable φ Q := hIR₁.add_measure hIR₂
  have hLower : M ≤ BoundsV3.expect R φ := by
    have hmono : ∀ᵐ y ∂R, M ≤ φ y := ProbabilityTheory.ae_cond_mem hE
    simpa [BoundsV3.expect] using integral_mono_ae (integrable_const M) hRφ hmono
  refine ⟨Q, hMember, hQφ, ?_⟩
  unfold BoundsV3.expect at *
  unfold Q DivergenceV3.mixture
  rw [integral_add_measure hIR₁ hIR₂, integral_smul_measure, integral_smul_measure]
  simp only [smul_eq_mul, ENNReal.coe_toReal]
  have he : (e : ℝ) = 1/2 := by norm_num [e]
  have he' : ((1 - e : ℝ≥0) : ℝ) = 1/2 := by norm_num [e]
  rw [he, he']
  change 2*t - ∫ x, φ x ∂P ≤ ∫ x, φ x ∂R at hLower
  linarith

end ITBoundArxivV3Terms.ProofAudit

/-! ## Proposition 4. Counterexample to a shared pointwise null set. -/

namespace ITBoundArxivV3Terms.RiskV3.SparseCounterexample

noncomputable section
open MeasureTheory
open scoped ENNReal

abbrev Param := Nuisance Bool ℝ

def sparse (h u : Param) : Prop :=
  (∀ a x, h a x = 0) ∧
  (∀ a x, u a x = 0 ∨ u a x = 1) ∧
  ∀ a, ({x | u a x ≠ 1} : Set ℝ).Finite

def paste (B : Set (Bool × ℝ)) (f g : Param) : Param := by
  classical
  exact fun a x ↦ if (a, x) ∈ B then f a x else g a x

theorem sparse_paste (B : Set (Bool × ℝ)) {h₁ u₁ h₂ u₂ : Param}
    (h₁s : sparse h₁ u₁) (h₂s : sparse h₂ u₂) :
    sparse (paste B h₁ h₂) (paste B u₁ u₂) := by
  classical
  refine ⟨?_, ?_, ?_⟩
  · intro a x
    by_cases H : (a,x) ∈ B <;> simp [paste, H, h₁s.1, h₂s.1]
  · intro a x
    by_cases H : (a,x) ∈ B
    · simpa [paste, H] using h₁s.2.1 a x
    · simpa [paste, H] using h₂s.2.1 a x
  · intro a
    apply (Set.Finite.union (h₁s.2.2 a) (h₂s.2.2 a)).subset
    intro x hx
    change paste B u₁ u₂ a x ≠ 1 at hx
    by_cases H : (a,x) ∈ B
    · exact Or.inl (by simpa [paste, H] using hx)
    · exact Or.inr (by simpa [paste, H] using hx)

def mu : Measure ℝ := volume.restrict (Set.Icc 0 1)
theorem mu_univ : mu Set.univ = 1 := by
  rw [mu, Measure.restrict_apply_univ, Real.volume_Icc]
  norm_num

local instance : IsProbabilityMeasure mu := ⟨mu_univ⟩

def cRisk (h u : Param) (a : Bool) (x : ℝ) : ℝ :=
  conditionalRisk (fun _ _ ↦ Measure.dirac ()) (dualLoss (fun p ↦ 1 - p)
    (fun t ↦ max t (-(1 / 2))) (fun _ : Unit ↦ 0)
    h u (fun _ _ ↦ 1 / 2)) a x

def risk (h u : Param) : ℝ :=
  (∫ x, cRisk h u false x ∂mu) / 2 + (∫ x, cRisk h u true x ∂mu) / 2

def baselineH : Param := fun _ _ ↦ 0
def baselineU : Param := fun _ _ ↦ 1

def singletonU (a₀ : Bool) (x₀ : ℝ) : Param := by
  classical
  exact fun a x ↦ if a = a₀ ∧ x = x₀ then 0 else 1

theorem baseline_sparse : sparse baselineH baselineU := by
  refine ⟨fun _ _ ↦ rfl, fun _ _ ↦ Or.inr rfl, ?_⟩
  intro a
  simp [baselineU]

theorem singleton_sparse (a₀ : Bool) (x₀ : ℝ) : sparse baselineH (singletonU a₀ x₀) := by
  classical
  refine ⟨fun _ _ ↦ rfl, ?_, ?_⟩
  · intro a x
    by_cases hx : a = a₀ ∧ x = x₀ <;> simp [singletonU, hx]
  · intro a
    apply (Set.finite_singleton x₀).subset
    intro x hx
    by_contra h
    have hne : x ≠ x₀ := by simpa using h
    have hnot : ¬(a = a₀ ∧ x = x₀) := fun H ↦ hne H.2
    have hn : singletonU a₀ x₀ a x ≠ 1 := hx
    exact hn (by simp [singletonU, hnot])

theorem cRisk_one {h u : Param} {a : Bool} {x : ℝ}
    (hh : h a x = 0) (hu : u a x = 1) : cRisk h u a x = 1 := by
  simp [cRisk, conditionalRisk, dualLoss, outcomeLoss, scale, hh, hu]
  norm_num

theorem cRisk_half {h u : Param} {a : Bool} {x : ℝ}
    (hh : h a x = 0) (hu : u a x = 0) : cRisk h u a x = 1 / 2 := by
  simp [cRisk, conditionalRisk, dualLoss, outcomeLoss, scale, hh, hu]
  norm_num

theorem sparse_ae_cRisk_one {h u : Param} (hf : sparse h u) (a : Bool) :
    ∀ᵐ x ∂mu, cRisk h u a x = 1 := by
  have huVol : ∀ᵐ x ∂(volume : Measure ℝ), u a x = 1 :=
    ae_iff.mpr ((hf.2.2 a).measure_zero volume)
  have hu : ∀ᵐ x ∂mu, u a x = 1 := ae_mono Measure.restrict_le_self huVol
  filter_upwards [hu] with x hux
  exact cRisk_one (hf.1 a x) hux

theorem sparse_cRisk_integrable {h u : Param} (hf : sparse h u) (a : Bool) :
    Integrable (cRisk h u a) mu := by
  have ha : cRisk h u a =ᵐ[mu] (fun _ : ℝ ↦ 1) := sparse_ae_cRisk_one hf a
  exact (integrable_const (1 : ℝ)).congr ha.symm

theorem sparse_risk_one {h u : Param} (hf : sparse h u) :
    risk h u = 1 := by
  have arm (a : Bool) : (∫ x, cRisk h u a x ∂mu) = 1 := by
    calc
      _ = ∫ _x : ℝ, (1 : ℝ) ∂mu := integral_congr_ae (sparse_ae_cRisk_one hf a)
      _ = 1 := by simp [integral_const, Measure.real_def]
  simp [risk, arm false, arm true]
  norm_num

theorem baseline_global_but_nowhere_pointwise :
    (∀ h u, sparse h u → risk baselineH baselineU ≤ risk h u) ∧
    (∀ a x, ∃ h u, sparse h u ∧ cRisk h u a x < cRisk baselineH baselineU a x) := by
  refine ⟨?_, ?_⟩
  · intro h u hs
    rw [sparse_risk_one baseline_sparse, sparse_risk_one hs]
  · intro a x
    refine ⟨baselineH, singletonU a x, singleton_sparse a x, ?_⟩
    rw [cRisk_half rfl (by simp [singletonU]), cRisk_one rfl rfl]
    norm_num

theorem not_ae_global_comparator :
    ¬ ∀ᵐ x ∂mu, ∀ a h u, sparse h u →
      cRisk baselineH baselineU a x ≤ cRisk h u a x := by
  intro hae
  have impossible : ∀ᵐ _x ∂mu, False := by
    filter_upwards [hae] with x hx
    obtain ⟨h,u,hs,hi⟩ := baseline_global_but_nowhere_pointwise.2 false x
    exact (not_le_of_gt hi) (hx false h u hs)
  rw [ae_iff] at impossible
  simp at impossible

end

end ITBoundArxivV3Terms.RiskV3.SparseCounterexample

namespace ITBoundArxivV3Terms.ProofAudit

/-! ## Corollary P1. All five formulas under the published convention s > 0. -/

open ConvexDualV3 DivergenceV3

private theorem conjugate_of_attainment (f : ℝ → ℝ) (t m : ℝ)
    (hbound : ∀ p : PosReal, p.val * t - perspective f p.val ≤ m)
    (s : PosReal) (hs : s.val * t - perspective f s.val = m) :
    conjugate f t = (m : EReal) := by
  change (⨆ r : PosReal, ((r.val * t : ℝ) : EReal) -
    (perspective f r.val : EReal)) = (m : EReal)
  apply le_antisymm
  · apply iSup_le
    intro r
    rw [← EReal.coe_sub, EReal.coe_le_coe_iff]
    exact hbound r
  · refine le_iSup_of_le s ?_
    rw [← EReal.coe_sub, EReal.coe_le_coe_iff, hs]

private theorem conjugate_of_cofinal (f : ℝ → ℝ) (t : ℝ)
    (hunbd : ∀ q : ℚ, ∃ p : PosReal, (q : ℝ) ≤ p.val * t - perspective f p.val) :
    conjugate f t = ⊤ := by
  change (⨆ s : PosReal, ((s.val * t : ℝ) : EReal) -
    (perspective f s.val : EReal)) = ⊤
  apply top_unique
  apply EReal.le_of_forall_ratCast_lt_imp_le
  intro q _
  obtain ⟨p, hp⟩ := hunbd q
  refine le_iSup_of_le p ?_
  rw [← EReal.coe_sub, EReal.coe_le_coe_iff]
  exact hp

theorem chi_square_conjugate_formula : HasConjugateFormula .chiSquare := by
  intro t
  change conjugate chiSquared t = if t ≤ 1/2 then ((1-Real.sqrt (1-2*t) : ℝ) : EReal) else ⊤
  by_cases ht : t ≤ 1/2
  · rw [ite_eq_left ht]
    rcases lt_or_eq_of_le ht with hlt | hEq
    · let a := Real.sqrt (1 - 2 * t)
      have ha : 0 < a := Real.sqrt_pos.mpr (by linarith)
      have ha2 : a ^ 2 = 1 - 2 * t := Real.sq_sqrt (by linarith)
      have hr : t - 1 / 2 = - (a^2) / 2 := by linarith
      let s : PosReal := ⟨1/a, one_div_pos.mpr ha⟩
      change conjugate chiSquared t = ((1-a : ℝ) : EReal)
      refine conjugate_of_attainment _ _ _ ?_ s ?_
      · intro p
        have hi : (a * p.val - 1)^2 / p.val =
            a^2 * p.val - 2*a + 1/p.val := by
          field_simp [p.property.ne']
          ring
        have hh := div_nonneg (sq_nonneg (a * p.val - 1)) p.property.le
        rw [hi] at hh
        rw [chi_square_obj _ _ p.property, hr, show 1/(2*p.val) = (1/p.val)/2 by ring]
        linarith only [hh]
      · rw [chi_square_obj _ _ s.property, hr]
        dsimp [s]
        have h1 : (1/a) * (-(a^2)/2) = -a/2 := by field_simp
        have h2 : 1/(2*(1/a)) = a/2 := by field_simp
        rw [h1,h2]
        ring
    · subst t
      simpa using chi_square_boundary_value
  · rw [ite_eq_right ht]
    have hδ : 0 < t - 1/2 := by linarith [lt_of_not_ge ht]
    apply conjugate_of_cofinal
    intro q
    let s : PosReal := ⟨max 1 (((q : ℝ)+1)/(t-1/2)), zero_lt_one.trans_le (le_max_left _ _)⟩
    refine ⟨s, ?_⟩
    have hs1 : 1 ≤ s.val := le_max_left _ _
    have hs2 : (q : ℝ) + 1 ≤ s.val * (t - 1/2) :=
      (div_le_iff₀ hδ).mp (le_max_right _ _)
    have hb : 1/(2*s.val) ≤ 1 := (div_le_one (by
      exact mul_pos (by norm_num) s.property)).mpr (by linarith)
    rw [chi_square_obj _ _ s.property]
    linarith

theorem tv_conjugate_formula : HasConjugateFormula .tv := by
  intro t
  change conjugate tv t = if t ≤ 1/2 then ((max (-1/2) t : ℝ) : EReal) else ⊤
  by_cases ht : t ≤ 1/2
  · rw [ite_eq_left ht]
    rcases lt_or_ge t (-(1/2)) with hl | hl
    · rw [max_eq_left (by linarith : t ≤ -1/2)]
      rw [show (-1 / 2 : ℝ) = -(1 / 2) by norm_num]
      exact tv_low_value t hl
    · rw [max_eq_right (by linarith : -1/2 ≤ t)]
      let s : PosReal := ⟨1, zero_lt_one⟩
      refine conjugate_of_attainment _ _ _ ?_ s ?_
      · intro p
        rw [tv_perspective _ p.property]
        by_cases hp : p.val ≤ 1
        · rw [abs_of_nonneg (sub_nonneg.mpr hp)]
          have h := mul_nonneg (sub_nonneg.mpr hp) (show 0 ≤ t + 1/2 by linarith)
          nlinarith only [h]
        · have hp' : 1 ≤ p.val := le_of_not_ge hp
          rw [abs_of_nonpos (by linarith : 1-p.val ≤ 0)]
          have h := mul_nonneg (sub_nonneg.mpr hp') (sub_nonneg.mpr ht)
          nlinarith only [h]
      · rw [tv_perspective _ s.property]
        simp [s]
  · rw [ite_eq_right ht]
    have hδ : 0 < t - 1/2 := by linarith [lt_of_not_ge ht]
    apply conjugate_of_cofinal
    intro q
    let s : PosReal := ⟨max 1 ((q : ℝ)/(t-1/2)), zero_lt_one.trans_le (le_max_left _ _)⟩
    refine ⟨s, ?_⟩
    have hs1 : 1 ≤ s.val := le_max_left _ _
    have hs2 : (q : ℝ) ≤ s.val * (t - 1/2) :=
      (div_le_iff₀ hδ).mp (le_max_right _ _)
    rw [tv_perspective _ s.property, abs_of_nonpos (by linarith : 1-s.val ≤ 0)]
    linarith

private theorem kl_perspective (s : ℝ) (hs : 0 < s) :
    perspective kl s = -Real.log s := by
  unfold perspective kl
  rw [one_div, Real.log_inv, ← mul_assoc, mul_inv_cancel₀ hs.ne', one_mul]

theorem kl_conjugate_formula : HasConjugateFormula .kl := by
  intro t
  change conjugate kl t = if t < 0 then ((-1-Real.log (-t) : ℝ) : EReal) else ⊤
  by_cases ht : t < 0
  · rw [ite_eq_left ht]
    let a := -t
    have ha : 0 < a := by dsimp [a]; linarith
    let s : PosReal := ⟨1/a, one_div_pos.mpr ha⟩
    refine conjugate_of_attainment _ _ _ ?_ s ?_
    · intro p
      rw [kl_perspective _ p.property]
      have h := Real.log_le_sub_one_of_pos (mul_pos ha p.property)
      rw [Real.log_mul ha.ne' p.property.ne'] at h
      dsimp [a] at h
      linarith only [h]
    · rw [kl_perspective _ s.property]
      dsimp [s]
      rw [show t = -a by simp [a], one_div, Real.log_inv]
      field_simp
  · rw [ite_eq_right ht]
    have ht0 := le_of_not_gt ht
    apply conjugate_of_cofinal
    intro q
    let s : PosReal := ⟨Real.exp (q : ℝ), Real.exp_pos _⟩
    refine ⟨s, ?_⟩
    rw [kl_perspective _ s.property]
    have h : 0 ≤ s.val * t := mul_nonneg s.property.le ht0
    dsimp [s] at *
    rw [Real.log_exp]
    linarith

private theorem hellinger_obj (t s : ℝ) (hs : 0 < s) :
    s * t - perspective hellinger s =
      (t-1/2)*(Real.sqrt s)^2 + Real.sqrt s - 1/2 := by
  let u := Real.sqrt s
  have hu : 0 < u := Real.sqrt_pos.mpr hs
  have hsq : u^2 = s := Real.sq_sqrt hs.le
  have hv : Real.sqrt (1/s) = 1/u := by
    dsimp [u]
    rw [Real.sqrt_div (by norm_num : (0:ℝ) ≤ 1), Real.sqrt_one]
  unfold perspective hellinger
  rw [hv]
  change s*t - s*((1/u-1)^2/2) = (t-1/2)*u^2+u-1/2
  rw [← hsq]
  field_simp [hu.ne']
  ring

theorem hellinger_conjugate_formula : HasConjugateFormula .hellinger := by
  intro t
  change conjugate hellinger t =
    if t < 1/2 then ((t / (1-2*t) : ℝ) : EReal) else ⊤
  by_cases ht : t < 1/2
  · rw [ite_eq_left ht]
    let d := 1-2*t
    have hd : 0 < d := by dsimp [d]; linarith
    have hr : t - 1/2 = -d/2 := by dsimp [d]; ring
    have hh : t/d = 1/(2*d)-1/2 := by field_simp [hd.ne']; dsimp [d]; ring
    let s : PosReal := ⟨(1/d)^2, sq_pos_of_pos (one_div_pos.mpr hd)⟩
    change conjugate hellinger t = ((t/d : ℝ) : EReal)
    refine conjugate_of_attainment _ _ _ ?_ s ?_
    · intro p
      let u := Real.sqrt p.val
      have he : (d*u-1)^2/(2*d)=d*u^2/2-u+1/(2*d) := by
        field_simp [hd.ne']
        ring
      have hn := div_nonneg (sq_nonneg (d*u-1)) (by positivity : 0 ≤ 2*d)
      rw [he] at hn
      rw [hellinger_obj _ _ p.property, hr, hh]
      change -d/2*u^2+u-1/2 ≤ 1/(2*d)-1/2
      linarith only [hn]
    · rw [hellinger_obj _ _ s.property, hr, hh]
      dsimp [s]
      rw [Real.sqrt_sq (one_div_pos.mpr hd).le]
      field_simp [hd.ne']
      ring
  · rw [ite_eq_right ht]
    have ht' : 0 ≤ t-1/2 := sub_nonneg.mpr (le_of_not_gt ht)
    apply conjugate_of_cofinal
    intro q
    let u := max 1 ((q:ℝ)+1)
    have hu : 0 < u := zero_lt_one.trans_le (le_max_left _ _)
    let s : PosReal := ⟨u^2, sq_pos_of_pos hu⟩
    refine ⟨s, ?_⟩
    rw [hellinger_obj _ _ s.property]
    dsimp [s]
    rw [Real.sqrt_sq hu.le]
    have h₁ : (q:ℝ)+1 ≤ u := le_max_right _ _
    have h₂ := mul_nonneg ht' (sq_nonneg u)
    linarith only [h₁,h₂]

private theorem js_general_obj (t s : ℝ) (hs : 0 < s) :
    2 * (s * t - perspective js s) =
      s * (2*t - Real.log s + Real.log (1+s) - Real.log 2) +
        (Real.log (1+s) - Real.log 2) := by
  unfold perspective js
  have hss : (1+s) ≠ 0 := by positivity
  have h₂ : (2*s) ≠ 0 := by positivity
  have hratio : (1/s+1)/2 = (1+s)/(2*s) := by field_simp
  rw [hratio, Real.log_div hss h₂, Real.log_mul (by norm_num : (2:ℝ) ≠ 0) hs.ne',
    one_div, Real.log_inv]
  field_simp
  ring

private theorem js_log_ratio (t s k m : ℝ) (hs : 0 < s) (hk : 0 < k) (hm : 0 < m)
    (hlog : Real.log k = 2*t) :
    2 * (s*t - perspective js s) + Real.log m =
      s * Real.log (k*(1+s)/(2*s)) + Real.log (m*(1+s)/2) := by
  rw [js_general_obj _ _ hs]
  have hss : (1+s) ≠ 0 := by positivity
  have h₂ : (2*s) ≠ 0 := by positivity
  have hk' : k*(1+s) ≠ 0 := by positivity
  have hm' : m*(1+s) ≠ 0 := by positivity
  rw [Real.log_div hk' h₂, Real.log_div hm' (by norm_num : (2:ℝ) ≠ 0),
    Real.log_mul hk.ne' hss, Real.log_mul hm.ne' hss,
    Real.log_mul (by norm_num : (2:ℝ) ≠ 0) hs.ne', hlog]
  ring

theorem js_conjugate_formula : HasConjugateFormula .js := by
  intro t
  let critical := Real.log 2/2
  change conjugate js t = if t < critical then ((-Real.log (2-Real.exp (2*t))/2 : ℝ) : EReal) else ⊤
  by_cases ht : t < critical
  · rw [ite_eq_left ht]
    let k := Real.exp (2*t)
    have hk : 0 < k := Real.exp_pos _
    have hk₂ : k < 2 := by
      have h : 2*t < Real.log 2 := by dsimp [critical] at ht; linarith
      have he := Real.exp_lt_exp.mpr h
      rw [Real.exp_log (by norm_num : 0 < (2:ℝ))] at he
      exact he
    have hlog : Real.log k = 2*t := Real.log_exp _
    let m := 2-k
    have hm : 0 < m := sub_pos.mpr hk₂
    let s : PosReal := ⟨k/m, div_pos hk hm⟩
    change conjugate js t = ((-Real.log m/2 : ℝ) : EReal)
    refine conjugate_of_attainment _ _ _ ?_ s ?_
    · intro p
      have h1 := Real.log_le_sub_one_of_pos (show 0 < k*(1+p.val)/(2*p.val) by
        have hp := p.property
        positivity)
      have h2 := Real.log_le_sub_one_of_pos (show 0 < m*(1+p.val)/2 by
        have hp := p.property
        positivity)
      have h3 := mul_le_mul_of_nonneg_left h1 p.property.le
      have h4 : p.val*(k*(1+p.val)/(2*p.val)-1) + (m*(1+p.val)/2-1) = 0 := by
        dsimp [m]
        field_simp [p.property.ne']
        ring
      have he := js_log_ratio t p.val k m p.property hk hm hlog
      linarith only [h2,h3,h4,he]
    · have h1 : k*(1+s.val)/(2*s.val) = 1 := by
        dsimp [s]
        field_simp [hk.ne',hm.ne']
        dsimp [m]
        ring
      have h2 : m*(1+s.val)/2 = 1 := by
        dsimp [s]
        field_simp [hm.ne']
        dsimp [m]
        ring
      have he := js_log_ratio t s.val k m s.property hk hm hlog
      rw [h1,h2,Real.log_one,mul_zero,add_zero] at he
      linarith only [he]
  · rw [ite_eq_right ht]
    have ht' : critical ≤ t := le_of_not_gt ht
    apply top_unique
    change ⊤ ≤ conjugate js t
    calc
      ⊤ = conjugate js critical := js_critical_value.symm
      _ ≤ conjugate js t := by
        apply iSup_mono
        intro p
        rw [← EReal.coe_sub, ← EReal.coe_sub, EReal.coe_le_coe_iff]
        exact sub_le_sub_right (mul_le_mul_of_nonneg_left ht' p.property.le) _

end ITBoundArxivV3Terms.ProofAudit

namespace ITBoundArxivV3Terms.ProofAudit

open MeasureTheory ProbabilityTheory
open scoped ENNReal

/-! ## Theorem 2. Full first equality for the corrected ambiguity set. -/

theorem corrected_candidate_primal
    {Y : Type*} [MeasurableSpace Y] (P Q : Measure Y) [IsProbabilityMeasure P]
    (ambient : Set (Measure Y)) (f : ℝ → ℝ) (η : ℝ) (φ : Y → ℝ)
    (hc : Q ∈ BoundsV3.correctedAmbiguity ambient P f η)
    (hi : Integrable φ Q) :
    (BoundsV3.expect Q φ : EReal) ≤ BoundsV3.primal ambient P f η φ := by
  rcases hc with ⟨⟨hamb, hprob, hPQ, hfi, hbound⟩, hQP⟩
  let _ : IsProbabilityMeasure Q := hprob
  let s := DivergenceV3.density Q P
  have hpersp : (fun y => BoundsV3.perspective f (s y)) =ᵐ[P]
      (fun y => s y * f (BoundsV3.density Q P y)) := by
    filter_upwards [Measure.inv_rnDeriv' hPQ] with y hy
    have hi' : 1 / s y = BoundsV3.density Q P y := by
      have he := congrArg ENNReal.toReal hy
      simpa [s, DivergenceV3.density, BoundsV3.density, one_div, ENNReal.toReal_inv] using he
    simp [BoundsV3.perspective, hi']
  have ha : P.withDensity (fun y => ENNReal.ofReal (s y)) = Q := by
    rw [← Measure.withDensity_rnDeriv_eq Q P hQP]
    apply withDensity_congr_ae
    filter_upwards [Measure.rnDeriv_ne_top Q P] with y hy
    exact ENNReal.ofReal_toReal hy
  have hm : BoundsV3.expect P (fun y => BoundsV3.perspective f (s y)) =
      BoundsV3.divergence f P Q := by
    rw [BoundsV3.expect, integral_congr_ae hpersp]
    exact integral_toReal_rnDeriv_mul hQP
  have hs : s ∈ BoundsV3.feasibleRatio ambient P f η := by
    refine ⟨(Measure.measurable_rnDeriv Q P).ennreal_toReal,
      DivergenceV3.density_ae_pos Q P ⟨hQP, hPQ⟩, Measure.integrable_toReal_rnDeriv,
      DivergenceV3.density_mean_one Q P hQP, by rwa [ha], ?_, hm.trans_le hbound⟩
    exact ((integrable_toReal_rnDeriv_mul_iff hQP).2 hfi).congr hpersp.symm
  exact le_sSup ⟨s, hs, (integrable_toReal_rnDeriv_mul_iff hQP).2 hi,
    congrArg (fun z : ℝ => (z : EReal)) (integral_toReal_rnDeriv_mul hQP).symm⟩

theorem feasible_ratio_ambiguity
    {Y : Type*} [MeasurableSpace Y] (P : Measure Y) [IsProbabilityMeasure P]
    (ambient : Set (Measure Y)) (f : ℝ → ℝ) (η : ℝ) (φ s : Y → ℝ)
    (hf : s ∈ BoundsV3.feasibleRatio ambient P f η)
    (hi : Integrable (fun y => s y * φ y) P) :
    ((BoundsV3.expect P (fun y => s y * φ y) : ℝ) : EReal) ≤
      BoundsV3.upper (BoundsV3.correctedAmbiguity ambient P f η) φ := by
  rcases hf with ⟨hsm, hsp, hsi, hsmass, hamb, hg, hgη⟩
  let d : Y → ℝ≥0∞ := fun y => ENNReal.ofReal (s y)
  let Q := P.withDensity d
  have hd : Measurable d := hsm.ennreal_ofReal
  have hdn : ∀ᵐ y ∂P, d y ≠ 0 := by
    filter_upwards [hsp] with y hy
    exact (ENNReal.ofReal_pos.mpr hy).ne'
  let _ : IsProbabilityMeasure Q := ⟨by
    rw [show Q = P.withDensity d from rfl, withDensity_apply _ MeasurableSet.univ,
      Measure.restrict_univ]
    change (∫⁻ y, ENNReal.ofReal (s y) ∂P) = 1
    rw [← ofReal_integral_eq_lintegral_ofReal hsi
      (hsp.mono fun _ hy => hy.le)]
    exact congrArg ENNReal.ofReal hsmass⟩
  have hPQ : P ≪ Q := withDensity_absolutelyContinuous' hd.aemeasurable hdn
  have hQP : Q ≪ P := withDensity_absolutelyContinuous _ _
  have hr : (fun y => (Q.rnDeriv P y).toReal) =ᵐ[P] s := by
    filter_upwards [Measure.rnDeriv_withDensity P hd, hsp] with y hy hp
    change ((P.withDensity d).rnDeriv P y).toReal = s y
    rw [hy]
    exact ENNReal.toReal_ofReal hp.le
  have hpersp : (fun y => BoundsV3.perspective f (s y)) =ᵐ[P]
      (fun y => (Q.rnDeriv P y).toReal * f (BoundsV3.density Q P y)) := by
    filter_upwards [Measure.inv_rnDeriv' hPQ, hr] with y hy hyr
    have he := congrArg ENNReal.toReal hy
    have hi' : 1 / s y = BoundsV3.density Q P y := by
      simpa [BoundsV3.density, one_div, ENNReal.toReal_inv, hyr] using he
    simp [BoundsV3.perspective, hi', hyr]
  have hfi : Integrable (fun y => f (BoundsV3.density Q P y)) Q :=
    (integrable_toReal_rnDeriv_mul_iff hQP).1 (hg.congr hpersp)
  have hm : BoundsV3.expect P (fun y => BoundsV3.perspective f (s y)) =
      BoundsV3.divergence f P Q := by
    rw [BoundsV3.expect, integral_congr_ae hpersp]
    exact integral_toReal_rnDeriv_mul hQP
  have hcy : Q ∈ BoundsV3.correctedAmbiguity ambient P f η :=
    ⟨⟨hamb, inferInstance, hPQ, hfi, hm.symm.trans_le hgη⟩, hQP⟩
  have hrφ : (fun y => (Q.rnDeriv P y).toReal * φ y) =ᵐ[P] (fun y => s y * φ y) := by
    filter_upwards [hr] with y hy
    rw [hy]
  have hiQ : Integrable φ Q := (integrable_toReal_rnDeriv_mul_iff hQP).1 (hi.congr hrφ.symm)
  refine le_sSup ⟨Q, hcy, hiQ, ?_⟩
  exact congrArg (fun z : ℝ => (z : EReal))
    ((integral_congr_ae hrφ.symm).trans (integral_toReal_rnDeriv_mul hQP))

theorem corrected_ambiguity_eq_primal
    {Y : Type*} [MeasurableSpace Y] (P : Measure Y) [IsProbabilityMeasure P]
    (ambient : Set (Measure Y)) (f : ℝ → ℝ) (η : ℝ) (φ : Y → ℝ) :
    BoundsV3.upper (BoundsV3.correctedAmbiguity ambient P f η) φ =
      BoundsV3.primal ambient P f η φ := by
  apply le_antisymm <;> apply sSup_le
  · rintro z ⟨Q, hc, hi, rfl⟩
    exact corrected_candidate_primal P Q ambient f η φ hc hi
  · rintro z ⟨s, hc, hi, rfl⟩
    exact feasible_ratio_ambiguity P ambient f η φ s hc hi

/-! ## Theorem 2. Positive multiplier values near the zero-multiplier branch. -/

private theorem extended_expectation_le_constant {Y : Type*} [MeasurableSpace Y]
    (P : Measure Y) [IsProbabilityMeasure P] {G : Y → EReal} {c : ℝ}
    (h : ∀ᵐ y ∂P, G y ≤ (c : EReal)) :
    ConvexDualV3.extendedExpectation P G ≤ (c : EReal) := by
  have hp : (∫⁻ y, (G y).toENNReal ∂P) ≤ ENNReal.ofReal c := by
    calc
      _ ≤ ∫⁻ _y, (c : EReal).toENNReal ∂P :=
        lintegral_mono_ae (h.mono fun y hy => EReal.toENNReal_le_toENNReal hy)
      _ = _ := by simp [lintegral_const]
  have hn : ENNReal.ofReal (-c) ≤ (∫⁻ y, (-G y).toENNReal ∂P) := by
    calc
      ENNReal.ofReal (-c) = ∫⁻ _y, (↑(-c) : EReal).toENNReal ∂P := by
        simp [lintegral_const]
      _ ≤ _ := lintegral_mono_ae (h.mono fun y hy => by
        rw [EReal.coe_neg]
        exact EReal.toENNReal_le_toENNReal (EReal.neg_le_neg_iff.mpr hy))
  calc
    _ ≤ (ENNReal.ofReal c : EReal) - (ENNReal.ofReal (-c) : EReal) :=
      EReal.sub_le_sub (EReal.coe_ennreal_le_coe_ennreal_iff.mpr hp)
        (EReal.coe_ennreal_le_coe_ennreal_iff.mpr hn)
    _ = (c : EReal) := by
      rw [EReal.coe_ennreal_ofReal, EReal.coe_ennreal_ofReal, ← EReal.coe_sub]
      congr 1
      by_cases hc : 0 ≤ c
      · simp [max_eq_left hc, max_eq_right (neg_nonpos.mpr hc)]
      · have hc' : c ≤ 0 := le_of_not_ge hc
        simp [max_eq_right hc', max_eq_left (neg_nonneg.mpr hc')]

/-- Positive-multiplier upper estimate used when passing to lambda = 0. -/
theorem positive_lambda_approximation {Y : Type*} [MeasurableSpace Y]
    (P : Measure Y) [IsProbabilityMeasure P] (f : ℝ → ℝ) (φ : Y → ℝ)
    (η M b : ℝ) (lam : ConvexDualV3.PosReal)
    (hM : ∀ᵐ y ∂P, φ y ≤ M)
    (hb : ∀ r : ℝ, 0 < r → b * (r - 1) ≤ f r) :
    ConvexDualV3.dualObjective P f φ η lam (M+lam.val*b) ≤ ((M+lam.val*η : ℝ) : EReal) := by
  have hConj : ∀ᵐ y ∂P,
      ConvexDualV3.conjugate f ((φ y - (M+lam.val*b)) / lam.val) ≤ (↑(-b) : EReal) := by
    filter_upwards [hM] with y hy
    apply ConvexDualV3.conjugate_le_of_supportingSlope f b _ hb
    apply (div_le_iff₀ lam.property).2
    linarith
  have hExp := extended_expectation_le_constant P hConj
  have hl : (0 : EReal) ≤ (lam.val : EReal) := by exact_mod_cast lam.property.le
  unfold ConvexDualV3.dualObjective
  calc
    _ ≤ (↑(M + lam.val * b + lam.val * η) : EReal) + (lam.val : EReal) * (↑(-b) : EReal) :=
      add_le_add_right (mul_le_mul_of_nonneg_left hExp hl) _
    _ = ((M+lam.val*η : ℝ) : EReal) := by
      rw [← EReal.coe_mul, ← EReal.coe_add]
      congr 1
      ring

/-! ## Theorem 4. From deterministic deviations to the local squared bound. -/

theorem marginal_quadratic_of_uniform_erm
    {Θ : Type*} {domain near : Set Θ} (R Rfit Rhat : Θ → ℝ)
    (θ₀ θhat : Θ) (distance : Θ → ℝ) (a b gap k : ℝ)
    (h₀ : θ₀ ∈ domain) (hhat : θhat ∈ domain)
    (hmin : Rhat θhat ≤ Rhat θ₀)
    (sampling : ∀ θ ∈ domain, |Rhat θ - Rfit θ| ≤ a)
    (nuisance : ∀ θ ∈ domain, |Rfit θ - R θ| ≤ b)
    (separation : ∀ θ ∈ domain \ near, gap ≤ R θ - R θ₀)
    (growth : ∀ θ ∈ near, (k / 2) * distance θ ^ 2 ≤ R θ - R θ₀)
    (hk : 0 < k) (hgap : 2*a + 2*b < gap) :
    θhat ∈ near ∧ distance θhat ^ 2 ≤ 2 * (2*a + 2*b) / k := by
  have h1 := (abs_le.mp (sampling θhat hhat)).1
  have h2 := (abs_le.mp (nuisance θhat hhat)).1
  have h3 := (abs_le.mp (sampling θ₀ h₀)).2
  have h4 := (abs_le.mp (nuisance θ₀ h₀)).2
  have hexcess : R θhat - R θ₀ ≤ 2*a + 2*b := by linarith
  have hhnear : θhat ∈ near := by
    by_contra hn
    have := separation θhat ⟨hhat, hn⟩
    linarith
  refine ⟨hhnear, (le_div_iff₀ hk).mpr ?_⟩
  have h := (growth θhat hhnear).trans hexcess
  linarith

end ITBoundArxivV3Terms.ProofAudit

namespace ITBoundArxivV3Terms.ProofAudit

/-! ## Proposition 2. Attainment and subgradients for an extended-real generator. -/

open ConvexDualV3
open Filter
open scoped Topology

noncomputable def extendedConjugate (f : ℝ → EReal) (t : ℝ) : EReal :=
  fenchelConjugate (extendedPerspective f) t

noncomputable def reciprocalObjective (f : ℝ → EReal) (t : ℝ) (r : PosReal) : EReal :=
  ((1 / r.val : ℝ) : EReal) * ((t : EReal) - f r.val)

private theorem extended_objective_reciprocal (f : ℝ → EReal) (t : ℝ) (s : PosReal) :
    ((s.val * t : ℝ) : EReal) - extendedPerspective f s =
      reciprocalObjective f t ⟨1 / s.val, one_div_pos.mpr s.property⟩ := by
  unfold extendedPerspective reciprocalObjective
  simp only [one_div_div, div_one]
  rw [EReal.mul_sub_of_nonneg_of_ne_top (EReal.coe_nonneg.mpr s.property.le)
    (EReal.coe_ne_top _), EReal.coe_mul]

theorem extended_conjugate_reciprocal (f : ℝ → EReal) (t : ℝ) :
    extendedConjugate f t = ⨆ r : PosReal, reciprocalObjective f t r := by
  change (⨆ s : PosReal, ((s.val * t : ℝ) : EReal) -
    extendedPerspective f s) = _
  apply le_antisymm
  · apply iSup_le
    intro s
    rw [extended_objective_reciprocal]
    exact le_iSup (reciprocalObjective f t) _
  · apply iSup_le
    intro r
    let s : PosReal := ⟨1 / r.val, one_div_pos.mpr r.property⟩
    refine le_iSup_of_le s ?_
    rw [extended_objective_reciprocal]
    have hr : (⟨1 / s.val, one_div_pos.mpr s.property⟩ : PosReal) = r := by
      ext
      simp [s]
    rw [hr]

def IsSupportingSlope (f : ℝ → EReal) (rStar : PosReal) (a : ℝ) : Prop :=
  ∀ r : PosReal, f rStar.val + ((a * (r.val - rStar.val) : ℝ) : EReal) ≤ f r.val

private theorem reciprocal_of_finite (f : ℝ → EReal) (t : ℝ) (r : PosReal)
    (hf : f r.val ≠ ⊤) (hf' : f r.val ≠ ⊥) :
    reciprocalObjective f t r = (((t - (f r.val).toReal) / r.val : ℝ) : EReal) := by
  unfold reciprocalObjective
  nth_rewrite 1 [← EReal.coe_toReal hf hf']
  rw [← EReal.coe_sub, ← EReal.coe_mul]
  congr 1
  ring

private theorem reciprocal_of_top (f : ℝ → EReal) (t : ℝ) (r : PosReal)
    (hf : f r.val = ⊤) : reciprocalObjective f t r = ⊥ := by
  unfold reciprocalObjective
  rw [hf]
  simp [sub_eq_add_neg, EReal.coe_mul_bot_of_pos (inv_pos.mpr r.property)]

/-- The attained-optimizer statement in Proposition 2, using supporting lines
to define subgradients for an extended-real generator. -/
theorem extended_conjugate_attained_support (f : ℝ → EReal) (t : ℝ) (rStar : PosReal)
    (hf : IsExtendedGenerator f)
    (hopt : extendedConjugate f t = reciprocalObjective f t rStar) :
    ∃ a : ℝ, IsSupportingSlope f rStar a ∧
      (t : EReal) = f rStar.val - ((rStar.val * a : ℝ) : EReal) ∧
      extendedConjugate f t = ((-a : ℝ) : EReal) := by
  have hbound (r : PosReal) : reciprocalObjective f t r ≤ extendedConjugate f t := by
    rw [extended_conjugate_reciprocal]
    exact le_iSup (reciprocalObjective f t) r
  have hStar : f rStar.val ≠ ⊤ := by
    intro htop
    obtain ⟨r0, hr0⟩ := hf.2.1
    have hb := hbound r0
    rw [hopt, reciprocal_of_top _ _ _ htop, reciprocal_of_finite _ _ _ hr0.ne (hf.1 r0)] at hb
    exact (EReal.coe_ne_bot _) (le_bot_iff.mp hb)
  let w := (f rStar.val).toReal
  let v := (t-w)/rStar.val
  have hvalue : extendedConjugate f t = (v : EReal) :=
    hopt.trans (reciprocal_of_finite _ _ _ hStar (hf.1 rStar))
  have hw : (w : EReal) = f rStar.val := EReal.coe_toReal hStar (hf.1 rStar)
  have hv : v * rStar.val = t-w := (div_mul_cancel₀ _ rStar.property.ne')
  refine ⟨-v, ?_, ?_, ?_⟩
  · intro r
    by_cases htop : f r.val = ⊤
    · rw [htop]
      exact le_top
    · have hI := hbound r
      rw [hvalue, reciprocal_of_finite _ _ _ htop (hf.1 r), EReal.coe_le_coe_iff] at hI
      have hI' := (div_le_iff₀ r.property).mp hI
      let z := (f r.val).toReal
      have hz : (z : EReal) = f r.val := EReal.coe_toReal htop (hf.1 r)
      rw [← hw, ← hz, ← EReal.coe_add, EReal.coe_le_coe_iff]
      change t-z ≤ v*r.val at hI'
      nlinarith only [hI',hv]
  · rw [← hw, ← EReal.coe_sub, EReal.coe_eq_coe_iff]
    nlinarith only [hv]
  · simpa using hvalue

theorem supporting_slope_eq_derivative (f : ℝ → EReal) (rStar : PosReal) (a d : ℝ)
    (hs : IsSupportingSlope f rStar a)
    (hfin : ∀ᶠ r in 𝓝 rStar.val, f r ≠ ⊤ ∧ f r ≠ ⊥)
    (hd : HasDerivAt (fun r => (f r).toReal) d rStar.val) : a = d := by
  let g := fun (r:ℝ) => (f r).toReal - a*r
  have hfinStar := hfin.self_of_nhds
  have hmin : IsLocalMin g rStar.val := by
    unfold IsLocalMin
    filter_upwards [hfin, Ioi_mem_nhds rStar.property] with r hr hp
    have hh := hs ⟨r,hp⟩
    change f rStar.val + ((a * (r-rStar.val) : ℝ) : EReal) ≤ f r at hh
    rw [← EReal.coe_toReal hfinStar.1 hfinStar.2, ← EReal.coe_add,
      ← EReal.coe_toReal hr.1 hr.2, EReal.coe_le_coe_iff] at hh
    change g rStar.val ≤ g r
    dsimp [g]
    linarith only [hh]
  have hda : HasDerivAt (fun r => a*r) a rStar.val := by
    simpa using (hasDerivAt_id rStar.val).const_mul a
  have hev : deriv g rStar.val = d-a := (hd.sub hda).deriv
  linarith only [hev,hmin.deriv_eq_zero]

theorem extended_attained_differentiable (f : ℝ → EReal) (t : ℝ)
    (rStar : PosReal) (d : ℝ) (hf : IsExtendedGenerator f)
    (hopt : extendedConjugate f t = reciprocalObjective f t rStar)
    (hfin : ∀ᶠ r in 𝓝 rStar.val, f r ≠ ⊤ ∧ f r ≠ ⊥)
    (hd : HasDerivAt (fun r => (f r).toReal) d rStar.val) :
    (t : EReal) = f rStar.val - ((rStar.val * d : ℝ) : EReal) ∧
      extendedConjugate f t = ((-d : ℝ) : EReal) := by
  obtain ⟨a, ha, h0, h1⟩ := extended_conjugate_attained_support f t rStar hf hopt
  rw [supporting_slope_eq_derivative f rStar a d ha hfin hd] at h0 h1
  exact ⟨h0,h1⟩

end ITBoundArxivV3Terms.ProofAudit

namespace ITBoundArxivV3Terms.ProofAudit

/-! ## Corollary T1.3. IPM and MMD bounds under the structural mixture. -/

open MeasureTheory ProbabilityTheory DivergenceV3
open scoped ENNReal NNReal InnerProductSpace

theorem tv_radius {e : ℝ} (he : 0 < e) (he1 : e ≤ 1) : radius tv e = 1 - e := by
  have h : 0 ≤ 1 / e - 1 := sub_nonneg.mpr ((le_div_iff₀ he).2 (by simpa using he1))
  rw [radius, tv, abs_of_nonneg h]
  norm_num [tv]
  field_simp
  ring

theorem tv_radius_le_pinsker_radius {e : ℝ} (he : 0 < e) (he1 : e ≤ 1) :
    1-e ≤ Real.sqrt (-(1/2 : ℝ) * Real.log e) := by
  let H (v : ℝ) := - Real.log v - 2 * (1-v)^2
  have hderiv (v : ℝ) (hv : 0 < v) :
      HasDerivAt H (-v⁻¹ + 4 * (1-v)) v := by
    have hd := (Real.hasDerivAt_log hv.ne').neg.sub
      ((((hasDerivAt_const v (1 : ℝ)).sub (hasDerivAt_id v)).pow 2).const_mul 2)
    convert hd using 1
    · ext w
      simp [H, Pi.sub_apply, Pi.pow_apply]
    · norm_num
      ring
  have hanti : AntitoneOn H (Set.Ioi 0) := by
    refine antitoneOn_of_hasDerivWithinAt_nonpos (convex_Ioi 0)
      (f' := fun v : ℝ => -v⁻¹ + 4 * (1-v))
      (fun v hv => (hderiv v hv).continuousAt.continuousWithinAt) ?_ ?_
    · intro v hv
      rw [interior_Ioi] at hv
      exact (hderiv v hv).hasDerivWithinAt
    · intro v hv
      rw [interior_Ioi] at hv
      have hpos : 0 < v := hv
      have hval : -v⁻¹ + 4 * (1-v) = -(2*v-1)^2/v := by
        field_simp
        ring
      rw [hval]
      exact div_nonpos_of_nonpos_of_nonneg (neg_nonpos.mpr (sq_nonneg _)) hpos.le
  have h0 : H 1 ≤ H e := hanti he (show (1 : ℝ) ∈ Set.Ioi 0 by simp) he1
  have H1 : H 1 = 0 := by norm_num [H]
  have hhalf : (1-e)^2 ≤ -(1/2 : ℝ) * Real.log e := by
    rw [H1] at h0
    dsimp [H] at h0
    linarith only [h0]
  apply (sq_le_sq₀ (sub_nonneg.mpr he1) (Real.sqrt_nonneg _)).mp
  rw [Real.sq_sqrt ((sq_nonneg _).trans hhalf)]
  exact hhalf

theorem bounded_test_expectations_le_twice_tv
    {Y : Type*} [MeasurableSpace Y] (P Q : Measure Y)
    [IsProbabilityMeasure P] [IsProbabilityMeasure Q]
    (hP : AC P Q) (φ : Y → ℝ) (hφP : Integrable φ P) (hφQ : Integrable φ Q)
    {C : ℝ} (hC : ∀ y, |φ y| ≤ C) :
    |(∫ y, φ y ∂P) - ∫ y, φ y ∂Q| ≤
      2 * C * ∫ y, tv (density P Q y) ∂Q := by
  have hrfn : AEMeasurable (P.rnDeriv Q) Q := (Measure.measurable_rnDeriv P Q).aemeasurable
  have hrfin : ∀ᵐ y ∂Q, P.rnDeriv Q y < ∞ := density_ae_finite P Q
  have hφqr : Integrable (fun y => density P Q y * φ y) Q := by
    have hW : Integrable φ (Q.withDensity (P.rnDeriv Q)) := by
      rw [Measure.withDensity_rnDeriv_eq P Q hP]
      exact hφP
    exact (integrable_withDensity_iff_integrable_smul₀' hrfn hrfin).mp hW
  have ht : Integrable (fun y => density P Q y - 1) Q :=
    Measure.integrable_toReal_rnDeriv.sub (integrable_const _)
  have hChange : (∫ y, density P Q y * φ y ∂Q) = ∫ y, φ y ∂P :=
    integral_toReal_rnDeriv_mul hP
  rw [← hChange, ← integral_sub hφqr hφQ]
  calc
    |∫ y, density P Q y * φ y - φ y ∂Q| ≤
        ∫ y, |density P Q y * φ y - φ y| ∂Q :=
      abs_integral_le_integral_abs
    _ ≤ ∫ y, C * |density P Q y - 1| ∂Q := by
      exact integral_mono ((hφqr.sub hφQ).abs) (ht.abs.const_mul C) (fun y => by
        rw [show density P Q y * φ y - φ y = (density P Q y - 1) * φ y by ring,
          abs_mul, mul_comm C]
        exact mul_le_mul_of_nonneg_left (hC y) (abs_nonneg _))
    _ = 2 * C * ∫ y, tv (density P Q y) ∂Q := by
      unfold tv
      rw [integral_const_mul, integral_div]
      ring

theorem ipm_bound_of_tv
    {Y : Type*} [MeasurableSpace Y] (P Q : Measure Y)
    [IsProbabilityMeasure P] [IsProbabilityMeasure Q] (hP : AC P Q) (C : ℝ)
    (hF : ∀ g ∈ PolicyMetricsV3.BoundedTests (Y := Y) C,
      Measurable g ∧ Integrable g P ∧ Integrable g Q) :
    PolicyMetricsV3.ipm P Q
      (PolicyMetricsV3.BoundedTests (Y := Y) C) hF ≤
      ENNReal.ofReal (2 * C * ∫ y, tv (density P Q y) ∂Q) := by
  apply iSup_le
  intro g
  refine ENNReal.ofReal_le_ofReal (bounded_test_expectations_le_twice_tv P Q hP g.val
    (hF g.val g.property).2.1 (hF g.val g.property).2.2 ?_)
  rcases g.property.2 with ⟨c, _, hcC, hc⟩
  exact fun y => (hc y).trans hcC.le

theorem mmd_bound_with_kernel_norm
    {Y H : Type*} [MeasurableSpace Y] [NormedAddCommGroup H] [InnerProductSpace ℝ H]
    [RKHS ℝ H Y ℝ] [CompleteSpace H]
    (P Q : Measure Y) [IsProbabilityMeasure P] [IsProbabilityMeasure Q] (hP : AC P Q)
    {K : ℝ} (hk : ∀ y : Y, ‖RKHS.kernel H y y‖ ≤ K)
    (hF : ∀ h : H, ‖h‖ ≤ 1 → Integrable (fun y : Y => RKHS.eval H y h) P ∧
        Integrable (fun y : Y => RKHS.eval H y h) Q) :
    PolicyMetricsV3.mmd P Q hF ≤
      ENNReal.ofReal (2 * Real.sqrt K * ∫ y, tv (density P Q y) ∂Q) := by
  apply iSup_le
  intro h
  refine ENNReal.ofReal_le_ofReal (bounded_test_expectations_le_twice_tv P Q hP
    (fun y : Y => RKHS.eval H y h.val) (hF h.val h.property).1 (hF h.val h.property).2 ?_)
  intro y
  change |h.val y| ≤ Real.sqrt K
  rw [← Real.norm_eq_abs]
  calc
    ‖h.val y‖ ≤ ‖h.val‖ * Real.sqrt ‖RKHS.kernel H y y‖ := RKHS.norm_apply_le h.val y
    _ ≤ 1 * Real.sqrt K :=
      mul_le_mul h.property (Real.sqrt_le_sqrt (hk y)) (Real.sqrt_nonneg _) zero_le_one
    _ = Real.sqrt K := one_mul _

theorem scalar_kernel_diagonal_norm
    {Y H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℝ H]
    [RKHS ℝ H Y ℝ] [CompleteSpace H] (y : Y) :
    ‖RKHS.kernel H y y‖ = PolicyMetricsV3.scalarKernel H y y := by
  let L : ℝ →L[ℝ] ℝ := RKHS.kernel H y y
  change ‖L‖ = L 1
  have h0 : 0 ≤ L 1 := by
    have h := RKHS.kernel_inner H y y (1 : ℝ) (1 : ℝ)
    change ⟪L 1, (1 : ℝ)⟫_ℝ = _ at h
    rw [Real.inner_apply, mul_one] at h
    rw [h]
    exact real_inner_self_nonneg
  apply le_antisymm
  · refine L.opNorm_le_bound h0 ?_
    intro x
    have hL : L x = x * L 1 := by simpa [smul_eq_mul] using L.map_smul x (1 : ℝ)
    rw [hL, Real.norm_eq_abs, abs_mul, abs_of_nonneg h0, Real.norm_eq_abs, mul_comm]
  · simpa [Real.norm_eq_abs, abs_of_nonneg h0] using L.le_opNorm (1 : ℝ)

theorem mmd_bound_with_kernel_diagonal
    {Y H : Type*} [MeasurableSpace Y] [NormedAddCommGroup H] [InnerProductSpace ℝ H]
    [RKHS ℝ H Y ℝ] [CompleteSpace H]
    (P Q : Measure Y) [IsProbabilityMeasure P] [IsProbabilityMeasure Q] (hP : AC P Q)
    {K : ℝ} (hk : PolicyMetricsV3.DiagonalBound
      (PolicyMetricsV3.scalarKernel H (Y := Y)) K)
    (hF : ∀ h : H, ‖h‖ ≤ 1 → Integrable (fun y : Y => RKHS.eval H y h) P ∧
        Integrable (fun y : Y => RKHS.eval H y h) Q) :
    PolicyMetricsV3.mmd P Q hF ≤
      ENNReal.ofReal (2 * Real.sqrt K * ∫ y, tv (density P Q y) ∂Q) := by
  refine mmd_bound_with_kernel_norm P Q hP (fun y => ?_) hF
  rw [scalar_kernel_diagonal_norm (H := H)]
  exact hk y

theorem tv_is_generator : IsGenerator tv := by
  refine ⟨?_, by simp [tv]⟩
  have h :=
    (convexOn_dist (1 : ℝ) (convex_Ici (0 : ℝ))).smul (c := (1 / 2 : ℝ)) (by norm_num)
  convert h using 1
  ext t
  simp only [tv, Real.dist_eq, smul_eq_mul]
  ring

theorem structural_tv_le_minimum
    {Y : Type*} [MeasurableSpace Y] (P Q : Measure Y)
    [IsProbabilityMeasure P] [IsProbabilityMeasure Q] {e : ℝ≥0}
    (he : 0 < e) (he1 : e ≤ 1) (hm : StructuralMixture e P Q) :
    (∫ y, tv (density P Q y) ∂Q) ≤
      min (1 - (e : ℝ)) (Real.sqrt (-(1/2 : ℝ) * Real.log (e : ℝ))) := by
  have hp : AC P Q := structural_ac he.ne' hm
  have hi : CanIntegrate P Q tv := by
    refine ⟨hp, ?_⟩
    exact (Measure.integrable_toReal_rnDeriv.sub (integrable_const (1 : ℝ))).abs.div_const _
  have hb := radius_bound tv tv_is_generator he hm hi
  have heR : 0 < (e : ℝ) := by exact_mod_cast he
  have he1R : (e : ℝ) ≤ 1 := by exact_mod_cast he1
  rw [fDivergence, tv_radius heR he1R] at hb
  exact le_min hb (hb.trans (tv_radius_le_pinsker_radius heR he1R))

theorem ipm_corollary_T1_3
    {Y : Type*} [MeasurableSpace Y] (P Q : Measure Y)
    [IsProbabilityMeasure P] [IsProbabilityMeasure Q] {e : ℝ≥0}
    (he : 0 < e) (he1 : e ≤ 1) (hm : StructuralMixture e P Q)
    {C : ℝ} (hC : 0 ≤ C)
    (hF : ∀ g ∈ PolicyMetricsV3.BoundedTests (Y := Y) C,
      Measurable g ∧ Integrable g P ∧ Integrable g Q) :
    PolicyMetricsV3.ipm P Q
      (PolicyMetricsV3.BoundedTests (Y := Y) C) hF ≤
      ENNReal.ofReal (2 * C * min (1 - (e : ℝ))
        (Real.sqrt (-(1/2 : ℝ) * Real.log (e : ℝ)))) := by
  exact (ipm_bound_of_tv P Q (structural_ac he.ne' hm) C hF).trans
    (ENNReal.ofReal_le_ofReal (mul_le_mul_of_nonneg_left (structural_tv_le_minimum P Q he he1 hm)
      (mul_nonneg (by norm_num) hC)))

theorem mmd_corollary_T1_3
    {Y H : Type*} [MeasurableSpace Y] [NormedAddCommGroup H] [InnerProductSpace ℝ H]
    [RKHS ℝ H Y ℝ] [CompleteSpace H]
    (P Q : Measure Y) [IsProbabilityMeasure P] [IsProbabilityMeasure Q] {e : ℝ≥0}
    (he : 0 < e) (he1 : e ≤ 1) (hm : StructuralMixture e P Q)
    {K : ℝ} (hk : PolicyMetricsV3.DiagonalBound
      (PolicyMetricsV3.scalarKernel H (Y := Y)) K)
    (hF : ∀ h : H, ‖h‖ ≤ 1 → Integrable (fun y : Y => RKHS.eval H y h) P ∧
        Integrable (fun y : Y => RKHS.eval H y h) Q) :
    PolicyMetricsV3.mmd P Q hF ≤
      ENNReal.ofReal (2 * Real.sqrt K * min (1 - (e : ℝ))
        (Real.sqrt (-(1/2 : ℝ) * Real.log (e : ℝ)))) := by
  exact (mmd_bound_with_kernel_diagonal P Q (structural_ac he.ne' hm) hk hF).trans
    (ENNReal.ofReal_le_ofReal (mul_le_mul_of_nonneg_left (structural_tv_le_minimum P Q he he1 hm)
      (mul_nonneg (by norm_num) (Real.sqrt_nonneg _))))

end ITBoundArxivV3Terms.ProofAudit
