import ITBoundArxivV3Terms
import ITBoundArxivV4SharpRadius
import Mathlib.Probability.Kernel.Composition.Lemmas
import ITBoundArxivV3ProofAudit
import Mathlib.Analysis.Convex.Deriv
import Mathlib.MeasureTheory.Measure.Decomposition.IntegralRNDeriv
import Mathlib.MeasureTheory.Measure.LogLikelihoodRatio
import Mathlib.MeasureTheory.Measure.TotalVariation.Basic
import Mathlib.Tactic
import Mathlib.Probability.Kernel.Composition.RadonNikodym
import Mathlib.Probability.Kernel.Composition.IntegralCompProd
import Mathlib.Analysis.Calculus.Taylor
import Mathlib.Analysis.SpecialFunctions.Integrals.Basic
import Mathlib.MeasureTheory.Integral.Bochner.SumMeasure
import Mathlib.Analysis.SpecialFunctions.Pow.Asymptotics
import Mathlib.MeasureTheory.Integral.Lebesgue.Add
import Mathlib.MeasureTheory.Constructions.BorelSpace.Order
import Mathlib.Analysis.Convex.Continuous
import Mathlib.MeasureTheory.Function.EssSup
import Mathlib.Tactic.Linarith
import Mathlib.Topology.Instances.Real.Lemmas
import Mathlib.Topology.Instances.Rat
import Mathlib.Analysis.SpecialFunctions.Log.NegMulLog
import Mathlib.InformationTheory.KullbackLeibler.DataProcessing
import Mathlib.Analysis.InnerProductSpace.Reproducing
import Mathlib.Analysis.InnerProductSpace.Dual
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.MeasureTheory.Integral.IntegrableOn
import Mathlib.Probability.Kernel.CondDistrib
import Mathlib.Probability.Distributions.Bernoulli
import Mathlib.Probability.Distributions.Poisson.Basic
import Mathlib.Probability.Distributions.Exponential
import Mathlib.Analysis.Calculus.Deriv.MeanValue
import Mathlib.Analysis.Asymptotics.Lemmas
import Mathlib.Probability.Distributions.Gaussian.Multivariate
import Mathlib.MeasureTheory.Integral.Pi
import Mathlib.MeasureTheory.Measure.Lebesgue.Basic
import Mathlib.Probability.Distributions.Gaussian.Real
import Mathlib.Probability.Moments.SubGaussian
import Mathlib.MeasureTheory.Measure.HasOuterApproxClosed
import Mathlib.Analysis.Calculus.ParametricIntegral
import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.MeasureTheory.Measure.Decomposition.RadonNikodym
import Mathlib.MeasureTheory.Function.ConvergenceInDistribution
import Mathlib.MeasureTheory.Measure.LevyConvergence
import Mathlib.Probability.CDF

/-!
# Formal checks for the v4 ITBound draft

This file extends the source-mapped v3 definitions. The sections below give
the SCM proof of Theorem 1, divergence identities and policy inequalities,
Theorem 3's ambiguity, primal, and dual equality, conditional risk identities,
and statistical-rate implications with explicit inputs.

The binary SCM witness in `ITBoundArxivV4SharpRadius.lean` combines with
Theorem 1 to prove the supremum in Theorem 2.
See `verification.md` for the coverage and assumptions of these checks.
-/

open MeasureTheory ProbabilityTheory Set ITBoundArxivV3Terms
open scoped ENNReal NNReal MeasureTheory ProbabilityTheory

namespace ITBoundV4Conditional

variable {W X Z Y : Type*} [MeasurableSpace W] [MeasurableSpace X] [MeasurableSpace Z]
  [MeasurableSpace Y] [StandardBorelSpace Y] [Nonempty Y]

set_option maxHeartbeats 500000 in
theorem condDistrib_tower_bool {μ : Measure W} [IsFiniteMeasure μ]
    {x : W → X} {a : W → Bool} {y : W → Y}
    (hx : Measurable x) (ha : Measurable a) (hy : Measurable y) :
    condDistrib y x μ =ᵐ[μ.map x]
      ((condDistrib a x μ) ⊗ₖ (condDistrib y (fun w ↦ (x w, a w)) μ)).snd := by
  apply condDistrib_ae_eq_of_measure_eq_compProd hx.aemeasurable hy.aemeasurable
  have hproj : Measurable (Prod.map id Prod.snd : X × (Bool × Y) → X × Y) :=
    measurable_id.prodMap measurable_snd
  have hassoc : Measurable (MeasurableEquiv.prodAssoc :
      (X × Bool) × Y ≃ᵐ X × (Bool × Y)) := MeasurableEquiv.prodAssoc.measurable
  rw [Kernel.snd_eq]
  rw [Measure.compProd_map measurable_snd, ← Measure.compProd_assoc',
    compProd_map_condDistrib hx.aemeasurable ha.aemeasurable,
    compProd_map_condDistrib (hx.prodMk ha).aemeasurable hy.aemeasurable,
    Measure.map_map hproj hassoc,
    Measure.map_map (hproj.comp hassoc) ((hx.prodMk ha).prodMk hy)]
  rfl

omit [StandardBorelSpace Y] [Nonempty Y] in
theorem map_compProd_left_equiv {ν : Measure Z} [IsFiniteMeasure ν]
    (κ : Kernel Z Y) [IsFiniteKernel κ] (e : Z ≃ᵐ X) :
    (ν ⊗ₘ κ).map (Prod.map e id) =
      (ν.map e) ⊗ₘ κ.comap e.symm e.symm.measurable := by
  ext s hs
  rw [Measure.map_apply (e.measurable.prodMap measurable_id) hs,
    Measure.compProd_apply (hs.preimage (e.measurable.prodMap measurable_id)),
    Measure.compProd_apply hs,
    lintegral_map (Kernel.measurable_kernel_prodMk_left hs) e.measurable]
  congr with z : 1
  simp only [Kernel.comap_apply, MeasurableEquiv.symm_apply_apply]
  rfl

theorem condDistrib_equiv_input {μ : Measure W} [IsFiniteMeasure μ]
    {z : W → Z} {y : W → Y}
    (hz : Measurable z) (hy : Measurable y)
    (e : Z ≃ᵐ X) :
    condDistrib y (e ∘ z) μ =ᵐ[μ.map (e ∘ z)]
      (condDistrib y z μ).comap e.symm e.symm.measurable := by
  apply condDistrib_ae_eq_of_measure_eq_compProd (e.measurable.comp hz).aemeasurable hy.aemeasurable
  rw [← Measure.map_map e.measurable hz, ← map_compProd_left_equiv,
    compProd_map_condDistrib hz.aemeasurable hy.aemeasurable,
    Measure.map_map (e.measurable.prodMap measurable_id) (hz.prodMk hy)]
  rfl

theorem condDistrib_ae_eq_on_bool_arm {μ : Measure W} [IsFiniteMeasure μ]
    {x : W → X} {a : W → Bool} {y y' : W → Y} (b : Bool)
    (hx : Measurable x) (ha : Measurable a) (hy : Measurable y) (hy' : Measurable y')
    (hagree : ∀ w, a w = b → y w = y' w) :
    ∀ᵐ z ∂μ.map (fun w ↦ (x w, a w)), z.2 = b →
      condDistrib y (fun w ↦ (x w, a w)) μ z =
        condDistrib y' (fun w ↦ (x w, a w)) μ z := by
  let z : W → X × Bool := fun w ↦ (x w, a w)
  let v : W → Y × Y := fun w ↦ (y w, y' w)
  have hz : Measurable z := hx.prodMk ha
  have hv : Measurable v := hy.prodMk hy'
  have hmeas : MeasurableSet {p : (X × Bool) × (Y × Y) | p.1.2 = b → p.2.1 = p.2.2} := by
    have hA : MeasurableSet {p : (X × Bool) × (Y × Y) | p.1.2 = b} :=
      measurableSet_eq_fun (measurable_snd.comp measurable_fst) measurable_const
    have hY : MeasurableSet {p : (X × Bool) × (Y × Y) | p.2.1 = p.2.2} :=
      measurableSet_eq_fun (measurable_fst.comp measurable_snd)
        (measurable_snd.comp measurable_snd)
    convert hA.compl.union hY using 1
    ext p
    exact imp_iff_not_or
  have hdiag : ∀ᵐ p ∂μ.map (fun w ↦ (z w, v w)), p.1.2 = b → p.2.1 = p.2.2 := by
    exact (ae_map_iff (hz.prodMk hv).aemeasurable hmeas).2
      (ae_of_all _ fun w ↦ hagree w)
  rw [← compProd_map_condDistrib hz.aemeasurable hv.aemeasurable] at hdiag
  have hdiag' := Measure.ae_ae_of_ae_compProd hdiag
  have hfst := condDistrib_comp (μ := μ) hz.aemeasurable hv.aemeasurable
    (measurable_fst : Measurable (Prod.fst : Y × Y → Y))
  have hsnd := condDistrib_comp (μ := μ) hz.aemeasurable hv.aemeasurable
    (measurable_snd : Measurable (Prod.snd : Y × Y → Y))
  filter_upwards [hdiag', hfst, hsnd] with q hq hqf hqs hqb
  change condDistrib (Prod.fst ∘ v) z μ q = condDistrib (Prod.snd ∘ v) z μ q
  rw [hqf, hqs, Kernel.map_apply _ measurable_fst, Kernel.map_apply _ measurable_snd]
  exact Measure.map_congr <| hq.mono fun _ hp ↦ hp hqb


omit [StandardBorelSpace Y] [Nonempty Y] in
theorem bool_compProd_snd (κ : Kernel X Bool) [IsFiniteKernel κ]
    (η : Kernel (X × Bool) Y) [IsFiniteKernel η] (x : X) (a : Bool) :
    (κ ⊗ₖ η).snd x =
      (κ x {a}) • η (x, a) + (κ x {!a}) • η (x, !a) := by
  ext s hs
  rw [Kernel.snd_apply, Measure.map_apply measurable_snd hs,
    Kernel.compProd_apply (measurable_snd hs), lintegral_fintype, Fintype.sum_bool,
    add_apply, smul_apply, smul_apply]
  have hpre (b : Bool) : Prod.mk b ⁻¹' ((Prod.snd : Bool × Y → Y) ⁻¹' s) = s := rfl
  simp only [hpre]
  cases a <;> simp [mul_comm, add_comm]

omit [StandardBorelSpace Y] [Nonempty Y] in
theorem ae_bool_arm_smul_eq {ν : Measure Bool} (a : Bool)
    {κ η : Bool → Measure Y}
    (h : ∀ᵐ b ∂ν, b = a → κ b = η b) :
    (ν {a}) • κ a = (ν {a}) • η a := by
  by_cases hν : ν {a} = 0
  · rw [hν, zero_smul, zero_smul]
  · have hEq : κ a = η a := by
      by_contra hne
      rw [ae_iff] at h
      exact hν (measure_mono_null (by
        intro b hb
        have hb' : b = a := Set.mem_singleton_iff.mp hb
        subst b
        simpa using hne) h)
    rw [hEq]


private theorem bool_singleton_compl (a : Bool) : ({a} : Set Bool)ᶜ = {!a} := by
  ext b
  cases a <;> cases b <;> decide

theorem scm_conditional_structuralMixture
    {U E₀ E₁ E₂ E₃ : Type*}
    [MeasurableSpace U] [MeasurableSpace E₀] [MeasurableSpace E₁]
    [MeasurableSpace E₂] [MeasurableSpace E₃]
    (M : CausalV3.SCM U X Y E₀ E₁ E₂ E₃) (a : Bool) :
    ∀ᵐ x ∂M.exogenousLaw.map M.covariate,
      DivergenceV3.StructuralMixture ((M.propensityKernel x) {a}).toNNReal
        (M.P a x) (M.Q a x) := by
  let μ := M.exogenousLaw
  let κ := M.propensityKernel
  let z := fun w ↦ (M.covariate w, M.treatment w)
  let η := condDistrib (M.potentialOutcome a) z μ
  let _ : IsMarkovKernel κ := by
    change IsMarkovKernel (condDistrib M.treatment M.covariate μ)
    infer_instance
  let _ : IsMarkovKernel η := by
    dsimp only [η]
    infer_instance
  have hx := M.measurable_covariate
  have ha := M.measurable_treatment
  have hp := M.measurable_potentialOutcome a
  have hobs := M.measurable_outcome
  have htower : M.interventionalKernel a =ᵐ[μ.map M.covariate] (κ ⊗ₖ η).snd :=
    condDistrib_tower_bool hx ha hp
  have hagree : ∀ᵐ q ∂μ.map z, q.2 = a →
      η q = condDistrib M.outcome z μ q := by
    apply condDistrib_ae_eq_on_bool_arm a hx ha hp hobs
    intro w hw
    simp only [CausalV3.SCM.outcome, hw]
  have hswap : ∀ᵐ q ∂μ.map z,
      condDistrib M.outcome z μ q = M.observationalKernel (q.2, q.1) := by
    exact condDistrib_equiv_input (ha.prodMk hx) hobs MeasurableEquiv.prodComm
  have hall : ∀ᵐ q ∂μ.map z, q.2 = a → η q = M.P a q.1 := by
    filter_upwards [hagree, hswap] with q hq hq' hqa
    rw [hq hqa, hq', hqa]
    rfl
  have hz : μ.map z = μ.map M.covariate ⊗ₘ κ :=
    (compProd_map_condDistrib hx.aemeasurable ha.aemeasurable).symm
  rw [hz] at hall
  have hall' := Measure.ae_ae_of_ae_compProd hall
  filter_upwards [htower, hall'] with x hxt hxarm
  have hsmul := ae_bool_arm_smul_eq a hxarm
  have hinf : ((κ x) {a}) ≠ ∞ := measure_ne_top _ _
  have hcoe : ((((κ x) {a}).toNNReal : ℝ≥0) : ℝ≥0∞) = (κ x) {a} :=
    ENNReal.coe_toNNReal hinf
  have hle : ((κ x) {a}).toNNReal ≤ 1 := by
    exact_mod_cast (show ((((κ x) {a}).toNNReal : ℝ≥0) : ℝ≥0∞) ≤ 1 by
      rw [hcoe, ← measure_univ (μ := κ x)]
      exact measure_mono (Set.subset_univ _))
  refine ⟨hle, η (x, !a), inferInstance, ?_⟩
  unfold DivergenceV3.mixture
  rw [hcoe, ENNReal.coe_sub, ENNReal.coe_one, hcoe,
    ← measure_univ (μ := κ x), ← measure_compl (measurableSet_singleton a) hinf,
    bool_singleton_compl]
  change M.interventionalKernel a x = _
  rw [hxt, bool_compProd_snd κ η x a, hsmul]


private theorem convex_bounded_zero_to {f : ℝ → ℝ} {L : ℝ}
    (hf : ConvexOn ℝ (Set.Ici 0) f) (hL : 0 < L) :
    ∃ C : ℝ, ∀ t ∈ Set.Icc 0 L, ‖f t‖ ≤ C := by
  let B := max (f 0) (f (2 * L))
  have hmax : ∀ t ∈ Set.Icc 0 (2 * L), f t ≤ B := by
    intro t ht
    exact hf.le_max_of_mem_Icc (by simp) (Set.mem_Ici.mpr (by linarith)) ht
  refine ⟨|B| + 2 * |f L|, ?_⟩
  intro t ht
  have htl : t ≤ L := ht.2
  have ht0 : 0 ≤ t := ht.1
  have hupper := hmax t ⟨ht0, by linarith⟩
  have hreflect := hmax (2 * L - t) ⟨by linarith, by linarith⟩
  have hmid := hf.2 (Set.mem_Ici.mpr ht0) (Set.mem_Ici.mpr (show 0 ≤ 2 * L - t by linarith))
    (show (0 : ℝ) ≤ 1 / 2 by norm_num) (show (0 : ℝ) ≤ 1 / 2 by norm_num)
    (show (1 : ℝ) / 2 + 1 / 2 = 1 by norm_num)
  simp only [smul_eq_mul] at hmid
  rw [show (1 / 2 : ℝ) * t + (1 / 2) * (2 * L - t) = L by ring] at hmid
  rw [Real.norm_eq_abs, abs_le]
  exact ⟨by linarith [le_abs_self B, neg_abs_le (f L)],
    by linarith [le_abs_self B, abs_nonneg (f L)]⟩

omit [StandardBorelSpace Y] [Nonempty Y] in
theorem convex_canIntegrate_of_structuralMixture {P Q : Measure Y}
    [IsProbabilityMeasure P] [IsProbabilityMeasure Q]
    {e : ℝ≥0} {f : ℝ → ℝ} (hf : DivergenceV3.IsGenerator f)
    (he : 0 < e) (hm : DivergenceV3.StructuralMixture e P Q) :
    DivergenceV3.CanIntegrate P Q f := by
  refine ⟨DivergenceV3.structural_ac he.ne' hm, ?_⟩
  classical
  have hed : (0 : ℝ) < (e : ℝ) := by exact_mod_cast he
  obtain ⟨C, hC⟩ := convex_bounded_zero_to hf.1 (one_div_pos.mpr hed)
  let F := (Set.Ioi (0 : ℝ)).piecewise f (fun _ ↦ f 0)
  have hF : Measurable F := by
    apply ContinuousOn.measurable_piecewise _ continuousOn_const measurableSet_Ioi
    simpa only [interior_Ici] using hf.1.continuousOn_interior
  have hF_eq (t : ℝ) (ht : 0 ≤ t) : F t = f t := by
    rcases ht.eq_or_lt with rfl | hpos
    · simp [F]
    · simp [F, hpos]
  have hden : Measurable (DivergenceV3.density P Q) :=
    (Measure.measurable_rnDeriv P Q).ennreal_toReal
  have hcomp : (fun y ↦ f (DivergenceV3.density P Q y)) = F ∘ DivergenceV3.density P Q :=
    funext fun y ↦ (hF_eq _ ENNReal.toReal_nonneg).symm
  have hmeas : Measurable (fun y ↦ f (DivergenceV3.density P Q y)) := by
    rw [hcomp]
    exact hF.comp hden
  refine Integrable.of_bound hmeas.aestronglyMeasurable C ?_
  filter_upwards [DivergenceV3.structural_density_le he hm] with y hy
  exact hC _ ⟨ENNReal.toReal_nonneg, hy⟩

theorem scm_conditional_divergence_radius
    {U E₀ E₁ E₂ E₃ : Type*}
    [MeasurableSpace U] [MeasurableSpace E₀] [MeasurableSpace E₁]
    [MeasurableSpace E₂] [MeasurableSpace E₃]
    (M : CausalV3.SCM U X Y E₀ E₁ E₂ E₃) (a : Bool) (f : ℝ → ℝ)
    (hf : DivergenceV3.IsGenerator f) :
    ∀ᵐ x ∂M.exogenousLaw.map M.covariate, 0 < M.propensity a x →
      ∃ h : DivergenceV3.CanIntegrate (M.P a x) (M.Q a x) f,
        DivergenceV3.fDivergence (M.P a x) (M.Q a x) f h ≤
          DivergenceV3.radius f (M.propensity a x) := by
  filter_upwards [scm_conditional_structuralMixture M a] with x hx he
  let _ : IsMarkovKernel M.observationalKernel := by
    unfold CausalV3.SCM.observationalKernel
    infer_instance
  let _ : IsMarkovKernel (M.interventionalKernel a) := by
    unfold CausalV3.SCM.interventionalKernel
    infer_instance
  let _ : IsProbabilityMeasure (M.P a x) := by
    unfold CausalV3.SCM.P
    infer_instance
  let _ : IsProbabilityMeasure (M.Q a x) := by
    unfold CausalV3.SCM.Q
    infer_instance
  have he' : 0 < (M.propensityKernel x {a}).toNNReal := by exact_mod_cast he
  let h := convex_canIntegrate_of_structuralMixture hf he' hx
  exact ⟨h, DivergenceV3.radius_bound f hf he' hx h⟩

theorem scm_conditional_radius_one
    {U E₀ E₁ E₂ E₃ : Type*}
    [MeasurableSpace U] [MeasurableSpace E₀] [MeasurableSpace E₁]
    [MeasurableSpace E₂] [MeasurableSpace E₃]
    (M : CausalV3.SCM U X Y E₀ E₁ E₂ E₃) (a : Bool) (f : ℝ → ℝ)
    (hf : DivergenceV3.IsGenerator f) :
    ∀ᵐ x ∂M.exogenousLaw.map M.covariate, M.propensity a x = 1 →
      M.P a x = M.Q a x ∧ DivergenceV3.radius f 1 = 0 := by
  filter_upwards [scm_conditional_structuralMixture M a] with x hx he
  change (((M.propensityKernel x {a}).toNNReal : ℝ≥0) : ℝ) = 1 at he
  have he' : (M.propensityKernel x {a}).toNNReal = 1 := by exact_mod_cast he
  obtain ⟨_, R, _, hQ⟩ := hx
  rw [he'] at hQ
  exact ⟨by simpa [DivergenceV3.mixture] using hQ.symm, DivergenceV3.radius_one hf⟩

end ITBoundV4Conditional

#print axioms ITBoundV4Conditional.scm_conditional_structuralMixture
#print axioms ITBoundV4Conditional.convex_canIntegrate_of_structuralMixture
#print axioms ITBoundV4Conditional.scm_conditional_divergence_radius
#print axioms ITBoundV4Conditional.scm_conditional_radius_one

namespace ITBoundArxivV3Terms.DivergenceV3
open MeasureTheory
open scoped ENNReal

theorem two_hellinger_le_adjusted_kl {t : ℝ} (ht : 0 ≤ t) :
    2 * hellinger t ≤ kl t - t + 1 := by
  rcases ht.eq_or_lt with rfl | hpos
  · norm_num [hellinger, kl]
  have hs : 0 < Real.sqrt t := Real.sqrt_pos.2 hpos
  have hlog := Real.log_le_sub_one_of_pos (inv_pos.mpr hs)
  rw [Real.log_inv, Real.log_sqrt ht] at hlog
  have hm := mul_le_mul_of_nonneg_left hlog (show 0 ≤ 2 * t by positivity)
  have hst : t * (Real.sqrt t)⁻¹ = Real.sqrt t := by
    apply (mul_inv_eq_iff_eq_mul₀ hs.ne').2
    nlinarith [Real.sq_sqrt ht]
  have hsq := Real.sq_sqrt ht
  unfold hellinger kl
  nlinarith [show (2 * t) * ((Real.sqrt t)⁻¹ - 1) = 2 * Real.sqrt t - 2 * t by
    linear_combination 2 * hst]

theorem hellinger_le_half_kl {Y : Type*} [MeasurableSpace Y] (P Q : Measure Y)
    [IsProbabilityMeasure P] [IsProbabilityMeasure Q]
    (hH : CanIntegrate P Q hellinger) (hK : CanIntegrate P Q kl) :
    fDivergence P Q hellinger hH ≤ fDivergence P Q kl hK / 2 := by
  have hd : Integrable (density P Q) Q := Measure.integrable_toReal_rnDeriv
  have hleft := hH.2.const_mul 2
  have hs : Integrable (fun y ↦ kl (density P Q y) - density P Q y) Q := hK.2.sub hd
  have hright : Integrable (fun y ↦ kl (density P Q y) - density P Q y + 1) Q :=
    hs.add (integrable_const (1 : ℝ))
  have h := integral_mono_ae hleft hright
    (ae_of_all Q (fun y ↦ two_hellinger_le_adjusted_kl
      (show 0 ≤ density P Q y from ENNReal.toReal_nonneg)))
  change (∫ y, 2 * hellinger (density P Q y) ∂Q) ≤
    (∫ y, (kl (density P Q y) - density P Q y) + 1 ∂Q) at h
  rw [integral_const_mul, integral_add hs (integrable_const (1 : ℝ)),
    integral_sub hK.2 hd, density_mean_one P Q hH.1] at h
  unfold fDivergence
  simp [measureReal_def] at h
  linarith
end ITBoundArxivV3Terms.DivergenceV3
#print axioms ITBoundArxivV3Terms.DivergenceV3.hellinger_le_half_kl

noncomputable section
namespace ITBoundArxivV3Terms.RatesV3
open MeasureTheory Filter
open scoped ENNReal

variable {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω}
variable {E F : ℕ → Set Ω} {X Y : ℕ → Ω → ℝ} {a b : ℕ → ℝ}

theorem hp_univ : HighProbability P (fun _ => Set.univ) := by
  intro ε hε
  refine ⟨0, ?_⟩
  intro n hn
  simp

theorem hp_inter (hE : HighProbability P E) (hF : HighProbability P F) :
    HighProbability P (fun n => E n ∩ F n) := by
  intro ε hε
  obtain ⟨N, hN⟩ := hE (ε / 2) (by linarith)
  obtain ⟨M, hM⟩ := hF (ε / 2) (by linarith)
  refine ⟨max N M, ?_⟩
  intro n hn
  rw [Set.compl_inter]
  calc
    _ ≤ P (E n)ᶜ + P (F n)ᶜ := measure_union_le _ _
    _ ≤ ENNReal.ofReal (ε / 2) + ENNReal.ofReal (ε / 2) :=
      add_le_add (hN n ((le_max_left _ _).trans hn)) (hM n ((le_max_right _ _).trans hn))
    _ = _ := by rw [← ENNReal.ofReal_add (by linarith) (by linarith)]; congr 1; ring

theorem Op_dominate_on (hE : HighProbability P E) (hY : Op P Y a)
    {C : ℝ} (hC : 0 < C)
    (hXY : ∀ n w, w ∈ E n → |X n w| ≤ C * |Y n w|) :
    Op P X a := by
  intro ε hε
  obtain ⟨D, hD, N, hN⟩ := hY (ε / 2) (by linarith)
  obtain ⟨M, hM⟩ := hE (ε / 2) (by linarith)
  refine ⟨C * D, mul_pos hC hD, max N M, ?_⟩
  intro n hn
  have hsub : {w | C * D * a n < |X n w|} ⊆
      {w | D * a n < |Y n w|} ∪ (E n)ᶜ := by
    intro w hw
    by_cases hwE : w ∈ E n
    · left
      change C * D * a n < |X n w| at hw
      change D * a n < |Y n w|
      have hh := hw.trans_le (hXY n w hwE)
      rw [mul_assoc] at hh
      exact (mul_lt_mul_iff_right₀ hC).mp hh
    · exact Or.inr hwE
  calc
    _ ≤ P ({w | D * a n < |Y n w|} ∪ (E n)ᶜ) := measure_mono hsub
    _ ≤ P {w | D * a n < |Y n w|} + P (E n)ᶜ := measure_union_le _ _
    _ ≤ ENNReal.ofReal (ε / 2) + ENNReal.ofReal (ε / 2) :=
      add_le_add (hN n ((le_max_left _ _).trans hn)) (hM n ((le_max_right _ _).trans hn))
    _ = _ := by rw [← ENNReal.ofReal_add (by linarith) (by linarith)]; congr 1; ring

theorem Op_mul_const {C : ℝ} (hC : 0 ≤ C) (hX : Op P X a) :
    Op P (fun n w => C * X n w) a :=
  Op_dominate_on hp_univ hX (show 0 < C + 1 by linarith) fun n w _ => by
    rw [abs_mul, abs_of_nonneg hC]
    exact mul_le_mul_of_nonneg_right (by linarith) (abs_nonneg _)

theorem Op_add (ha : ∀ n, 0 ≤ a n) (hb : ∀ n, 0 ≤ b n)
    (hX : Op P X a) (hY : Op P Y b) :
    Op P (fun n w => X n w + Y n w) (fun n => a n + b n) := by
  intro ε hε
  obtain ⟨C, hC, N, hN⟩ := hX (ε / 2) (by linarith)
  obtain ⟨D, hD, M, hM⟩ := hY (ε / 2) (by linarith)
  let K := max C D
  refine ⟨K, hC.trans_le (le_max_left _ _), max N M, ?_⟩
  intro n hn
  have hsub : {w | K * (a n + b n) < |X n w + Y n w|} ⊆
      {w | C * a n < |X n w|} ∪ {w | D * b n < |Y n w|} := by
    intro w hw
    by_cases h₁ : C * a n < |X n w|
    · exact Or.inl h₁
    by_cases h₂ : D * b n < |Y n w|
    · exact Or.inr h₂
    change K * (a n + b n) < |X n w + Y n w| at hw
    have hCa := mul_le_mul_of_nonneg_right (show C ≤ K from le_max_left _ _) (ha n)
    have hDb := mul_le_mul_of_nonneg_right (show D ≤ K from le_max_right _ _) (hb n)
    have ht := abs_add_le (X n w) (Y n w)
    rw [mul_add] at hw
    linarith only [hw, ht, le_of_not_gt h₁, le_of_not_gt h₂, hCa, hDb]
  calc
    _ ≤ P ({w | C * a n < |X n w|} ∪ {w | D * b n < |Y n w|}) := measure_mono hsub
    _ ≤ P {w | C * a n < |X n w|} + P {w | D * b n < |Y n w|} := measure_union_le _ _
    _ ≤ ENNReal.ofReal (ε / 2) + ENNReal.ofReal (ε / 2) :=
      add_le_add (hN n ((le_max_left _ _).trans hn)) (hM n ((le_max_right _ _).trans hn))
    _ = _ := by rw [← ENNReal.ofReal_add (by linarith) (by linarith)]; congr 1; ring

theorem Op_scale_dominate {K : ℝ} (hK : 0 < K) (h : Op P X a)
    (hscale : ∀ n, a n ≤ K * b n) : Op P X b := by
  intro ε hε
  obtain ⟨C, hC, N, hN⟩ := h ε hε
  refine ⟨C * K, mul_pos hC hK, N, ?_⟩
  intro n hn
  refine (measure_mono ?_).trans (hN n hn)
  intro w hw
  change C * K * b n < |X n w| at hw
  change C * a n < |X n w|
  rw [mul_assoc] at hw
  exact (mul_le_mul_of_nonneg_left (hscale n) hC.le).trans_lt hw

theorem Op_square (ha : ∀ n, 0 ≤ a n) (hX : Op P X a) :
    Op P (fun n w => X n w ^ 2) (fun n => a n ^ 2) := by
  intro ε hε
  obtain ⟨C, hC, N, hN⟩ := hX ε hε
  refine ⟨C ^ 2, pow_pos hC _, N, ?_⟩
  intro n hn
  refine (measure_mono ?_).trans (hN n hn)
  intro w hw
  change C ^ 2 * a n ^ 2 < |X n w ^ 2| at hw
  change C * a n < |X n w|
  rw [abs_of_nonneg (sq_nonneg (X n w)), ← mul_pow, ← sq_abs (X n w)] at hw
  exact (sq_lt_sq₀ (mul_nonneg hC.le (ha n)) (abs_nonneg _)).mp hw

theorem inverseSquareRoot_nonneg (n : ℕ) : 0 ≤ inverseSquareRoot n :=
  Real.rpow_nonneg (by positivity) _

section Conditional
variable {Θ : Type*} [NormedAddCommGroup Θ]

private def samplingMax (empirical fittedPopulation : ℕ → Ω → Θ → ℝ)
    (fit : ℕ → Ω → Θ) (θ₀ : Θ) (n : ℕ) (w : Ω) : ℝ :=
  max |empirical n w (fit n w) - fittedPopulation n w (fit n w)|
    |empirical n w θ₀ - fittedPopulation n w θ₀|

omit [NormedAddCommGroup Θ] in
private theorem sampling_max_Op {D : Set Θ}
    {empirical fittedPopulation : ℕ → Ω → Θ → ℝ} {fit : ℕ → Ω → Θ} {θ₀ : Θ}
    (h₀ : θ₀ ∈ D) (hE : HighProbability P E) (hfit : ∀ n w, w ∈ E n → fit n w ∈ D)
    (hd : UniformDeviation P D empirical fittedPopulation a) :
    Op P (samplingMax empirical fittedPopulation fit θ₀) a := by
  intro ε hε
  obtain ⟨C, hC, N, hN⟩ := hd (ε / 2) (by linarith)
  obtain ⟨M, hM⟩ := hE (ε / 2) (by linarith)
  let T (n : ℕ) := {w | ∃ θ ∈ D,
    C * a n < |empirical n w θ - fittedPopulation n w θ|}
  refine ⟨C, hC, max N M, ?_⟩
  intro n hn
  have hsub : {w | C * a n < |samplingMax empirical fittedPopulation fit θ₀ n w|} ⊆
      T n ∪ (E n)ᶜ := by
    intro w hw
    by_cases hwE : w ∈ E n
    · left
      have hnonneg : 0 ≤ samplingMax empirical fittedPopulation fit θ₀ n w :=
        (abs_nonneg _).trans (le_max_left _ _)
      change C * a n < |samplingMax empirical fittedPopulation fit θ₀ n w| at hw
      rw [abs_of_nonneg hnonneg] at hw
      unfold samplingMax at hw
      rcases (lt_max_iff.mp hw) with hfit' | h₀'
      · exact ⟨fit n w, hfit n w hwE, hfit'⟩
      · exact ⟨θ₀, h₀, h₀'⟩
    · exact Or.inr hwE
  calc
    _ ≤ P (T n ∪ (E n)ᶜ) := measure_mono hsub
    _ ≤ P (T n) + P (E n)ᶜ := measure_union_le _ _
    _ ≤ ENNReal.ofReal (ε / 2) + ENNReal.ofReal (ε / 2) :=
      add_le_add (hN n ((le_max_left _ _).trans hn)) (hM n ((le_max_right _ _).trans hn))
    _ = _ := by rw [← ENNReal.ofReal_add (by linarith) (by linarith)]; congr 1; ring

theorem eq54_of_conditional_inputs {D near : Set Θ} {R : Θ → ℝ}
    {empirical fittedPopulation : ℕ → Ω → Θ → ℝ} {fit : ℕ → Ω → Θ} {θ₀ : Θ}
    {κ C : ℝ} {propensityError : ℕ → Ω → ℝ} {r : ℕ → ℝ}
    (hC : 0 ≤ C) (hr : ∀ n, 0 ≤ r n) (h₀ : θ₀ ∈ near)
    (hnear : near ⊆ D) (hE : HighProbability P E)
    (hfit : ∀ n w, w ∈ E n →
      fit n w ∈ near ∧ IsRiskMin D (empirical n w) (fit n w))
    (dev : UniformDeviation P D empirical fittedPopulation inverseSquareRoot)
    (growth : LocalQuadraticGrowth near R θ₀ κ)
    (drift : ∀ n w, w ∈ E n → ∀ θ ∈ near,
      |fittedPopulation n w θ - R θ| ≤ C * propensityError n w ^ 2)
    (propRate : Op P propensityError r) :
    ConditionalParameterRate P (fun n w => ‖fit n w - θ₀‖ ^ 2) r := by
  let J := samplingMax empirical fittedPopulation fit θ₀
  have jRate : Op P J inverseSquareRoot :=
    sampling_max_Op (hnear h₀) hE (fun n w hw => hnear (hfit n w hw).1) dev
  have rate := Op_add inverseSquareRoot_nonneg (fun n => sq_nonneg (r n))
    jRate (Op_mul_const hC (Op_square hr propRate))
  change Op P _ _
  apply Op_dominate_on hE rate (show 0 < 4 / κ from div_pos (by norm_num) growth.1)
  intro n w hw
  have hmin := (hfit n w hw).2.2 θ₀ (hnear h₀)
  have hθs := (abs_le.mp (le_max_left
    |empirical n w (fit n w) - fittedPopulation n w (fit n w)|
    |empirical n w θ₀ - fittedPopulation n w θ₀|)).1
  have h₀s := (abs_le.mp (le_max_right
    |empirical n w (fit n w) - fittedPopulation n w (fit n w)|
    |empirical n w θ₀ - fittedPopulation n w θ₀|)).2
  have hθn := (abs_le.mp (drift n w hw (fit n w) (hfit n w hw).1)).1
  have h₀n := (abs_le.mp (drift n w hw θ₀ h₀)).2
  have hex : R (fit n w) - R θ₀ ≤ 2 * (J n w + C * propensityError n w ^ 2) := by
    dsimp [J, samplingMax]
    linarith only [hmin, hθs, h₀s, hθn, h₀n]
  have hs := square_le_of_growth growth (hfit n w hw).1 hex
  rw [abs_of_nonneg (sq_nonneg _)]
  calc
    _ ≤ 2 * (2 * (J n w + C * propensityError n w ^ 2)) / κ := hs
    _ = (4 / κ) * (J n w + C * propensityError n w ^ 2) := by ring
    _ ≤ _ := mul_le_mul_of_nonneg_left (le_abs_self _) (div_nonneg (by norm_num) growth.1.le)

end Conditional

section Endpoint
variable {G : Type*} [NormedAddCommGroup G]

private theorem two_norm_square (x y : G) : ‖x + y‖ ^ 2 ≤ 2 * (‖x‖ ^ 2 + ‖y‖ ^ 2) := by
  have h := (sq_le_sq₀ (norm_nonneg (x + y)) (add_nonneg (norm_nonneg x) (norm_nonneg y))).2
    (norm_add_le x y)
  nlinarith only [h, sq_nonneg (‖x‖ - ‖y‖)]

theorem five_norm_square (v₁ v₂ v₃ v₄ v₅ : G) :
    ‖v₁ + v₂ + v₃ + v₄ + v₅‖ ^ 2 ≤
      16 * (‖v₁‖ ^ 2 + ‖v₂‖ ^ 2 + ‖v₃‖ ^ 2 + ‖v₄‖ ^ 2 + ‖v₅‖ ^ 2) := by
  linarith only [two_norm_square v₁ v₂, two_norm_square (v₁ + v₂) v₃,
    two_norm_square (v₁ + v₂ + v₃) v₄, two_norm_square (v₁ + v₂ + v₃ + v₄) v₅,
    sq_nonneg ‖v₃‖, sq_nonneg ‖v₄‖, sq_nonneg ‖v₅‖]

theorem eq55_of_five_terms {pErr eErr mErr : ℕ → Ω → ℝ} {r s : ℕ → ℝ}
    {v₁ v₂ v₃ v₄ v₅ endpointError : ℕ → Ω → G} {C : ℝ}
    (hC : 0 < C) (hr : ∀ n, 0 ≤ r n) (hs : ∀ n, 0 ≤ s n)
    (hE : HighProbability P E)
    (par : ConditionalParameterRate P (fun n w => pErr n w ^ 2) r)
    (propRate : Op P eErr r) (regRate : Op P mErr s)
    (decomposition : ∀ n w, w ∈ E n →
      endpointError n w = v₁ n w + v₂ n w + v₃ n w + v₄ n w + v₅ n w)
    (terms : ∀ n w, w ∈ E n →
      ‖v₁ n w‖ ^ 2 ≤ C * pErr n w ^ 2 ∧
      ‖v₂ n w‖ ^ 2 ≤ C * eErr n w ^ 2 ∧
      ‖v₃ n w‖ ^ 2 ≤ C * eErr n w ^ 2 ∧
      ‖v₄ n w‖ ^ 2 ≤ C * (pErr n w ^ 2 + mErr n w ^ 2) ∧
      ‖v₅ n w‖ ^ 2 ≤ C * pErr n w ^ 2) :
    ConditionalEndpointRate P (fun n w => ‖endpointError n w‖ ^ 2) r s := by
  have pRe : Op P (fun n w => pErr n w ^ 2 + eErr n w ^ 2)
      (fun n => inverseSquareRoot n + (r n)^2) := by
    have hr₂ (n : ℕ) : 0 ≤ (r n)^2 := sq_nonneg _
    have hnonneg (n : ℕ) : 0 ≤ inverseSquareRoot n + (r n)^2 :=
      add_nonneg (inverseSquareRoot_nonneg n) (hr₂ n)
    apply Op_scale_dominate (K := 2) (by norm_num)
      (Op_add hnonneg hr₂ par (Op_square hr propRate))
    intro n
    linarith only [inverseSquareRoot_nonneg n]
  have pRem := Op_add (fun n => add_nonneg (inverseSquareRoot_nonneg n) (sq_nonneg _))
    (fun n => sq_nonneg (s n)) pRe (Op_square hs regRate)
  change Op P _ _
  apply Op_dominate_on hE pRem (show 0 < 48 * C by positivity)
  intro n w hw
  obtain ⟨l₁, l₂, l₃, l₄, l₅⟩ := terms n w hw
  have h₅ := five_norm_square (v₁ n w) (v₂ n w) (v₃ n w) (v₄ n w) (v₅ n w)
  rw [abs_of_nonneg (sq_nonneg _), decomposition n w hw]
  refine le_trans ?_ (mul_le_mul_of_nonneg_left (le_abs_self _) (by positivity))
  nlinarith only [l₁, l₂, l₃, l₄, l₅, h₅, mul_nonneg hC.le (sq_nonneg (eErr n w)),
    mul_nonneg hC.le (sq_nonneg (mErr n w))]

end Endpoint

#print axioms hp_inter
#print axioms Op_add
#print axioms Op_square
#print axioms Op_dominate_on
#print axioms eq54_of_conditional_inputs
#print axioms eq55_of_five_terms

end ITBoundArxivV3Terms.RatesV3

namespace ITBoundArxivV3Terms.SharpRadius
open MeasureTheory Filter DivergenceV3
open scoped Topology

/-- Theorem 2 as a supremum of admissible structural models with a binary
outcome and constant covariate. The universal radius theorem also permits
arbitrary latent and noise spaces. -/
theorem radius_isLUB_scm_divergences (f : ℝ → ℝ) (hf : IsGenerator f)
    (hf0 : ContinuousWithinAt f (Set.Ioi 0) 0) (e : ℝ) (he : 0 < e) (he1 : e < 1) :
    IsLUB {d : ℝ | ∃ (M : CausalV3.SCM Bool Unit Bool Bool Unit Unit Bool)
      (_ : M.Positivity) (_ : M.MutualAC) (_ : M.propensity true () = e)
      (h : CanIntegrate (M.P true ()) (M.Q true ()) f),
        d = fDivergence (M.P true ()) (M.Q true ()) f h} (radius f e) := by
  constructor
  · rintro _ ⟨M, _, _, heq, h, rfl⟩
    have hProb : IsProbabilityMeasure (M.exogenousLaw.map M.covariate) :=
      ⟨by rw [Measure.map_apply M.measurable_covariate MeasurableSet.univ,
        Set.preimage_univ, measure_univ]⟩
    obtain ⟨x, hx⟩ := (ITBoundV4Conditional.scm_conditional_divergence_radius M true f hf).exists
    cases x
    obtain ⟨_, hu⟩ := hx (heq.symm ▸ he)
    rw [heq] at hu
    exact hu
  · intro r hr
    exact scm_uniform_radius_sharp f e r he he1 hf0
      (fun M hpos hac heq h ↦ hr ⟨M, hpos, hac, heq, h, rfl⟩)
end ITBoundArxivV3Terms.SharpRadius
#print axioms ITBoundArxivV3Terms.SharpRadius.radius_isLUB_scm_divergences

open MeasureTheory Set ITBoundArxivV3Terms DivergenceV3
open scoped ENNReal NNReal
namespace ITBoundV4Corollaries

theorem hellinger_isGenerator : IsGenerator hellinger := by
  refine ⟨⟨convex_Ici 0, ?_⟩, by simp [hellinger]⟩
  intro x hx y hy a b ha hb hab
  have hc := Real.strictConcaveOn_sqrt.concaveOn.2 hx hy ha hb hab
  rw [mem_Ici] at hx hy
  have hform (z : ℝ) (hz : 0 ≤ z) : hellinger z = (z + 1) / 2 - Real.sqrt z := by
    unfold hellinger
    nlinarith [Real.sq_sqrt hz]
  simp only [smul_eq_mul] at hc ⊢
  rw [hform _ (by positivity), hform _ hx, hform _ hy]
  linarith

private noncomputable def jsExpanded (x : ℝ) : ℝ :=
  (x * Real.log x - (x + 1) * Real.log (x + 1) + (x + 1) * Real.log 2) / 2

private theorem js_eq_expanded {x : ℝ} (hx : 0 ≤ x) : js x = jsExpanded x := by
  unfold js jsExpanded
  rw [Real.log_div (by linarith : x + 1 ≠ 0) (by norm_num : (2 : ℝ) ≠ 0)]
  ring

private theorem jsExpanded_continuous : Continuous jsExpanded := by
  unfold jsExpanded
  exact ((Real.continuous_mul_log.sub
    (Real.continuous_mul_log.comp (continuous_id.add continuous_const))).add
    ((continuous_id.add continuous_const).mul continuous_const)).div_const _

private theorem jsExpanded_deriv {x : ℝ} (hx : 0 < x) :
    HasDerivAt jsExpanded ((Real.log x - Real.log (x + 1) + Real.log 2) / 2) x := by
  unfold jsExpanded
  have hx1 : 0 < x + 1 := by linarith
  have h := (((Real.hasDerivAt_mul_log hx.ne').sub
    ((Real.hasDerivAt_mul_log hx1.ne').comp x ((hasDerivAt_id x).add_const 1))).add
    (((hasDerivAt_id x).add_const 1).mul_const (Real.log 2))).div_const 2
  convert h using 1
  · ext t
    simp only [Pi.add_apply, Pi.sub_apply, Function.comp_apply, id_eq]
  · ring

private theorem jsExpanded_second {x : ℝ} (hx : 0 < x) :
    HasDerivAt (fun t : ℝ => (Real.log t - Real.log (t + 1) + Real.log 2) / 2)
      ((x⁻¹ - (x + 1)⁻¹) / 2) x := by
  have hx1 : 0 < x + 1 := by linarith
  have h := (((Real.hasDerivAt_log hx.ne').sub
    ((Real.hasDerivAt_log hx1.ne').comp x ((hasDerivAt_id x).add_const 1))).add_const
    (Real.log 2)).div_const 2
  convert h using 1
  · ext t
    simp only [Pi.sub_apply, Function.comp_apply, id_eq]
  · ring

theorem js_isGenerator : IsGenerator js := by
  refine ⟨?_, by norm_num [js]⟩
  have hc : ConvexOn ℝ (Ici 0) jsExpanded := by
    refine convexOn_of_hasDerivWithinAt2_nonneg (convex_Ici 0)
      jsExpanded_continuous.continuousOn (f' := fun x =>
        (Real.log x - Real.log (x + 1) + Real.log 2) / 2)
      (f'' := fun x => (x⁻¹ - (x + 1)⁻¹) / 2) ?_ ?_ ?_
    · intro x hx
      rw [interior_Ici, mem_Ioi] at hx
      exact (jsExpanded_deriv hx).hasDerivWithinAt
    · intro x hx
      rw [interior_Ici, mem_Ioi] at hx
      exact (jsExpanded_second hx).hasDerivWithinAt
    · intro x hx
      rw [interior_Ici, mem_Ioi] at hx
      have hp : 0 < x + 1 := by linarith
      have heq : (x⁻¹ - (x + 1)⁻¹) / 2 = 1 / (2 * x * (x + 1)) := by
        field_simp
        ring
      rw [heq]
      positivity
  exact hc.congr (fun x hx => (js_eq_expanded hx).symm)


theorem kl_radius_exact {e : ℝ} (he : 0 < e) : radius kl e = -Real.log e := by
  have h0 : e ≠ 0 := ne_of_gt he
  simp only [radius, kl, Real.log_zero, mul_zero, add_zero,
    one_div, Real.log_inv]
  field_simp

theorem hellinger_radius_exact {e : ℝ} (he : 0 < e) :
    radius hellinger e = 1 - Real.sqrt e := by
  have h0 : Real.sqrt e ≠ 0 := (Real.sqrt_pos.2 he).ne'
  simp only [radius, hellinger, Real.sqrt_zero, zero_sub]
  rw [Real.sqrt_div (by norm_num : (0 : ℝ) ≤ 1), Real.sqrt_one]
  nth_rw 1 [← Real.sq_sqrt he.le]
  field_simp; nlinarith [Real.sq_sqrt he.le]

theorem chi_square_radius_exact {e : ℝ} (he : 0 < e) :
    radius chiSquared e = (1 - e) / (2 * e) := by
  have h0 : e ≠ 0 := ne_of_gt he
  unfold radius chiSquared
  field_simp; ring

theorem tv_radius_exact {e : ℝ} (he : 0 < e) (he1 : e ≤ 1) :
    radius tv e = 1 - e := by
  have h : 0 ≤ 1 / e - 1 := by
    have := (le_div_iff₀ he).2 (by simpa using he1 : 1 * e ≤ 1)
    linarith
  have h0 : e ≠ 0 := ne_of_gt he
  rw [radius, tv, abs_of_nonneg h]
  simp only [tv, zero_sub, abs_neg, abs_one]
  field_simp; ring

theorem js_radius_exact {e : ℝ} (he : 0 < e) :
    radius js e = (1 / 2 : ℝ) *
      Real.log (4 * e ^ e / (1 + e) ^ (1 + e)) := by
  have hn : 0 < 1 + e := by linarith
  have h0 : e ≠ 0 := he.ne'
  have hs : 0 ≤ 1 / e := (one_div_pos.2 he).le
  have hl : 1 / e + 1 = (1 + e) / e := by field_simp
  unfold radius
  rw [js_eq_expanded hs, js_eq_expanded (by norm_num : (0 : ℝ) ≤ 0)]
  unfold jsExpanded
  have hlogR : Real.log (4 * e ^ e / (1 + e) ^ (1 + e)) =
      Real.log 4 + e * Real.log e - (1 + e) * Real.log (1 + e) := by
    have hnum : 0 < 4 * e ^ e := mul_pos (by norm_num) (Real.rpow_pos_of_pos he _)
    have hden : 0 < (1 + e) ^ (1 + e) := Real.rpow_pos_of_pos hn _
    rw [Real.log_div hnum.ne' hden.ne',
      Real.log_mul (by norm_num : (4 : ℝ) ≠ 0) (Real.rpow_pos_of_pos he _).ne',
      Real.log_rpow he, Real.log_rpow hn]
  rw [hlogR, hl, Real.log_div hn.ne' h0]
  simp only [one_div, Real.log_inv, zero_add, Real.log_zero, Real.log_one,
    mul_zero, sub_zero, one_mul]
  have hlog : Real.log 4 = 2 * Real.log 2 := by
    rw [show (4 : ℝ) = 2 * 2 by norm_num, Real.log_mul (by norm_num) (by norm_num)]
    ring
  rw [hlog]
  field_simp; ring


theorem chiSquared_isGenerator : IsGenerator chiSquared := by
  refine ⟨⟨convex_Ici _, ?_⟩, by norm_num [chiSquared]⟩
  intro x _ y _ a b ha hb hab
  obtain rfl : b = 1 - a := by linarith
  simp only [smul_eq_mul]
  apply sub_nonneg.mp
  rw [show a * chiSquared x + (1-a) * chiSquared y - chiSquared (a*x+(1-a)*y)
      = a*(1-a)*(x-y)^2/2 by unfold chiSquared; ring]
  positivity

theorem tv_isGenerator : IsGenerator tv := by
  refine ⟨?_, by simp [tv]⟩
  have h :=
    (convexOn_dist (1 : ℝ) (convex_Ici (0 : ℝ))).smul (c := (1 / 2 : ℝ)) (by norm_num)
  convert h using 1
  ext t
  simp only [tv, Real.dist_eq, smul_eq_mul]
  ring

theorem scm_corollary_T1_1
    {X Y U E₀ E₁ E₂ E₃ : Type*}
    [MeasurableSpace X] [MeasurableSpace Y] [StandardBorelSpace Y] [Nonempty Y]
    [MeasurableSpace U] [MeasurableSpace E₀] [MeasurableSpace E₁]
    [MeasurableSpace E₂] [MeasurableSpace E₃]
    (M : CausalV3.SCM U X Y E₀ E₁ E₂ E₃) (a : Bool) :
    ∀ᵐ x ∂M.exogenousLaw.map M.covariate,
      let e := M.propensity a x
      let HasBound := fun f B => ∃ h : CanIntegrate (M.P a x) (M.Q a x) f,
        fDivergence (M.P a x) (M.Q a x) f h ≤ B
      0 < e → HasBound kl (-Real.log e) ∧ HasBound hellinger (1 - Real.sqrt e) ∧
        HasBound chiSquared ((1 - e) / (2 * e)) ∧ HasBound tv (1 - e) ∧
        HasBound js ((1 / 2 : ℝ) * Real.log (4 * e ^ e / (1+e) ^ (1+e))) := by
  filter_upwards [ITBoundV4Conditional.scm_conditional_structuralMixture M a,
    ITBoundV4Conditional.scm_conditional_divergence_radius M a kl kl_isGenerator,
    ITBoundV4Conditional.scm_conditional_divergence_radius M a hellinger hellinger_isGenerator,
    ITBoundV4Conditional.scm_conditional_divergence_radius M a chiSquared chiSquared_isGenerator,
    ITBoundV4Conditional.scm_conditional_divergence_radius M a tv tv_isGenerator,
    ITBoundV4Conditional.scm_conditional_divergence_radius M a js js_isGenerator] with
    x hmix hkl hh hchi htv hjs
  dsimp only
  intro he
  have hOne : M.propensity a x ≤ 1 := by exact_mod_cast hmix.1
  exact ⟨by simpa only [kl_radius_exact he] using hkl he,
    by simpa only [hellinger_radius_exact he] using hh he,
    by simpa only [chi_square_radius_exact he] using hchi he,
    by simpa only [tv_radius_exact he hOne] using htv he,
    by simpa only [js_radius_exact he] using hjs he⟩

end ITBoundV4Corollaries

#print axioms ITBoundV4Corollaries.scm_corollary_T1_1

open MeasureTheory

namespace DivergenceV4Formulas
noncomputable section
variable {Y : Type*} [MeasurableSpace Y]

def density (P Q : Measure Y) (y : Y) : ℝ := (P.rnDeriv Q y).toReal

theorem common_form {P Q m : Measure Y} [IsProbabilityMeasure P]
    [IsProbabilityMeasure Q] [SigmaFinite m] (hP : P ≪ m) (hQ : Q ≪ m) (f : ℝ → ℝ) :
    (∫ y, f (density P Q y) ∂Q) =
      ∫ y, density Q m y * f (density P m y / density Q m y) ∂m := by
  calc
    (∫ y, f (density P Q y) ∂Q) =
        ∫ y, f (density P m y / density Q m y) ∂Q := by
      apply integral_congr_ae
      filter_upwards [Measure.rnDeriv_eq_div hP hQ] with y hy
      simp only [density, hy, ENNReal.toReal_div]
    _ = _ := (integral_toReal_rnDeriv_mul hQ).symm

theorem kl_forms {P Q m : Measure Y} [IsProbabilityMeasure P]
    [IsProbabilityMeasure Q] [SigmaFinite m] (h : P ≪ Q) (hP : P ≪ m) (hQ : Q ≪ m)
    (_hi : Integrable (llr P Q) P) :
    ((∫ y, density P Q y * Real.log (density P Q y) ∂Q) =
      ∫ y, Real.log (density P Q y) ∂P) ∧
    ((∫ y, Real.log (density P Q y) ∂P) =
      ∫ y, density P m y * Real.log (density P m y / density Q m y) ∂m) := by
  refine ⟨integral_toReal_rnDeriv_mul h, ?_⟩
  calc
    (∫ y, Real.log (density P Q y) ∂P) =
        ∫ y, Real.log (density P m y / density Q m y) ∂P := by
      apply integral_congr_ae
      filter_upwards [h.ae_le (Measure.rnDeriv_eq_div hP hQ)] with y hy
      simp only [density, hy, ENNReal.toReal_div]
    _ = _ := (integral_toReal_rnDeriv_mul hP).symm

theorem chiSquared_forms {P Q m : Measure Y} [IsProbabilityMeasure P]
    [IsProbabilityMeasure Q] [SigmaFinite m] (hP : P ≪ m) (hQ : Q ≪ m)
    (_hi : Integrable (fun y => (density P Q y - 1)^2) Q) :
    (∫ y, (density P Q y - 1)^2 / 2 ∂Q) =
      (1/2 : ℝ) * ∫ y, (density P m y - density Q m y)^2 / density Q m y ∂m := by
  rw [common_form hP hQ (fun z => (z - 1)^2 / 2), ← integral_const_mul]
  apply integral_congr_ae
  filter_upwards with y
  let p := density P m y
  let q := density Q m y
  change q * ((p / q - 1)^2 / 2) = (1 / 2) * ((p - q)^2 / q)
  by_cases hq : q = 0
  · simp [hq]
  · field_simp

theorem tv_rnDeriv {P Q : Measure Y} [IsProbabilityMeasure P]
    [IsProbabilityMeasure Q] (h : P ≪ Q) :
    (∫ y, |density P Q y - 1| / 2 ∂Q) = tvDist P Q / 2 := by
  rw [tvDist_eq_integral_abs_rnDeriv_of_ac h, integral_div]
  congr 1
  apply integral_congr_ae
  filter_upwards with y
  exact abs_sub_comm _ _

theorem density_chain {P Q m : Measure Y} [IsProbabilityMeasure P]
    [IsProbabilityMeasure Q] [SigmaFinite m] (h : P ≪ Q) :
    ∀ᵐ y ∂m, density P m y = density P Q y * density Q m y := by
  filter_upwards [Measure.rnDeriv_mul_rnDeriv (κ := m) h] with y hy
  simpa only [density, ENNReal.toReal_mul, Pi.mul_apply] using congrArg ENNReal.toReal hy.symm

theorem density_measurable (P m : Measure Y) : Measurable (density P m) :=
  (Measure.measurable_rnDeriv P m).ennreal_toReal

theorem tv_common {P Q m : Measure Y} [IsProbabilityMeasure P]
    [IsProbabilityMeasure Q] [SigmaFinite m] (h : P ≪ Q) (hP : P ≪ m) (hQ : Q ≪ m) :
    (∫ y, |density P Q y - 1| / 2 ∂Q) =
      (1/2 : ℝ) * ∫ y, |density P m y - density Q m y| ∂m := by
  rw [common_form hP hQ (fun z => |z - 1| / 2), ← integral_const_mul]
  apply integral_congr_ae
  filter_upwards [density_chain (m := m) h] with y hy
  let p := density P m y
  let q := density Q m y
  change q * (|p / q - 1| / 2) = (1 / 2) * |p - q|
  have hq0 : 0 ≤ q := ENNReal.toReal_nonneg
  by_cases hq : q = 0
  · have hp : p = 0 := by change p = density P Q y * q at hy; rw [hy, hq, mul_zero]
    simp [hp, hq]
  · rw [show p / q - 1 = (p - q) / q by field_simp, abs_div, abs_of_nonneg hq0]
    field_simp

theorem hellinger_common {P Q m : Measure Y} [IsProbabilityMeasure P]
    [IsProbabilityMeasure Q] [SigmaFinite m] (h : P ≪ Q) (hP : P ≪ m) (hQ : Q ≪ m) :
    (∫ y, (Real.sqrt (density P Q y) - 1)^2 / 2 ∂Q) =
      1 - ∫ y, Real.sqrt (density P m y * density Q m y) ∂m := by
  have hPi : Integrable (density P m) m := Measure.integrable_toReal_rnDeriv
  have hQi : Integrable (density Q m) m := Measure.integrable_toReal_rnDeriv
  have hAi : Integrable (fun y => Real.sqrt (density P m y * density Q m y)) m := by
    apply (hPi.add hQi).mono'
    · exact (Real.continuous_sqrt.measurable.comp
        ((density_measurable P m).mul (density_measurable Q m))).aestronglyMeasurable
    · filter_upwards with y
      have hp : 0 ≤ density P m y := ENNReal.toReal_nonneg
      have hq : 0 ≤ density Q m y := ENNReal.toReal_nonneg
      rw [Real.norm_eq_abs, abs_of_nonneg (Real.sqrt_nonneg _)]
      exact (Real.sqrt_le_left (add_nonneg hp hq)).2 (by nlinarith)
  rw [common_form hP hQ (fun z => (Real.sqrt z - 1)^2 / 2)]
  calc
    _ = ∫ y, (density P m y + density Q m y) / 2 -
        Real.sqrt (density P m y * density Q m y) ∂m := by
      apply integral_congr_ae
      filter_upwards [density_chain (m := m) h] with y hy
      let p := density P m y
      let q := density Q m y
      change q * ((Real.sqrt (p / q) - 1)^2 / 2) = (p + q)/2 - Real.sqrt (p*q)
      have hp0 : 0 ≤ p := ENNReal.toReal_nonneg
      have hq0 : 0 ≤ q := ENNReal.toReal_nonneg
      by_cases hq : q = 0
      · have hp : p = 0 := by change p = density P Q y * q at hy; rw [hy, hq, mul_zero]
        simp [hp, hq]
      · rw [Real.sqrt_div hp0, Real.sqrt_mul hp0]
        have hs : Real.sqrt q ≠ 0 := (Real.sqrt_pos.2 (lt_of_le_of_ne hq0 (Ne.symm hq))).ne'
        have alg (a b : ℝ) (hb : b ≠ 0) :
            b^2 * ((a / b - 1)^2 / 2) = (a^2 + b^2) / 2 - a * b := by
          field_simp
          ring
        simpa only [Real.sq_sqrt hp0, Real.sq_sqrt hq0] using
          alg (Real.sqrt p) (Real.sqrt q) hs
    _ = _ := by
      have hSi : Integrable (fun y => (density P m y + density Q m y) / 2) m :=
        (hPi.add hQi).div_const 2
      rw [integral_sub hSi hAi, integral_div, integral_add hPi hQi]
      norm_num [density, Measure.integral_toReal_rnDeriv hP,
        Measure.integral_toReal_rnDeriv hQ]

end
end DivergenceV4Formulas

namespace ITBoundArxivV3Terms.ProofAudit

open MeasureTheory
open ConvexDualV3

variable {Y : Type*} [MeasurableSpace Y]

private theorem zero_lagrangian_integral
    (P : Measure Y) (f : ℝ → ℝ) (φ s : Y → ℝ) (η u : ℝ)
    (h : Admissible P f φ s) :
    lagrangian P f φ s η 0 u = u + ∫ y, s y * (φ y - u) ∂P := by
  have he : (fun y => s y * (φ y - u)) = fun y => s y * φ y - u * s y := by
    ext y
    ring
  rw [he, integral_sub h.2.2.2 (h.2.1.const_mul u), integral_const_mul]
  unfold lagrangian reward mass
  ring

private theorem small_pos_mul (a ε : ℝ) (hε : 0 < ε) :
    ∃ l : PosReal, |l.val * a| < ε := by
  have hp : 0 < |a| + 1 := by positivity
  refine ⟨⟨ε / (|a| + 1), div_pos hε hp⟩, ?_⟩
  change |ε / (|a| + 1) * a| < ε
  rw [abs_mul, abs_of_nonneg (div_nonneg hε.le hp.le), div_mul_eq_mul_div,
    div_lt_iff₀ hp]
  nlinarith

private theorem zero_envelope_ge_u
    (P : Measure Y) [IsProbabilityMeasure P] (f : ℝ → ℝ) (φ : Y → ℝ)
    (η u : ℝ) (hφ : Integrable φ P) :
    (u : EReal) ≤ lagrangianEnvelope P f φ η 0 u := by
  by_contra! h
  obtain ⟨r, hr1, hr2⟩ := EReal.exists_between_coe_real h
  obtain ⟨l, hl⟩ := small_pos_mul (∫ y, (φ y - u) ∂P) (u - r)
    (sub_pos.mpr (EReal.coe_lt_coe_iff.mp hr2))
  let s : Y → ℝ := fun _ => l.val
  have hs : Admissible P f φ s :=
    ⟨Filter.Eventually.of_forall (fun _ => l.property),
      integrable_const l.val, integrable_const (perspective f l.val), hφ.const_mul l.val⟩
  have hb : (lagrangian P f φ s η 0 u : EReal) ≤ lagrangianEnvelope P f φ η 0 u :=
    le_iSup_of_le ⟨s, hs⟩ le_rfl
  have habs := (abs_lt.mp hl).1
  rw [zero_lagrangian_integral P f φ s η u hs] at hb
  simp only [s, integral_const_mul] at hb
  have hab : (r : EReal) < ((u + l.val * ∫ y, (φ y - u) ∂P : ℝ) : EReal) :=
    EReal.coe_lt_coe_iff.mpr (by linarith)
  exact (hr1.trans hab).not_ge hb

private theorem zero_envelope_eq_top_of_not_le_ae
    (P : Measure Y) [IsProbabilityMeasure P] (f : ℝ → ℝ) (φ : Y → ℝ)
    (η u : ℝ) (hφm : Measurable φ) (hφ : Integrable φ P)
    (hu : ¬ (∀ᵐ y ∂P, φ y ≤ u)) :
    lagrangianEnvelope P f φ η 0 u = ⊤ := by
  let t : Set Y := {y | u < φ y}
  let v : Y → ℝ := fun y => φ y - u
  have ht : MeasurableSet t := measurableSet_lt measurable_const hφm
  have hI : Integrable v P := hφ.sub (integrable_const u)
  have hV : Integrable (t.indicator v) P := hI.indicator ht
  have hpos : 0 ≤ t.indicator v := by
    intro y
    by_cases hy : y ∈ t
    · have hy' : u < φ y := hy
      simpa [Set.indicator_of_mem hy, v] using sub_nonneg.mpr hy'.le
    · simp [Set.indicator_of_notMem hy]
  have hsupp : Function.support (t.indicator v) = t := by
    ext y
    by_cases hy : y ∈ t
    · have hy' : u < φ y := hy
      simp [Function.mem_support, v, (sub_pos.mpr hy').ne', hy]
    · simp [Function.mem_support, hy]
  have htpos : 0 < P t := by
    by_contra! h
    apply hu
    rw [ae_iff]
    simpa only [not_le] using le_antisymm h bot_le
  have hIv : 0 < ∫ y, t.indicator v y ∂P := by
    apply (integral_pos_iff_support_of_nonneg hpos hV).2
    rwa [hsupp]
  by_contra h
  obtain ⟨r, hr, _⟩ := EReal.exists_between_coe_real
    (lt_top_iff_ne_top.mpr h)
  let c := (|r - (u + ∫ y, v y ∂P)| + 1) / (∫ y, t.indicator v y ∂P)
  have hc : 0 < c := by dsimp [c]; positivity
  let s : Y → ℝ := fun y => 1 + t.indicator (fun _ => c) y
  have hsp (y : Y) : 0 < s y := by
    by_cases hy : y ∈ t <;> simp [s, Set.indicator_of_mem, Set.indicator_of_notMem, hy]
    positivity
  have hmass : Integrable s P :=
    (integrable_const 1).add ((integrable_const c).indicator ht)
  have hg : Integrable (fun y => perspective f (s y)) P := by
    have h₁ := (integrable_const (perspective f 1) : Integrable (fun _ : Y => perspective f 1) P)
    have h₂ := (integrable_const (perspective f (1 + c) - perspective f 1) :
      Integrable (fun _ : Y => perspective f (1 + c) - perspective f 1) P).indicator ht
    convert h₁.add h₂ using 1
    ext y
    by_cases hy : y ∈ t <;> simp [s, hy]
  have he (w : Y → ℝ) : (fun y => s y*w y) = fun y => w y + c * t.indicator w y := by
    ext y
    by_cases hy : y ∈ t <;> simp [s, hy]
    ring
  have hsw (w : Y → ℝ) (hw : Integrable w P) : Integrable (fun y => s y*w y) P := by
    rw [he]
    exact hw.add ((hw.indicator ht).const_mul c)
  have had : Admissible P f φ s :=
    ⟨Filter.Eventually.of_forall hsp, hmass, hg, hsw φ hφ⟩
  have hb : (lagrangian P f φ s η 0 u : EReal) ≤ lagrangianEnvelope P f φ η 0 u :=
    le_iSup_of_le ⟨s, had⟩ le_rfl
  have he' : lagrangian P f φ s η 0 u =
      u + (∫ y, v y ∂P) + c * ∫ y, t.indicator v y ∂P := by
    rw [zero_lagrangian_integral P f φ s η u had]
    change u + (∫ y, s y * v y ∂P) = _
    rw [he, integral_add hI ((hI.indicator ht).const_mul c), integral_const_mul]
    ring
  have hci : c * (∫ y, t.indicator v y ∂P) = |r - (u + ∫ y, v y ∂P)| + 1 := by
    exact div_mul_cancel₀ _ hIv.ne'
  rw [he', hci] at hb
  have hl : (r : EReal) < ((u + (∫ y, v y ∂P) + (|r - (u + ∫ y, v y ∂P)| + 1) : ℝ) : EReal) :=
    EReal.coe_lt_coe_iff.mpr (by linarith [le_abs_self (r - (u + ∫ y, v y ∂P))])
  exact (hr.trans hl).not_ge hb

theorem zero_envelope_eq_of_le_ae
    (P : Measure Y) [IsProbabilityMeasure P] (f : ℝ → ℝ) (φ : Y → ℝ)
    (η u : ℝ) (hφ : Integrable φ P) (hu : ∀ᵐ y ∂P, φ y ≤ u) :
    lagrangianEnvelope P f φ η 0 u = (u : EReal) := by
  apply le_antisymm _ (zero_envelope_ge_u P f φ η u hφ)
  refine iSup_le (fun s => ?_)
  rw [zero_lagrangian_integral P f φ s.val η u s.property]
  apply EReal.coe_le_coe
  have hn : (∫ y, s.val y * (φ y - u) ∂P) ≤ 0 := by
    apply integral_nonpos_of_ae
    filter_upwards [hu, s.property.1] with y hy hs
    exact mul_nonpos_of_nonneg_of_nonpos hs.le (sub_nonpos.mpr hy)
  linarith

theorem zero_multiplier_closure_of_pos_approx
    (P : Measure Y) [IsProbabilityMeasure P] (f : ℝ → ℝ) (φ : Y → ℝ)
    (η : ℝ) (hφm : Measurable φ) (hφ : Integrable φ P)
    (hApprox : ∀ (M : ℝ), (∀ᵐ y ∂P, φ y ≤ M) → ∀ l : PosReal,
      ∃ z : ℝ, dualObjective P f φ η l z ≤ ((M + l.val * η : ℝ) : EReal)) :
    HasZeroMultiplierClosure P f φ η := by
  apply le_iInf
  intro u
  by_cases hu : ∀ᵐ y ∂P, φ y ≤ u
  · apply le_trans _ (zero_envelope_ge_u P f φ η u hφ)
    by_contra! h
    obtain ⟨r, hr1, hr2⟩ := EReal.exists_between_coe_real h
    obtain ⟨l, hl⟩ := small_pos_mul η (r-u) (sub_pos.mpr (EReal.coe_lt_coe_iff.mp hr1))
    obtain ⟨z, hz⟩ := hApprox u hu l
    have h' : dualValue P f φ η ≤ dualObjective P f φ η l z :=
      (iInf_le _ l).trans (iInf_le _ z)
    have hl' : ((u + l.val * η : ℝ) : EReal) < (r : EReal) :=
      EReal.coe_lt_coe_iff.mpr (by linarith [(abs_lt.mp hl).2])
    exact (hl'.trans hr2).not_ge (h'.trans hz)
  · rw [zero_envelope_eq_top_of_not_le_ae P f φ η u hφm hφ hu]
    exact le_top

theorem zero_multiplier_closure_of_supporting_slope
    (P : Measure Y) [IsProbabilityMeasure P] (f : ℝ → ℝ) (φ : Y → ℝ)
    (η b : ℝ) (hφm : Measurable φ) (hφ : Integrable φ P)
    (hb : ∀ r : ℝ, 0 < r → b * (r - 1) ≤ f r) :
    HasZeroMultiplierClosure P f φ η :=
  zero_multiplier_closure_of_pos_approx P f φ η hφm hφ (fun M hM l =>
    ⟨M + l.val * b, positive_lambda_approximation P f φ η M b l hM hb⟩)

end ITBoundArxivV3Terms.ProofAudit

namespace ITBoundArxivV3Terms.ConvexDualV3
open Set MeasureTheory

theorem exists_supporting_slope_at_one (f : ℝ → ℝ) (hf : IsGenerator f) :
    ∃ b : ℝ, ∀ r : ℝ, 0 < r → b * (r - 1) ≤ f r := by
  let b := derivWithin f (Iio 1) 1
  refine ⟨b, fun r hr ↦ ?_⟩
  have h1 : (1 : ℝ) ∈ interior (Ici (0 : ℝ)) := by
    rw [interior_Ici]
    exact Set.mem_Ioi.mpr zero_lt_one
  rcases lt_trichotomy r 1 with hlt | rfl | hgt
  · have hs := hf.1.slope_le_leftDeriv_of_mem_interior (mem_Ici.mpr hr.le) h1 hlt
    rw [slope_def_field, hf.2] at hs
    change (0 - f r) / (1 - r) ≤ b at hs
    have hc := (div_le_iff₀ (sub_pos.mpr hlt)).mp hs
    nlinarith
  · simp [hf.2]
  · have hs := (hf.1.leftDeriv_le_rightDeriv_of_mem_interior h1).trans
      (hf.1.rightDeriv_le_slope_of_mem_interior h1 (mem_Ici.mpr hr.le) hgt)
    rw [slope_def_field, hf.2] at hs
    change b ≤ (f r - 0) / (r - 1) at hs
    have hc := (le_div_iff₀ (sub_pos.mpr hgt)).mp hs
    linarith

theorem zero_multiplier_closure {Y : Type*} [MeasurableSpace Y]
    (P : Measure Y) [IsProbabilityMeasure P] (f : ℝ → ℝ) (φ : Y → ℝ)
    (η : ℝ) (hf : IsGenerator f) (hφm : Measurable φ) (hφ : Integrable φ P) :
    HasZeroMultiplierClosure P f φ η := by
  obtain ⟨b, hb⟩ := exists_supporting_slope_at_one f hf
  exact ITBoundArxivV3Terms.ProofAudit.zero_multiplier_closure_of_supporting_slope
    P f φ η b hφm hφ hb
end ITBoundArxivV3Terms.ConvexDualV3
#print axioms ITBoundArxivV3Terms.ConvexDualV3.zero_multiplier_closure

namespace ITBoundArxivV3Terms.DivergenceV3
open MeasureTheory ProbabilityTheory Filter
open scoped ENNReal
noncomputable section
variable {Y : Type*} [MeasurableSpace Y] (P : Measure Y) [IsProbabilityMeasure P]
variable {E : Set Y} (hE : MeasurableSet E) (hP : P E ≠ 0)

include hE hP in
theorem density_cond_event :
    density (cond P E) P =ᵐ[P] E.indicator (fun _ ↦ 1 / (P E).toReal) := by
  have hInv : (P E)⁻¹ ≠ ∞ := ENNReal.inv_ne_top.mpr hP
  have h := Measure.rnDeriv_smul_left_of_ne_top (P.restrict E) P (r := (P E)⁻¹) hInv
  filter_upwards [h, Measure.rnDeriv_restrict_self P hE] with y hy hr
  simp only [density, ProbabilityTheory.cond, hy, Pi.smul_apply, smul_eq_mul,
    hr, ENNReal.toReal_mul, ENNReal.toReal_inv, one_div]
  by_cases HE : y ∈ E <;> simp [HE]

include hE hP in
theorem fDivergence_cond_event (f : ℝ → ℝ) :
    ∃ h : CanIntegrate (cond P E) P f,
      fDivergence (cond P E) P f h =
        (P E).toReal * f (1 / (P E).toReal) + (1 - (P E).toReal) * f 0 := by
  have hfun : (fun y ↦ f (density (cond P E) P y)) =ᵐ[P]
      fun y ↦ E.indicator (fun _ ↦ f (1 / (P E).toReal)) y + Eᶜ.indicator (fun _ ↦ f 0) y := by
    filter_upwards [density_cond_event P hE hP] with y hy
    by_cases HE : y ∈ E <;> simp [hy, HE]
  have hi₁ := (integrable_const (f (1 / (P E).toReal)) (μ := P)).indicator hE
  have hi₂ := (integrable_const (f 0) (μ := P)).indicator hE.compl
  have hAC : cond P E ≪ P := by
    unfold ProbabilityTheory.cond
    exact (Measure.restrict_le_self (s := E)).absolutelyContinuous.smul_left _
  refine ⟨⟨hAC, (hi₁.add hi₂).congr hfun.symm⟩, ?_⟩
  unfold fDivergence
  rw [integral_congr_ae hfun, integral_add hi₁ hi₂,
    integral_indicator hE, integral_indicator hE.compl]
  simp [smul_eq_mul, Measure.real, prob_compl_eq_one_sub hE,
    ENNReal.toReal_sub_of_le prob_le_one ENNReal.one_ne_top]
end
end ITBoundArxivV3Terms.DivergenceV3
#print axioms ITBoundArxivV3Terms.DivergenceV3.fDivergence_cond_event

namespace ITBoundArxivV3Terms.DivergenceV3
open MeasureTheory Filter Set
open scoped ENNReal
noncomputable section

theorem tv_isLUB_event_difference {Y : Type*} [MeasurableSpace Y]
    (P Q : Measure Y) [IsProbabilityMeasure P] [IsProbabilityMeasure Q]
    (h : CanIntegrate P Q tv) :
    IsLUB {z : ℝ | ∃ E : Set Y, MeasurableSet E ∧ z = |P.real E - Q.real E|}
      (fDivergence P Q tv h) := by
  let r := density P Q
  let u := fun y ↦ r y - 1
  have hmeas : Measurable u := (Measure.measurable_rnDeriv P Q).ennreal_toReal.sub_const _
  have hr : Integrable r Q := Measure.integrable_toReal_rnDeriv
  have hi : Integrable u Q := hr.sub (integrable_const _)
  have hMean : ∫ x, u x ∂Q = 0 := by
    unfold u
    rw [integral_sub hr (integrable_const _)]
    simp [r, density_mean_one P Q h.1, measureReal_def]
  let S : Set Y := {y | 0 ≤ u y}
  have hS : MeasurableSet S := measurableSet_le measurable_const hmeas
  have hScomp : ∫ y in Sᶜ, u y ∂Q = -(∫ y in S, u y ∂Q) := by
    have hc := integral_add_compl hS hi
    rw [hMean] at hc
    linarith
  have hAbsS : ∫ y in S, |u y| ∂Q = ∫ y in S, u y ∂Q := by
    apply setIntegral_congr_fun hS
    intro y hy
    exact abs_of_nonneg hy
  have hAbsSc : ∫ y in Sᶜ, |u y| ∂Q = -(∫ y in Sᶜ, u y ∂Q) := by
    rw [← integral_neg]
    apply setIntegral_congr_fun hS.compl
    intro y hy
    exact abs_of_nonpos (le_of_not_ge hy)
  have hTV : fDivergence P Q tv h = ∫ y in S, u y ∂Q := by
    change (∫ y, |u y| / 2 ∂Q) = _
    rw [integral_div, ← integral_add_compl hS hi.abs, hAbsS, hAbsSc, hScomp]
    ring
  have hEq (E : Set Y) : ∫ y in E, u y ∂Q = P.real E - Q.real E := by
    dsimp [u]
    rw [integral_sub hr.restrict (integrable_const _)]
    unfold r density
    rw [Measure.setIntegral_toReal_rnDeriv h.1 E]
    simp [measureReal_def]
  have hUp (E : Set Y) (hE : MeasurableSet E) :
      ∫ y in E, u y ∂Q ≤ ∫ y in S, u y ∂Q := by
    rw [← integral_indicator hE, ← integral_indicator hS]
    apply integral_mono (hi.indicator hE) (hi.indicator hS)
    intro y
    by_cases hy : y ∈ E <;> by_cases hs : y ∈ S
    · simp [hy, hs]
    · simpa [hy, hs] using le_of_not_ge hs
    · simpa only [Set.indicator_of_notMem hy, Set.indicator_of_mem hs] using (show 0 ≤ u y from hs)
    · simp [hy, hs]
  rw [hTV]
  constructor
  · rintro z ⟨E, hE, rfl⟩
    rw [← hEq E, abs_le]
    have hcompl := integral_add_compl hE hi
    rw [hMean] at hcompl
    have hUpC := hUp Eᶜ hE.compl
    exact ⟨by linarith, hUp E hE⟩
  · intro m hm
    have hv : 0 ≤ ∫ y in S, u y ∂Q :=
      setIntegral_nonneg hS (by intro y hy; exact hy)
    have hmem : (∫ y in S, u y ∂Q) ∈
        {z : ℝ | ∃ E : Set Y, MeasurableSet E ∧ z = |P.real E - Q.real E|} := by
      refine ⟨S, hS, ?_⟩
      rw [← hEq S, abs_of_nonneg hv]
    exact hm hmem
end
end ITBoundArxivV3Terms.DivergenceV3
#print axioms ITBoundArxivV3Terms.DivergenceV3.tv_isLUB_event_difference

namespace ITBoundArxivV3Terms.PolicyMetricsV3
open MeasureTheory ProbabilityTheory Filter
open scoped ENNReal MeasureTheory ProbabilityTheory

theorem joint_divergence_compProd
    {Z Y : Type*} [MeasurableSpace Z] [MeasurableSpace Y]
    [MeasurableSpace.CountableOrCountablyGenerated Z Y]
    (μ : Measure Z) [IsProbabilityMeasure μ] (P Q : Kernel Z Y)
    [IsMarkovKernel P] [IsMarkovKernel Q] (f : ℝ → ℝ)
    (h : DivergenceV3.CanIntegrate (μ ⊗ₘ P) (μ ⊗ₘ Q) f) :
    DivergenceV3.fDivergence (μ ⊗ₘ P) (μ ⊗ₘ Q) f h =
      ∫ z, ∫ y, f (DivergenceV3.density (P z) (Q z) y) ∂(Q z) ∂μ := by
  have hRN : (fun p ↦ f (DivergenceV3.density (μ ⊗ₘ P) (μ ⊗ₘ Q) p)) =ᵐ[μ ⊗ₘ Q]
      (fun p ↦ f ((P.rnDeriv Q p.1 p.2).toReal)) :=
    (rnDeriv_measure_compProd_right μ P Q).mono
      (fun p hp ↦ congrArg (fun r : ℝ≥0∞ ↦ f r.toReal) hp)
  unfold DivergenceV3.fDivergence
  rw [integral_congr_ae hRN, Measure.integral_compProd (h.2.congr hRN)]
  apply integral_congr_ae
  filter_upwards [] with z
  apply integral_congr_ae
  exact (Kernel.rnDeriv_eq_rnDeriv_measure (κ := P) (η := Q) (a := z)).mono
    (fun y hy ↦ congrArg (fun r : ℝ≥0∞ ↦ f r.toReal) hy)

theorem joint_divergence_compProd_le
    {Z Y : Type*} [MeasurableSpace Z] [MeasurableSpace Y]
    [MeasurableSpace.CountableOrCountablyGenerated Z Y]
    (μ : Measure Z) [IsProbabilityMeasure μ] (P Q : Kernel Z Y)
    [IsMarkovKernel P] [IsMarkovKernel Q] (f : ℝ → ℝ) (B : Z → ℝ)
    (h : DivergenceV3.CanIntegrate (μ ⊗ₘ P) (μ ⊗ₘ Q) f)
    (hB : Integrable B μ)
    (hLocal : ∀ᵐ z ∂μ,
      ∃ hi : DivergenceV3.CanIntegrate (P z) (Q z) f,
        DivergenceV3.fDivergence (P z) (Q z) f hi ≤ B z) :
    DivergenceV3.fDivergence (μ ⊗ₘ P) (μ ⊗ₘ Q) f h ≤ ∫ z, B z ∂μ := by
  rw [joint_divergence_compProd μ P Q f h]
  have hRN : (fun p ↦ f (DivergenceV3.density (μ ⊗ₘ P) (μ ⊗ₘ Q) p)) =ᵐ[μ ⊗ₘ Q]
      (fun p ↦ f ((P.rnDeriv Q p.1 p.2).toReal)) :=
    (rnDeriv_measure_compProd_right μ P Q).mono
      (fun p hp ↦ congrArg (fun r : ℝ≥0∞ ↦ f r.toReal) hp)
  have hint : Integrable (fun z ↦ ∫ y, f (DivergenceV3.density (P z) (Q z) y) ∂(Q z)) μ := by
    apply (h.2.congr hRN).integral_compProd.congr
    filter_upwards [] with z
    apply integral_congr_ae
    exact (Kernel.rnDeriv_eq_rnDeriv_measure (κ := P) (η := Q) (a := z)).mono
      (fun y hy ↦ congrArg (fun r : ℝ≥0∞ ↦ f r.toReal) hy)
  exact integral_mono_ae hint hB (hLocal.mono fun _ ⟨_, hu⟩ ↦ hu)
end ITBoundArxivV3Terms.PolicyMetricsV3
#print axioms ITBoundArxivV3Terms.PolicyMetricsV3.joint_divergence_compProd_le

namespace ITBoundArxivV3Terms.RatesV3
open MeasureTheory Set
open scoped Interval

theorem scalar_taylor_integral_one (g : ℝ → ℝ)
    (hg : ContDiffOn ℝ 2 g (Icc 0 1)) (h0 : HasDerivAt g 0 0) :
    g 1 - g 0 =
      ∫ t in (0 : ℝ)..1, (1 - t) * iteratedDerivWithin 2 g (Icc 0 1) t := by
  have h := taylor_integral_remainder (f := g) (n := 1) (x₀ := 0) (x := 1)
    (by simpa [uIcc_of_le (zero_le_one' ℝ)] using hg)
  have hu := uniqueDiffOn_Icc (show (0 : ℝ) < 1 by norm_num)
  have hder := h0.hasDerivWithinAt.derivWithin
    (hu 0 (show (0 : ℝ) ∈ Icc 0 1 from ⟨le_rfl, zero_le_one⟩))
  rw [uIcc_of_le (zero_le_one' ℝ), taylorWithinEval_succ] at h
  simpa [taylor_within_zero_eval, taylorCoeffWithin, iteratedDerivWithin_one, hder,
    Nat.factorial] using h

theorem local_quadratic_of_scalar_second_derivative (g : ℝ → ℝ) (a b : ℝ)
    (hg : ContDiffOn ℝ 2 g (Icc 0 1)) (h0 : HasDerivAt g 0 0)
    (h : ∀ t ∈ Icc (0 : ℝ) 1, a ≤ iteratedDerivWithin 2 g (Icc 0 1) t ∧
      iteratedDerivWithin 2 g (Icc 0 1) t ≤ b) :
    a/2 ≤ g 1 - g 0 ∧ g 1 - g 0 ≤ b/2 := by
  rw [scalar_taylor_integral_one g hg h0]
  have hu := uniqueDiffOn_Icc (show (0 : ℝ) < 1 by norm_num)
  have hgcont := hg.continuousOn_iteratedDerivWithin (le_refl (2 : WithTop ℕ∞)) hu
  have hc : ContinuousOn (fun t : ℝ ↦ 1 - t) (Icc 0 1) := by fun_prop
  have hi := (hc.mul hgcont).intervalIntegrable_of_Icc (μ := volume) (zero_le_one' ℝ)
  have haux (k : ℝ) : (∫ t in (0 : ℝ)..1, (1 - t) * k) = k/2 := by
    rw [intervalIntegral.integral_mul_const,
      intervalIntegral.integral_sub (f := fun _ : ℝ ↦ (1 : ℝ)) (g := fun t : ℝ ↦ t)
        (continuous_const.intervalIntegrable 0 1) (continuous_id.intervalIntegrable 0 1)]
    norm_num [integral_id]
    ring
  rw [← haux a, ← haux b]
  constructor
  · apply intervalIntegral.integral_mono_on (zero_le_one' ℝ) ((hc.mul continuousOn_const).intervalIntegrable_of_Icc zero_le_one) hi
    intro t ht
    exact mul_le_mul_of_nonneg_left (h t ht).1 (sub_nonneg.mpr ht.2)
  · apply intervalIntegral.integral_mono_on (zero_le_one' ℝ) hi ((hc.mul continuousOn_const).intervalIntegrable_of_Icc zero_le_one)
    intro t ht
    exact mul_le_mul_of_nonneg_left (h t ht).2 (sub_nonneg.mpr ht.2)
end ITBoundArxivV3Terms.RatesV3
#print axioms ITBoundArxivV3Terms.RatesV3.local_quadratic_of_scalar_second_derivative

noncomputable section
set_option maxHeartbeats 1200000

namespace ITBoundArxivV3Terms.RatesV3
open MeasureTheory ProbabilityTheory Filter
open scoped ENNReal

variable {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω} [IsProbabilityMeasure P]

def sampleProportion (B : ℕ → Ω → ℝ) (n : ℕ) (w : Ω) : ℝ :=
  (n : ℝ)⁻¹ * ∑ i ∈ Finset.range n, B i w

theorem variance_bernoulli (B : Ω → ℝ) (p : ℝ)
    (hB : AEStronglyMeasurable B P) (h01 : ∀ᵐ w ∂P, B w = 0 ∨ B w = 1)
    (hmean : ∫ w, B w ∂ P = p) :
    variance B P = p * (1 - p) := by
  have hLp : MemLp B 2 P := MemLp.of_bound hB 1 (by
    filter_upwards [h01] with w hw
    rcases hw with h | h <;> simp [h])
  rw [variance_eq_sub hLp, hmean]
  have hpow : (B ^ 2) =ᵐ[P] B := by
    filter_upwards [h01] with w hw
    simp only [Pi.pow_apply]
    rcases hw with h | h <;> simp [h]
  rw [integral_congr_ae hpow, hmean]
  ring

theorem bernoulli_sample_proportion_moments (B : ℕ → Ω → ℝ) (p : ℝ)
    (hB : ∀ i, AEStronglyMeasurable (B i) P)
    (h01 : ∀ i, ∀ᵐ w ∂P, B i w = 0 ∨ B i w = 1)
    (hmean : ∀ i, ∫ w, B i w ∂ P = p)
    (hind : Pairwise fun i j => IndepFun (B i) (B j) P)
    {n : ℕ} (hn : 0 < n) :
    MemLp (sampleProportion B n) 2 P ∧
      (∫ w, sampleProportion B n w ∂ P) = p ∧
      variance (sampleProportion B n) P = p * (1-p) / n := by
  have hLp (i : ℕ) : MemLp (B i) 2 P := MemLp.of_bound (hB i) 1 (by
    filter_upwards [h01 i] with w hw
    rcases hw with h | h <;> simp [h])
  have hv : (0 : ℝ) < n := by exact_mod_cast hn
  refine ⟨(memLp_finsetSum _ (fun i _ => hLp i)).const_mul _, ?_, ?_⟩
  · unfold sampleProportion
    rw [integral_const_mul, integral_finsetSum _ (fun i _ => (hLp i).integrable (by simp))]
    simp only [hmean, Finset.sum_const, Finset.card_range, nsmul_eq_mul]
    field_simp
  · have hFun :
        sampleProportion B n = fun w => (n : ℝ)⁻¹ * (∑ i ∈ Finset.range n, B i) w := by
      ext w
      simp [sampleProportion, Finset.sum_apply]
    rw [hFun, variance_const_mul, IndepFun.variance_sum (fun i _ => hLp i)
      (fun _ _ _ _ hij => hind hij)]
    simp only [variance_bernoulli _ p (hB _) (h01 _) (hmean _),
      Finset.sum_const, Finset.card_range, nsmul_eq_mul]
    field_simp

theorem sampleProportion_sub_Op (B : ℕ → Ω → ℝ) (p : ℝ)
    (hB : ∀ i, AEStronglyMeasurable (B i) P)
    (h01 : ∀ i, ∀ᵐ w ∂P, B i w = 0 ∨ B i w = 1)
    (hmean : ∀ i, ∫ w, B i w ∂ P = p)
    (hind : Pairwise fun i j => IndepFun (B i) (B j) P) :
    Op P (fun n w => sampleProportion B n w - p) inverseSquareRoot := by
  intro ε hε
  let C := (Real.sqrt ε)⁻¹
  have hC : 0 < C := inv_pos.mpr (Real.sqrt_pos.2 hε)
  refine ⟨C, hC, 1, ?_⟩
  intro n hn
  have hn' : 0 < n := hn
  have hv : (0 : ℝ) < n := by exact_mod_cast hn'
  obtain ⟨hLp, hm, hVar⟩ := bernoulli_sample_proportion_moments B p hB h01 hmean hind hn'
  have hsqrt : inverseSquareRoot n = (Real.sqrt (n : ℝ))⁻¹ := by
    unfold inverseSquareRoot
    have hr := Real.rpow_neg (x := (n : ℝ)) hv.le (1 / 2)
    rw [Real.sqrt_eq_rpow, ← hr]
    congr 1
    ring
  have hc : 0 < C * inverseSquareRoot n := by
    rw [hsqrt]
    positivity
  refine (measure_mono (t := {w | C * inverseSquareRoot n ≤ |sampleProportion B n w -
      (∫ w, sampleProportion B n w ∂ P)|}) ?_).trans
      ((meas_ge_le_variance_div_sq hLp hc).trans (ENNReal.ofReal_le_ofReal ?_))
  · intro w hw
    rw [hm]
    change C * inverseSquareRoot n < |sampleProportion B n w - p| at hw
    exact le_of_lt hw
  · rw [hVar]
    apply (div_le_iff₀ (sq_pos_of_pos hc)).2
    have hCsq : C ^ 2 = ε⁻¹ := by
      dsimp [C]
      rw [inv_pow, Real.sq_sqrt hε.le]
    have hs : (inverseSquareRoot n)^2 = (n : ℝ)⁻¹ := by
      rw [hsqrt, inv_pow, Real.sq_sqrt hv.le]
    rw [mul_pow, hCsq, hs, ← mul_assoc, mul_inv_cancel₀ hε.ne', one_mul]
    rw [div_eq_mul_inv]
    exact mul_le_of_le_one_left (inv_nonneg.mpr hv.le) (by nlinarith [sq_nonneg (p - 1 / 2)])

#print axioms bernoulli_sample_proportion_moments
#print axioms sampleProportion_sub_Op

end ITBoundArxivV3Terms.RatesV3

open MeasureTheory ProbabilityTheory
open scoped NNReal ENNReal BigOperators ProbabilityTheory Topology

namespace ITBoundArxivV3Terms.V4RiskAudit
noncomputable section
set_option maxHeartbeats 1200000

theorem eq42_exp_reparameterization {Y : Type*} [MeasurableSpace Y]
    (μ : Measure Y) (f : ℝ → ℝ) (φ : Y → ℝ) (η : ℝ) :
    ConvexDualV3.dualValue μ f φ η =
      ⨅ h : ℝ, ⨅ u : ℝ,
        ConvexDualV3.dualObjective μ f φ η ⟨Real.exp h, Real.exp_pos h⟩ u := by
  unfold ConvexDualV3.dualValue
  apply le_antisymm
  · apply le_iInf
    intro h
    exact iInf_le (fun lam : ConvexDualV3.PosReal ↦
      ⨅ u : ℝ, ConvexDualV3.dualObjective μ f φ η lam u)
      (⟨Real.exp h, Real.exp_pos h⟩ : ConvexDualV3.PosReal)
  · apply le_iInf
    intro lam
    have hh : (⟨Real.exp (Real.log lam.val), Real.exp_pos _⟩ : ConvexDualV3.PosReal) = lam :=
      Subtype.ext (Real.exp_log lam.property)
    simpa only [hh] using
      (iInf_le (fun h : ℝ ↦ ⨅ u : ℝ,
        ConvexDualV3.dualObjective μ f φ η ⟨Real.exp h, Real.exp_pos h⟩ u)
        (Real.log lam.val))

theorem finite_arm_propensity_sums_to_one {A X : Type*} [Fintype A]
    [MeasurableSpace A] [MeasurableSingletonClass A] [MeasurableSpace X]
    (γ : Kernel X A) [IsMarkovKernel γ] (x : X) :
    (∑ a, (γ x).real {a}) = 1 := by
  simpa only [smul_eq_mul, mul_one, integral_const, measureReal_def, measure_univ,
    ENNReal.toReal_one, one_smul] using
      (integral_fintype (μ := γ x) (f := fun _ : A ↦ (1 : ℝ))
        (integrable_const 1)).symm

theorem finite_arm_kernel_tower {A X Y : Type*} [Fintype A]
    [MeasurableSpace A] [MeasurableSingletonClass A] [MeasurableSpace X] [MeasurableSpace Y]
    (μ : Measure X) [SFinite μ] (γ : Kernel X A) [IsMarkovKernel γ]
    (κ : Kernel (X × A) Y) [IsMarkovKernel κ] (F : (X × A) × Y → ℝ)
    (hF : Integrable F ((μ ⊗ₘ γ) ⊗ₘ κ)) :
    (∫ v, F v ∂((μ ⊗ₘ γ) ⊗ₘ κ)) =
      ∫ x, (∑ a, (γ x).real {a} * (∫ y, F ((x,a),y) ∂κ (x,a))) ∂μ := by
  rw [Measure.integral_compProd hF]
  have hInner := hF.integral_compProd
  change Integrable (fun v : X × A ↦ ∫ y, F (v,y) ∂κ v) (μ ⊗ₘ γ) at hInner
  rw [Measure.integral_compProd hInner]
  apply integral_congr_ae
  exact Filter.Eventually.of_forall fun x ↦ by
    simpa only [smul_eq_mul] using
      (integral_fintype (μ := γ x) (f := fun a ↦ ∫ y, F ((x,a),y) ∂κ (x,a))
        Integrable.of_finite)

theorem conditional_risk_of_local_paste {A X Y : Type*} [MeasurableSpace Y]
    (ν : A → X → Measure Y) (B : Set (A × X)) [DecidablePred (· ∈ B)]
    (l l₁ l₂ : RiskV3.Obs A X Y → ℝ)
    (h : ∀ v, l v = if (v.a,v.x) ∈ B then l₁ v else l₂ v) (a : A) (x : X) :
    RiskV3.conditionalRisk ν l a x =
      if (a,x) ∈ B then RiskV3.conditionalRisk ν l₁ a x
      else RiskV3.conditionalRisk ν l₂ a x := by
  by_cases hb : (a,x) ∈ B
  · simp only [hb, ite_true]
    exact integral_congr_ae (Filter.Eventually.of_forall (fun y ↦ by simpa [hb] using h ⟨a,x,y⟩))
  · simp only [hb, ite_false]
    exact integral_congr_ae (Filter.Eventually.of_forall (fun y ↦ by simpa [hb] using h ⟨a,x,y⟩))


abbrev asObs {A X Y : Type*} (v : (X × A) × Y) : RiskV3.Obs A X Y :=
  ⟨v.1.2, v.1.1, v.2⟩

theorem eq46_kernel_population_curve {A X Y : Type*} [Fintype A] [DecidableEq A]
    [MeasurableSpace A] [MeasurableSingletonClass A] [MeasurableSpace X] [MeasurableSpace Y]
    (μ : Measure X) [SFinite μ] (γ : Kernel X A) [IsMarkovKernel γ]
    (κ : Kernel (X × A) Y) [IsMarkovKernel κ] (B B' gStar : ℝ → ℝ) (φ : Y → ℝ)
    (h u p d : RiskV3.Nuisance A X) (hp : ∀ a x, p a x = (γ x).real {a})
    (hi : ∀ a x, Integrable (fun y ↦ RiskV3.outcomeLoss gStar φ h u ⟨a,x,y⟩) (κ (x,a)))
    (t : ℝ) (hF : Integrable (fun v : (X × A) × Y ↦ RiskV3.debiasedLoss B B' gStar φ h u
      (RiskV3.perturb p d t) (asObs v)) ((μ ⊗ₘ γ) ⊗ₘ κ)) :
    (∫ v, RiskV3.debiasedLoss B B' gStar φ h u (RiskV3.perturb p d t) (asObs v)
      ∂((μ ⊗ₘ γ) ⊗ₘ κ)) =
    RiskV3.populationCurve μ B B' (RiskV3.conditionalRisk (fun a x ↦ κ (x,a))
      (RiskV3.outcomeLoss gStar φ h u)) h p d t := by
  rw [finite_arm_kernel_tower μ γ κ _ hF]
  unfold RiskV3.populationCurve
  apply integral_congr_ae
  apply Filter.Eventually.of_forall
  intro x
  have hsum : (∑ a, p a x) = 1 := by simpa only [hp] using finite_arm_propensity_sums_to_one γ x
  rw [← RiskV3.reducedRisk_eq_armAverage _ _ _ _ _ _ _ hsum]
  refine Finset.sum_congr rfl (fun a _ ↦ ?_)
  rw [← hp a x]
  congr 1
  change RiskV3.conditionalRisk (fun a x ↦ κ (x,a))
    (RiskV3.debiasedLoss B B' gStar φ h u (RiskV3.perturb p d t)) a x = _
  exact RiskV3.conditionalRisk_debiased (fun a x ↦ κ (x,a))
    B B' gStar φ h u (RiskV3.perturb p d t) a x (hi a x)

theorem lemma1_kernel_population_orthogonal {A X Y : Type*} [Fintype A] [DecidableEq A]
    [MeasurableSpace A] [MeasurableSingletonClass A] [MeasurableSpace X] [MeasurableSpace Y]
    (μ : Measure X) [SFinite μ] (γ : Kernel X A) [IsMarkovKernel γ]
    (κ : Kernel (X × A) Y) [IsMarkovKernel κ] (B B' gStar : ℝ → ℝ) (φ : Y → ℝ)
    (h u p d b₂ : RiskV3.Nuisance A X) (hp : ∀ a x, p a x = (γ x).real {a})
    (hi : ∀ a x, Integrable (fun y ↦ RiskV3.outcomeLoss gStar φ h u ⟨a,x,y⟩) (κ (x,a)))
    (hF : ∀ᶠ t : ℝ in 𝓝 (0 : ℝ), Integrable (fun v : (X × A) × Y ↦
      RiskV3.debiasedLoss B B' gStar φ h u (RiskV3.perturb p d t) (asObs v)) ((μ ⊗ₘ γ) ⊗ₘ κ))
    (base : RiskV3.Nuisance A X)
    (hbase : base = RiskV3.conditionalRisk (fun a x ↦ κ (x,a)) (RiskV3.outcomeLoss gStar φ h u))
    (hB : ∀ a x, HasDerivAt B (B' (p a x)) (p a x))
    (hB' : ∀ a x, HasDerivAt B' (b₂ a x) (p a x))
    {S : Set ℝ} {bound : X → ℝ} (hS : S ∈ 𝓝 (0 : ℝ))
    (h_meas : ∀ᶠ t : ℝ in 𝓝 0,
      AEStronglyMeasurable (RiskV3.reducedRisk B B' base h p (RiskV3.perturb p d t)) μ)
    (h_int : Integrable (RiskV3.reducedRisk B B' base h p (RiskV3.perturb p d 0)) μ)
    (h_lip : ∀ᵐ x ∂μ, LipschitzOnWith (Real.nnabs (bound x))
      (fun t ↦ RiskV3.reducedRisk B B' base h p (RiskV3.perturb p d t) x) S)
    (h_bound : Integrable bound μ) :
    HasDerivAt (fun t ↦ ∫ v, RiskV3.debiasedLoss B B' gStar φ h u (RiskV3.perturb p d t) (asObs v)
      ∂((μ ⊗ₘ γ) ⊗ₘ κ)) 0 0 := by
  apply (RiskV3.populationCurve_orthogonal μ B B' base h p d b₂
    hB hB' hS h_meas h_int h_lip h_bound).congr_of_eventuallyEq
  refine hF.mono fun t ht ↦ ?_
  rw [hbase]
  exact eq46_kernel_population_curve μ γ κ B B' gStar φ h u p d hp hi t ht


theorem radiusPart_hasDerivAt_q (B B' : ℝ → ℝ) (p q b₂ : ℝ)
    (hB : HasDerivAt B (B' q) q) (hB' : HasDerivAt B' b₂ q) :
    HasDerivAt (RiskV3.radiusPart B B' p) ((p - q) * (2 * B' q + q * b₂)) q := by
  have hq : HasDerivAt (fun z : ℝ => z) 1 q := hasDerivAt_id' q
  have hdiff := (hasDerivAt_const q p).sub hq
  have hx := (hB.const_mul p).add ((hq.mul hB').mul hdiff)
  convert hx using 1
  · rfl
  · simp only [Pi.sub_apply, Pi.mul_apply, one_mul, zero_sub]
    ring

theorem radiusPart_derivative_bound (p q b₁ b₂ M₁ M₂ : ℝ)
    (hp : p ∈ Set.Icc (0 : ℝ) 1) (hq : q ∈ Set.Icc (0 : ℝ) 1)
    (hb₁ : |b₁| ≤ M₁) (hb₂ : |b₂| ≤ M₂) :
    |(p - q) * (2 * b₁ + q * b₂)| ≤ 2 * M₁ + M₂ := by
  have hd : |p - q| ≤ 1 := abs_le.mpr ⟨by linarith [hp.1, hq.2], by linarith [hp.2, hq.1]⟩
  have he : |2 * b₁ + q * b₂| ≤ 2 * M₁ + M₂ := by
    calc
      _ ≤ |2 * b₁| + |q * b₂| := abs_add_le _ _
      _ = 2 * |b₁| + q * |b₂| := by simp [abs_mul, abs_of_nonneg hq.1]
      _ ≤ 2 * M₁ + M₂ := add_le_add (mul_le_mul_of_nonneg_left hb₁ (by norm_num))
        (by simpa using mul_le_mul hq.2 hb₂ (abs_nonneg b₂) (by norm_num : (0 : ℝ) ≤ 1))
  rw [abs_mul]
  calc
    _ ≤ 1 * |2 * b₁ + q * b₂| := mul_le_mul_of_nonneg_right hd (abs_nonneg _)
    _ ≤ _ := by simpa using he

theorem radiusPart_lipschitzOn (B B' B₂ : ℝ → ℝ) (p : ℝ) {I : Set ℝ}
    (hp : p ∈ Set.Icc (0 : ℝ) 1) (hI : I ⊆ Set.Icc (0 : ℝ) 1) (hc : Convex ℝ I)
    (M₁ M₂ : ℝ≥0) (hB : ∀ q ∈ I, HasDerivAt B (B' q) q)
    (hB' : ∀ q ∈ I, HasDerivAt B' (B₂ q) q)
    (hM₁ : ∀ q ∈ I, |B' q| ≤ (M₁ : ℝ)) (hM₂ : ∀ q ∈ I, |B₂ q| ≤ (M₂ : ℝ)) :
    LipschitzOnWith (2 * M₁ + M₂) (RiskV3.radiusPart B B' p) I := by
  refine hc.lipschitzOnWith_of_nnNorm_hasDerivWithin_le
    (fun q hq ↦ (radiusPart_hasDerivAt_q B B' p q (B₂ q) (hB q hq) (hB' q hq)).hasDerivWithinAt) ?_
  intro q hq
  rw [← NNReal.coe_le_coe, coe_nnNorm]
  simpa only [Real.norm_eq_abs, NNReal.coe_add, NNReal.coe_mul, NNReal.coe_ofNat] using
    radiusPart_derivative_bound p q (B' q) (B₂ q) M₁ M₂ hp (hI hq) (hM₁ q hq) (hM₂ q hq)

end
end ITBoundArxivV3Terms.V4RiskAudit

#print axioms ITBoundArxivV3Terms.V4RiskAudit.eq42_exp_reparameterization
#print axioms ITBoundArxivV3Terms.V4RiskAudit.finite_arm_propensity_sums_to_one
#print axioms ITBoundArxivV3Terms.V4RiskAudit.finite_arm_kernel_tower
#print axioms ITBoundArxivV3Terms.V4RiskAudit.conditional_risk_of_local_paste
#print axioms ITBoundArxivV3Terms.V4RiskAudit.eq46_kernel_population_curve
#print axioms ITBoundArxivV3Terms.V4RiskAudit.lemma1_kernel_population_orthogonal

#print axioms ITBoundArxivV3Terms.V4RiskAudit.radiusPart_lipschitzOn

namespace ITBoundArxivV3Terms

namespace ExponentialV3
noncomputable section

theorem bernoulli_printed_ratio (p q : Probability) (y : Bool) :
    bernoulliFamily.density p y / bernoulliFamily.density q y = bernoulliRatio p q y := by
  rw [Family.density_div _ _ _ _ (by norm_num [bernoulliFamily])]
  have hp := p.property.1.ne'
  have hq := q.property.1.ne'
  have hp1 := (sub_pos.mpr p.property.2).ne'
  have hq1 := (sub_pos.mpr q.property.2).ne'
  have hnorm (r : Probability) : 1 + r.val / (1 - r.val) = 1 / (1 - r.val) := by
    field_simp [(sub_pos.mpr r.property.2).ne']
    ring
  simp only [Family.densityRatio, bernoulliFamily, bernoulliNatural, bernoulliRatio]
  rw [Real.exp_log (div_pos p.property.1 (sub_pos.mpr p.property.2)),
      Real.exp_log (div_pos q.property.1 (sub_pos.mpr q.property.2)), hnorm p, hnorm q]
  simp only [Real.log_div hp hp1, Real.log_div hq hq1, Real.log_div one_ne_zero hp1,
    Real.log_div one_ne_zero hq1, Real.log_one, Real.log_div hp1 hq1,
    Real.log_div (mul_ne_zero hp hq1) (mul_ne_zero hq hp1),
    Real.log_mul hp hq1, Real.log_mul hq hp1]
  congr 1
  ring

theorem poisson_printed_ratio (p q : Rate) (y : ℕ) :
    poissonFamily.density p y / poissonFamily.density q y = poissonRatio p q y := by
  rw [Family.density_div _ _ _ _ (by
    dsimp [poissonFamily]
    positivity)]
  simp only [Family.densityRatio, poissonFamily, poissonNatural, poissonRatio,
    Real.log_div p.property.ne' q.property.ne']
  congr 1
  ring

theorem exponential_printed_ratio (p q : Rate) (y : Set.Ici (0 : ℝ)) :
    exponentialFamily.density p y / exponentialFamily.density q y =
      exponentialRatio p q y := by
  rw [Family.density_div _ _ _ _ (by norm_num [exponentialFamily])]
  have hr : 0 < p.val / q.val := div_pos p.property q.property
  simp only [Family.densityRatio, exponentialFamily, exponentialNatural, exponentialRatio, id_eq]
  rw [← Real.exp_log hr, ← Real.exp_add, Real.log_div p.property.ne' q.property.ne']
  congr 1
  ring

end
end ExponentialV3

namespace ExponentialV3
open scoped BigOperators
noncomputable section

private theorem gaussian_quad_sub {d : ℕ} (M : Square d) (y m : Vector d)
    (hs : ∀ i j, M i j = M j i) :
    quadratic M (y - m) =
      quadratic M y - 2 * (∑ i, Matrix.mulVec M m i * y i) + quadratic M m := by
  unfold quadratic
  simp only [Pi.sub_apply, Matrix.mulVec, dotProduct]
  simp_rw [sub_mul, mul_sub, Finset.sum_sub_distrib, Finset.sum_mul]
  have h₁ : (∑ i, ∑ j, m i * M i j * y j) = ∑ i, ∑ j, y i * M i j * m j := by
    rw [show (∑ i, ∑ j, m i * M i j * y j) = ∑ j, ∑ i, m i * M i j * y j from
      Finset.sum_comm]
    apply Finset.sum_congr rfl
    intro i _
    apply Finset.sum_congr rfl
    intro j _
    rw [hs j i]
    ring
  have h₂ : (∑ i, ∑ j, M i j * m j * y i) = ∑ i, ∑ j, y i * M i j * m j := by
    apply Finset.sum_congr rfl
    intro i _
    apply Finset.sum_congr rfl
    intro j _
    ring
  rw [h₁, h₂]
  ring

private theorem gaussian_log_kernel {d : ℕ} (p : GaussianParam d) (y : Vector d) :
    (gaussianFamily d).pairing p ((gaussianFamily d).statistic y) -
        (gaussianFamily d).logPartition p =
      -((d : ℝ) * Real.log (2 * Real.pi)) / 2 -
        Real.log p.covariance.det / 2 - quadratic p.covariance⁻¹ (y - p.mean) / 2 := by
  have hs : ∀ i j, p.covariance⁻¹ i j = p.covariance⁻¹ j i :=
    fun i j => by simpa using p.positiveDefinite.isHermitian.inv.apply j i
  rw [gaussian_quad_sub _ _ _ hs]
  change (∑ i, Matrix.mulVec p.covariance⁻¹ p.mean i * y i) +
      (∑ i, ∑ j, -(p.covariance⁻¹ i j) / 2 * (y i * y j)) -
        (((d : ℝ) * Real.log (2 * Real.pi) + Real.log p.covariance.det +
          quadratic p.covariance⁻¹ p.mean) / 2) = _
  have hq : (∑ i, ∑ j, -(p.covariance⁻¹ i j) / 2 * (y i * y j)) =
      -(quadratic p.covariance⁻¹ y) / 2 := by
    rw [show -(quadratic p.covariance⁻¹ y) / 2 =
      (-1 / 2 : ℝ) * quadratic p.covariance⁻¹ y by ring]
    simp_rw [quadratic, Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro i _
    apply Finset.sum_congr rfl
    intro j _
    ring
  rw [hq]
  ring

theorem gaussian_printed_ratio {d : ℕ} (p q : GaussianParam d) (y : Vector d) :
    (gaussianFamily d).density p y / (gaussianFamily d).density q y =
      gaussianRatio p q y := by
  rw [Family.density_div _ _ _ _ (by norm_num [gaussianFamily])]
  unfold Family.densityRatio gaussianRatio
  rw [show GaussianParam.covariance q = q.covariance from rfl]
  have hp := p.positiveDefinite.det_pos
  have hq := q.positiveDefinite.det_pos
  have hr : 0 < Real.sqrt q.covariance.det / Real.sqrt p.covariance.det :=
    div_pos (Real.sqrt_pos.2 hq) (Real.sqrt_pos.2 hp)
  rw [← Real.exp_log hr, ← Real.exp_add,
    Real.log_div (Real.sqrt_pos.2 hq).ne' (Real.sqrt_pos.2 hp).ne',
    Real.log_sqrt hp.le, Real.log_sqrt hq.le]
  congr 1
  rw [show (gaussianFamily d).pairing p ((gaussianFamily d).statistic y) -
      (gaussianFamily d).pairing q ((gaussianFamily d).statistic y) -
      ((gaussianFamily d).logPartition p - (gaussianFamily d).logPartition q) =
      ((gaussianFamily d).pairing p ((gaussianFamily d).statistic y) -
        (gaussianFamily d).logPartition p) -
      ((gaussianFamily d).pairing q ((gaussianFamily d).statistic y) -
        (gaussianFamily d).logPartition q) by ring,
    gaussian_log_kernel, gaussian_log_kernel]
  ring

end
end ExponentialV3

end ITBoundArxivV3Terms



namespace ITBoundArxivV3Terms.RatesV3
open MeasureTheory ProbabilityTheory
open scoped ENNReal

variable {Ω A Y : Type*} [MeasurableSpace Ω] {P : Measure Ω} [IsProbabilityMeasure P]

def treatmentIndicator [DecidableEq A] (T : ℕ → Ω → A) (a : A) (i : ℕ) (w : Ω) : ℝ :=
  if T i w = a then 1 else 0

omit [MeasurableSpace Ω] in
theorem marginalPropensity_eq_sampleProportion [DecidableEq A]
    (data : ℕ → Ω → EstimatorV3.Observation A PUnit Y) (a : A) (n : ℕ) (hn : 0 < n) (w : Ω) :
    EstimatorV3.marginalPropensity (fun i : Fin n => data i.val w) hn a =
      sampleProportion (treatmentIndicator (fun i w => (data i w).treatment) a) n w := by
  have hcount :
      ∑ i ∈ Finset.range n, treatmentIndicator (fun i w => (data i w).treatment) a i w =
        ((EstimatorV3.armIndices (fun i : Fin n => data i.val w) a).card : ℝ) := by
    rw [← Fin.sum_univ_eq_sum_range]
    unfold EstimatorV3.armIndices treatmentIndicator
    rw [← Finset.sum_filter]
    simp
  simp [EstimatorV3.marginalPropensity, sampleProportion, hcount, div_eq_mul_inv, mul_comm]

theorem iid_treatment_proportion_Op [MeasurableSpace A] [MeasurableSingletonClass A]
    [DecidableEq A] (T : ℕ → Ω → A) (a : A) (p : ℝ)
    (hmeas : ∀ i, Measurable (T i)) (hind : iIndepFun T P)
    (hprob : ∀ i, P.real {w | T i w = a} = p) :
    Op P (fun n w => sampleProportion (treatmentIndicator T a) n w - p) inverseSquareRoot := by
  have hIndMeas : Measurable (fun b : A => if b = a then (1 : ℝ) else 0) := by
    have h := (measurable_const.indicator (measurableSet_singleton a) :
      Measurable (({a} : Set A).indicator (fun _ : A => (1 : ℝ))))
    convert h using 1
    ext b
    by_cases hb : b = a <;> simp [Set.indicator, hb]
  apply sampleProportion_sub_Op _ p
  · intro i
    exact (hIndMeas.comp (hmeas i)).aestronglyMeasurable
  · intro i
    exact ae_of_all _ fun w => by by_cases h : T i w = a <;> simp [treatmentIndicator, h]
  · intro i
    have hs : MeasurableSet {w | T i w = a} :=
      (measurableSet_singleton a).preimage (hmeas i)
    have h := integral_indicator_one (μ := P) hs
    simpa [Set.indicator, treatmentIndicator, hprob i] using h
  · intro i j hne
    exact (hind.indepFun hne).comp hIndMeas hIndMeas

#print axioms marginalPropensity_eq_sampleProportion
#print axioms iid_treatment_proportion_Op

end ITBoundArxivV3Terms.RatesV3

namespace ITBoundArxivV3Terms.RatesV3
open MeasureTheory Filter
open scoped ENNReal Topology

variable {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω}
variable {E : ℕ → Set Ω} {X : ℕ → Ω → ℝ} {a : ℕ → ℝ}

theorem Op_eventually_small (hX : Op P X a) (ha : Tendsto a atTop (𝓝 0))
    {c : ℝ} (hc : 0 < c) :
    HighProbability P (fun n => {w | |X n w| < c}) := by
  intro ε hε
  obtain ⟨C, _, N, hN⟩ := hX ε hε
  have ht : Tendsto (fun n => C * a n) atTop (𝓝 0) := by
    simpa using ha.const_mul C
  obtain ⟨M, hM⟩ := eventually_atTop.1 ((tendsto_order.1 ht).2 c hc)
  refine ⟨max N M, fun n hn => (measure_mono ?_).trans (hN n ((le_max_left _ _).trans hn))⟩
  intro w hw
  change ¬ |X n w| < c at hw
  exact (hM n ((le_max_right _ _).trans hn)).trans_le (le_of_not_gt hw)

theorem inverseSquareRoot_tendsto : Tendsto inverseSquareRoot atTop (𝓝 0) := by
  have ht := (tendsto_rpow_neg_atTop (y := (1/2 : ℝ)) (by norm_num)).comp
    (tendsto_natCast_atTop_atTop (R := ℝ))
  unfold inverseSquareRoot
  convert ht using 1
  funext n
  change (n : ℝ) ^ (-(1 : ℝ)/2) = (n : ℝ) ^ (-(1/2 : ℝ))
  congr 1
  ring

theorem marginal_parameter_Op {Θ : Type*} [NormedAddCommGroup Θ]
    {D near : Set Θ} {R : Θ → ℝ} {θ₀ : Θ} {fit : ℕ → Ω → Θ}
    {empirical fittedPopulation : ℕ → Ω → Θ → ℝ}
    {gap κ C : ℝ} {propErr : ℕ → Ω → ℝ}
    (h₀ : θ₀ ∈ D) (hE : HighProbability P E)
    (hfit : ∀ n w, w ∈ E n → IsRiskMin D (empirical n w) (fit n w))
    (hdev : UniformDeviation P D empirical fittedPopulation inverseSquareRoot)
    (hsep : RiskSeparation D near R θ₀ gap)
    (hgrowth : LocalQuadraticGrowth near R θ₀ κ)
    (hC : 0 ≤ C)
    (hdrift : ∀ n w, w ∈ E n → ∀ θ ∈ D,
      |fittedPopulation n w θ - R θ| ≤ C * |propErr n w|)
    (he : Op P propErr inverseSquareRoot) :
    Op P (fun n w => ‖fit n w - θ₀‖ ^ 2) inverseSquareRoot := by
  let J := samplingMax empirical fittedPopulation fit θ₀
  let U (n : ℕ) (w : Ω) := J n w + C * |propErr n w|
  have jRate : Op P J inverseSquareRoot :=
    sampling_max_Op h₀ hE (fun n w hw => (hfit n w hw).1) hdev
  have eRate : Op P (fun n w => |propErr n w|) inverseSquareRoot := by
    simpa only [Op, abs_abs] using he
  have uRate : Op P U inverseSquareRoot := by
    apply Op_scale_dominate (K := 2) (by norm_num)
      (Op_add inverseSquareRoot_nonneg inverseSquareRoot_nonneg
        jRate (Op_mul_const hC eRate))
    intro n
    ring_nf
    rfl
  have hsmall := Op_eventually_small uRate inverseSquareRoot_tendsto
    (show 0 < gap / 2 by linarith [hsep.1])
  apply Op_dominate_on (hp_inter hE hsmall) uRate
    (show 0 < 4 / κ from div_pos (by norm_num) hgrowth.1)
  intro n w hw
  obtain ⟨hwE, hwSmall⟩ := hw
  have hfit' := hfit n w hwE
  have hmin := hfit'.2 θ₀ h₀
  have hθs := (abs_le.mp (le_max_left
    |empirical n w (fit n w) - fittedPopulation n w (fit n w)|
    |empirical n w θ₀ - fittedPopulation n w θ₀|)).1
  have h₀s := (abs_le.mp (le_max_right
    |empirical n w (fit n w) - fittedPopulation n w (fit n w)|
    |empirical n w θ₀ - fittedPopulation n w θ₀|)).2
  have hθn := (abs_le.mp (hdrift n w hwE (fit n w) hfit'.1)).1
  have h₀n := (abs_le.mp (hdrift n w hwE θ₀ h₀)).2
  have hex : R (fit n w) - R θ₀ ≤ 2 * U n w := by
    dsimp [U, J, samplingMax]
    linarith only [hmin, hθs, h₀s, hθn, h₀n]
  change |U n w| < gap / 2 at hwSmall
  have hfitNear := near_of_separation hsep hfit'.1
    (show R (fit n w) - R θ₀ < gap by linarith only [hex, hwSmall, le_abs_self (U n w)])
  have hs := square_le_of_growth hgrowth hfitNear hex
  rw [abs_of_nonneg (sq_nonneg _)]
  calc
    _ ≤ 2 * (2 * U n w) / κ := hs
    _ = (4 / κ) * U n w := by ring
    _ ≤ _ := mul_le_mul_of_nonneg_left (le_abs_self _) (div_nonneg (by norm_num) hgrowth.1.le)

theorem inverseSquareRoot_sq_le (n : ℕ) : (inverseSquareRoot n)^2 ≤ inverseSquareRoot n := by
  have h := inverseSquareRoot_nonneg n
  suffices hn : inverseSquareRoot n ≤ 1 by
    simpa [pow_two] using (mul_le_mul_of_nonneg_right hn h)
  unfold inverseSquareRoot
  by_cases hn : n = 0
  · simp [hn]
  · have h1 : (1 : ℝ) ≤ n := by exact_mod_cast Nat.one_le_iff_ne_zero.mpr hn
    simpa using (Real.rpow_le_rpow_of_nonpos (by norm_num : (0 : ℝ) < 1)
      h1 (by norm_num : -(1 : ℝ)/2 ≤ 0))

theorem marginal_endpoint_Op {G : Type*} [NormedAddCommGroup G]
    {endpoint : ℕ → Ω → G} {parameterError propensityError meanNoise : ℕ → Ω → ℝ}
    (hE : HighProbability P E) {L : ℝ} (hL : 0 < L)
    (hP : Op P (fun n w => parameterError n w ^ 2) inverseSquareRoot)
    (hProp : Op P propensityError inverseSquareRoot)
    (hNoise : Op P meanNoise inverseSquareRoot)
    (pointwise : ∀ n w, w ∈ E n → ‖endpoint n w‖ ≤ L *
      (|parameterError n w| + |propensityError n w| + |meanNoise n w|)) :
    Op P (fun n w => ‖endpoint n w‖^2) inverseSquareRoot := by
  have hsquare (V : ℕ → Ω → ℝ) (hV : Op P V inverseSquareRoot) :
      Op P (fun n w => V n w ^ 2) inverseSquareRoot :=
    Op_scale_dominate (K := 1) (by norm_num) (Op_square inverseSquareRoot_nonneg hV)
      (fun n => by simpa using inverseSquareRoot_sq_le n)
  let T (n : ℕ) (w : Ω) :=
    parameterError n w ^ 2 + propensityError n w ^ 2 + meanNoise n w ^ 2
  have hT : Op P T inverseSquareRoot := by
    apply Op_scale_dominate (K := 3) (by norm_num) (Op_add
      (fun n => add_nonneg (inverseSquareRoot_nonneg n) (inverseSquareRoot_nonneg n))
      inverseSquareRoot_nonneg
      (Op_add inverseSquareRoot_nonneg inverseSquareRoot_nonneg hP (hsquare _ hProp))
      (hsquare _ hNoise))
    intro n
    ring_nf
    rfl
  apply Op_dominate_on hE hT (show 0 < 3 * L ^ 2 by positivity)
  intro n w hw
  have hys : 0 ≤ L * (|parameterError n w| + |propensityError n w| + |meanNoise n w|) := by positivity
  have hsq := (sq_le_sq₀ (norm_nonneg _) hys).2 (pointwise n w hw)
  have habs : (|parameterError n w| + |propensityError n w| + |meanNoise n w|)^2 ≤
      3 * T n w := by
    dsimp [T]
    have h1 := sq_nonneg (|parameterError n w| - |propensityError n w|)
    have h2 := sq_nonneg (|parameterError n w| - |meanNoise n w|)
    have h3 := sq_nonneg (|propensityError n w| - |meanNoise n w|)
    nlinarith only [h1, h2, h3, sq_abs (parameterError n w),
      sq_abs (propensityError n w), sq_abs (meanNoise n w)]
  rw [abs_of_nonneg (sq_nonneg _), abs_of_nonneg (show 0 ≤ T n w by dsimp [T]; positivity)]
  calc
    _ ≤ _ := hsq
    _ = L^2 * (|parameterError n w| + |propensityError n w| + |meanNoise n w|)^2 := by rw [mul_pow]
    _ ≤ L^2 * (3 * T n w) := mul_le_mul_of_nonneg_left habs (sq_nonneg _)
    _ = _ := by ring

theorem thm4_of_marginal_inputs {Θ G : Type*} [NormedAddCommGroup Θ] [NormedAddCommGroup G]
    {D near : Set Θ} {R : Θ → ℝ} {θ₀ : Θ} {fit : ℕ → Ω → Θ}
    {empirical fittedPopulation : ℕ → Ω → Θ → ℝ}
    {gap κ C L : ℝ} {propErr meanNoise : ℕ → Ω → ℝ} {endpoint : ℕ → Ω → G}
    (h₀ : θ₀ ∈ D) (hE : HighProbability P E)
    (hfit : ∀ n w, w ∈ E n → IsRiskMin D (empirical n w) (fit n w))
    (hdev : UniformDeviation P D empirical fittedPopulation inverseSquareRoot)
    (hsep : RiskSeparation D near R θ₀ gap)
    (hgrowth : LocalQuadraticGrowth near R θ₀ κ)
    (hC : 0 ≤ C) (hL : 0 < L)
    (hdrift : ∀ n w, w ∈ E n → ∀ θ ∈ D,
      |fittedPopulation n w θ - R θ| ≤ C * |propErr n w|)
    (he : Op P propErr inverseSquareRoot) (hm : Op P meanNoise inverseSquareRoot)
    (pointwise : ∀ n w, w ∈ E n → ‖endpoint n w‖ ≤ L *
      (‖fit n w - θ₀‖ + |propErr n w| + |meanNoise n w|)) :
    MarginalSquaredErrorRates P (fun n w => ‖fit n w - θ₀‖ ^ 2)
      (fun n w => ‖endpoint n w‖ ^ 2) := by
  have hparam := marginal_parameter_Op h₀ hE hfit hdev hsep hgrowth hC hdrift he
  refine ⟨hparam, marginal_endpoint_Op hE hL hparam he hm ?_⟩
  intro n w hw
  simpa [abs_of_nonneg (norm_nonneg (fit n w - θ₀))] using pointwise n w hw

#print axioms thm4_of_marginal_inputs
end ITBoundArxivV3Terms.RatesV3

open MeasureTheory
open scoped ENNReal

namespace ITBoundArxivV3Terms.RatesV3
open MeasureTheory Set Filter
open scoped Topology

theorem local_quadratic_of_hessian
    {Θ : Type*} [NormedAddCommGroup Θ] [NormedSpace ℝ Θ]
    {near : Set Θ} {R : Θ → ℝ} {θ₀ θ : Θ} {κ₁ κ₂ : ℝ}
    (hessian : HessianRegularity near R κ₁ κ₂)
    (hmin : IsLocalMin R θ₀) (h0 : θ₀ ∈ near) (hθ : θ ∈ near) :
    κ₁ / 2 * ‖θ - θ₀‖ ^ 2 ≤ R θ - R θ₀ ∧
      R θ - R θ₀ ≤ κ₂ / 2 * ‖θ - θ₀‖ ^ 2 := by
  obtain ⟨ho, hc, hr, _, _, H⟩ := hessian
  let v := θ - θ₀
  let line := fun t : ℝ ↦ θ₀ + t • v
  let g := R ∘ line
  have hLine : MapsTo line (Icc 0 1) near := fun _ ht ↦ hc.add_smul_sub_mem h0 hθ ht
  have hLineSmooth : ContDiff ℝ 2 line := by dsimp [line]; fun_prop
  have hgs : ContDiffOn ℝ 2 g (Icc 0 1) := hr.comp hLineSmooth.contDiffOn hLine
  have hLineDeriv (t : ℝ) : HasDerivAt line v t := by
    simpa [line] using (((hasDerivAt_id t).smul_const v).const_add θ₀)
  have hRdiff {t : ℝ} (ht : line t ∈ near) : DifferentiableAt ℝ R (line t) :=
    (hr.contDiffAt (ho.mem_nhds ht)).differentiableAt (by norm_num)
  have hDeriv (t : ℝ) (ht : line t ∈ near) :
      HasDerivAt g (fderiv ℝ R (line t) v) t :=
    (hRdiff ht).hasFDerivAt.comp_hasDerivAt t (hLineDeriv t)
  have hZero : HasDerivAt g 0 0 := by
    have hp : line 0 = θ₀ := by simp [line]
    simpa [hp, hmin.fderiv_eq_zero] using hDeriv 0 (hp.symm ▸ h0)
  have hDerivs (t : ℝ) (ht : t ∈ Icc 0 1) :
      iteratedDerivWithin 2 g (Icc 0 1) t = fderiv ℝ (fderiv ℝ R) (line t) v v := by
    have hfr : ContDiffOn ℝ 1 (fderiv ℝ R) near := hr.fderiv_of_isOpen ho (by norm_num)
    have hdiff := (hfr.contDiffAt (ho.mem_nhds (hLine ht))).differentiableAt (by norm_num)
    have hdr := (hdiff.hasFDerivAt.comp_hasDerivAt t (hLineDeriv t)).clm_apply
      (hasDerivAt_const t v)
    have hdc : HasDerivAt (fun s ↦ fderiv ℝ R (line s) v)
        (fderiv ℝ (fderiv ℝ R) (line t) v v) t := by
      simpa [Function.comp_def] using hdr
    have hu := uniqueDiffOn_Icc (show (0 : ℝ) < 1 by norm_num)
    have hinner (s : ℝ) (hs : s ∈ Icc 0 1) :
        derivWithin g (Icc 0 1) s = fderiv ℝ R (line s) v :=
      (hDeriv s (hLine hs)).hasDerivWithinAt.derivWithin (hu s hs)
    have houter := hdc.hasDerivWithinAt.congr hinner (hinner t ht)
    rw [show (2 : ℕ) = 1 + 1 by norm_num, iteratedDerivWithin_succ, iteratedDerivWithin_one]
    exact houter.derivWithin (hu t ht)
  have hh (t : ℝ) (ht : t ∈ Icc 0 1) :
      κ₁ * ‖v‖ ^ 2 ≤ iteratedDerivWithin 2 g (Icc 0 1) t ∧
        iteratedDerivWithin 2 g (Icc 0 1) t ≤ κ₂ * ‖v‖ ^ 2 := by
    rw [hDerivs t ht]
    exact H (line t) (hLine ht) v
  have ht := local_quadratic_of_scalar_second_derivative g (κ₁ * ‖v‖^2)
    (κ₂ * ‖v‖^2) hgs hZero hh
  have hθ₁ : line 1 = θ := by simp [line, v]
  have hθ₀ : line 0 = θ₀ := by simp [line]
  simp only [g, Function.comp_apply, hθ₁, hθ₀] at ht
  convert ht using 2 <;> dsimp [v] <;> ring
end ITBoundArxivV3Terms.RatesV3
#print axioms ITBoundArxivV3Terms.RatesV3.local_quadratic_of_hessian

namespace ITBoundArxivV3Terms

open Classical MeasureTheory ProbabilityTheory
open scoped BigOperators NNReal
namespace ExperimentsV3
noncomputable section

theorem v4_latentScore (x u : ℝ) : latentScore x u = 2*x + u := by
  norm_num [latentScore, alpha, beta]

theorem v4_latentPropensity (x u : ℝ) :
    latentPropensity x u = 1/20 + (9/10) * normalCDF (2*x + u) := by
  unfold latentPropensity
  rw [v4_latentScore]
  norm_num [c]

theorem v4_potentialOutcome (x u ε : ℝ) (a : Bool) :
    potentialOutcome x u ε a = cate x * (if a then 1 else 0) + u + ε := by
  simp [potentialOutcome, gamma]

theorem v4_marginalPropensity (x : ℝ) :
    marginalPropensity x = 1/20 + (9/10) * normalCDF (2*x / Real.sqrt 2) := by
  norm_num [marginalPropensity, c, alpha, beta]

theorem v4_cate (x : ℝ) :
    cate x = 5 * Real.sin (2 * Real.pi * normalCDF (2*x / Real.sqrt 2)) := by
  rw [cate, v4_marginalPropensity]
  congr 2
  unfold c
  ring

theorem v4_primaryVariance : primaryScale^2 = 1/2 := by
  unfold primaryScale
  rw [div_pow, Real.sq_sqrt (by positivity)]
  norm_num [alpha, beta]

theorem v4_marginalOverlap (x : ℝ) :
    (1/20 : ℝ) ≤ marginalPropensity x ∧ marginalPropensity x ≤ 19/20 := by
  rw [v4_marginalPropensity]
  have h₀ := cdf_nonneg standardNormal (2*x / Real.sqrt 2)
  have h₁ := cdf_le_one standardNormal (2*x / Real.sqrt 2)
  unfold normalCDF
  constructor <;> linarith

theorem v4_cateBounds (x : ℝ) : -5 ≤ cate x ∧ cate x ≤ 5 := by
  rw [v4_cate]
  have hl := Real.neg_one_le_sin (2 * Real.pi * normalCDF (2*x / Real.sqrt 2))
  have hu := Real.sin_le_one (2 * Real.pi * normalCDF (2*x / Real.sqrt 2))
  constructor <;> linarith

theorem v4_penalty (w cov : ℝ) :
    penalizedWidthTarget95 w cov = w * (1 + 10 * max 0 ((95 / 100 : ℝ) - cov)) := by
  unfold penalizedWidthTarget95
  norm_num

theorem v4_penalty_eighty :
    penalizedWidthTarget95 1 (4/5) = 5/2 := by
  norm_num [penalizedWidthTarget95, max_def]

theorem v4_propensityNoiseLaw (n : ℕ) :
    perturbationNoiseLaw n true =
      gaussianReal (convergenceNoiseScale n)
        (Real.toNNReal ((convergenceNoiseScale n)^2)) := rfl

theorem v4_propensityClipping (eps p noise : ℝ) (h : eps ≤ 1 - eps) :
    eps ≤ perturbClipped eps p noise ∧ perturbClipped eps p noise ≤ 1 - eps :=
  clip_bounds h (perturb p noise)

theorem v4_baseLaw_probability : IsProbabilityMeasure baseLaw := by
  have : IsProbabilityMeasure standardNormal := by
    unfold standardNormal
    infer_instance
  have : IsProbabilityMeasure (volume.restrict (Set.Icc (0 : ℝ) 1)) := ⟨by
    rw [Measure.restrict_apply_univ, Real.volume_Icc]
    norm_num⟩
  unfold baseLaw
  infer_instance

end
end ExperimentsV3

end ITBoundArxivV3Terms

namespace ITBoundArxivV3Terms.ConvexDualV3
open Set MeasureTheory Filter
open scoped Topology ENNReal
noncomputable section

/-- The finite convex generator's perspective on its positive domain. -/
theorem audit_convex_perspective (f : ℝ → ℝ) (hf : IsGenerator f) :
    ConvexOn ℝ (Ioi 0) (perspective f) := by
  refine ⟨convex_Ioi _, ?_⟩
  intro x hx y hy a b ha hb hab
  have hx' : 0 < x := mem_Ioi.mp hx
  have hy' : 0 < y := mem_Ioi.mp hy
  let z := a*x+b*y
  have hz : 0 < z := by
    dsimp [z]
    rcases eq_or_lt_of_le ha with rfl | hap
    · have : b = 1 := by linarith
      simpa [this] using hy'
    · positivity
  have hCoeff : a*x/z+b*y/z=1 := by
    rw [← add_div]
    exact div_self hz.ne'
  have hPoint : (a*x/z)*(1/x)+(b*y/z)*(1/y)=1/z := by
    field_simp
    nlinarith
  have h := hf.1.2 (show 1/x ∈ Ici (0:ℝ) by exact one_div_nonneg.mpr hx'.le)
    (show 1/y ∈ Ici (0:ℝ) by exact one_div_nonneg.mpr hy'.le)
    (show 0 ≤ a*x/z by positivity) (show 0 ≤ b*y/z by positivity) hCoeff
  simp only [smul_eq_mul, hPoint] at h
  simp only [smul_eq_mul]
  change z*f (1/z) ≤ a*(x*f (1/x))+b*(y*f (1/y))
  calc
    z*f (1/z) ≤ z*(a*x/z*f (1/x)+b*y/z*f (1/y)) := mul_le_mul_of_nonneg_left h hz.le
    _ = _ := by field_simp

lemma audit_perspective_affine_lower {f : ℝ → ℝ} {k u : ℝ}
    (hk : ∀ r : ℝ, 0 < r → k*(r-1)≤f r) (hu : 0<u) :
    k*(1-u) ≤ perspective f u := by
  have h := mul_le_mul_of_nonneg_left (hk (1/u) (one_div_pos.mpr hu)) hu.le
  unfold perspective
  refine (le_of_eq ?_).trans h
  field_simp

variable {X : Type*} [MeasurableSpace X]

theorem admissible_mix_and_moment (μ : Measure X) [IsProbabilityMeasure μ]
    {f : ℝ → ℝ} {φ s t : X → ℝ}
    (hf : IsGenerator f)
    (hk : ∃ k : ℝ, ∀ r : ℝ, 0 < r → k*(r-1)≤f r)
    (hs : Admissible μ f φ s) (ht : Admissible μ f φ t)
    {a b : ℝ} (ha : 0 ≤ a) (hb : 0 ≤ b) (hab : a+b=1) :
    let w := fun x => a*s x+b*t x
    Admissible μ f φ w ∧
      mass μ w = a*mass μ s+b*mass μ t ∧
      moment μ f w ≤ a*moment μ f s+b*moment μ f t ∧
      reward μ φ w = a*reward μ φ s+b*reward μ φ t := by
  obtain ⟨k,hk⟩ := hk
  let w := fun x => a*s x+b*t x
  let U := fun x => a*perspective f (s x)+b*perspective f (t x)
  let L := fun x => k*(1-w x)
  have hwI : Integrable w μ := (hs.2.1.const_mul a).add (ht.2.1.const_mul b)
  have hUI : Integrable U μ := (hs.2.2.1.const_mul a).add (ht.2.2.1.const_mul b)
  have hLI : Integrable L μ := ((integrable_const (1:ℝ)).sub hwI).const_mul k
  have hwpos : ∀ᵐ x ∂μ, 0 < w x := by
    filter_upwards [hs.1, ht.1] with x hsx htx
    change 0 < s x at hsx
    change 0 < t x at htx
    dsimp [w]
    rcases eq_or_lt_of_le ha with rfl | hap
    · have : b = 1 := by linarith
      simpa [this] using htx
    · positivity
  have hg := audit_convex_perspective f hf
  have hLU : ∀ᵐ x ∂μ, L x ≤ perspective f (w x) ∧ perspective f (w x) ≤ U x := by
    filter_upwards [hs.1, ht.1, hwpos] with x hsx htx hwx
    change 0 < s x at hsx
    change 0 < t x at htx
    have h := hg.2 (mem_Ioi.mpr hsx) (mem_Ioi.mpr htx) ha hb hab
    simp only [smul_eq_mul] at h
    exact ⟨audit_perspective_affine_lower hk hwx,h⟩
  have hgM : AEStronglyMeasurable (fun x => perspective f (w x)) μ := by
    classical
    let ext : ℝ → ℝ := (Ioi 0 : Set ℝ).piecewise (perspective f) (fun _ => 0)
    have hExt : Measurable ext :=
      (hg.continuousOn isOpen_Ioi).measurable_piecewise continuousOn_const measurableSet_Ioi
    refine (hExt.comp_aemeasurable hwI.aemeasurable).aestronglyMeasurable.congr ?_
    filter_upwards [hwpos] with x hx
    change (Ioi (0:ℝ)).piecewise (perspective f) (fun _ => 0) (w x) = _
    exact Set.piecewise_eq_of_mem _ _ _ (mem_Ioi.mpr hx)
  have hgI : Integrable (fun x => perspective f (w x)) μ := by
    refine (hLI.abs.add hUI.abs).mono' hgM ?_
    filter_upwards [hLU] with x h
    rw [Real.norm_eq_abs]
    change |perspective f (w x)| ≤ |L x| + |U x|
    rcases le_total 0 (perspective f (w x)) with hn | hn
    · rw [abs_of_nonneg hn]
      linarith [h.2, le_abs_self (U x), abs_nonneg (L x)]
    · rw [abs_of_nonpos hn]
      linarith [h.1, neg_le_abs (L x), abs_nonneg (U x)]
  have hwR : (fun x => w x*φ x) = fun x => a*(s x*φ x)+b*(t x*φ x) := by
    funext x
    dsimp [w]
    ring
  have hwRF : Integrable (fun x => w x*φ x) μ := by
    rw [hwR]
    exact (hs.2.2.2.const_mul a).add (ht.2.2.2.const_mul b)
  refine ⟨⟨hwpos,hwI,hgI,hwRF⟩, ?_, ?_, ?_⟩
  · unfold mass
    change (∫ x, a*s x+b*t x ∂μ) = _
    rw [integral_add (hs.2.1.const_mul a) (ht.2.1.const_mul b), integral_const_mul,
      integral_const_mul]
  · calc
      moment μ f w ≤ ∫ x, U x ∂μ := integral_mono_ae hgI hUI (hLU.mono fun _ h => h.2)
      _ = _ := by
        unfold U moment
        rw [integral_add (hs.2.2.1.const_mul a) (ht.2.2.1.const_mul b), integral_const_mul,
          integral_const_mul]
  · unfold reward
    rw [hwR, integral_add (hs.2.2.2.const_mul a) (ht.2.2.2.const_mul b), integral_const_mul,
      integral_const_mul]

end
end ITBoundArxivV3Terms.ConvexDualV3

namespace ITBoundArxivV3Terms.ConvexDualV3
open Set

theorem supporting_plane_of_open_lower_box
    (C : Set ((ℝ × ℝ) × ℝ)) (hC : Convex ℝ C) (m₀ b₀ v₀ z₀ r : ℝ) (hr : 0 < r)
    (hboundary : ((m₀, b₀), v₀) ∉ interior C)
    (hbox : ∀ m b z, |m - m₀| < r → |b - b₀| < r → z < z₀ → ((m, b), z) ∈ C) :
    ∃ a c : ℝ, ∀ m b z, ((m, b), z) ∈ C →
      z ≤ v₀ + a * (m - m₀) + c * (b - b₀) := by
  have hne : (interior C).Nonempty := by
    let S := (Ioo (m₀ - r) (m₀ + r) ×ˢ Ioo (b₀ - r) (b₀ + r)) ×ˢ Iio z₀
    have ho : IsOpen S := (isOpen_Ioo.prod isOpen_Ioo).prod isOpen_Iio
    have hSC : S ⊆ C := by
      rintro ⟨⟨m,b⟩,z⟩ ⟨⟨hm, hb⟩, hz⟩
      exact hbox m b z (abs_lt.mpr ⟨by linarith [hm.1], by linarith [hm.2]⟩)
        (abs_lt.mpr ⟨by linarith [hb.1], by linarith [hb.2]⟩) hz
    refine ⟨((m₀, b₀), z₀ - 1), (interior_maximal hSC ho) ?_⟩
    change (m₀ ∈ Ioo (m₀-r) (m₀+r) ∧ b₀ ∈ Ioo (b₀-r) (b₀+r)) ∧ z₀-1 < z₀
    exact ⟨⟨⟨by linarith, by linarith⟩, ⟨by linarith, by linarith⟩⟩, by linarith⟩
  obtain ⟨F, hF, hsep⟩ := geometric_hahn_banach_of_nonempty_interior_point hC hboundary hne
  let a := F ((1,0),0)
  let b := F ((0,1),0)
  let c := F ((0,0),1)
  have hFval (x y z : ℝ) : F ((x,y),z) = x*a + y*b + z*c := by
    have hs : ((x,y),z) = x • (((1,0),0) : (ℝ × ℝ) × ℝ) +
        y • (((0,1),0) : (ℝ × ℝ) × ℝ) + z • (((0,0),1) : (ℝ × ℝ) × ℝ) := by
      simp
    rw [hs, map_add, map_add, map_smul, map_smul, map_smul]
    rfl
  have hsep' (m v z : ℝ) (hm : ((m,v),z) ∈ C) :
      m*a + v*b + z*c ≤ m₀*a + b₀*b + v₀*c := by
    have h := hsep _ hm
    rwa [hFval, hFval] at h
  have hc : 0 < c := by
    by_contra! hc
    rcases hc.eq_or_lt with hc0 | hcneg
    · have hc' : c = 0 := hc0
      have a_le : a ≤ 0 := by
        have hx : |m₀ + r/2 - m₀| < r := by
          rw [show m₀ + r/2 - m₀ = r/2 by ring, abs_of_pos (by linarith)]
          linarith
        have h := hsep' _ _ _ (hbox (m₀+r/2) b₀ (z₀-1) hx (by simpa) (by linarith))
        have hh : a * (r/2) ≤ 0 := by rw [hc'] at h; linarith
        exact nonpos_of_mul_nonpos_left hh (by linarith)
      have a_ge : 0 ≤ a := by
        have hx : |m₀ - r/2 - m₀| < r := by
          rw [show m₀ - r/2 - m₀ = -(r/2) by ring, abs_neg, abs_of_pos (by linarith)]
          linarith
        have h := hsep' _ _ _ (hbox (m₀-r/2) b₀ (z₀-1) hx (by simpa) (by linarith))
        have hh : 0 ≤ a * (r/2) := by rw [hc'] at h; linarith
        exact nonneg_of_mul_nonneg_left hh (by linarith)
      have b_le : b ≤ 0 := by
        have hx : |b₀ + r/2 - b₀| < r := by
          rw [show b₀ + r/2 - b₀ = r/2 by ring, abs_of_pos (by linarith)]
          linarith
        have h := hsep' _ _ _ (hbox m₀ (b₀+r/2) (z₀-1) (by simpa) hx (by linarith))
        have hh : b * (r/2) ≤ 0 := by rw [hc'] at h; linarith
        exact nonpos_of_mul_nonpos_left hh (by linarith)
      have b_ge : 0 ≤ b := by
        have hx : |b₀ - r/2 - b₀| < r := by
          rw [show b₀ - r/2 - b₀ = -(r/2) by ring, abs_neg, abs_of_pos (by linarith)]
          linarith
        have h := hsep' _ _ _ (hbox m₀ (b₀-r/2) (z₀-1) (by simpa) hx (by linarith))
        have hh : 0 ≤ b * (r/2) := by rw [hc'] at h; linarith
        exact nonneg_of_mul_nonneg_left hh (by linarith)
      apply hF
      apply DFunLike.ext
      rintro ⟨⟨x,y⟩,z⟩
      simp [hFval, le_antisymm a_le a_ge, le_antisymm b_le b_ge, hc']
    · let z := min v₀ z₀ - 1
      have hz0 : z < z₀ := by dsimp [z]; linarith [min_le_right v₀ z₀]
      have hzv : z < v₀ := by dsimp [z]; linarith [min_le_left v₀ z₀]
      have hh := hsep' m₀ b₀ z (hbox _ _ _ (by simpa) (by simpa) hz0)
      linarith [mul_lt_mul_of_neg_right hzv hcneg]
  refine ⟨-a/c, -b/c, fun m v z hm ↦ ?_⟩
  have hh := hsep' m v z hm
  have hp : z - v₀ ≤ ((-a)*(m-m₀) + (-b)*(v-b₀))/c := (le_div_iff₀ hc).mpr (by linarith)
  rw [add_div, mul_div_right_comm (-a), mul_div_right_comm (-b)] at hp
  linarith

end ITBoundArxivV3Terms.ConvexDualV3


namespace ITBoundArxivV3Terms.ConvexDualV3
open Set Filter MeasureTheory
open scoped Topology ENNReal
noncomputable section

variable {X : Type*} [MeasurableSpace X]

private theorem audit_supporting_slope_at_one (f : ℝ → ℝ) (hf : IsGenerator f) :
    ∃ b : ℝ, ∀ r : ℝ, 0 < r → b * (r - 1) ≤ f r := by
  let b := derivWithin f (Iio 1) 1
  refine ⟨b, fun r hr ↦ ?_⟩
  have h1 : (1 : ℝ) ∈ interior (Ici (0 : ℝ)) := by
    rw [interior_Ici]
    exact Set.mem_Ioi.mpr zero_lt_one
  rcases lt_trichotomy r 1 with hlt | rfl | hgt
  · have hs := hf.1.slope_le_leftDeriv_of_mem_interior (mem_Ici.mpr hr.le) h1 hlt
    rw [slope_def_field, hf.2] at hs
    change (0 - f r) / (1 - r) ≤ b at hs
    have hc := (div_le_iff₀ (sub_pos.mpr hlt)).mp hs
    nlinarith
  · simp [hf.2]
  · have hs := (hf.1.leftDeriv_le_rightDeriv_of_mem_interior h1).trans
      (hf.1.rightDeriv_le_slope_of_mem_interior h1 (mem_Ici.mpr hr.le) hgt)
    rw [slope_def_field, hf.2] at hs
    change b ≤ (f r - 0) / (r - 1) at hs
    have hc := (le_div_iff₀ (sub_pos.mpr hgt)).mp hs
    linarith

/-- Downward closure in reward and upward closure in divergence budget of the
    triples attained by admissible likelihood ratios. -/
private def perturbationHypograph (μ : Measure X) (f : ℝ → ℝ)
    (φ : X → ℝ) : Set ((ℝ × ℝ) × ℝ) :=
  {p | ∃ s : X → ℝ, Admissible μ f φ s ∧ mass μ s = p.1.1 ∧
    moment μ f s ≤ p.1.2 ∧ p.2 ≤ reward μ φ s}

private theorem perturbationHypograph_convex (μ : Measure X) [IsProbabilityMeasure μ]
    (f : ℝ → ℝ) (φ : X → ℝ) (hf : IsGenerator f) :
    Convex ℝ (perturbationHypograph μ f φ) := by
  intro p hp q hq a b ha hb hab
  obtain ⟨s, hs, hms, hbs, hrs⟩ := hp
  obtain ⟨t, ht, hmt, hbt, hrt⟩ := hq
  obtain ⟨hw, hmm, hbm, hrm⟩ :=
    admissible_mix_and_moment μ hf (audit_supporting_slope_at_one f hf) hs ht ha hb hab
  refine ⟨fun x => a*s x+b*t x, hw, ?_, ?_, ?_⟩
  · simpa only [Prod.fst_add, Prod.smul_fst, smul_eq_mul, hms, hmt] using hmm
  · exact hbm.trans (add_le_add (mul_le_mul_of_nonneg_left hbs ha)
      (mul_le_mul_of_nonneg_left hbt hb))
  · rw [hrm]
    exact add_le_add (mul_le_mul_of_nonneg_left hrs ha) (mul_le_mul_of_nonneg_left hrt hb)

private theorem abs_reward_le_mul_mass (μ : Measure X) {f : ℝ → ℝ} {φ s : X → ℝ}
    (hs : Admissible μ f φ s) {C : ℝ} (hφ : ∀ᵐ x ∂μ, |φ x| ≤ C) :
    |reward μ φ s| ≤ C * mass μ s := by
  calc
    |reward μ φ s| ≤ ∫ x, |s x*φ x| ∂μ := by
      simpa only [Real.norm_eq_abs, reward] using norm_integral_le_integral_norm (μ := μ)
        (f := fun x => s x*φ x)
    _ ≤ ∫ x, C*s x ∂μ := by
      refine integral_mono_ae hs.2.2.2.abs (hs.2.1.const_mul C) ?_
      filter_upwards [hs.1,hφ] with x hsx hφx
      change 0 < s x at hsx
      rw [abs_mul, abs_of_nonneg hsx.le, mul_comm C]
      exact mul_le_mul_of_nonneg_left hφx hsx.le
    _ = C * mass μ s := by rw [mass, integral_const_mul]

private theorem admissible_const_positive (μ : Measure X) [IsProbabilityMeasure μ]
    (f : ℝ → ℝ) {φ : X → ℝ} (hφ : Integrable φ μ) {m : ℝ} (hm : 0 < m) :
    Admissible μ f φ (fun _ => m) := by
  exact ⟨Eventually.of_forall (fun _ => hm), integrable_const m,
    integrable_const (perspective f m), hφ.const_mul m⟩

private theorem hypograph_slater_box (μ : Measure X) [IsProbabilityMeasure μ]
    (f : ℝ → ℝ) {φ : X → ℝ} {η C : ℝ}
    (hf : IsGenerator f) (hη : 0 < η) (hφi : Integrable φ μ)
    (hC : 0 ≤ C) (hφ : ∀ᵐ x ∂μ, |φ x| ≤ C) :
    ∃ z₀ r : ℝ, 0 < r ∧ ∀ m b z, |m - 1| < r → |b - η| < r → z < z₀ →
      ((m,b),z) ∈ perturbationHypograph μ f φ := by
  have hp : (1:ℝ) ∈ Ioi (0:ℝ) := by norm_num
  have hcont : ContinuousAt (perspective f) 1 :=
    ((audit_convex_perspective f hf).continuousOn isOpen_Ioi 1 hp).continuousAt
      (Ioi_mem_nhds zero_lt_one)
  have hg : perspective f 1 < η/2 := by
    simp [perspective,hf.2]
    linarith
  have hn : {m : ℝ | perspective f m < η/2} ∈ 𝓝 1 :=
    hcont (Iio_mem_nhds hg)
  obtain ⟨δ,hδ,hδ'⟩ := Metric.mem_nhds_iff.mp hn
  let r : ℝ := min δ (min (1/2) (η/2))
  have hr : 0 < r := by
    exact lt_min hδ (lt_min (by norm_num) (by positivity))
  refine ⟨-2*C,r,hr,fun m b z hm hb hz => ?_⟩
  have hrδ : r ≤ δ := min_le_left _ _
  have hrm : r ≤ 1/2 := (min_le_right _ _).trans (min_le_left _ _)
  have hrb : r ≤ η/2 := (min_le_right _ _).trans (min_le_right _ _)
  have hm0 : 0 < m := by linarith [(abs_lt.mp hm).1]
  have hm2 : m ≤ 2 := by linarith [(abs_lt.mp hm).2]
  have hbL : η/2 ≤ b := by linarith [(abs_lt.mp hb).1]
  have hgm : perspective f m < η/2 := hδ' (by
    simpa [Metric.mem_ball, Real.dist_eq] using hm.trans_le hrδ)
  have hadm := admissible_const_positive μ f hφi hm0
  have hrw := (abs_le.mp (abs_reward_le_mul_mass μ hadm hφ)).1
  have hmass : mass μ (fun _ => m) = m := by simp [mass]
  refine ⟨fun _ => m, hadm, hmass, ?_, ?_⟩
  · have hmom : moment μ f (fun _ => m) = perspective f m := by simp [moment]
    rw [hmom]
    exact hgm.le.trans hbL
  · rw [hmass] at hrw
    linarith [mul_le_mul_of_nonneg_left hm2 hC]

private def primalHeights (μ : Measure X) (f : ℝ → ℝ) (φ : X → ℝ) (η : ℝ) : Set ℝ :=
  {z | ((1, η), z) ∈ perturbationHypograph μ f φ}

private theorem primalHeights_nonempty (μ : Measure X) [IsProbabilityMeasure μ]
    (f : ℝ → ℝ) (φ : X → ℝ) (η : ℝ) (hf : IsGenerator f)
    (hφ : Integrable φ μ) (hη : 0 < η) :
    (primalHeights μ f φ η).Nonempty := by
  obtain ⟨s,hs,hm,hb⟩ := hasSlaterPoint_const_one μ f φ hf.2 hφ hη
  exact ⟨reward μ φ s, s, hs, hm, hb.le, le_rfl⟩

private theorem primalHeights_bddAbove (μ : Measure X) (f : ℝ → ℝ) (φ : X → ℝ) (η : ℝ)
    {C : ℝ} (hφ : ∀ᵐ x ∂μ, |φ x| ≤ C) :
    BddAbove (primalHeights μ f φ η) := by
  refine ⟨C, ?_⟩
  rintro z ⟨s,hs,hm,_hb,hz⟩
  have h := (abs_le.mp (abs_reward_le_mul_mass μ hs hφ)).2
  rw [hm, mul_one] at h
  exact hz.trans h

private theorem primalValue_eq_coe_heightSup (μ : Measure X) (f : ℝ → ℝ)
    (φ : X → ℝ) (η : ℝ) (hN : (primalHeights μ f φ η).Nonempty)
    (hB : BddAbove (primalHeights μ f φ η)) :
    primalValue μ f φ η = ((sSup (primalHeights μ f φ η) : ℝ) : EReal) := by
  apply le_antisymm
  · refine iSup_le (fun s => EReal.coe_le_coe (le_csSup hB ?_))
    exact ⟨s.val,s.property.1,s.property.2.1,s.property.2.2,le_rfl⟩
  · by_contra! h
    obtain ⟨r,hr,hr'⟩ := EReal.exists_between_coe_real h
    have hrbound : ∀ z ∈ primalHeights μ f φ η, z ≤ r := by
      rintro z ⟨s,hs,hm,hb,hz⟩
      exact EReal.coe_le_coe_iff.mp ((EReal.coe_le_coe hz).trans
        ((le_iSup (fun s : {s : X → ℝ // PrimalFeasible μ f φ η s} =>
            (reward μ φ s.val : EReal)) ⟨s,hs,hm,hb⟩).trans hr.le))
    exact (not_lt_of_ge (EReal.coe_le_coe (csSup_le hN hrbound))) hr'

private theorem heightSup_not_in_interior (μ : Measure X) (f : ℝ → ℝ) (φ : X → ℝ) (η : ℝ)
    (hB : BddAbove (primalHeights μ f φ η)) :
    ((1,η), sSup (primalHeights μ f φ η)) ∉ interior (perturbationHypograph μ f φ) := by
  intro hi
  let v := sSup (primalHeights μ f φ η)
  have hN : interior (perturbationHypograph μ f φ) ∈ 𝓝 ((1,η),v) :=
    isOpen_interior.mem_nhds hi
  obtain ⟨δ,hδ,hδ'⟩ := Metric.mem_nhds_iff.mp hN
  have hball : ((1,η),v+δ/2) ∈ Metric.ball ((1,η),v) δ := by
    have hp : |δ|/2 < δ := by rw [abs_of_pos hδ]; linarith
    simpa [Metric.mem_ball, Prod.dist_eq, max_lt_iff, hδ] using hp
  have hH : v+δ/2 ∈ primalHeights μ f φ η := by
    change ((1,η),v+δ/2) ∈ perturbationHypograph μ f φ
    exact interior_subset (hδ' hball)
  have hl := le_csSup hB hH
  change v+δ/2 ≤ v at hl
  linarith

/-- The concrete Lagrange strong duality result used in ITBound, Thm. 3.
    The positive-conjugate interchange and zero-multiplier closure are
    independent steps from this Lagrange equation. -/
theorem lagrange_strong_duality (μ : Measure X) [IsProbabilityMeasure μ] (f : ℝ → ℝ)
    (φ : X → ℝ) (η : ℝ) (hf : IsGenerator f) (hη : 0 < η)
    (hφm : Measurable φ) (hφbound : ∃ C : ℝ, 0 ≤ C ∧ ∀ᵐ x ∂μ, |φ x| ≤ C) :
    HasLagrangeStrongDuality μ f φ η := by
  obtain ⟨C,hC,hφ⟩ := hφbound
  have hφi : Integrable φ μ :=
    (integrable_const C).mono' hφm.aestronglyMeasurable
      (by simpa only [Real.norm_eq_abs] using hφ)
  let H := primalHeights μ f φ η
  let v := sSup H
  have hN : H.Nonempty := primalHeights_nonempty μ f φ η hf hφi hη
  have hB : BddAbove H := primalHeights_bddAbove μ f φ η hφ
  have hv : primalValue μ f φ η = (v : EReal) :=
    primalValue_eq_coe_heightSup μ f φ η hN hB
  obtain ⟨z₀,r,hr,hbox⟩ := hypograph_slater_box μ f hf hη hφi hC hφ
  obtain ⟨u,lam,hplane⟩ := supporting_plane_of_open_lower_box (perturbationHypograph μ f φ)
    (perturbationHypograph_convex μ f φ hf) 1 η v z₀ r hr
    (heightSup_not_in_interior μ f φ η hB) hbox
  have hlam : 0 ≤ lam := by
    by_contra! hlam
    obtain ⟨z,hz⟩ := hN
    have hzv : z ≤ v := le_csSup hB hz
    obtain ⟨s,hs,hm,hb,hrs⟩ := hz
    let step := (v-z+1)/(-lam)
    have hstep : 0 < step := by dsimp [step]; apply div_pos <;> linarith
    have htriple : ((1, η+step),z) ∈ perturbationHypograph μ f φ :=
      ⟨s,hs,hm,hb.trans (by linarith),hrs⟩
    have hh := hplane _ _ _ htriple
    have hcancel : lam*step = -(v-z+1) := by
      dsimp [step]
      field_simp [ne_of_lt hlam]
    rw [sub_self, mul_zero, add_zero, show η+step-η=step by ring, hcancel] at hh
    linarith
  have hLag : lagrangianEnvelope μ f φ η lam u ≤ (v : EReal) := by
    refine iSup_le fun s => EReal.coe_le_coe ?_
    have htriple : ((mass μ s.val, moment μ f s.val), reward μ φ s.val)
        ∈ perturbationHypograph μ f φ :=
      ⟨s.val,s.property,rfl,le_rfl,le_rfl⟩
    have hh := hplane _ _ _ htriple
    unfold lagrangian
    linarith
  unfold HasLagrangeStrongDuality
  refine le_antisymm (weakDuality μ f φ η) ?_
  rw [hv]
  exact (iInf_le (fun lam : {r : ℝ // 0 ≤ r} => ⨅ u : ℝ,
       lagrangianEnvelope μ f φ η lam.val u) ⟨lam,hlam⟩).trans
    ((iInf_le (lagrangianEnvelope μ f φ η lam) u).trans hLag)

end
end ITBoundArxivV3Terms.ConvexDualV3
#print axioms ITBoundArxivV3Terms.ConvexDualV3.lagrange_strong_duality

namespace ITBoundArxivV3Terms.ConvexDualV3

open MeasureTheory Set
open scoped ENNReal
noncomputable section

theorem bounds_primal_univ_eq_primalValue {Y : Type*} [MeasurableSpace Y]
    (P : Measure Y) (f : ℝ → ℝ) (φ : Y → ℝ) (η : ℝ) :
    BoundsV3.primal Set.univ P f η φ = primalValue P f φ η := by
  apply le_antisymm
  · apply sSup_le
    rintro r ⟨s, ⟨_, hpos, hI, hmass, _, hg, hmoment⟩, hreward, rfl⟩
    have hs : PrimalFeasible P f φ η s :=
      ⟨⟨hpos, hI, hg, hreward⟩, hmass, hmoment⟩
    exact le_iSup (fun t : {t : Y → ℝ // PrimalFeasible P f φ η t} =>
      (reward P φ t.val : EReal)) ⟨s, hs⟩
  · apply iSup_le
    rintro ⟨s, ⟨⟨hpos, hI, hg, hreward⟩, hmass, hmoment⟩⟩
    let t := hI.aemeasurable.mk s
    have ht : Measurable t := hI.aemeasurable.measurable_mk
    have hst : s =ᵐ[P] t := hI.aemeasurable.ae_eq_mk
    have htg : (fun y => perspective f (s y)) =ᵐ[P]
        (fun y => BoundsV3.perspective f (t y)) := by
      filter_upwards [hst] with y hy
      simp only [perspective, BoundsV3.perspective, hy]
    have htr : (fun y => s y * φ y) =ᵐ[P] fun y => t y * φ y := by
      filter_upwards [hst] with y hy
      rw [hy]
    refine le_sSup ⟨t, ⟨ht, ?_, hI.congr hst, ?_, Set.mem_univ _, hg.congr htg, ?_⟩,
      hreward.congr htr, ?_⟩
    · filter_upwards [hst, hpos] with y hy hpy
      rwa [← hy]
    · exact (integral_congr_ae hst).symm.trans hmass
    · exact (integral_congr_ae htg).symm.trans_le hmoment
    · exact congrArg (fun z : ℝ => (z : EReal)) (integral_congr_ae htr)

end
end ITBoundArxivV3Terms.ConvexDualV3

#print axioms ITBoundArxivV3Terms.ConvexDualV3.bounds_primal_univ_eq_primalValue


namespace ITBoundArxivV3Terms.BoundsV3
open MeasureTheory
open scoped ENNReal

theorem essentiallyBoundedTarget_integrable_ac {Y : Type*} [MeasurableSpace Y]
    {P Q : Measure Y} [IsFiniteMeasure Q] {φ : Y → ℝ}
    (hφ : Measurable φ) (hb : EssentiallyBoundedTarget P φ) (hQP : Q ≪ P) :
    Integrable φ Q := by
  obtain ⟨M, _, hM⟩ := hb
  refine (integrable_const M).mono' hφ.aestronglyMeasurable ?_
  filter_upwards [hQP.ae_le hM] with y hy
  rwa [Real.norm_eq_abs]

theorem density_mul_integrable_of_essentiallyBoundedTarget {Y : Type*} [MeasurableSpace Y]
    {P : Measure Y} {φ s : Y → ℝ}
    (hφ : Measurable φ) (hb : EssentiallyBoundedTarget P φ) (hs : Integrable s P) :
    Integrable (fun y => s y * φ y) P := by
  obtain ⟨M, _, hM⟩ := hb
  exact hs.mul_bdd hφ.aestronglyMeasurable (by simpa only [Real.norm_eq_abs] using hM)

end ITBoundArxivV3Terms.BoundsV3

#print axioms ITBoundArxivV3Terms.BoundsV3.essentiallyBoundedTarget_integrable_ac
#print axioms ITBoundArxivV3Terms.BoundsV3.density_mul_integrable_of_essentiallyBoundedTarget

namespace ITBoundArxivV3Terms.ConvexDualV3
open MeasureTheory Set
open scoped ENNReal
noncomputable section

theorem integrable_of_extendedExpectation_le {Y : Type*} [MeasurableSpace Y]
    (P : Measure Y) (h : Y → ℝ) (hM : AEMeasurable h P)
    (hneg : (∫⁻ y, ENNReal.ofReal (-h y) ∂P) < ⊤) {η : ℝ}
    (hη : extendedExpectation P (fun y => (h y : EReal)) ≤ (η : EReal)) :
    Integrable h P := by
  have hpos : (∫⁻ y, ENNReal.ofReal (h y) ∂P) < ⊤ := by
    by_contra! hn
    have htop : (∫⁻ y, ENNReal.ofReal (h y) ∂P) = ⊤ := top_unique hn
    have hneg' : ((∫⁻ y, ENNReal.ofReal (-h y) ∂P) : EReal) ≠ ⊤ := by
      apply ne_of_lt
      rw [← EReal.coe_ennreal_top, EReal.coe_ennreal_lt_coe_ennreal_iff]
      exact hneg
    simp only [extendedExpectation, EReal.real_coe_toENNReal, ← EReal.coe_neg,
      htop, EReal.coe_ennreal_top, EReal.top_sub hneg'] at hη
    exact (EReal.coe_lt_top η).not_ge hη
  refine ⟨hM.aestronglyMeasurable, (hasFiniteIntegral_iff_norm h).2 ?_⟩
  have hsplit (y : Y) : ENNReal.ofReal ‖h y‖ =
      ENNReal.ofReal (h y) + ENNReal.ofReal (-h y) := by
    rw [Real.norm_eq_abs]
    by_cases hy : 0 ≤ h y
    · rw [abs_of_nonneg hy, ENNReal.ofReal_eq_zero.mpr (neg_nonpos.mpr hy), add_zero]
    · have hy' := le_of_not_ge hy
      rw [abs_of_nonpos hy', ENNReal.ofReal_eq_zero.mpr hy', zero_add]
  simp_rw [hsplit]
  rw [lintegral_add_left' hM.ennreal_ofReal]
  exact ENNReal.add_lt_top.mpr ⟨hpos, hneg⟩

theorem finite_generator_comp_ae_measurable {Y : Type*} [MeasurableSpace Y]
    (P : Measure Y) (f : ℝ → ℝ) (hf : IsGenerator f) (r : Y → ℝ)
    (hr : AEMeasurable r P) (hpos : ∀ᵐ y ∂P, 0 < r y) :
    AEMeasurable (fun y => f (r y)) P := by
  classical
  have hc := hf.1.continuousOn_interior
  rw [interior_Ici] at hc
  let g := (Ioi (0 : ℝ)).piecewise f (fun _ => f 0)
  have hg : Measurable g :=
    hc.measurable_piecewise continuousOn_const measurableSet_Ioi
  apply (hg.comp_aemeasurable hr).congr
  filter_upwards [hpos] with y hy
  change (Ioi (0 : ℝ)).piecewise f (fun _ => f 0) (r y) = _
  exact Set.piecewise_eq_of_mem _ _ _ (mem_Ioi.mpr hy)

theorem finite_generator_divergence_integrable_of_radius {Y : Type*} [MeasurableSpace Y]
    (Q : Measure Y) [IsFiniteMeasure Q] (f : ℝ → ℝ) (hf : IsGenerator f)
    (r : Y → ℝ) (hr : Integrable r Q) (hpos : ∀ᵐ y ∂Q, 0 < r y)
    (b : ℝ) (hb : ∀ x : ℝ, 0 < x → b * (x - 1) ≤ f x) {η : ℝ}
    (hη : extendedExpectation Q (fun y => (f (r y) : EReal)) ≤ (η : EReal)) :
    Integrable (fun y => f (r y)) Q := by
  apply integrable_of_extendedExpectation_le Q _ (finite_generator_comp_ae_measurable Q f hf r
    hr.aemeasurable hpos) _ hη
  have hI : Integrable (fun y => |b * (r y - 1)|) Q :=
    ((hr.sub (integrable_const (1 : ℝ))).const_mul b).abs
  apply lt_of_le_of_lt _ hI.lintegral_lt_top
  apply lintegral_mono_ae
  filter_upwards [hpos] with y hy
  exact ENNReal.ofReal_le_ofReal ((neg_le_neg (hb _ hy)).trans (neg_le_abs _))

end
end ITBoundArxivV3Terms.ConvexDualV3

#print axioms ITBoundArxivV3Terms.ConvexDualV3.finite_generator_divergence_integrable_of_radius


namespace ITBoundArxivV3Terms.ConvexDualV3
open MeasureTheory Set
open scoped ENNReal
noncomputable section

theorem extendedExpectation_coe_eq_integral {Y : Type*} [MeasurableSpace Y]
    (P : Measure Y) (h : Y → ℝ) (hh : Integrable h P) :
    extendedExpectation P (fun y => (h y : EReal)) = ((∫ y, h y ∂P : ℝ) : EReal) := by
  have hn : (∫⁻ y, ENNReal.ofReal (-h y) ∂P) < ⊤ := hh.neg.lintegral_lt_top
  simp only [extendedExpectation, ← EReal.coe_neg, EReal.real_coe_toENNReal]
  rw [integral_eq_lintegral_pos_part_sub_lintegral_neg_part hh, EReal.coe_sub,
    EReal.coe_ennreal_toReal hh.lintegral_lt_top.ne, EReal.coe_ennreal_toReal hn.ne]

theorem paper_ambiguity_eq_corrected {Y : Type*} [MeasurableSpace Y]
    (P : Measure Y) [IsProbabilityMeasure P] (f : ℝ → ℝ) (hf : IsGenerator f)
    (η : ℝ) (b : ℝ) (hb : ∀ x : ℝ, 0 < x → b * (x - 1) ≤ f x) :
    {Q : Measure Y | IsProbabilityMeasure Q ∧ P ≪ Q ∧ Q ≪ P ∧
      extendedExpectation Q (fun y => (f (BoundsV3.density Q P y) : EReal)) ≤ (η : EReal)}
    = BoundsV3.correctedAmbiguity Set.univ P f η := by
  ext Q
  constructor
  · rintro ⟨hQ, hPQ, hQP, hη⟩
    let _ : IsProbabilityMeasure Q := hQ
    have hr : Integrable (BoundsV3.density Q P) Q := Measure.integrable_toReal_rnDeriv
    have hpos : ∀ᵐ y ∂Q, 0 < BoundsV3.density Q P y :=
      DivergenceV3.density_ae_pos P Q ⟨hPQ, hQP⟩
    have hi := finite_generator_divergence_integrable_of_radius Q f hf _ hr hpos b hb hη
    exact ⟨⟨Set.mem_univ _, hQ, hPQ, hi,
      EReal.coe_le_coe_iff.mp ((extendedExpectation_coe_eq_integral Q _ hi).symm.trans_le hη)⟩,
      hQP⟩
  · rintro ⟨⟨_, hQ, hPQ, hi, hη⟩, hQP⟩
    exact ⟨hQ, hPQ, hQP, (extendedExpectation_coe_eq_integral Q _ hi).trans_le
      (EReal.coe_le_coe_iff.mpr hη)⟩

end
end ITBoundArxivV3Terms.ConvexDualV3

#print axioms ITBoundArxivV3Terms.ConvexDualV3.paper_ambiguity_eq_corrected

namespace ITBoundArxivV3Terms.ProofAudit
open MeasureTheory Filter ConvexDualV3
open scoped ENNReal

theorem zero_multiplier_value_eq_essSup
    {Y : Type*} [MeasurableSpace Y] (P : Measure Y) [IsProbabilityMeasure P]
    (f : ℝ → ℝ) (φ : Y → ℝ) (η C : ℝ)
    (hφm : Measurable φ) (hφ : Integrable φ P)
    (hb : ∀ᵐ y ∂P, |φ y| ≤ C) :
    (⨅ u : ℝ, lagrangianEnvelope P f φ η 0 u) =
      essSup (fun y ↦ (φ y : EReal)) P := by
  let M := essSup (fun y ↦ (φ y : EReal)) P
  have hup : M ≤ (C : EReal) :=
    essSup_le_of_ae_le _ (hb.mono fun _ h ↦ EReal.coe_le_coe (abs_le.mp h).2)
  have hlo : ((-C : ℝ) : EReal) ≤ M := by
    have Cst : essSup (fun _ : Y ↦ ((-C : ℝ) : EReal)) P = ((-C : ℝ) : EReal) :=
      essSup_const' _
    rw [← Cst]
    exact essSup_mono_ae (hb.mono fun _ h ↦ EReal.coe_le_coe (abs_le.mp h).1)
  have hM : (M.toReal : EReal) = M :=
    EReal.coe_toReal (ne_of_lt (hup.trans_lt (EReal.coe_lt_top C)))
      (ne_of_gt ((EReal.bot_lt_coe (-C)).trans_le hlo))
  have hMae : ∀ᵐ y ∂P, φ y ≤ M.toReal := by
    have h := ae_le_essSup (f := fun y ↦ (φ y : EReal)) (μ := P)
    filter_upwards [h] with y hy
    apply EReal.coe_le_coe_iff.mp
    rw [hM]
    exact hy
  change (⨅ u : ℝ, lagrangianEnvelope P f φ η 0 u) = M
  apply le_antisymm
  · calc
      _ ≤ lagrangianEnvelope P f φ η 0 M.toReal := iInf_le _ _
      _ = M := (zero_envelope_eq_of_le_ae P f φ η M.toReal hφ hMae).trans hM
  · apply le_iInf
    intro u
    by_cases hu : ∀ᵐ y ∂P, φ y ≤ u
    · rw [zero_envelope_eq_of_le_ae P f φ η u hφ hu]
      exact essSup_le_of_ae_le _ (hu.mono fun _ h ↦ EReal.coe_le_coe h)
    · rw [zero_envelope_eq_top_of_not_le_ae P f φ η u hφm hφ hu]
      exact le_top
end ITBoundArxivV3Terms.ProofAudit

namespace ITBoundArxivV3Terms.ConvexDualV3
theorem conjugate_eq_at_supporting_slope (f : ℝ → ℝ) (hf : IsGenerator f) (b : ℝ)
    (hb : ∀ r : ℝ, 0 < r → b * (r - 1) ≤ f r) : conjugate f (-b) = ((-b : ℝ) : EReal) :=
  le_antisymm (conjugate_le_of_supportingSlope f b (-b) hb le_rfl)
    (le_conjugate_of_normalized f hf.2 (-b))

theorem conjugate_monotone (f : ℝ → ℝ) : Monotone (conjugate f) := by
  intro x y hxy
  apply iSup_mono
  intro s
  rw [← EReal.coe_sub, ← EReal.coe_sub, EReal.coe_le_coe_iff]
  exact sub_le_sub_right (mul_le_mul_of_nonneg_left hxy s.property.le) _
end ITBoundArxivV3Terms.ConvexDualV3
#print axioms ITBoundArxivV3Terms.ProofAudit.zero_multiplier_value_eq_essSup

open MeasureTheory
open scoped ENNReal

namespace ITBoundInterchange

variable {Y : Type*} [MeasurableSpace Y]

noncomputable def prefixMax (H : ℕ → Y → ℝ≥0∞) : ℕ → Y → ℝ≥0∞
  | 0 => H 0
  | n + 1 => fun y => max (prefixMax H n y) (H (n + 1) y)

noncomputable def prefixArg (H : ℕ → Y → ℝ≥0∞) : ℕ → Y → ℕ
  | 0 => fun _ => 0
  | n + 1 => fun y => if prefixMax H n y < H (n + 1) y then n + 1 else prefixArg H n y

omit [MeasurableSpace Y] in
theorem prefix_arg_le (H : ℕ → Y → ℝ≥0∞) (n : ℕ) (y : Y) : prefixArg H n y ≤ n := by
  induction n with
  | zero => exact le_refl _
  | succ n ih =>
    simp only [prefixArg]
    split
    · exact le_refl _
    · exact ih.trans (Nat.le_succ n)

omit [MeasurableSpace Y] in
theorem prefix_arg_achieves (H : ℕ → Y → ℝ≥0∞) (n : ℕ) (y : Y) :
    H (prefixArg H n y) y = prefixMax H n y := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [prefixArg, prefixMax]
    split
    · symm
      apply max_eq_right
      exact le_of_lt (by assumption)
    · rw [ih, max_eq_left (le_of_not_gt (by assumption))]

theorem measurable_prefix_max (H : ℕ → Y → ℝ≥0∞) (hH : ∀ n, Measurable (H n))
    (n : ℕ) : Measurable (prefixMax H n) := by
  induction n with
  | zero => exact hH 0
  | succ n ih => exact ih.max (hH (n+1))

theorem measurable_prefix_arg (H : ℕ → Y → ℝ≥0∞) (hH : ∀ n, Measurable (H n))
    (n : ℕ) : Measurable (prefixArg H n) := by
  induction n with
  | zero => exact measurable_const
  | succ n ih =>
    exact Measurable.ite (measurableSet_lt (measurable_prefix_max H hH n) (hH (n+1)))
      measurable_const ih

theorem lintegral_iSup_prefixArg (P : Measure Y) (H : ℕ → Y → ℝ≥0∞)
    (hH : ∀ n, Measurable (H n)) :
    (∫⁻ y, (⨆ n, H n y) ∂P) = ⨆ n, ∫⁻ y, H (prefixArg H n y) y ∂P := by
  have hmono : Monotone (prefixMax H) :=
    monotone_nat_of_le_succ (fun n y => le_max_left _ _)
  have hsup (y : Y) : (⨆ n, H n y) = ⨆ n, prefixMax H n y := by
    apply le_antisymm <;> apply iSup_le
    · intro n
      apply le_iSup_of_le n
      cases n with
      | zero => exact le_refl _
      | succ n => exact le_max_right _ _
    · intro n
      rw [← prefix_arg_achieves]
      exact le_iSup (fun i => H i y) _
  simp_rw [hsup, prefix_arg_achieves]
  exact lintegral_iSup (measurable_prefix_max H hH) hmono

end ITBoundInterchange

namespace ITBoundArxivV3Terms.ConvexDualV3
open MeasureTheory
open scoped ENNReal

private theorem positive_parts_shift (b : ℝ) (h : EReal) (hle : (b : EReal) ≤ h) :
    h.toENNReal + ENNReal.ofReal (-b) =
      (h - (b : EReal)).toENNReal + (-h).toENNReal + ENNReal.ofReal b := by
  induction h using EReal.rec with
  | bot => exact (not_le_of_gt (EReal.bot_lt_coe b) hle).elim
  | top => simp [sub_eq_add_neg]
  | coe a =>
    have hab : b ≤ a := EReal.coe_le_coe_iff.mp hle
    rw [← EReal.coe_sub, ← EReal.coe_neg]
    simp only [EReal.real_coe_toENNReal]
    apply (ENNReal.toReal_eq_toReal_iff' (by simp) (by simp)).mp
    have realPart (x : ℝ) : (ENNReal.ofReal x).toReal = max x 0 := by
      by_cases hx : 0 ≤ x
      · rw [ENNReal.toReal_ofReal hx, max_eq_left hx]
      · have hx' : x ≤ 0 := le_of_not_ge hx
        rw [ENNReal.ofReal_of_nonpos hx', ENNReal.toReal_zero, max_eq_right hx']
    simp only [ENNReal.toReal_add ENNReal.ofReal_ne_top ENNReal.ofReal_ne_top,
      ENNReal.toReal_add (by simp : ENNReal.ofReal (a - b) + ENNReal.ofReal (-a) ≠ ∞)
        ENNReal.ofReal_ne_top, realPart, max_eq_left (sub_nonneg.mpr hab)]
    have split (v : ℝ) : max v 0 - max (-v) 0 = v := by
      by_cases hv : 0 ≤ v
      · simp [max_eq_left hv, max_eq_right (neg_nonpos.mpr hv)]
      · have hv' : v ≤ 0 := le_of_not_ge hv
        simp [max_eq_right hv', max_eq_left (neg_nonneg.mpr hv')]
    linarith [split a, split b]

theorem extendedExpectation_eq_integral_add_lintegral
    {Y : Type*} [MeasurableSpace Y] (P : Measure Y) {base : Y → ℝ} {H : Y → EReal}
    (hbase : Integrable base P) (hH : AEMeasurable H P)
    (hle : ∀ᵐ y ∂P, (base y : EReal) ≤ H y) :
    ConvexDualV3.extendedExpectation P H = ((∫ y, base y ∂P : ℝ) : EReal) +
      ((∫⁻ y, (H y - (base y : EReal)).toENNReal ∂P : ℝ≥0∞) : EReal) := by
  let U := ∫⁻ y, ENNReal.ofReal (base y) ∂P
  let V := ∫⁻ y, ENNReal.ofReal (-base y) ∂P
  let F := ∫⁻ y, (H y).toENNReal ∂P
  let G := ∫⁻ y, (-H y).toENNReal ∂P
  let R := ∫⁻ y, (H y - (base y : EReal)).toENNReal ∂P
  have hU : U ≠ ∞ := by
    apply ne_of_lt
    refine (lintegral_mono (fun y ↦ ?_)).trans_lt hbase.hasFiniteIntegral
    rw [Real.eNorm_eq_ofReal_abs]
    exact ENNReal.ofReal_le_ofReal (le_abs_self _)
  have hV : V ≠ ∞ := by
    apply ne_of_lt
    refine (lintegral_mono (fun y ↦ ?_)).trans_lt hbase.neg.hasFiniteIntegral
    rw [Real.eNorm_eq_ofReal_abs]
    exact ENNReal.ofReal_le_ofReal (le_abs_self _)
  have hG : G ≠ ∞ := by
    apply ne_of_lt
    refine (lintegral_mono_ae ?_).trans_lt hV.lt_top
    filter_upwards [hle] with y hy
    exact EReal.toENNReal_le_toENNReal (EReal.neg_le_neg_iff.mpr hy)
  have hEq : F + V = R + G + U := by
    have hUm : AEMeasurable (fun y ↦ ENNReal.ofReal (base y)) P :=
      ENNReal.measurable_ofReal.comp_aemeasurable hbase.aemeasurable
    have hVm : AEMeasurable (fun y ↦ ENNReal.ofReal (-base y)) P :=
      ENNReal.measurable_ofReal.comp_aemeasurable hbase.aemeasurable.neg
    have hGm : AEMeasurable (fun y ↦ (-H y).toENNReal) P := hH.neg.ereal_toENNReal
    dsimp only [F, V, R, G, U]
    rw [← lintegral_add_right' (fun y ↦ (H y).toENNReal) hVm]
    have hsum : (∫⁻ y, ((H y - (base y : EReal)).toENNReal + (-H y).toENNReal) +
        ENNReal.ofReal (base y) ∂P) =
          (∫⁻ y, (H y - (base y : EReal)).toENNReal ∂P) +
          (∫⁻ y, (-H y).toENNReal ∂P) + (∫⁻ y, ENNReal.ofReal (base y) ∂P) := by
      rw [lintegral_add_right' (fun y ↦ (H y - (base y : EReal)).toENNReal + (-H y).toENNReal) hUm,
        lintegral_add_right' (fun y ↦ (H y - (base y : EReal)).toENNReal) hGm]
    rw [← hsum]
    apply lintegral_congr_ae
    filter_upwards [hle] with y hy
    exact positive_parts_shift _ _ hy
  have hbaseInt : ∫ y, base y ∂P = U.toReal - V.toReal :=
    integral_eq_lintegral_pos_part_sub_lintegral_neg_part hbase
  change (F : EReal) - (G : EReal) =
    ((∫ y, base y ∂P : ℝ) : EReal) + (R : EReal)
  rw [hbaseInt]
  by_cases hF : F = ∞
  · have hR : R = ∞ := by
      by_contra hn
      exact (ENNReal.add_ne_top.mpr ⟨ENNReal.add_ne_top.mpr ⟨hn, hG⟩, hU⟩)
        (hEq.symm.trans (by simp [hF]))
    rw [hF, hR, EReal.coe_ennreal_top, ← EReal.coe_ennreal_toReal hG]
    rw [EReal.top_sub_coe, EReal.add_top_of_ne_bot (EReal.coe_ne_bot _)]
  · have hR : R ≠ ∞ := by
      intro ht
      exact (ENNReal.add_ne_top.mpr ⟨hF, hV⟩) (hEq.trans (by simp [ht]))
    have he := congrArg ENNReal.toReal hEq
    rw [ENNReal.toReal_add hF hV, ENNReal.toReal_add (ENNReal.add_ne_top.mpr ⟨hR,hG⟩) hU,
      ENNReal.toReal_add hR hG] at he
    rw [← EReal.coe_ennreal_toReal hF, ← EReal.coe_ennreal_toReal hG,
      ← EReal.coe_ennreal_toReal hR, ← EReal.coe_sub, ← EReal.coe_add]
    exact congrArg (fun x : ℝ ↦ (x : EReal)) (by linarith)
end ITBoundArxivV3Terms.ConvexDualV3

namespace ITBoundArxivV3Terms.ConvexDualV3
open MeasureTheory Set Filter
open scoped ENNReal Topology

noncomputable section

private abbrev PosRat := {r : ℚ // 0 < r}

private def qcast (r : PosRat) : PosReal :=
  ⟨(r.val : ℝ), by exact_mod_cast r.property⟩

private def RatEnum : ℕ → PosRat :=
  let e := Classical.choose (exists_surjective_nat PosRat)
  fun n => Nat.rec ⟨1, zero_lt_one⟩ (fun k _ => e k) n

private theorem RatEnum_zero : (RatEnum 0).val = 1 := rfl

private theorem RatEnum_surjective : Function.Surjective RatEnum := by
  intro q
  obtain ⟨n, hn⟩ := Classical.choose_spec (exists_surjective_nat PosRat) q
  exact ⟨n+1, hn⟩

private def ratios (n : ℕ) : PosReal := qcast (RatEnum n)

private theorem ratios_zero : (ratios 0).val = 1 := by
  simp [ratios, qcast, RatEnum_zero]

private theorem continuous_perspective {f : ℝ → ℝ} (hf : IsGenerator f) :
    ContinuousOn (perspective f) (Ioi 0) := by
  have hfc : ContinuousOn f (Ioi 0) := by
    simpa only [interior_Ici] using hf.1.continuousOn_interior
  have hinv : ContinuousOn (fun s : ℝ => 1 / s) (Ioi 0) :=
    continuousOn_const.div continuousOn_id (fun _ hs => ne_of_gt hs)
  exact continuousOn_id.mul
    (hfc.comp hinv (fun x hx => show 0 < 1 / x from one_div_pos.mpr hx))

private def payoff (f : ℝ → ℝ) (s t : ℝ) : ℝ :=
  s * t - perspective f s

private theorem exists_pos_rat_above_of_continuous
    (F : ℝ → ℝ) (hF : ContinuousOn F (Ioi 0))
    {s p : ℝ} (hs : 0 < s) (hp : p < F s) :
    ∃ q : PosRat, p < F (q.val : ℝ) := by
  have hs' : Ioi (0 : ℝ) ∈ 𝓝 s := Ioi_mem_nhds hs
  have hcont : ContinuousAt F s := (hF s hs).continuousAt hs'
  have hpre : F ⁻¹' (Ioi p) ∈ 𝓝 s := hcont (Ioi_mem_nhds hp)
  obtain ⟨d, hd, hsub⟩ := Metric.mem_nhds_iff.mp (inter_mem hs' hpre)
  obtain ⟨q, hlow, hhigh⟩ := exists_rat_btwn (show s-d < s+d by linarith)
  have hmem : (q : ℝ) ∈ Metric.ball s d := by
    rw [Metric.mem_ball, Real.dist_eq, abs_lt]
    constructor <;> linarith
  obtain ⟨hq, hval⟩ := hsub hmem
  change 0 < (q : ℝ) at hq
  exact ⟨⟨q, by exact_mod_cast hq⟩, hval⟩

theorem conjugate_eq_sup_ratios (f : ℝ → ℝ) (hf : IsGenerator f) (t : ℝ) :
    conjugate f t = ⨆ n, (payoff f (ratios n).val t : EReal) := by
  have hct : ContinuousOn (fun s => payoff f s t) (Ioi 0) :=
    (continuousOn_id.mul continuousOn_const).sub (continuous_perspective hf)
  change (⨆ s : PosReal, ((s.val * t : ℝ) : EReal) -
    (perspective f s.val : EReal)) = ⨆ n, (payoff f (ratios n).val t : EReal)
  simp_rw [← EReal.coe_sub]
  apply le_antisymm <;> apply iSup_le
  · intro s
    by_contra! h
    obtain ⟨p, hpA, hpB⟩ := EReal.exists_between_coe_real h
    have hp : p < payoff f s.val t := EReal.coe_lt_coe_iff.mp hpB
    obtain ⟨q, hq⟩ := exists_pos_rat_above_of_continuous _ hct s.property hp
    obtain ⟨n, hn⟩ := RatEnum_surjective q
    have H : (payoff f (qcast q).val t : EReal) ≤ ⨆ n, (payoff f (ratios n).val t : EReal) := by
      rw [← hn]
      exact le_iSup (fun n => (payoff f (ratios n).val t : EReal)) n
    exact (not_lt_of_ge H) (hpA.trans (EReal.coe_lt_coe_iff.mpr hq))
  · intro n
    exact le_iSup (fun s : PosReal => ((s.val * t - perspective f s.val : ℝ) : EReal)) (ratios n)

open ITBoundInterchange

variable {Y : Type*} [MeasurableSpace Y]

private def shiftedScore (f : ℝ → ℝ) (t : Y → ℝ) (n : ℕ) (y : Y) : ℝ≥0∞ :=
  ENNReal.ofReal (payoff f (ratios n).val (t y) - t y)

private def selectedRatio (f : ℝ → ℝ) (t : Y → ℝ) (n : ℕ) (y : Y) : ℝ :=
  (ratios (prefixArg (shiftedScore f t) n y)).val

private theorem shiftedScore_measurable (f : ℝ → ℝ) (t : Y → ℝ) (ht : Measurable t)
    (n : ℕ) : Measurable (shiftedScore f t n) :=
  ((measurable_const.mul ht).sub measurable_const |>.sub ht).ennreal_ofReal

omit [MeasurableSpace Y] in
private theorem selectedRatio_pos (f : ℝ → ℝ) (t : Y → ℝ) (n : ℕ) (y : Y) :
    0 < selectedRatio f t n y :=
  (ratios (prefixArg (shiftedScore f t) n y)).property

omit [MeasurableSpace Y] in
private theorem selectedRatio_above_reference (f : ℝ → ℝ) (hf : IsGenerator f) (t : Y → ℝ)
    (n : ℕ) (y : Y) : t y ≤ payoff f (selectedRatio f t n y) (t y) := by
  unfold selectedRatio
  induction n with
  | zero => simp [prefixArg, ratios_zero, payoff, perspective, hf.2]
  | succ n ih =>
    simp only [prefixArg]
    split
    · rename_i h
      have hpos : 0 < shiftedScore f t (n+1) y := bot_le.trans_lt h
      have hval := ENNReal.ofReal_pos.mp hpos
      exact (sub_pos.mp hval).le
    · exact ih

private theorem measurable_composition_with_index (f : ℝ → ℝ) (t : Y → ℝ)
    (ht : Measurable t) (v : ℕ → ℝ) (n : ℕ) :
    Measurable (fun y => v (prefixArg (shiftedScore f t) n y)) :=
  (measurable_of_countable v).comp
    (measurable_prefix_arg (shiftedScore f t) (shiftedScore_measurable f t ht) n)

omit [MeasurableSpace Y] in
private theorem indexComposition_bound (f : ℝ → ℝ) (t : Y → ℝ) (v : ℕ → ℝ)
    (n : ℕ) (y : Y) :
    |v (prefixArg (shiftedScore f t) n y)| ≤ ∑ j ∈ Finset.range (n+1), |v j| := by
  apply Finset.single_le_sum (f := fun j => |v j|) (fun j _ => abs_nonneg (v j))
  exact Finset.mem_range.2 (Nat.lt_succ_of_le (prefix_arg_le (shiftedScore f t) n y))

private theorem indexComposition_integrable (P : Measure Y) [IsFiniteMeasure P]
    (f : ℝ → ℝ) (t : Y → ℝ) (ht : Measurable t) (v : ℕ → ℝ) (n : ℕ) :
    Integrable (fun y => v (prefixArg (shiftedScore f t) n y)) P := by
  refine (integrable_const (∑ j ∈ Finset.range (n+1), |v j|)).mono'
    (measurable_composition_with_index f t ht v n).aestronglyMeasurable ?_
  exact ae_of_all P (fun y => by simpa only [Real.norm_eq_abs] using indexComposition_bound f t v n y)

theorem selectedRatio_admissible (P : Measure Y) [IsFiniteMeasure P]
    (f : ℝ → ℝ) (t : Y → ℝ) (ht : Measurable t)
    (φ : Y → ℝ) (hφ : Integrable φ P) (n : ℕ) :
    Admissible P f φ (selectedRatio f t n) := by
  have hs := measurable_composition_with_index f t ht (fun k => (ratios k).val) n
  refine ⟨ae_of_all P (selectedRatio_pos f t n),
    indexComposition_integrable P f t ht (fun k => (ratios k).val) n,
    indexComposition_integrable P f t ht (fun k => perspective f (ratios k).val) n, ?_⟩
  let B := ∑ j ∈ Finset.range (n+1), |(ratios j).val|
  have hB : Integrable (fun y => B * ‖φ y‖) P := hφ.norm.const_mul B
  refine hB.mono' (hs.aestronglyMeasurable.mul hφ.aestronglyMeasurable) ?_
  refine ae_of_all P (fun y => ?_)
  rw [norm_mul, Real.norm_eq_abs]
  exact mul_le_mul_of_nonneg_right
    (indexComposition_bound f t (fun k => (ratios k).val) n y) (norm_nonneg _)

private theorem coeSup_affine_nonnegative (F : ℕ → ℝ≥0∞) :
    ((⨆ n, F n : ℝ≥0∞) : EReal) = ⨆ n, (F n : EReal) := by
  apply le_antisymm
  · have hnonneg : 0 ≤ ⨆ n, (F n : EReal) :=
      le_iSup_of_le 0 (EReal.coe_ennreal_nonneg (F 0))
    rw [← EReal.coe_toENNReal hnonneg, EReal.coe_ennreal_le_coe_ennreal_iff]
    apply iSup_le
    intro n
    simpa only [EReal.toENNReal_coe] using
      EReal.toENNReal_le_toENNReal (le_iSup (fun n => (F n : EReal)) n)
  · exact iSup_le (fun n => EReal.coe_ennreal_le_coe_ennreal_iff.mpr (le_iSup F n))

omit [MeasurableSpace Y] in
private theorem shiftedScore_sup (f : ℝ → ℝ) (hf : IsGenerator f) (t : Y → ℝ) (y : Y) :
    (conjugate f (t y) - (t y : EReal)).toENNReal = ⨆ n, shiftedScore f t n y := by
  have hC : (t y : EReal) ≤ conjugate f (t y) := le_conjugate_of_normalized f hf.2 (t y)
  have hnonneg : 0 ≤ conjugate f (t y) - (t y : EReal) :=
    (EReal.le_sub_iff_add_le (.inl (EReal.coe_ne_bot _)) (.inl (EReal.coe_ne_top _))).2
      (by simpa using hC)
  have hS :
      conjugate f (t y) - (t y : EReal) =
        ⨆ n, (shiftedScore f t n y : EReal) := by
    apply le_antisymm
    · apply (EReal.sub_le_iff_le_add (.inl (EReal.coe_ne_bot _)) (.inl (EReal.coe_ne_top _))).2
      rw [conjugate_eq_sup_ratios f hf]
      apply iSup_le
      intro n
      have hs₁ : ((payoff f (ratios n).val (t y) - t y : ℝ) : EReal) ≤
          (shiftedScore f t n y : EReal) := by
        simp only [shiftedScore, EReal.coe_ennreal_ofReal, EReal.coe_le_coe_iff]
        exact le_max_left _ _
      apply (EReal.sub_le_iff_le_add (.inl (EReal.coe_ne_bot _)) (.inl (EReal.coe_ne_top _))).1
      rw [← EReal.coe_sub]
      exact hs₁.trans (le_iSup (fun n => (shiftedScore f t n y : EReal)) n)
    · apply iSup_le
      intro n
      have hp : (payoff f (ratios n).val (t y) : EReal) ≤ conjugate f (t y) := by
        rw [conjugate_eq_sup_ratios f hf]
        exact le_iSup (fun n => (payoff f (ratios n).val (t y) : EReal)) n
      have hshift := EReal.sub_le_sub hp (le_refl (t y : EReal))
      simp only [shiftedScore, EReal.coe_ennreal_ofReal]
      by_cases hh : 0 ≤ payoff f (ratios n).val (t y) - t y
      · rw [max_eq_left hh]
        simpa only [EReal.coe_sub] using hshift
      · rw [max_eq_right (le_of_not_ge hh), EReal.coe_zero]
        exact hnonneg
  rw [hS, ← coeSup_affine_nonnegative, EReal.toENNReal_coe]

private theorem positiveAffine_iSup {ι : Type*} (c a : ℝ) (ha : 0 < a)
    (G : ι → EReal) :
    (c : EReal) + (a : EReal) * (⨆ i, G i) = ⨆ i, ((c : EReal) + (a : EReal) * G i) := by
  have hai : 0 < a⁻¹ := inv_pos.mpr ha
  let T : EReal ≃o EReal :=
    { toFun := fun x => (c : EReal) + (a : EReal) * x
      invFun := fun y => ((1 / a : ℝ) : EReal) * (y - (c : EReal))
      left_inv := by
        intro x
        cases x <;> simp [EReal.coe_mul_bot_of_pos ha, EReal.coe_mul_top_of_pos ha,
          EReal.coe_mul_bot_of_pos (hai), EReal.coe_mul_top_of_pos (hai),
          ← EReal.coe_mul, ← EReal.coe_add, ← EReal.coe_sub]
        field_simp [ne_of_gt ha]
      right_inv := by
        intro y
        cases y <;> simp [EReal.coe_mul_bot_of_pos ha, EReal.coe_mul_top_of_pos ha,
          EReal.coe_mul_bot_of_pos (hai), EReal.coe_mul_top_of_pos (hai),
          ← EReal.coe_mul, ← EReal.coe_add, ← EReal.coe_sub]
        field_simp [ne_of_gt ha]
        ring
      map_rel_iff' := by
        intro x y
        cases x <;> cases y <;> simp [EReal.coe_mul_bot_of_pos ha, EReal.coe_mul_top_of_pos ha,
          ← EReal.coe_mul, ← EReal.coe_add, mul_le_mul_iff_right₀ ha] }
  exact map_iSup T G

private theorem payoff_integrable (P : Measure Y) (f : ℝ → ℝ)
    (φ s : Y → ℝ) (lam : PosReal) (u : ℝ) (hs : Admissible P f φ s) :
    Integrable (fun y => payoff f (s y) ((φ y - u) / lam.val)) P := by
  have hMass : Integrable s P := hs.2.1
  have hDivergence : Integrable (fun y => perspective f (s y)) P := hs.2.2.1
  have hTarget : Integrable (fun y => s y * φ y) P := hs.2.2.2
  have h := ((hTarget.sub (hMass.mul_const u)).mul_const (1 / lam.val)).sub hDivergence
  refine h.congr (ae_of_all P (fun y => ?_))
  simp only [Pi.sub_apply, payoff]
  ring

private theorem lagrangian_eq_integral_payoff (P : Measure Y) (f : ℝ → ℝ)
    (φ s : Y → ℝ) (η : ℝ) (lam : PosReal) (u : ℝ) (hs : Admissible P f φ s) :
    lagrangian P f φ s η lam.val u =
      u + lam.val * η + lam.val * ∫ y, payoff f (s y) ((φ y - u) / lam.val) ∂P := by
  have hMass : Integrable s P := hs.2.1
  have hDiv : Integrable (fun y => perspective f (s y)) P := hs.2.2.1
  have hTarget : Integrable (fun y => s y * φ y) P := hs.2.2.2
  have heq (y : Y) :
      lam.val * payoff f (s y) ((φ y - u) / lam.val) =
        (s y * φ y - s y * u) - lam.val * perspective f (s y) := by
    unfold payoff
    field_simp [ne_of_gt lam.property]
  have hT : Integrable (fun y => s y * φ y - s y * u) P :=
    hTarget.sub (hMass.mul_const u)
  rw [← integral_const_mul, integral_congr_ae (ae_of_all P heq),
    integral_sub hT (hDiv.const_mul _),
    integral_sub hTarget (hMass.mul_const u), integral_mul_const, integral_const_mul]
  unfold lagrangian reward mass moment
  ring

private theorem extendedExpectation_mono_ae (P : Measure Y) {G H : Y → EReal}
    (hle : ∀ᵐ y ∂P, G y ≤ H y) :
    extendedExpectation P G ≤ extendedExpectation P H :=
  EReal.sub_le_sub
    (EReal.coe_ennreal_le_coe_ennreal_iff.mpr
      (lintegral_mono_ae (hle.mono (fun _ hy => EReal.toENNReal_le_toENNReal hy))))
    (EReal.coe_ennreal_le_coe_ennreal_iff.mpr
      (lintegral_mono_ae (hle.mono (fun _ hy =>
        EReal.toENNReal_le_toENNReal (EReal.neg_le_neg_iff.mpr hy)))))

private theorem extendedExpectation_of_real (P : Measure Y) {g : Y → ℝ}
    (h : Integrable g P) :
    extendedExpectation P (fun y => (g y : EReal)) = ((∫ y, g y ∂P : ℝ) : EReal) := by
  have hpos : (∫⁻ y, ENNReal.ofReal (g y) ∂P) ≠ ⊤ :=
    ((lintegral_mono (fun y => Real.ofReal_le_eNorm (g y))).trans_lt h.hasFiniteIntegral).ne
  have hneg : (∫⁻ y, ENNReal.ofReal (-g y) ∂P) ≠ ⊤ :=
    ((lintegral_mono (fun y => Real.ofReal_le_eNorm (-g y))).trans_lt h.neg.hasFiniteIntegral).ne
  rw [integral_eq_lintegral_pos_part_sub_lintegral_neg_part h, EReal.coe_sub,
    EReal.coe_ennreal_toReal hpos, EReal.coe_ennreal_toReal hneg]
  simp only [extendedExpectation, EReal.real_coe_toENNReal, ← EReal.coe_neg]

private theorem conjugate_comp_measurable (f : ℝ → ℝ) (hf : IsGenerator f)
    (t : Y → ℝ) (ht : Measurable t) : Measurable (fun y => conjugate f (t y)) := by
  simp_rw [conjugate_eq_sup_ratios f hf]
  exact Measurable.iSup (fun n => measurable_coe_real_ereal.comp
    ((measurable_const.mul ht).sub measurable_const))

private theorem conjugate_expectation_eq_sup (P : Measure Y) [IsFiniteMeasure P]
    (f : ℝ → ℝ) (hf : IsGenerator f) (φ : Y → ℝ) (hφ : Integrable φ P)
    (lam : PosReal) (u : ℝ)
    (htm : Measurable (fun y => (φ y - u) / lam.val)) :
    extendedExpectation P (fun y => conjugate f ((φ y - u) / lam.val)) =
      ⨆ n, ((∫ y, payoff f (selectedRatio f (fun y => (φ y - u) / lam.val) n y)
          ((φ y - u) / lam.val) ∂P : ℝ) : EReal) := by
  let t : Y → ℝ := fun y => (φ y - u) / lam.val
  let H := shiftedScore f t
  let sel := selectedRatio f t
  have ht : Integrable t P := (hφ.sub (integrable_const u)).div_const _
  have hConj : AEMeasurable (fun y => conjugate f (t y)) P :=
    (conjugate_comp_measurable f hf t htm).aemeasurable
  have hle : ∀ᵐ y ∂P, (t y : EReal) ≤ conjugate f (t y) :=
    ae_of_all P (fun y => le_conjugate_of_normalized f hf.2 (t y))
  have hshift :
      (∫⁻ y, (conjugate f (t y) - (t y : EReal)).toENNReal ∂P) =
        ⨆ n, ∫⁻ y, H (prefixArg H n y) y ∂P := by
    simp_rw [shiftedScore_sup f hf t]
    exact lintegral_iSup_prefixArg P H (shiftedScore_measurable f t htm)
  have hselected (n : ℕ) :
      ((∫ y, payoff f (sel n y) (t y) ∂P : ℝ) : EReal) =
        ((∫ y, t y ∂P : ℝ) : EReal) + ((∫⁻ y, H (prefixArg H n y) y ∂P : ℝ≥0∞) : EReal) := by
    have hap : Integrable (fun y => payoff f (sel n y) (t y)) P :=
      payoff_integrable P f φ (sel n) lam u (selectedRatio_admissible P f t htm φ hφ n)
    rw [← extendedExpectation_of_real P hap,
      extendedExpectation_eq_integral_add_lintegral P ht hap.aemeasurable.coe_real_ereal
        (ae_of_all P (fun y => EReal.coe_le_coe
          (selectedRatio_above_reference f hf t n y)))]
    simp only [← EReal.coe_sub, EReal.real_coe_toENNReal]
    rfl
  change extendedExpectation P (fun y => conjugate f (t y)) =
    ⨆ n, ((∫ y, payoff f (sel n y) (t y) ∂P : ℝ) : EReal)
  rw [extendedExpectation_eq_integral_add_lintegral P ht hConj hle, hshift,
    coeSup_affine_nonnegative]
  simp_rw [hselected]
  have he := positiveAffine_iSup (∫ y, t y ∂P) 1 zero_lt_one
    (fun n : ℕ => ((∫⁻ y, H (prefixArg H n y) y ∂P : ℝ≥0∞) : EReal))
  simpa only [EReal.coe_one, one_mul] using he

theorem hasConjugateInterchange_of_integrable (P : Measure Y) [IsFiniteMeasure P]
    (f : ℝ → ℝ) (hf : IsGenerator f) (φ : Y → ℝ)
    (hφm : Measurable φ) (hφ : Integrable φ P) (η : ℝ) :
    HasConjugateInterchange P f φ η := by
  intro lam u
  let t : Y → ℝ := fun y => (φ y - u) / lam.val
  have htm : Measurable t := (hφm.sub measurable_const).div measurable_const
  have hlam : (0 : EReal) ≤ (lam.val : EReal) := EReal.coe_nonneg.mpr lam.property.le
  apply le_antisymm
  · unfold lagrangianEnvelope
    apply iSup_le
    rintro ⟨s, hs⟩
    have hpoint : ∀ᵐ y ∂P, (payoff f (s y) (t y) : EReal) ≤ conjugate f (t y) := by
      filter_upwards [hs.1] with y hy
      have H := le_iSup (fun r : PosReal => ((r.val * t y : ℝ) : EReal) -
        (perspective f r.val : EReal)) ⟨s y, hy⟩
      simpa only [payoff, EReal.coe_sub, conjugate, fenchelConjugate] using H
    have hpay := payoff_integrable P f φ s lam u hs
    have H := extendedExpectation_mono_ae P hpoint
    rw [extendedExpectation_of_real P hpay] at H
    have hmono := add_le_add_left (mul_le_mul_of_nonneg_left H hlam) (u + lam.val * η : ℝ)
    rw [lagrangian_eq_integral_payoff P f φ s η lam u hs, EReal.coe_add, EReal.coe_mul]
    simpa only [dualObjective, add_comm] using hmono
  · unfold dualObjective
    rw [conjugate_expectation_eq_sup P f hf φ hφ lam u htm,
      positiveAffine_iSup (u + lam.val * η) lam.val lam.property]
    apply iSup_le
    intro n
    let s := selectedRatio f t n
    have hs := selectedRatio_admissible P f t htm φ hφ n
    have hL : (lagrangian P f φ s η lam.val u : EReal) ≤ lagrangianEnvelope P f φ η lam.val u :=
      le_iSup (fun r : {s : Y → ℝ // Admissible P f φ s} =>
        (lagrangian P f φ r.val η lam.val u : EReal)) ⟨s, hs⟩
    rw [lagrangian_eq_integral_payoff P f φ s η lam u hs, EReal.coe_add, EReal.coe_mul] at hL
    exact hL

theorem hasConjugateInterchange_of_ae_bounded (P : Measure Y) [IsFiniteMeasure P]
    (f : ℝ → ℝ) (hf : IsGenerator f) (φ : Y → ℝ)
    (hφm : Measurable φ) (hbound : ∃ M : ℝ, ∀ᵐ y ∂P, ‖φ y‖ ≤ M) (η : ℝ) :
    HasConjugateInterchange P f φ η := by
  obtain ⟨M, hM⟩ := hbound
  exact hasConjugateInterchange_of_integrable P f hf φ hφm
    ((integrable_const M).mono' hφm.aestronglyMeasurable hM) η

end
end ITBoundArxivV3Terms.ConvexDualV3

namespace ITBoundArxivV3Terms.ConvexDualV3
open MeasureTheory Set
open scoped ENNReal
noncomputable section

/-- The candidate laws in Eq. (28), reading the divergence expectation as extended real. -/
def paperAmbiguity {Y : Type*} [MeasurableSpace Y]
    (P : Measure Y) (f : ℝ → ℝ) (η : ℝ) : Set (Measure Y) :=
  {Q | IsProbabilityMeasure Q ∧ P ≪ Q ∧ Q ≪ P ∧
    extendedExpectation Q (fun y => (f (BoundsV3.density Q P y) : EReal)) ≤ (η : EReal)}

/-- The supremum of causal-target expectations over the ambiguity set. -/
def paperAmbiguityUpper {Y : Type*} [MeasurableSpace Y]
    (P : Measure Y) (f : ℝ → ℝ) (φ : Y → ℝ) (η : ℝ) : EReal :=
  sSup {z | ∃ Q ∈ paperAmbiguity P f η, z = (BoundsV3.expect Q φ : EReal)}

theorem paper_ambiguity_upper_eq_primalValue {Y : Type*} [MeasurableSpace Y]
    (P : Measure Y) [IsProbabilityMeasure P] (f : ℝ → ℝ) (φ : Y → ℝ) (η : ℝ)
    (hf : IsGenerator f) (hφm : Measurable φ)
    (hφb : BoundsV3.EssentiallyBoundedTarget P φ) :
    paperAmbiguityUpper P f φ η = primalValue P f φ η := by
  have hvalues : {z | ∃ Q ∈ paperAmbiguity P f η, z = (BoundsV3.expect Q φ : EReal)}
      = BoundsV3.outcomeValues (paperAmbiguity P f η) φ := by
    ext z
    constructor
    · rintro ⟨Q, hQ, hz⟩
      let _ : IsProbabilityMeasure Q := hQ.1
      exact ⟨Q, hQ, BoundsV3.essentiallyBoundedTarget_integrable_ac hφm hφb hQ.2.2.1, hz⟩
    · rintro ⟨Q, hQ, _, hz⟩
      exact ⟨Q, hQ, hz⟩
  obtain ⟨b, hb⟩ := exists_supporting_slope_at_one f hf
  have hset : paperAmbiguity P f η = BoundsV3.correctedAmbiguity Set.univ P f η :=
    paper_ambiguity_eq_corrected P f hf η b hb
  unfold paperAmbiguityUpper
  rw [hvalues, hset, ← BoundsV3.upper,
    ProofAudit.corrected_ambiguity_eq_primal,
    bounds_primal_univ_eq_primalValue]

end
end ITBoundArxivV3Terms.ConvexDualV3

#print axioms ITBoundArxivV3Terms.ConvexDualV3.paper_ambiguity_upper_eq_primalValue

namespace ITBoundArxivV3Terms.ConvexDualV3
open MeasureTheory Set
open scoped ENNReal

/-- Theorem 3. At a fixed conditioning pair, η is the positive propensity radius. -/
theorem paper_theorem2 {Y : Type*} [MeasurableSpace Y]
    (P : Measure Y) [IsProbabilityMeasure P] (f : ℝ → ℝ) (φ : Y → ℝ) (η : ℝ)
    (hf : IsGenerator f) (hη : 0 < η) (hφm : Measurable φ)
    (hφb : BoundsV3.EssentiallyBoundedTarget P φ) :
    paperAmbiguityUpper P f φ η = primalValue P f φ η ∧
    primalValue P f φ η = dualValue P f φ η := by
  refine ⟨paper_ambiguity_upper_eq_primalValue P f φ η hf hφm hφb, ?_⟩
  have hi : Integrable φ P := by
    obtain ⟨C, _, hC⟩ := hφb
    exact (integrable_const C).mono' hφm.aestronglyMeasurable
      (by simpa only [Real.norm_eq_abs] using hC)
  exact primalValue_eq_dualValue_of_obligations P f φ η
    (lagrange_strong_duality P f φ η hf hη hφm hφb)
    (hasConjugateInterchange_of_integrable P f hf φ hφm hi η)
    (zero_multiplier_closure P f φ η hf hφm hi)

end ITBoundArxivV3Terms.ConvexDualV3

#print axioms ITBoundArxivV3Terms.ConvexDualV3.paper_theorem2

namespace ITBoundArxivV3Terms.ConvexDualV3
open MeasureTheory Set
open scoped ENNReal
noncomputable section

/-- Eq. (32) as printed, interpreting every expectation as a signed extended integral. -/
def PaperRatioFeasible {Y : Type*} [MeasurableSpace Y]
    (P : Measure Y) (f : ℝ → ℝ) (η : ℝ) (s : Y → ℝ) : Prop :=
  Measurable s ∧ (∀ᵐ y ∂P, 0 < s y) ∧
    extendedExpectation P (fun y => (s y : EReal)) = ((1 : ℝ) : EReal) ∧
    extendedExpectation P (fun y => (perspective f (s y) : EReal)) ≤ (η : EReal)

/-- The real integral used in Lean follows from the printed normalization. -/
theorem integrable_mass_of_extended_mass_one {Y : Type*} [MeasurableSpace Y]
    (P : Measure Y) (s : Y → ℝ) (hsm : AEMeasurable s P)
    (hpos : ∀ᵐ y ∂P, 0 < s y)
    (hMass : extendedExpectation P (fun y => (s y : EReal)) = ((1 : ℝ) : EReal)) :
    Integrable s P ∧ mass P s = 1 := by
  have hZero : (∫⁻ y, ENNReal.ofReal (-s y) ∂P) = 0 := by
    calc
      (∫⁻ y, ENNReal.ofReal (-s y) ∂P) = ∫⁻ _ : Y, (0 : ℝ≥0∞) ∂P := by
        apply lintegral_congr_ae
        filter_upwards [hpos] with y hy
        exact ENNReal.ofReal_eq_zero.mpr (neg_nonpos.mpr hy.le)
      _ = 0 := lintegral_zero
  have hn : (∫⁻ y, ENNReal.ofReal (-s y) ∂P) < ⊤ := by rw [hZero]; exact ENNReal.zero_lt_top
  have hi := integrable_of_extendedExpectation_le P s hsm hn hMass.le
  refine ⟨hi, EReal.coe_injective ?_⟩
  exact (extendedExpectation_coe_eq_integral P s hi).symm.trans hMass

/-- Convexity excludes an infinite negative contribution to the printed moment. -/
theorem extended_moment_le_iff_integrable {Y : Type*} [MeasurableSpace Y]
    (P : Measure Y) [IsFiniteMeasure P] (f : ℝ → ℝ) (hf : IsGenerator f)
    (η : ℝ) (s : Y → ℝ) (hs : Integrable s P) (hpos : ∀ᵐ y ∂P, 0 < s y) :
    extendedExpectation P (fun y => (perspective f (s y) : EReal)) ≤ (η : EReal)
      ↔ Integrable (fun y => perspective f (s y)) P ∧ moment P f s ≤ η := by
  have hgm : AEMeasurable (fun y => perspective f (s y)) P := by
    classical
    let g := (Ioi (0 : ℝ)).piecewise (perspective f) (fun _ => 0)
    have hc : ContinuousOn (perspective f) (Ioi 0) :=
      (audit_convex_perspective f hf).continuousOn isOpen_Ioi
    have hg : Measurable g := hc.measurable_piecewise continuousOn_const measurableSet_Ioi
    apply (hg.comp_aemeasurable hs.aemeasurable).congr
    filter_upwards [hpos] with y hy
    change (Ioi (0 : ℝ)).piecewise (perspective f) (fun _ => 0) (s y) = _
    exact Set.piecewise_eq_of_mem _ _ _ (mem_Ioi.mpr hy)
  obtain ⟨b, hb⟩ := exists_supporting_slope_at_one f hf
  have hi : Integrable (fun y => |b * (1 - s y)|) P :=
    (((integrable_const (1 : ℝ)).sub hs).const_mul b).abs
  have hneg : (∫⁻ y, ENNReal.ofReal (-perspective f (s y)) ∂P) < ⊤ := by
    apply lt_of_le_of_lt _ hi.lintegral_lt_top
    apply lintegral_mono_ae
    filter_upwards [hpos] with y hy
    exact ENNReal.ofReal_le_ofReal
      ((neg_le_neg (audit_perspective_affine_lower hb hy)).trans (neg_le_abs _))
  constructor
  · intro h
    have hg := integrable_of_extendedExpectation_le P _ hgm hneg h
    have he := extendedExpectation_coe_eq_integral P _ hg
    exact ⟨hg, EReal.coe_le_coe_iff.mp (he.symm.trans_le h)⟩
  · rintro ⟨hg, hη⟩
    exact (extendedExpectation_coe_eq_integral P _ hg).trans_le
      (EReal.coe_le_coe_iff.mpr hη)

/-- Eq. (32)'s ratios and the measurable PrimalFeasible ratios agree exactly. -/
theorem paper_ratioFeasible_iff {Y : Type*} [MeasurableSpace Y]
    (P : Measure Y) [IsFiniteMeasure P] (f : ℝ → ℝ) (hf : IsGenerator f)
    (φ : Y → ℝ) (hφm : Measurable φ) (hφb : BoundsV3.EssentiallyBoundedTarget P φ)
    (η : ℝ) (s : Y → ℝ) :
    PaperRatioFeasible P f η s ↔ Measurable s ∧ PrimalFeasible P f φ η s := by
  constructor
  · rintro ⟨hsm, hpos, hm, hg⟩
    obtain ⟨hs, hm'⟩ := integrable_mass_of_extended_mass_one P s hsm.aemeasurable hpos hm
    obtain ⟨hgi, hg'⟩ := (extended_moment_le_iff_integrable P f hf η s hs hpos).mp hg
    exact ⟨hsm, ⟨hpos, hs, hgi, BoundsV3.density_mul_integrable_of_essentiallyBoundedTarget
      hφm hφb hs⟩, hm', hg'⟩
  · rintro ⟨hsm, ⟨hpos, hs, hgi, _⟩, hm, hg⟩
    have hm' : ((∫ y, s y ∂P : ℝ) : EReal) = ((1 : ℝ) : EReal) :=
      congrArg (fun x : ℝ => (x : EReal)) hm
    exact ⟨hsm, hpos, (extendedExpectation_coe_eq_integral P s hs).trans hm',
      (extended_moment_le_iff_integrable P f hf η s hs hpos).mpr ⟨hgi, hg⟩⟩

def paperPrimalValue {Y : Type*} [MeasurableSpace Y]
    (P : Measure Y) (f : ℝ → ℝ) (φ : Y → ℝ) (η : ℝ) : EReal :=
  sSup {z | ∃ s, PaperRatioFeasible P f η s ∧
    z = extendedExpectation P (fun y => ((s y * φ y : ℝ) : EReal))}

theorem paper_primalValue_eq_primalValue {Y : Type*} [MeasurableSpace Y]
    (P : Measure Y) [IsFiniteMeasure P] (f : ℝ → ℝ) (φ : Y → ℝ) (η : ℝ)
    (hf : IsGenerator f) (hφm : Measurable φ) (hφb : BoundsV3.EssentiallyBoundedTarget P φ) :
    paperPrimalValue P f φ η = primalValue P f φ η := by
  rw [← bounds_primal_univ_eq_primalValue]
  unfold paperPrimalValue BoundsV3.primal
  congr 1
  ext z
  constructor
  · rintro ⟨s, hs, hz⟩
    obtain ⟨hsm, ⟨hpos, hsi, hgi, hri⟩, hm, hg⟩ :=
      (paper_ratioFeasible_iff P f hf φ hφm hφb η s).mp hs
    exact ⟨s, ⟨hsm, hpos, hsi, hm, Set.mem_univ _, hgi, hg⟩, hri,
      hz.trans (extendedExpectation_coe_eq_integral P _ hri)⟩
  · rintro ⟨s, ⟨hsm, hpos, hsi, hm, _, hgi, hg⟩, hri, hz⟩
    have hfeas := (paper_ratioFeasible_iff P f hf φ hφm hφb η s).mpr
      ⟨hsm, ⟨hpos, hsi, hgi, hri⟩, hm, hg⟩
    exact ⟨s, hfeas, hz.trans (extendedExpectation_coe_eq_integral P _ hri).symm⟩

/-- The displayed v4 Theorem 3, with all displayed expectations interpreted as extended. -/
theorem paper_theorem2_extended {Y : Type*} [MeasurableSpace Y]
    (P : Measure Y) [IsProbabilityMeasure P] (f : ℝ → ℝ) (φ : Y → ℝ) (η : ℝ)
    (hf : IsGenerator f) (hη : 0 < η) (hφm : Measurable φ)
    (hφb : BoundsV3.EssentiallyBoundedTarget P φ) :
    paperAmbiguityUpper P f φ η = paperPrimalValue P f φ η ∧
    paperPrimalValue P f φ η = dualValue P f φ η := by
  rw [paper_primalValue_eq_primalValue P f φ η hf hφm hφb]
  exact paper_theorem2 P f φ η hf hη hφm hφb

end
end ITBoundArxivV3Terms.ConvexDualV3

#print axioms ITBoundArxivV3Terms.ConvexDualV3.paper_ratioFeasible_iff
#print axioms ITBoundArxivV3Terms.ConvexDualV3.paper_theorem2_extended

namespace ITBoundArxivV3Terms.RatesV3
open MeasureTheory Filter Set
open scoped ENNReal NNReal

theorem bounded_multiplier_lpNorm {Y : Type*} [MeasurableSpace Y] (P : Measure Y)
    {g h : Y → ℝ} {p : ℝ≥0∞} {C : ℝ}
    (hC : 0 ≤ C) (hm : AEStronglyMeasurable g P) (hb : ∀ᵐ y ∂P, |g y| ≤ C)
    (hLp : MemLp h p P) :
    MemLp (fun y ↦ g y * h y) p P ∧
      lpNorm (fun y ↦ g y * h y) p P ≤ C * lpNorm h p P := by
  have hcomp := hm.mul hLp.aestronglyMeasurable
  have hdom : ∀ᵐ y ∂P, ‖g y * h y‖ ≤ ‖(C • h) y‖ := by
    filter_upwards [hb] with y hy
    change ‖g y * h y‖ ≤ ‖C * h y‖
    rw [Real.norm_eq_abs, Real.norm_eq_abs, abs_mul, abs_mul, abs_of_nonneg hC]
    exact mul_le_mul_of_nonneg_right hy (abs_nonneg _)
  have hCLp := hLp.const_smul C
  refine ⟨hCLp.mono hcomp hdom, ?_⟩
  calc
    lpNorm (fun y ↦ g y * h y) p P ≤ lpNorm (C • h) p P :=
      ENNReal.toReal_mono hCLp.eLpNorm_ne_top (eLpNorm_mono_ae hcomp hdom)
    _ = C * lpNorm h p P := by
      rw [← toReal_eLpNorm, eLpNorm_const_smul, ENNReal.toReal_mul, toReal_eNorm,
        Real.norm_eq_abs, abs_of_nonneg hC, toReal_eLpNorm]

theorem endpoint_five_term_identity (lK l₀ ηk η₀ mk m₀ uk u₀ : ℝ) :
    (lK * (ηk + mk) + uk) - (l₀ * (η₀ + m₀) + u₀) =
      (lK - l₀) * (η₀ + m₀) + (lK - l₀) * (ηk - η₀) +
        l₀ * (ηk - η₀) + lK * (mk - m₀) + (uk - u₀) := by
  ring

theorem abs_exp_sub_exp_le_of_le (x y M : ℝ) (hx : x ≤ M) (hy : y ≤ M) :
    |Real.exp x - Real.exp y| ≤ Real.exp M * |x - y| := by
  have hb (z : ℝ) (hz : z ∈ Iic M) : ‖Real.exp z‖ ≤ Real.exp M := by
    rw [Real.norm_eq_abs, abs_of_nonneg (Real.exp_nonneg _)]
    exact Real.exp_le_exp.mpr hz
  have h := Convex.norm_image_sub_le_of_norm_hasDerivWithin_le
    (fun z (_ : z ∈ Iic M) ↦ (Real.hasDerivAt_exp z).hasDerivWithinAt)
    hb (convex_Iic M) hy hx
  simpa only [Real.norm_eq_abs] using h
end ITBoundArxivV3Terms.RatesV3

namespace ITBoundArxivV3Terms.RatesV3
open MeasureTheory Filter
open scoped ENNReal NNReal
variable {Y : Type*} [MeasurableSpace Y]
local notation "L₂(" μ "," f ")" => lpNorm f 2 μ

private theorem lpNorm_sq_le_mul {P : Measure Y} {g h : Y → ℝ} {C : ℝ}
    (hC : 0 ≤ C) (hl : L₂(P,g) ≤ C * L₂(P,h)) :
    L₂(P,g) ^ 2 ≤ C ^ 2 * L₂(P,h) ^ 2 := by
  rw [← mul_pow]
  exact (sq_le_sq₀ lpNorm_nonneg (mul_nonneg hC lpNorm_nonneg)).mpr hl

theorem endpoint_five_term_L2
    (P : Measure Y) [IsFiniteMeasure P]
    {lK l₀ ηK η₀ mK mFit m₀ uK u₀ : Y → ℝ} {L C : ℝ} (hL : 0 ≤ L) (hC : 0 ≤ C)
    (hlKm : AEStronglyMeasurable lK P) (hl₀m : AEStronglyMeasurable l₀ P)
    (hlK : ∀ᵐ x ∂P, |lK x| ≤ L) (hl₀ : ∀ᵐ x ∂P, |l₀ x| ≤ L)
    (hb₀m : AEStronglyMeasurable (η₀+m₀) P) (hb₀ : ∀ᵐ x ∂P, |η₀ x+m₀ x| ≤ C)
    (hη : MemLp (ηK-η₀) 2 P) (hmFit : MemLp (mK-mFit) 2 P)
    (hm₀ : MemLp (mFit-m₀) 2 P) (hu : MemLp (uK-u₀) 2 P) :
    MemLp (fun x ↦ (lK x * (ηK x+mK x)+uK x) - (l₀ x * (η₀ x+m₀ x)+u₀ x)) 2 P ∧
    L₂(P, fun x ↦ (lK x-l₀ x)*(η₀ x+m₀ x))^2 ≤ C^2* L₂(P,lK-l₀)^2 ∧
    L₂(P, fun x ↦ (lK x-l₀ x)*(ηK x-η₀ x))^2 ≤ (2*L)^2* L₂(P,ηK-η₀)^2 ∧
    L₂(P, fun x ↦ l₀ x*(ηK x-η₀ x))^2 ≤ L^2* L₂(P,ηK-η₀)^2 ∧
    L₂(P, fun x ↦ lK x*(mK x-m₀ x))^2 ≤ L^2*(L₂(P,mK-mFit)+L₂(P,mFit-m₀))^2 := by
  have hl : ∀ᵐ x ∂P, |(lK-l₀) x| ≤ 2*L := by
    filter_upwards [hlK, hl₀] with x hk h0
    change |lK x-l₀ x| ≤ 2*L
    exact (abs_sub _ _).trans (by linarith)
  have hlLp : MemLp (lK-l₀) 2 P :=
    MemLp.of_bound (hlKm.sub hl₀m) _ (by simpa only [Real.norm_eq_abs] using hl)
  have hp₁ : MemLp (fun x ↦ (lK x-l₀ x)*(η₀ x+m₀ x)) 2 P ∧
      L₂(P, fun x ↦ (lK x-l₀ x)*(η₀ x+m₀ x)) ≤ C*L₂(P,lK-l₀) := by
    simpa only [Pi.add_apply, Pi.sub_apply, mul_comm] using
      bounded_multiplier_lpNorm P hC hb₀m hb₀ hlLp
  have hp₂ := bounded_multiplier_lpNorm P (mul_nonneg (show 0 ≤ (2:ℝ) by norm_num) hL)
    (hlKm.sub hl₀m) hl hη
  have hp₃ := bounded_multiplier_lpNorm P hL hl₀m hl₀ hη
  have hmeq : mK-m₀ = (mK-mFit) + (mFit-m₀) := by
    ext x
    simp only [Pi.sub_apply, Pi.add_apply]
    ring
  have hmLp : MemLp (mK-m₀) 2 P := hmeq ▸ (hmFit.add hm₀)
  have hp₄ := bounded_multiplier_lpNorm P hL hlKm hlK hmLp
  have ht₄ : L₂(P, fun x ↦ lK x*(mK x-m₀ x)) ≤
      L*(L₂(P,mK-mFit)+L₂(P,mFit-m₀)) := by
    refine hp₄.2.trans (mul_le_mul_of_nonneg_left ?_ hL)
    rw [hmeq]
    exact lpNorm_add_le hmFit (by norm_num)
  have ht : (fun x ↦ (lK x * (ηK x+mK x)+uK x) - (l₀ x * (η₀ x+m₀ x)+u₀ x)) =
      (fun x ↦ (lK x-l₀ x)*(η₀ x+m₀ x)) +
      (fun x ↦ (lK-l₀) x*(ηK-η₀) x) +
      (fun x ↦ l₀ x*(ηK x-η₀ x)) +
      (fun x ↦ lK x*(mK-m₀) x) + (uK-u₀) := by
    ext x
    simp only [Pi.add_apply, Pi.sub_apply]
    exact endpoint_five_term_identity _ _ _ _ _ _ _ _
  refine ⟨?_, lpNorm_sq_le_mul hC hp₁.2, lpNorm_sq_le_mul (by positivity) hp₂.2,
    lpNorm_sq_le_mul hL hp₃.2, ?_⟩
  · rw [ht]
    exact ((((hp₁.1.add hp₂.1).add hp₃.1).add hp₄.1).add hu)
  · rw [← mul_pow]
    exact (sq_le_sq₀ lpNorm_nonneg (mul_nonneg hL (add_nonneg lpNorm_nonneg lpNorm_nonneg))).mpr ht₄
end ITBoundArxivV3Terms.RatesV3
#print axioms ITBoundArxivV3Terms.RatesV3.endpoint_five_term_L2

open MeasureTheory ProbabilityTheory Filter Set
open scoped BigOperators ProbabilityTheory Topology

namespace ITBoundArxivV3Terms.V4DriftAudit
noncomputable section
set_option maxHeartbeats 1000000

theorem radius_first_order_remainder (B B' B₂ : ℝ → ℝ)
    {l u p q M : ℝ} (hM : 0 ≤ M) (hp : p ∈ Icc l u) (hq : q ∈ Icc l u)
    (hB : ∀ z ∈ Icc l u, HasDerivAt B (B' z) z)
    (hB' : ∀ z ∈ Icc l u, HasDerivAt B' (B₂ z) z)
    (bound : ∀ z ∈ Icc l u, |B₂ z| ≤ M) :
    |B q - B p - B' q * (q - p)| ≤ M * (q - p) ^ 2 := by
  have pqI : uIcc q p ⊆ Icc l u :=
    Icc_subset_Icc (le_min hq.1 hp.1) (max_le hq.2 hp.2)
  let F (z : ℝ) := B z - B q - B' q * (z - q)
  have derivF (z : ℝ) (hz : z ∈ uIcc q p) :
      HasDerivWithinAt F (B' z - B' q) (uIcc q p) z := by
    have hlinear : HasDerivAt (fun t : ℝ => B' q * (t - q)) (B' q) z := by
      simpa using (((hasDerivAt_id' z).sub_const q).const_mul (B' q))
    exact (((hB z (pqI hz)).sub_const (B q)).sub hlinear).hasDerivWithinAt
  have dist_le (z : ℝ) (hz : z ∈ uIcc q p) : |z - q| ≤ |p - q| := by
    by_cases hqp : q ≤ p
    · rw [uIcc_of_le hqp] at hz
      rw [abs_of_nonneg (sub_nonneg.mpr hz.1), abs_of_nonneg (sub_nonneg.mpr hqp)]
      linarith [hz.2]
    · have hpq : p ≤ q := (le_of_not_ge hqp)
      rw [uIcc_of_ge hpq] at hz
      rw [abs_of_nonpos (sub_nonpos.mpr hz.2), abs_of_nonpos (sub_nonpos.mpr hpq)]
      linarith [hz.1]
  have db (z : ℝ) (hz : z ∈ uIcc q p) : ‖B' z - B' q‖ ≤ M * |p - q| := by
    have hz' := pqI hz
    have hstep := Convex.norm_image_sub_le_of_norm_hasDerivWithin_le
      (fun t ht => (hB' t ht).hasDerivWithinAt)
      (fun t ht => by simpa only [Real.norm_eq_abs] using bound t ht)
      (convex_Icc l u) hq hz'
    exact hstep.trans (mul_le_mul_of_nonneg_left (by simpa only [Real.norm_eq_abs] using dist_le z hz) hM)
  have h := Convex.norm_image_sub_le_of_norm_hasDerivWithin_le derivF db
    (convex_uIcc q p) left_mem_uIcc right_mem_uIcc
  rw [Real.norm_eq_abs, Real.norm_eq_abs] at h
  have h' : |B p - B q - B' q * (p - q)| ≤ M * (p - q)^2 := by
    have hm : M * |p - q| * |p - q| = M * (p - q)^2 := by
      rw [mul_assoc, ← pow_two, sq_abs]
    rw [hm] at h
    simpa [F] using h
  rw [show B q - B p - B' q * (q - p) = -(B p - B q - B' q * (p - q)) by ring,
    abs_neg, show (q - p)^2 = (p - q)^2 by ring]
  exact h'

theorem radius_regularity_data {c : ℝ} {B : ℝ → ℝ}
    (h : RatesV3.RadiusRegularity c B) :
    ∃ M₁ M₂ : ℝ, 0 ≤ M₁ ∧ 0 ≤ M₂ ∧
    (∀ z ∈ Icc c (1 - c), HasDerivAt B (deriv B z) z) ∧
    (∀ z ∈ Icc c (1 - c), HasDerivAt (deriv B) (deriv (deriv B) z) z) ∧
    (∀ z ∈ Icc c (1 - c), |deriv B z| ≤ M₁) ∧
    (∀ z ∈ Icc c (1 - c), |deriv (deriv B) z| ≤ M₂) := by
  obtain ⟨⟨S, hS, sub, smooth⟩, M, bound⟩ := h
  refine ⟨max M 0, max M 0, le_max_right _ _, le_max_right _ _, ?_, ?_, ?_, ?_⟩
  · intro z hz
    exact ((smooth.contDiffAt (hS.mem_nhds (sub hz))).differentiableAt (by norm_num)).hasDerivAt
  · intro z hz
    have hs : ContDiffAt ℝ 2 B z := smooth.contDiffAt (hS.mem_nhds (sub hz))
    have hds : ContDiffAt ℝ 1 (deriv B) z := hs.derivWithin (by norm_num)
    exact hds.differentiableAt_one.hasDerivAt
  · intro z hz
    have := bound z hz
    exact (show |deriv B z| ≤ M by linarith [abs_nonneg (B z), abs_nonneg (deriv (deriv B) z)]).trans
      (le_max_left _ _)
  · intro z hz
    have := bound z hz
    exact (show |deriv (deriv B) z| ≤ M by linarith [abs_nonneg (B z), abs_nonneg (deriv B z)]).trans
      (le_max_left _ _)

variable {A X Y : Type*} [Fintype A] [DecidableEq A]
  [MeasurableSpace A] [MeasurableSingletonClass A] [MeasurableSpace X] [MeasurableSpace Y]
  (μ : Measure X) [SFinite μ] (γ : Kernel X A) [IsMarkovKernel γ]
  (κ : Kernel (X × A) Y) [IsMarkovKernel κ]

def trueScore (a : A) (x : X) : ℝ := (γ x).real {a}

def jointRisk (B B' gStar : ℝ → ℝ) (φ : Y → ℝ)
    (h u q : RiskV3.Nuisance A X) : ℝ :=
  ∫ v, RiskV3.debiasedLoss B B' gStar φ h u q (V4RiskAudit.asObs v) ∂((μ ⊗ₘ γ) ⊗ₘ κ)

def armDrift (B B' : ℝ → ℝ) (h q : RiskV3.Nuisance A X) (a : A) (x : X) : ℝ :=
  RiskV3.scale h a x * (RiskV3.radiusPart B B' (trueScore γ a x) (q a x) -
    RiskV3.radiusPart B B' (trueScore γ a x) (trueScore γ a x))

def squaredScoreDistance (q : RiskV3.Nuisance A X) : ℝ :=
  ∫ x, ∑ a, (q a x - trueScore γ a x)^2 ∂μ

theorem jointRisk_difference (B B' gStar : ℝ → ℝ) (φ : Y → ℝ)
    (h u q : RiskV3.Nuisance A X)
    (hq : Integrable (fun v ↦ RiskV3.debiasedLoss B B' gStar φ h u q (V4RiskAudit.asObs v))
      ((μ ⊗ₘ γ) ⊗ₘ κ))
    (hp : Integrable (fun v ↦ RiskV3.debiasedLoss B B' gStar φ h u (trueScore γ) (V4RiskAudit.asObs v))
      ((μ ⊗ₘ γ) ⊗ₘ κ)) :
    (jointRisk μ γ κ B B' gStar φ h u q - jointRisk μ γ κ B B' gStar φ h u (trueScore γ) =
      ∫ x, ∑ a, armDrift γ B B' h q a x ∂μ) ∧
    Integrable (fun x ↦ ∑ a, armDrift γ B B' h q a x) μ := by
  let p := trueScore γ
  let F (v : (X × A) × Y) :=
    RiskV3.debiasedLoss B B' gStar φ h u q (V4RiskAudit.asObs v) -
    RiskV3.debiasedLoss B B' gStar φ h u p (V4RiskAudit.asObs v)
  have hF : Integrable F ((μ ⊗ₘ γ) ⊗ₘ κ) := hq.sub hp
  let L (s : RiskV3.Nuisance A X) (a : A) (x : X) :=
    RiskV3.scale h a x * B (s a x) + RiskV3.biasCorrection B' h s a x
  have hc (x : X) (a : A) : (∫ y, F ((x, a), y) ∂κ (x, a)) = L q a x - L p a x := by
    have hf : (fun y ↦ F ((x, a), y)) = (fun _ : Y ↦ L q a x - L p a x) := by
      funext y
      simp only [F, L, RiskV3.debiasedLoss, RiskV3.dualLoss, V4RiskAudit.asObs]
      ring
    rw [hf, integral_const]
    simp
  have hsum (x : X) (s : RiskV3.Nuisance A X) :
      (∑ a, p a x * L s a x) =
      ∑ a, RiskV3.scale h a x * RiskV3.radiusPart B B' (p a x) (s a x) := by
    simpa only [L, RiskV3.reducedRisk, Pi.zero_apply, zero_add, mul_zero] using
      RiskV3.reducedRisk_eq_armAverage B B' (0 : RiskV3.Nuisance A X) h p s x
        (V4RiskAudit.finite_arm_propensity_sums_to_one γ x)
  have hcond (x : X) :
      (∑ a, p a x * (∫ y, F ((x,a), y) ∂κ (x,a))) = ∑ a, armDrift γ B B' h q a x := by
    simp_rw [hc, mul_sub]
    rw [Finset.sum_sub_distrib, hsum, hsum]
    simp only [armDrift, mul_sub, Finset.sum_sub_distrib]
    rfl
  constructor
  · unfold jointRisk
    rw [← integral_sub hq hp]
    change (∫ v, F v ∂((μ ⊗ₘ γ) ⊗ₘ κ)) = _
    rw [V4RiskAudit.finite_arm_kernel_tower μ γ κ F hF]
    exact integral_congr_ae (Filter.Eventually.of_forall hcond)
  · have hx := hF.integral_compProd.integral_compProd
    apply hx.congr
    change (fun x ↦ ∫ a, ∫ y, F ((x,a), y) ∂κ (x,a) ∂γ x) =ᵐ[μ]
      (fun x ↦ ∑ a, armDrift γ B B' h q a x)
    apply Filter.Eventually.of_forall
    intro x
    change (∫ a, ∫ y, F ((x,a), y) ∂κ (x,a) ∂γ x) = _
    rw [integral_fintype (f := fun a ↦ ∫ y, F ((x,a), y) ∂κ (x,a)) Integrable.of_finite]
    simpa only [smul_eq_mul, p, trueScore] using hcond x

theorem jointRisk_drift_bound (B gStar : ℝ → ℝ) (φ : Y → ℝ)
    (h u q : RiskV3.Nuisance A X) {c W M₁ M₂ : ℝ}
    (hc : 0 < c) (hW : 0 ≤ W) (hM₁ : 0 ≤ M₁) (hM₂ : 0 ≤ M₂)
    (hB : ∀ z ∈ Icc c (1 - c), HasDerivAt B (deriv B z) z)
    (hB' : ∀ z ∈ Icc c (1 - c), HasDerivAt (deriv B) (deriv (deriv B) z) z)
    (bound₁ : ∀ z ∈ Icc c (1 - c), |deriv B z| ≤ M₁)
    (bound₂ : ∀ z ∈ Icc c (1 - c), |deriv (deriv B) z| ≤ M₂)
    (hoverlap : ∀ᵐ x ∂μ, ∀ a, trueScore γ a x ∈ Icc c (1 - c) ∧
      q a x ∈ Icc c (1 - c) ∧ RiskV3.scale h a x ≤ W)
    (hε : Integrable (fun x ↦ ∑ a, (q a x - trueScore γ a x)^2) μ)
    (hq : Integrable (fun v ↦ RiskV3.debiasedLoss B (deriv B) gStar φ h u q (V4RiskAudit.asObs v))
      ((μ ⊗ₘ γ) ⊗ₘ κ))
    (hp : Integrable (fun v ↦ RiskV3.debiasedLoss B (deriv B) gStar φ h u (trueScore γ) (V4RiskAudit.asObs v))
      ((μ ⊗ₘ γ) ⊗ₘ κ)) :
    |jointRisk μ γ κ B (deriv B) gStar φ h u q -
      jointRisk μ γ κ B (deriv B) gStar φ h u (trueScore γ)| ≤
        W * (M₂ + M₁) * squaredScoreDistance μ γ q := by
  obtain ⟨ht, hi⟩ := jointRisk_difference μ γ κ B (deriv B) gStar φ h u q hq hp
  let C := W * (M₂ + M₁)
  have hC : 0 ≤ C := by dsimp [C]; positivity
  have hpoint : ∀ᵐ x ∂μ, |∑ a, armDrift γ B (deriv B) h q a x| ≤
      C * ∑ a, (q a x - trueScore γ a x)^2 := by
    filter_upwards [hoverlap] with x hx
    refine (Finset.abs_sum_le_sum_abs _ _).trans ?_
    rw [Finset.mul_sum]
    apply Finset.sum_le_sum
    intro a ha
    rcases hx a with ⟨ha₀, ha₁, hw⟩
    let p := trueScore γ a x
    let z := q a x
    let w := RiskV3.scale h a x
    have hp₀ : 0 ≤ p := hc.le.trans ha₀.1
    have hp₁ : p ≤ 1 := ha₀.2.trans (by linarith)
    have hTaylor := radius_first_order_remainder B (deriv B) (deriv (deriv B))
      hM₂ ha₀ ha₁ hB hB' bound₂
    have hw₀ : 0 ≤ w := (RiskV3.scale_pos h a x).le
    have hD : armDrift γ B (deriv B) h q a x =
        w * (p * (B z - B p) + z * deriv B z * (p - z)) := by
      unfold armDrift RiskV3.radiusPart
      dsimp only [p, z, w]
      ring
    rw [hD]
    calc
      _ ≤ w * (p * M₂ + M₁) * (z - p)^2 :=
        RatesV3.conditional_shift_le B (deriv B) p z w M₂ M₁
          hp₀ hw₀ hTaylor (bound₁ z ha₁)
      _ ≤ C * (z - p)^2 := by
        apply mul_le_mul_of_nonneg_right _ (sq_nonneg _)
        apply mul_le_mul hw _ (by positivity) hW
        exact add_le_add (by simpa only [one_mul] using mul_le_mul_of_nonneg_right hp₁ hM₂) le_rfl
  rw [ht]
  calc
    _ ≤ ∫ x, |∑ a, armDrift γ B (deriv B) h q a x| ∂μ := by
      simpa only [Real.norm_eq_abs] using
        (norm_integral_le_integral_norm (μ := μ) (fun x ↦ ∑ a, armDrift γ B (deriv B) h q a x))
    _ ≤ ∫ x, C * ∑ a, (q a x - trueScore γ a x)^2 ∂μ :=
      integral_mono_ae (by simpa only [Real.norm_eq_abs] using hi.norm) (hε.const_mul C) hpoint
    _ = _ := by rw [integral_const_mul]; rfl

def scoreDistance (q : RiskV3.Nuisance A X) : ℝ :=
  Real.sqrt (squaredScoreDistance μ γ q)

omit [DecidableEq A] [MeasurableSingletonClass A] [SFinite μ] [IsMarkovKernel γ] in
theorem scoreDistance_sq (q : RiskV3.Nuisance A X) :
    scoreDistance μ γ q ^ 2 = squaredScoreDistance μ γ q := by
  apply Real.sq_sqrt
  unfold squaredScoreDistance
  exact integral_nonneg fun x ↦ Finset.sum_nonneg (fun a _ ↦ sq_nonneg _)

def ScoresInOverlap (c : ℝ) : Set (RiskV3.Nuisance A X) :=
  {q | ∀ᵐ x ∂μ, ∀ a, q a x ∈ Icc c (1 - c)}

omit [Fintype A] [DecidableEq A] [MeasurableSingletonClass A] [SFinite μ] [IsMarkovKernel γ] in
theorem aemeasurable_trueScore (a : A) [MeasurableSingletonClass A] :
    AEMeasurable (trueScore γ a) μ := by
  exact (ENNReal.measurable_toReal.comp (γ.measurable_coe (measurableSet_singleton a))).aemeasurable

omit [DecidableEq A] [SFinite μ] [IsMarkovKernel γ] in
theorem scoreDistance_integrable [IsFiniteMeasure μ]
    (q : RiskV3.Nuisance A X) {c : ℝ} (hc : 0 < c)
    (hqm : ∀ a, AEMeasurable (q a) μ) (hp : trueScore γ ∈ ScoresInOverlap μ c)
    (hq : q ∈ ScoresInOverlap μ c) :
    Integrable (fun x ↦ ∑ a, (q a x - trueScore γ a x)^2) μ := by
  apply integrable_finsetSum
  intro a ha
  have hm := (((hqm a).sub (aemeasurable_trueScore μ γ a)).pow_const 2).aestronglyMeasurable
  apply Integrable.of_bound hm 1
  filter_upwards [hp, hq] with x hx₀ hx₁
  have hl := (hx₁ a).1
  have hr := (hx₁ a).2
  have hl' := (hx₀ a).1
  have hr' := (hx₀ a).2
  have h₁ : 0 ≤ 1 - (q a x - trueScore γ a x) := by linarith
  have h₂ : 0 ≤ 1 + (q a x - trueScore γ a x) := by linarith
  rw [Real.norm_eq_abs, abs_of_nonneg (sq_nonneg _)]
  change (q a x - trueScore γ a x)^2 ≤ 1
  nlinarith only [mul_nonneg h₁ h₂]

variable {Ω Θ : Type*} [MeasurableSpace Ω] [NormedAddCommGroup Θ] [NormedSpace ℝ Θ]

omit [MeasurableSingletonClass A] in
/-- Pointwise-overlap measurable score versions suffice for a loss depending on
the fitted score only at the observed covariate. -/
private theorem memLp_debiasedLoss_of_ae_overlap
    (B gStar : ℝ → ℝ) (φ : Y → ℝ) (h u q : RiskV3.Nuisance A X)
    {c : ℝ} (hc : c ≤ 1 - c) (hq : q ∈ ScoresInOverlap μ c)
    (hqm : ∀ a, AEMeasurable (q a) μ)
    (loss : ∀ q' : RiskV3.Nuisance A X, (∀ a, Measurable (q' a)) →
      (∀ a x, q' a x ∈ Icc c (1 - c)) →
      MemLp (fun v ↦ RiskV3.debiasedLoss B (deriv B) gStar φ h u q'
        (V4RiskAudit.asObs v)) 2 ((μ ⊗ₘ γ) ⊗ₘ κ)) :
    MemLp (fun v ↦ RiskV3.debiasedLoss B (deriv B) gStar φ h u q
      (V4RiskAudit.asObs v)) 2 ((μ ⊗ₘ γ) ⊗ₘ κ) := by
  let q' : RiskV3.Nuisance A X := fun a x ↦ max c (min (1 - c) ((hqm a).mk (q a) x))
  have hq'm (a : A) : Measurable (q' a) :=
    measurable_const.max (measurable_const.min (hqm a).measurable_mk)
  have hq' (a : A) (x : X) : q' a x ∈ Icc c (1 - c) :=
    ⟨le_max_left _ _, max_le hc (min_le_left _ _)⟩
  have hm : ∀ᵐ x ∂μ, ∀ a, q a x = (hqm a).mk (q a) x :=
    ae_all_iff.mpr fun a ↦ (hqm a).ae_eq_mk
  have heq : ∀ᵐ x ∂μ, ∀ a, q a x = q' a x := by
    filter_upwards [hq, hm] with x hov hmk a
    simp only [q', ← hmk a, min_eq_right (hov a).2, max_eq_right (hov a).1]
  have hmap : Measure.map (fun z : (X × A) × Y ↦ z.1.1) ((μ ⊗ₘ γ) ⊗ₘ κ) = μ := by
    rw [show (fun z : (X × A) × Y ↦ z.1.1) = Prod.fst ∘ Prod.fst from rfl,
      ← Measure.map_map measurable_fst measurable_fst]
    change ((μ ⊗ₘ γ) ⊗ₘ κ).fst.fst = μ
    rw [Measure.fst_compProd, Measure.fst_compProd]
  have heq_obs : ∀ᵐ z ∂((μ ⊗ₘ γ) ⊗ₘ κ), ∀ a, q a z.1.1 = q' a z.1.1 :=
    ae_of_ae_map (measurable_fst.comp measurable_fst).aemeasurable (hmap.symm ▸ heq)
  refine (memLp_congr_ae ?_).2 (loss q' hq'm hq')
  filter_upwards [heq_obs] with v hv
  simp only [RiskV3.debiasedLoss, RiskV3.dualLoss, RiskV3.biasCorrection, V4RiskAudit.asObs]
  simp_rw [hv]

omit [NormedSpace ℝ Θ] in
theorem eq54_from_kernel_and_quadratic_growth [IsProbabilityMeasure μ] (P : Measure Ω)
    (B gStar : ℝ → ℝ) (φ : Y → ℝ) (h u : Θ → RiskV3.Nuisance A X)
    (empirical : ℕ → Ω → Θ → ℝ) (fit : ℕ → Ω → Θ)
    (qHat : ℕ → Ω → RiskV3.Nuisance A X) (θ₀ : Θ) (D near : Set Θ)
    (E : ℕ → Set Ω) (r : ℕ → ℝ) {c W k : ℝ}
    (hc : 0 < c) (hr : ∀ n, 0 ≤ r n) (hW : 0 ≤ W)
    (hθ₀ : θ₀ ∈ near) (hnear : near ⊆ D) (hE : RatesV3.HighProbability P E)
    (hfit : ∀ n w, w ∈ E n →
      fit n w ∈ near ∧ RatesV3.IsRiskMin D (empirical n w) (fit n w))
    (hp : trueScore γ ∈ ScoresInOverlap μ c)
    (hq : ∀ n w, w ∈ E n → qHat n w ∈ ScoresInOverlap μ c)
    (hqm : ∀ n w, w ∈ E n → ∀ a, AEMeasurable (qHat n w a) μ)
    (hweight : ∀ θ ∈ near, ∀ᵐ x ∂μ, ∀ a, RiskV3.scale (h θ) a x ≤ W)
    (radius : RatesV3.RadiusRegularity c B)
    (loss : ∀ θ ∈ near, ∀ q ∈ ScoresInOverlap μ c,
      (∀ a, AEMeasurable (q a) μ) → Integrable (fun v ↦ RiskV3.debiasedLoss B (deriv B) gStar φ (h θ) (u θ) q
        (V4RiskAudit.asObs v)) ((μ ⊗ₘ γ) ⊗ₘ κ))
    (dev : RatesV3.UniformDeviation P D empirical
      (fun n w θ ↦ jointRisk μ γ κ B (deriv B) gStar φ (h θ) (u θ) (qHat n w))
      RatesV3.inverseSquareRoot)
    (growth : RatesV3.LocalQuadraticGrowth near
      (fun θ ↦ jointRisk μ γ κ B (deriv B) gStar φ (h θ) (u θ) (trueScore γ)) θ₀ k)
    (propRate : RatesV3.Op P (fun n w ↦ scoreDistance μ γ (qHat n w)) r) :
    RatesV3.ConditionalParameterRate P (fun n w ↦ ‖fit n w - θ₀‖ ^ 2) r := by
  obtain ⟨M₁, M₂, hM₁, hM₂, hB, hB', bound₁, bound₂⟩ := radius_regularity_data radius
  refine RatesV3.eq54_of_conditional_inputs (C := W * (M₂ + M₁)) (by positivity)
    hr hθ₀ hnear hE hfit dev growth ?_ propRate
  intro n w hw θ hθ
  have hoverlap : ∀ᵐ x ∂μ, ∀ a, trueScore γ a x ∈ Icc c (1 - c) ∧
      qHat n w a x ∈ Icc c (1 - c) ∧ RiskV3.scale (h θ) a x ≤ W := by
    filter_upwards [hp, hq n w hw, hweight θ hθ] with x hp' hq' hw'
    exact fun a ↦ ⟨hp' a, hq' a, hw' a⟩
  rw [scoreDistance_sq]
  exact jointRisk_drift_bound μ γ κ B gStar φ (h θ) (u θ) (qHat n w)
    hc hW hM₁ hM₂ hB hB' bound₁ bound₂ hoverlap
    (scoreDistance_integrable μ γ (qHat n w) hc (hqm n w hw) hp (hq n w hw))
    (loss θ hθ (qHat n w) (hq n w hw) (hqm n w hw))
    (loss θ hθ (trueScore γ) hp (fun a => aemeasurable_trueScore μ γ a))

end
end ITBoundArxivV3Terms.V4DriftAudit

#print axioms ITBoundArxivV3Terms.V4DriftAudit.radius_first_order_remainder
#print axioms ITBoundArxivV3Terms.V4DriftAudit.jointRisk_difference
#print axioms ITBoundArxivV3Terms.V4DriftAudit.jointRisk_drift_bound

#print axioms ITBoundArxivV3Terms.V4DriftAudit.eq54_from_kernel_and_quadratic_growth

namespace ITBoundArxivV3Terms.RatesV3
open Filter
open scoped Topology

theorem localQuadraticGrowth_of_hessian_and_minimizer
    {Θ : Type*} [NormedAddCommGroup Θ] [NormedSpace ℝ Θ]
    {D near : Set Θ} {R : Θ → ℝ} {θ₀ : Θ} {κ₁ κ₂ : ℝ}
    (hess : HessianRegularity near R κ₁ κ₂) (h0 : θ₀ ∈ near)
    (hnear : near ⊆ D) (hmin : IsRiskMin D R θ₀) :
    LocalQuadraticGrowth near R θ₀ κ₁ := by
  have hlocal : IsLocalMin R θ₀ := by
    filter_upwards [hess.1.mem_nhds h0] with θ hθ
    exact hmin.2 θ (hnear hθ)
  exact ⟨hess.2.2.2.1, fun θ hθ ↦ (local_quadratic_of_hessian hess hlocal h0 hθ).1⟩
end ITBoundArxivV3Terms.RatesV3
#print axioms ITBoundArxivV3Terms.RatesV3.localQuadraticGrowth_of_hessian_and_minimizer

namespace ITBoundArxivV3Terms.V4DriftAudit
open MeasureTheory ProbabilityTheory
open scoped ProbabilityTheory

variable {A X Y : Type*} [Fintype A] [DecidableEq A]
  [MeasurableSpace A] [MeasurableSingletonClass A] [MeasurableSpace X] [MeasurableSpace Y]
  (μ : Measure X) [SFinite μ] (γ : Kernel X A) [IsMarkovKernel γ]
  (κ : Kernel (X × A) Y) [IsMarkovKernel κ]

variable {Ω Θ : Type*} [MeasurableSpace Ω] [NormedAddCommGroup Θ] [NormedSpace ℝ Θ]

theorem eq54_from_kernel_and_hessian [IsProbabilityMeasure μ] (P : Measure Ω)
    (B gStar : ℝ → ℝ) (φ : Y → ℝ) (h u : Θ → RiskV3.Nuisance A X)
    (empirical : ℕ → Ω → Θ → ℝ) (fit : ℕ → Ω → Θ)
    (qHat : ℕ → Ω → RiskV3.Nuisance A X) (θ₀ : Θ) (D near : Set Θ)
    (E : ℕ → Set Ω) (r : ℕ → ℝ) {c W k₁ k₂ : ℝ}
    (hc : 0 < c) (hc' : c ≤ 1 - c) (hr : ∀ n, 0 ≤ r n) (hW : 0 ≤ W)
    (hθ₀ : θ₀ ∈ near) (hnear : near ⊆ D) (hE : RatesV3.HighProbability P E)
    (hfit : ∀ n w, w ∈ E n →
      fit n w ∈ near ∧ RatesV3.IsRiskMin D (empirical n w) (fit n w))
    (hp : trueScore γ ∈ ScoresInOverlap μ c)
    (hq : ∀ n w, w ∈ E n → qHat n w ∈ ScoresInOverlap μ c)
    (hqm : ∀ n w, w ∈ E n → ∀ a, AEMeasurable (qHat n w a) μ)
    (hweight : ∀ θ ∈ near, ∀ᵐ x ∂μ, ∀ a, RiskV3.scale (h θ) a x ≤ W)
    (radius : RatesV3.RadiusRegularity c B)
    (loss : ∀ θ ∈ D, ∀ q : RiskV3.Nuisance A X, (∀ a, Measurable (q a)) →
      (∀ a x, q a x ∈ Icc c (1 - c)) →
      MemLp (fun v ↦ RiskV3.debiasedLoss B (deriv B) gStar φ (h θ) (u θ) q
        (V4RiskAudit.asObs v)) 2 ((μ ⊗ₘ γ) ⊗ₘ κ))
    (dev : RatesV3.UniformDeviation P D empirical
      (fun n w θ ↦ jointRisk μ γ κ B (deriv B) gStar φ (h θ) (u θ) (qHat n w))
      RatesV3.inverseSquareRoot)
    (hessian : RatesV3.HessianRegularity near
      (fun θ ↦ jointRisk μ γ κ B (deriv B) gStar φ (h θ) (u θ) (trueScore γ)) k₁ k₂)
    (populationMin : RatesV3.IsRiskMin D
      (fun θ ↦ jointRisk μ γ κ B (deriv B) gStar φ (h θ) (u θ) (trueScore γ)) θ₀)
    (propRate : RatesV3.Op P (fun n w ↦ scoreDistance μ γ (qHat n w)) r) :
    RatesV3.ConditionalParameterRate P (fun n w ↦ ‖fit n w - θ₀‖ ^ 2) r := by
  have growth := RatesV3.localQuadraticGrowth_of_hessian_and_minimizer
    hessian hθ₀ hnear populationMin
  exact eq54_from_kernel_and_quadratic_growth μ γ κ P B gStar φ h u
    empirical fit qHat θ₀ D near E r hc hr hW hθ₀ hnear hE hfit hp hq hqm
    hweight radius (fun θ hθ q hqOverlap hqMeas =>
      (memLp_debiasedLoss_of_ae_overlap μ γ κ B gStar φ (h θ) (u θ) q hc'
        hqOverlap hqMeas (loss θ (hnear hθ))).integrable (by norm_num)) dev growth propRate
end ITBoundArxivV3Terms.V4DriftAudit

#print axioms ITBoundArxivV3Terms.V4DriftAudit.eq54_from_kernel_and_hessian

namespace ITBoundArxivV3Terms.RatesV3
open MeasureTheory Filter Set
open scoped ENNReal NNReal
variable {Y : Type*} [MeasurableSpace Y]

theorem lpNorm_le_of_ae_mul_abs (P : Measure Y) {g h : Y → ℝ} {p : ℝ≥0∞} {C : ℝ}
    (hC : 0 ≤ C) (hg : AEStronglyMeasurable g P) (hh : MemLp h p P)
    (hdom : ∀ᵐ y ∂P, |g y| ≤ C * |h y|) :
    MemLp g p P ∧ lpNorm g p P ≤ C * lpNorm h p P := by
  have hdom' : ∀ᵐ y ∂P, ‖g y‖ ≤ ‖(C • h) y‖ := by
    filter_upwards [hdom] with y hy
    change ‖g y‖ ≤ ‖C * h y‖
    simpa only [Real.norm_eq_abs, abs_mul, abs_of_nonneg hC] using hy
  have hCLp := hh.const_smul C
  refine ⟨hCLp.mono hg hdom', ?_⟩
  calc
    lpNorm g p P ≤ lpNorm (C • h) p P :=
      ENNReal.toReal_mono hCLp.eLpNorm_ne_top (eLpNorm_mono_ae hg hdom')
    _ = C * lpNorm h p P := by
      rw [← toReal_eLpNorm, eLpNorm_const_smul, ENNReal.toReal_mul, toReal_eNorm,
        Real.norm_eq_abs, abs_of_nonneg hC, toReal_eLpNorm]

theorem endpoint_lambda_L2 (P : Measure Y) [IsProbabilityMeasure P] {h₀ hK : Y → ℝ} {M D : ℝ}
    (hD : 0 ≤ D) (h₀m : AEStronglyMeasurable h₀ P) (hKm : AEStronglyMeasurable hK P)
    (h₀M : ∀ᵐ y ∂P, h₀ y ≤ M) (hKM : ∀ᵐ y ∂P, hK y ≤ M)
    (hDiff : ∀ᵐ y ∂P, |hK y - h₀ y| ≤ D) :
    MemLp (fun y ↦ Real.exp (hK y) - Real.exp (h₀ y)) 2 P ∧
    lpNorm (fun y ↦ Real.exp (hK y) - Real.exp (h₀ y)) 2 P ≤ Real.exp M * D := by
  have hExp : AEStronglyMeasurable (fun y ↦ Real.exp (hK y) - Real.exp (h₀ y)) P :=
    (Real.continuous_exp.comp_aestronglyMeasurable hKm).sub
      (Real.continuous_exp.comp_aestronglyMeasurable h₀m)
  have hB : ∀ᵐ y ∂P, |Real.exp (hK y) - Real.exp (h₀ y)| ≤ Real.exp M * |(fun _ : Y ↦ D) y| := by
    filter_upwards [h₀M, hKM, hDiff] with y h0 hk hD'
    rw [abs_of_nonneg hD]
    exact (abs_exp_sub_exp_le_of_le _ _ _ hk h0).trans
      (mul_le_mul_of_nonneg_left hD' (Real.exp_nonneg _))
  have h := lpNorm_le_of_ae_mul_abs P (Real.exp_nonneg _) hExp
    (memLp_const D : MemLp (fun _ : Y ↦ D) 2 P) hB
  have hnorm : lpNorm (fun _ : Y ↦ D) 2 P = D := by
    rw [lpNorm_const' (by norm_num) (by simp)]
    simp [Real.norm_eq_abs, abs_of_nonneg hD, Measure.real]
  simpa only [hnorm] using h

theorem endpoint_radius_L2 (P : Measure Y) {eK e₀ : Y → ℝ} {radius : ℝ → ℝ}
    {I : Set ℝ} {L : ℝ≥0} (hI : MeasurableSet I)
    (hLip : LipschitzOnWith L radius I)
    (heKm : AEStronglyMeasurable eK P) (he₀m : AEStronglyMeasurable e₀ P)
    (hK : ∀ᵐ y ∂P, eK y ∈ I) (h₀ : ∀ᵐ y ∂P, e₀ y ∈ I)
    (he : MemLp (eK - e₀) 2 P) :
    MemLp (fun y ↦ radius (eK y) - radius (e₀ y)) 2 P ∧
    lpNorm (fun y ↦ radius (eK y) - radius (e₀ y)) 2 P ≤ (L : ℝ) * lpNorm (eK - e₀) 2 P := by
  classical
  let r := I.piecewise radius (fun _ ↦ (0 : ℝ))
  have hr : Measurable r :=
    hLip.continuousOn.measurable_piecewise continuousOn_const hI
  have hmeas {e : Y → ℝ} (hm : AEStronglyMeasurable e P) (hmem : ∀ᵐ y ∂P, e y ∈ I) :
      AEStronglyMeasurable (fun y ↦ radius (e y)) P := by
    apply (hr.comp_aemeasurable hm.aemeasurable).aestronglyMeasurable.congr
    filter_upwards [hmem] with y hy
    change I.piecewise radius (fun _ ↦ (0 : ℝ)) (e y) = radius (e y)
    exact Set.piecewise_eq_of_mem I radius (fun _ ↦ (0 : ℝ)) hy
  apply lpNorm_le_of_ae_mul_abs P L.coe_nonneg ((hmeas heKm hK).sub (hmeas he₀m h₀)) he
  filter_upwards [hK, h₀] with y hk h0
  simpa only [Real.dist_eq, Pi.sub_apply] using hLip.dist_le_mul _ hk _ h0
end ITBoundArxivV3Terms.RatesV3
#print axioms ITBoundArxivV3Terms.RatesV3.endpoint_lambda_L2
#print axioms ITBoundArxivV3Terms.RatesV3.endpoint_radius_L2

open MeasureTheory ProbabilityTheory Filter Set
open scoped BigOperators ProbabilityTheory Topology

namespace ITBoundArxivV3Terms.V4EndpointRate
noncomputable section
set_option maxHeartbeats 1000000

variable {A X : Type*} [Fintype A] [MeasurableSpace A] [MeasurableSingletonClass A]
  [MeasurableSpace X] (μ : Measure X) [IsProbabilityMeasure μ]
  (γ : Kernel X A) [IsMarkovKernel γ]

def armEval (q : RiskV3.Nuisance A X) (z : X × A) : ℝ := q z.2 z.1

private theorem measurable_armEval (q : RiskV3.Nuisance A X) (hq : ∀ a, Measurable (q a)) :
    Measurable (armEval q) := by
  intro s hs
  have hset : armEval q ⁻¹' s = ⋃ a, ((q a) ⁻¹' s) ×ˢ ({a} : Set A) := by
    ext z
    constructor
    · intro hz
      exact mem_iUnion.mpr ⟨z.2, hz, rfl⟩
    · rintro hz
      obtain ⟨a, h₁, h₂⟩ := mem_iUnion.mp hz
      have h₂' : z.2 = a := h₂
      change q z.2 z.1 ∈ s
      change q a z.1 ∈ s at h₁
      simpa only [h₂'] using h₁
  rw [hset]
  exact MeasurableSet.iUnion (fun a => (hq a hs).prod (measurableSet_singleton a))

omit [Fintype A] [MeasurableSingletonClass A] in
theorem ae_pullback_fst {p : X → Prop} (h : ∀ᵐ x ∂μ, p x) :
    ∀ᵐ z ∂μ ⊗ₘ γ, p z.1 := by
  apply ae_of_ae_map measurable_fst.aemeasurable
  change ∀ᵐ x ∂(μ ⊗ₘ γ).fst, p x
  rwa [Measure.fst_compProd]

theorem aemeasurable_armEval (q : RiskV3.Nuisance A X) (hq : ∀ a, AEMeasurable (q a) μ) :
    AEMeasurable (armEval q) (μ ⊗ₘ γ) := by
  let qm := fun a => (hq a).mk (q a)
  have hm : Measurable (armEval qm) := measurable_armEval qm fun a => (hq a).measurable_mk
  have ha : ∀ᵐ x ∂μ, ∀ a, q a x = qm a x := ae_all_iff.mpr fun a => (hq a).ae_eq_mk
  exact hm.aemeasurable.congr ((ae_pullback_fst μ γ ha).mono fun z hz => (hz z.2).symm)

theorem lpNorm_sq_eq_integral_sq {D : Type*} [MeasurableSpace D] {Q : Measure D}
    {F : D → ℝ} (hF : MemLp F 2 Q) :
    lpNorm F 2 Q ^ 2 = ∫ z, F z ^ 2 ∂Q := by
  rw [← toReal_eLpNorm, ← Lp.norm_toLp F hF, ← real_inner_self_eq_norm_sq,
    MeasureTheory.L2.inner_def]
  apply integral_congr_ae
  filter_upwards [hF.coeFn_toLp] with z hz
  rw [hz, real_inner_self_eq_norm_sq, Real.norm_eq_abs, sq_abs]

def scoreDiff (q : RiskV3.Nuisance A X) : X × A → ℝ :=
  armEval q - armEval (V4DriftAudit.trueScore γ)

theorem scoreDiff_memLp (q : RiskV3.Nuisance A X) {c : ℝ}
    (hc : 0 < c) (hqm : ∀ a, AEMeasurable (q a) μ)
    (hp : V4DriftAudit.trueScore γ ∈ V4DriftAudit.ScoresInOverlap μ c)
    (hq : q ∈ V4DriftAudit.ScoresInOverlap μ c) : MemLp (scoreDiff γ q) 2 (μ ⊗ₘ γ) := by
  have hm := (aemeasurable_armEval μ γ q hqm).sub
    (aemeasurable_armEval μ γ (V4DriftAudit.trueScore γ) (fun a => V4DriftAudit.aemeasurable_trueScore μ γ a))
  apply MemLp.of_bound hm.aestronglyMeasurable 1
  filter_upwards [ae_pullback_fst μ γ hp, ae_pullback_fst μ γ hq] with z hp' hq'
  have hlo := (hq' z.2).1
  have hhi := (hq' z.2).2
  have hlo' := (hp' z.2).1
  have hhi' := (hp' z.2).2
  rw [Real.norm_eq_abs, abs_le]
  change -1 ≤ q z.2 z.1 - V4DriftAudit.trueScore γ z.2 z.1 ∧
    q z.2 z.1 - V4DriftAudit.trueScore γ z.2 z.1 ≤ 1
  constructor <;> linarith

theorem joint_score_L2_le (q : RiskV3.Nuisance A X) {c : ℝ} (hc : 0 < c)
    (hqm : ∀ a, AEMeasurable (q a) μ)
    (hp : V4DriftAudit.trueScore γ ∈ V4DriftAudit.ScoresInOverlap μ c)
    (hq : q ∈ V4DriftAudit.ScoresInOverlap μ c) :
    lpNorm (scoreDiff γ q) 2 (μ ⊗ₘ γ) ≤ V4DriftAudit.scoreDistance μ γ q := by
  have hLp := scoreDiff_memLp μ γ q hc hqm hp hq
  have hi := hLp.integrable_sq
  have hs : 0 ≤ V4DriftAudit.scoreDistance μ γ q := Real.sqrt_nonneg _
  apply (sq_le_sq₀ lpNorm_nonneg hs).mp
  rw [lpNorm_sq_eq_integral_sq hLp, V4DriftAudit.scoreDistance_sq, Measure.integral_compProd hi]
  have hj : Integrable (fun x ↦ ∫ a, scoreDiff γ q (x, a) ^ 2 ∂γ x) μ := hi.integral_compProd
  refine integral_mono_ae hj (V4DriftAudit.scoreDistance_integrable μ γ q hc hqm hp hq) ?_
  apply Filter.Eventually.of_forall
  intro x
  change (∫ a, scoreDiff γ q (x, a) ^ 2 ∂γ x) ≤ ∑ a, (q a x - V4DriftAudit.trueScore γ a x)^2
  rw [integral_fintype (f := fun a ↦ scoreDiff γ q (x, a) ^ 2) Integrable.of_finite]
  simp only [smul_eq_mul]
  apply Finset.sum_le_sum
  intro a ha
  have hpa : (γ x).real {a} ≤ 1 := by
    have hM := measureReal_mono (μ := γ x) (subset_univ ({a} : Set A))
    simpa only [Measure.real, measure_univ, ENNReal.toReal_one] using hM
  exact mul_le_of_le_one_left (sq_nonneg _) hpa

theorem lpNorm_mul_bound {D : Type*} [MeasurableSpace D] {Q : Measure D}
    {F G : D → ℝ} {C : ℝ} (hF : MemLp F 2 Q) (hG : MemLp G 2 Q)
    (h : ∀ᵐ z ∂Q, |F z| ≤ C * |G z|) :
    lpNorm F 2 Q ≤ C * lpNorm G 2 Q := by
  rw [← toReal_eLpNorm, ← Lp.norm_toLp F hF, ← toReal_eLpNorm, ← Lp.norm_toLp G hG]
  apply Lp.norm_le_mul_norm_of_ae_le_mul
  filter_upwards [h, hF.coeFn_toLp, hG.coeFn_toLp] with z hz hzf hzg
  rw [hzf, hzg, Real.norm_eq_abs, Real.norm_eq_abs]
  exact hz

def radiusDiff (B : ℝ → ℝ) (q : RiskV3.Nuisance A X) : X × A → ℝ :=
  (B ∘ armEval q) - (B ∘ armEval (V4DriftAudit.trueScore γ))

theorem joint_radius_L2 (B : ℝ → ℝ) (q : RiskV3.Nuisance A X)
    {c K : ℝ} (hc : 0 < c) (hc' : c ≤ 1 - c) (hK : 0 ≤ K)
    (hqm : ∀ a, AEMeasurable (q a) μ)
    (hp : V4DriftAudit.trueScore γ ∈ V4DriftAudit.ScoresInOverlap μ c)
    (hq : q ∈ V4DriftAudit.ScoresInOverlap μ c)
    (hB : ∀ t ∈ Icc c (1 - c), HasDerivAt B (deriv B t) t)
    (hBound : ∀ t ∈ Icc c (1 - c), |deriv B t| ≤ K) :
    MemLp (radiusDiff γ B q) 2 (μ ⊗ₘ γ) ∧
      lpNorm (radiusDiff γ B q) 2 (μ ⊗ₘ γ) ≤ K * V4DriftAudit.scoreDistance μ γ q := by
  let clip (t : ℝ) := min (max c t) (1 - c)
  have hcMeas : Continuous clip := (continuous_const.max continuous_id).min continuous_const
  have hcIn : MapsTo clip univ (Icc c (1 - c)) :=
    fun t _ => ⟨le_min (le_max_left _ _) hc', min_le_right _ _⟩
  have hcEq {t : ℝ} (ht : t ∈ Icc c (1 - c)) : clip t = t := by
    simp only [clip, max_eq_right ht.1, min_eq_left ht.2]
  have hBcont : ContinuousOn B (Icc c (1 - c)) :=
    fun t ht => (hB t ht).continuousAt.continuousWithinAt
  have hBclip : Measurable (B ∘ clip) := (hBcont.comp_continuous hcMeas (fun t => hcIn (mem_univ t))).measurable
  have hQ := aemeasurable_armEval μ γ q hqm
  have hP := aemeasurable_armEval μ γ (V4DriftAudit.trueScore γ)
    (fun a => V4DriftAudit.aemeasurable_trueScore μ γ a)
  have hm : AEMeasurable (radiusDiff γ B q) (μ ⊗ₘ γ) := by
    refine ((hBclip.comp_aemeasurable hQ).sub (hBclip.comp_aemeasurable hP)).congr ?_
    filter_upwards [ae_pullback_fst μ γ hp, ae_pullback_fst μ γ hq] with z hp' hq'
    change B (clip (q z.2 z.1)) - B (clip (V4DriftAudit.trueScore γ z.2 z.1)) =
      B (q z.2 z.1) - B (V4DriftAudit.trueScore γ z.2 z.1)
    rw [hcEq (hp' z.2), hcEq (hq' z.2)]
  have hdom : ∀ᵐ z ∂μ ⊗ₘ γ, |radiusDiff γ B q z| ≤ K * |scoreDiff γ q z| := by
    filter_upwards [ae_pullback_fst μ γ hp, ae_pullback_fst μ γ hq] with z hp' hq'
    have h := Convex.norm_image_sub_le_of_norm_hasDerivWithin_le
      (fun t ht => (hB t ht).hasDerivWithinAt)
      (fun t ht => by simpa only [Real.norm_eq_abs] using hBound t ht)
      (convex_Icc c (1 - c)) (hp' z.2) (hq' z.2)
    simpa only [Real.norm_eq_abs, radiusDiff, scoreDiff, Pi.sub_apply, Function.comp_apply, armEval] using h
  have hδ := scoreDiff_memLp μ γ q hc hqm hp hq
  have hη : MemLp (radiusDiff γ B q) 2 (μ ⊗ₘ γ) := by
    apply (hδ.const_smul K).mono hm.aestronglyMeasurable
    filter_upwards [hdom] with z hz
    change |radiusDiff γ B q z| ≤ |K * scoreDiff γ q z|
    rwa [abs_mul, abs_of_nonneg hK]
  exact ⟨hη, (lpNorm_mul_bound hη hδ hdom).trans
    (mul_le_mul_of_nonneg_left (joint_score_L2_le μ γ q hc hqm hp hq) hK)⟩

end
end ITBoundArxivV3Terms.V4EndpointRate

#print axioms ITBoundArxivV3Terms.V4EndpointRate.joint_score_L2_le

#print axioms ITBoundArxivV3Terms.V4EndpointRate.joint_radius_L2

open MeasureTheory ProbabilityTheory Filter Set
open scoped BigOperators ENNReal ProbabilityTheory Topology

namespace ITBoundArxivV3Terms.V4EndpointRate
noncomputable section
set_option maxHeartbeats 180000

structure EndpointData (D : Type*) where
  lK : D → ℝ
  l₀ : D → ℝ
  ηK : D → ℝ
  η₀ : D → ℝ
  mK : D → ℝ
  mFit : D → ℝ
  m₀ : D → ℝ
  uK : D → ℝ
  u₀ : D → ℝ

namespace EndpointData
variable {D : Type*}

def endpointErr (w : EndpointData D) (x : D) : ℝ :=
  w.lK x * (w.ηK x + w.mK x) + w.uK x -
    (w.l₀ x * (w.η₀ x + w.m₀ x) + w.u₀ x)

def t₁ (w : EndpointData D) (x : D) : ℝ := (w.lK x - w.l₀ x) * (w.η₀ x + w.m₀ x)
def t₂ (w : EndpointData D) (x : D) : ℝ := (w.lK x - w.l₀ x) * (w.ηK x - w.η₀ x)
def t₃ (w : EndpointData D) (x : D) : ℝ := w.l₀ x * (w.ηK x - w.η₀ x)
def t₄ (w : EndpointData D) (x : D) : ℝ := w.lK x * (w.mK x - w.m₀ x)
def t₅ (w : EndpointData D) : D → ℝ := w.uK - w.u₀

variable [MeasurableSpace D]
def regressionErr (w : EndpointData D) (Q : Measure D) : ℝ := lpNorm (w.mK - w.mFit) 2 Q

end EndpointData

structure EndpointOtherGood {D : Type*} [MeasurableSpace D] (Q : Measure D)
    (w : EndpointData D) (L C K d : ℝ) : Prop where
  lKm : AEStronglyMeasurable w.lK Q
  l₀m : AEStronglyMeasurable w.l₀ Q
  lK_bound : ∀ᵐ x ∂Q, |w.lK x| ≤ L
  l₀_bound : ∀ᵐ x ∂Q, |w.l₀ x| ≤ L
  base_meas : AEStronglyMeasurable (w.η₀ + w.m₀) Q
  base_bound : ∀ᵐ x ∂Q, |w.η₀ x + w.m₀ x| ≤ C
  mFit_mem : MemLp (w.mK - w.mFit) 2 Q
  m₀_mem : MemLp (w.mFit - w.m₀) 2 Q
  u_mem : MemLp (w.uK - w.u₀) 2 Q
  lambda_L2 : lpNorm (w.lK - w.l₀) 2 Q ≤ K * d
  regression_L2 : lpNorm (w.mFit - w.m₀) 2 Q ≤ K * d
  u_L2 : lpNorm (w.uK - w.u₀) 2 Q ≤ K * d

structure EndpointGood {D : Type*} [MeasurableSpace D] (Q : Measure D)
    (w : EndpointData D) (L C K d e : ℝ) : Prop extends EndpointOtherGood Q w L C K d where
  eta_mem : MemLp (w.ηK - w.η₀) 2 Q
  radius_L2 : lpNorm (w.ηK - w.η₀) 2 Q ≤ K * e

private def l2Of {D : Type*} [MeasurableSpace D] (Q : Measure D) (f : D → ℝ) :
    Lp ℝ 2 Q := by
  classical
  exact if h : MemLp f 2 Q then h.toLp f else 0

private theorem l2Of_eq {D : Type*} [MeasurableSpace D] {Q : Measure D} {f : D → ℝ}
    (h : MemLp f 2 Q) : l2Of Q f = h.toLp f := by
  classical
  simp only [l2Of, dite_eq_left h]

private theorem norm_l2Of {D : Type*} [MeasurableSpace D] (Q : Measure D) (f : D → ℝ) :
    ‖l2Of Q f‖ = lpNorm f 2 Q := by
  classical
  by_cases h : MemLp f 2 Q
  · rw [l2Of_eq h, Lp.norm_toLp, toReal_eLpNorm]
  · rw [lpNorm_of_not_memLp h]
    simp only [l2Of, dite_eq_right h, norm_zero]

private theorem l2Of_add {D : Type*} [MeasurableSpace D] (Q : Measure D)
    {f g : D → ℝ} (hf : MemLp f 2 Q) (hg : MemLp g 2 Q) :
    l2Of Q (f + g) = l2Of Q f + l2Of Q g := by
  rw [l2Of_eq (hf.add hg), l2Of_eq hf, l2Of_eq hg]
  exact MemLp.toLp_add hf hg

private theorem square_norm_bound {D : Type*} [MeasurableSpace D] {Q : Measure D}
    {f : D → ℝ} {K d : ℝ} (hKd : 0 ≤ K * d) (h : lpNorm f 2 Q ≤ K * d) :
    lpNorm f 2 Q ^ 2 ≤ K^2 * d^2 := by
  rw [← mul_pow]
  exact (sq_le_sq₀ lpNorm_nonneg hKd).mpr h

private def endpointConstant (L C K : ℝ) : ℝ :=
  max 1 (max (C^2*K^2) (max ((2*L)^2*K^2) (max (L^2*K^2) (max (2*L^2) (max (2*L^2*K^2) (K^2))))))

private theorem endpoint_five_l2Of {D : Type*} [MeasurableSpace D] (Q : Measure D)
    [IsFiniteMeasure Q] (w : EndpointData D) {L C K d e : ℝ}
    (hL : 0 ≤ L) (hC : 0 ≤ C) (hK : 0 ≤ K) (hd : 0 ≤ d) (he : 0 ≤ e)
    (h : EndpointGood Q w L C K d e) :
    l2Of Q w.endpointErr = l2Of Q w.t₁ + l2Of Q w.t₂ + l2Of Q w.t₃ + l2Of Q w.t₄ + l2Of Q w.t₅ ∧
    ‖l2Of Q w.t₁‖^2 ≤ endpointConstant L C K * d^2 ∧
    ‖l2Of Q w.t₂‖^2 ≤ endpointConstant L C K * e^2 ∧
    ‖l2Of Q w.t₃‖^2 ≤ endpointConstant L C K * e^2 ∧
    ‖l2Of Q w.t₄‖^2 ≤ endpointConstant L C K * (d^2 + w.regressionErr Q ^2) ∧
    ‖l2Of Q w.t₅‖^2 ≤ endpointConstant L C K * d^2 := by
  let M := endpointConstant L C K
  have hl : ∀ᵐ x ∂Q, |(w.lK - w.l₀) x| ≤ 2*L := by
    filter_upwards [h.lK_bound, h.l₀_bound] with x hk h0
    change |w.lK x - w.l₀ x| ≤ 2*L
    exact (abs_sub _ _).trans (by linarith)
  have hlLp : MemLp (w.lK - w.l₀) 2 Q :=
    MemLp.of_bound (h.lKm.sub h.l₀m) _ (by simpa only [Real.norm_eq_abs] using hl)
  have h₁ : MemLp w.t₁ 2 Q := by
    change MemLp (fun x => (w.lK x - w.l₀ x) * (w.η₀ x + w.m₀ x)) 2 Q
    simpa only [Pi.sub_apply, Pi.add_apply, mul_comm] using
      (RatesV3.bounded_multiplier_lpNorm Q hC h.base_meas h.base_bound hlLp).1
  have h₂ : MemLp w.t₂ 2 Q :=
    (RatesV3.bounded_multiplier_lpNorm Q (show 0 ≤ 2*L by positivity)
      (h.lKm.sub h.l₀m) hl h.eta_mem).1
  have h₃ : MemLp w.t₃ 2 Q :=
    (RatesV3.bounded_multiplier_lpNorm Q hL h.l₀m h.l₀_bound h.eta_mem).1
  have hmeq : w.mK-w.m₀ = (w.mK-w.mFit) + (w.mFit-w.m₀) := by
    ext x
    simp only [Pi.sub_apply, Pi.add_apply]
    ring
  have hm : MemLp (w.mK - w.m₀) 2 Q := hmeq ▸ h.mFit_mem.add h.m₀_mem
  have h₄ : MemLp w.t₄ 2 Q :=
    (RatesV3.bounded_multiplier_lpNorm Q hL h.lKm h.lK_bound hm).1
  have h₅ : MemLp w.t₅ 2 Q := h.u_mem
  have hsum : w.endpointErr = w.t₁ + w.t₂ + w.t₃ + w.t₄ + w.t₅ := by
    ext x
    simp only [EndpointData.endpointErr, EndpointData.t₁, EndpointData.t₂,
      EndpointData.t₃, EndpointData.t₄, EndpointData.t₅, Pi.add_apply, Pi.sub_apply]
    exact RatesV3.endpoint_five_term_identity _ _ _ _ _ _ _ _
  have hk1 : C^2*K^2 ≤ M := by simp [M, endpointConstant, le_max_iff]
  have hk2 : (2*L)^2*K^2 ≤ M := by simp [M, endpointConstant, le_max_iff]
  have hk3 : L^2*K^2 ≤ M := by simp [M, endpointConstant, le_max_iff]
  have hk4a : 2*L^2 ≤ M := by simp [M, endpointConstant, le_max_iff]
  have hk4b : 2*L^2*K^2 ≤ M := by simp [M, endpointConstant, le_max_iff]
  have hk5 : K^2 ≤ M := by simp [M, endpointConstant, le_max_iff]
  have ⟨_, b₁, b₂, b₃, b₄⟩ := RatesV3.endpoint_five_term_L2 Q hL hC h.lKm h.l₀m
    h.lK_bound h.l₀_bound h.base_meas h.base_bound h.eta_mem h.mFit_mem h.m₀_mem h.u_mem
  have normL := square_norm_bound (mul_nonneg hK hd) h.lambda_L2
  have normη := square_norm_bound (mul_nonneg hK he) h.radius_L2
  have normu := square_norm_bound (mul_nonneg hK hd) h.u_L2
  have nr₄ : (lpNorm (w.mK - w.mFit) 2 Q + lpNorm (w.mFit - w.m₀) 2 Q)^2 ≤
        2 * (w.regressionErr Q)^2 + 2 * K^2 * d^2 := by
    have hA : 0 ≤ lpNorm (w.mK - w.mFit) 2 Q + lpNorm (w.mFit - w.m₀) 2 Q :=
      add_nonneg lpNorm_nonneg lpNorm_nonneg
    have hB : 0 ≤ w.regressionErr Q + K*d := add_nonneg lpNorm_nonneg (mul_nonneg hK hd)
    have he := (sq_le_sq₀ hA hB).mpr (add_le_add (le_refl _) h.regression_L2)
    change (w.regressionErr Q + lpNorm (w.mFit - w.m₀) 2 Q)^2 ≤ _ at he
    calc
      _ ≤ (w.regressionErr Q + K*d)^2 := he
      _ ≤ 2 * (w.regressionErr Q)^2 + 2 * (K*d)^2 := by
        nlinarith only [sq_nonneg (w.regressionErr Q - K*d)]
      _ = _ := by ring
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩
  · rw [hsum, l2Of_add Q ((((h₁.add h₂).add h₃).add h₄)) h₅,
      l2Of_add Q (((h₁.add h₂).add h₃)) h₄, l2Of_add Q (h₁.add h₂) h₃, l2Of_add Q h₁ h₂]
  · rw [norm_l2Of]
    exact b₁.trans ((mul_le_mul_of_nonneg_left normL (sq_nonneg C)).trans
      (by rw [← mul_assoc]; exact mul_le_mul_of_nonneg_right hk1 (sq_nonneg _)))
  · rw [norm_l2Of]
    exact b₂.trans ((mul_le_mul_of_nonneg_left normη (sq_nonneg (2*L))).trans
      (by rw [← mul_assoc]; exact mul_le_mul_of_nonneg_right hk2 (sq_nonneg _)))
  · rw [norm_l2Of]
    exact b₃.trans ((mul_le_mul_of_nonneg_left normη (sq_nonneg L)).trans
      (by rw [← mul_assoc]; exact mul_le_mul_of_nonneg_right hk3 (sq_nonneg _)))
  · rw [norm_l2Of]
    calc
      _ ≤ L^2 * (2 * (w.regressionErr Q)^2 + 2 * K^2 * d^2) :=
        b₄.trans (mul_le_mul_of_nonneg_left nr₄ (sq_nonneg L))
      _ = (2 * L^2 * K^2) * d^2 + (2 * L^2) * (w.regressionErr Q)^2 := by ring
      _ ≤ M * d^2 + M * (w.regressionErr Q)^2 := add_le_add
        (mul_le_mul_of_nonneg_right hk4b (sq_nonneg _))
        (mul_le_mul_of_nonneg_right hk4a (sq_nonneg _))
      _ = _ := by ring
  · rw [norm_l2Of]
    exact normu.trans (mul_le_mul_of_nonneg_right hk5 (sq_nonneg _))

theorem eq55_from_regularized_L2 {Ω D : Type*} [MeasurableSpace Ω] [MeasurableSpace D]
    (P : Measure Ω) (Q : Measure D) [IsFiniteMeasure Q] (w : ℕ → Ω → EndpointData D)
    (E : ℕ → Set Ω) (d e : ℕ → Ω → ℝ) (r s : ℕ → ℝ) {L C K : ℝ}
    (hL : 0 ≤ L) (hC : 0 ≤ C) (hK : 0 ≤ K)
    (hr : ∀ n, 0 ≤ r n) (hs : ∀ n, 0 ≤ s n) (hE : RatesV3.HighProbability P E)
    (hd : ∀ n ω, ω ∈ E n → 0 ≤ d n ω)
    (he : ∀ n ω, ω ∈ E n → 0 ≤ e n ω)
    (hgood : ∀ n ω, ω ∈ E n → EndpointGood Q (w n ω) L C K (d n ω) (e n ω))
    (par : RatesV3.ConditionalParameterRate P (fun n ω ↦ d n ω ^ 2) r)
    (prop : RatesV3.Op P e r)
    (reg : RatesV3.Op P (fun n ω ↦ (w n ω).regressionErr Q) s) :
    RatesV3.ConditionalEndpointRate P (fun n ω ↦ lpNorm (w n ω).endpointErr 2 Q ^2) r s := by
  let v (t : EndpointData D → D → ℝ) (n : ℕ) (ω : Ω) := l2Of Q (t (w n ω))
  have hPos : 0 < endpointConstant L C K := zero_lt_one.trans_le (le_max_left _ _)
  have h := RatesV3.eq55_of_five_terms hPos hr hs hE par prop reg
    (G := Lp ℝ 2 Q) (endpointError := v EndpointData.endpointErr)
    (v₁ := v EndpointData.t₁) (v₂ := v EndpointData.t₂) (v₃ := v EndpointData.t₃)
    (v₄ := v EndpointData.t₄) (v₅ := v EndpointData.t₅)
    (fun n ω hw => (endpoint_five_l2Of Q (w n ω) hL hC hK (hd n ω hw) (he n ω hw)
      (hgood n ω hw)).1)
    (fun n ω hw => (endpoint_five_l2Of Q (w n ω) hL hC hK (hd n ω hw) (he n ω hw)
      (hgood n ω hw)).2)
  simpa only [v, norm_l2Of] using h

theorem eq55_from_joint_nuisance_conditions
    {Ω A X : Type*} [MeasurableSpace Ω] [Fintype A] [MeasurableSpace A]
    [MeasurableSingletonClass A] [MeasurableSpace X]
    (P : Measure Ω) (μ : Measure X) [IsProbabilityMeasure μ]
    (γ : Kernel X A) [IsMarkovKernel γ] (w : ℕ → Ω → EndpointData (X × A))
    (qHat : ℕ → Ω → RiskV3.Nuisance A X) (B : ℝ → ℝ)
    (E : ℕ → Set Ω) (d : ℕ → Ω → ℝ) (r s : ℕ → ℝ) {c L C K : ℝ}
    (hc : 0 < c) (hc' : c ≤ 1 - c) (hL : 0 ≤ L) (hC : 0 ≤ C) (hK : 0 ≤ K)
    (hr : ∀ n, 0 ≤ r n) (hs : ∀ n, 0 ≤ s n) (hE : RatesV3.HighProbability P E)
    (hd : ∀ n ω, ω ∈ E n → 0 ≤ d n ω)
    (hp : V4DriftAudit.trueScore γ ∈ V4DriftAudit.ScoresInOverlap μ c)
    (hq : ∀ n ω, ω ∈ E n → qHat n ω ∈ V4DriftAudit.ScoresInOverlap μ c)
    (hqm : ∀ n ω, ω ∈ E n → ∀ a, AEMeasurable (qHat n ω a) μ)
    (hB : ∀ t ∈ Icc c (1 - c), HasDerivAt B (deriv B t) t)
    (hBound : ∀ t ∈ Icc c (1 - c), |deriv B t| ≤ K)
    (hη : ∀ n ω, ω ∈ E n → (w n ω).ηK - (w n ω).η₀ = radiusDiff γ B (qHat n ω))
    (hother : ∀ n ω, ω ∈ E n → EndpointOtherGood (μ ⊗ₘ γ) (w n ω) L C K (d n ω))
    (par : RatesV3.ConditionalParameterRate P (fun n ω ↦ d n ω ^ 2) r)
    (prop : RatesV3.Op P (fun n ω ↦ V4DriftAudit.scoreDistance μ γ (qHat n ω)) r)
    (reg : RatesV3.Op P (fun n ω ↦ (w n ω).regressionErr (μ ⊗ₘ γ)) s) :
    RatesV3.ConditionalEndpointRate P (fun n ω ↦ lpNorm (w n ω).endpointErr 2 (μ ⊗ₘ γ) ^2) r s := by
  refine eq55_from_regularized_L2 P (μ ⊗ₘ γ) w E d
    (fun n ω ↦ V4DriftAudit.scoreDistance μ γ (qHat n ω)) r s hL hC hK hr hs hE hd
    (fun n ω _ => Real.sqrt_nonneg _) ?_ par prop reg
  intro n ω hw
  have hrad := joint_radius_L2 μ γ B (qHat n ω) hc hc' hK (hqm n ω hw)
    hp (hq n ω hw) hB hBound
  rw [← hη n ω hw] at hrad
  exact ⟨hother n ω hw, hrad.1, hrad.2⟩

end
end ITBoundArxivV3Terms.V4EndpointRate

#print axioms ITBoundArxivV3Terms.V4EndpointRate.eq55_from_regularized_L2

#print axioms ITBoundArxivV3Terms.V4EndpointRate.eq55_from_joint_nuisance_conditions

namespace ITBoundArxivV3Terms.RatesV3
open MeasureTheory ProbabilityTheory Filter
open scoped ENNReal

section SignedAverage

variable {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω} [IsProbabilityMeasure P]

theorem signed_sample_mean_moments (X : ℕ → Ω → ℝ) (m V : ℝ)
    (hL2 : ∀ i, MemLp (X i) 2 P) (hmean : ∀ i, ∫ w, X i w ∂ P = m)
    (hvar : ∀ i, variance (X i) P = V)
    (hind : Pairwise fun i j => IndepFun (X i) (X j) P)
    {n : ℕ} (hn : 0 < n) :
    MemLp (sampleProportion X n) 2 P ∧
      (∫ w, sampleProportion X n w ∂ P) = m ∧
      variance (sampleProportion X n) P = V / n := by
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  refine ⟨(memLp_finsetSum _ (fun i _ => hL2 i)).const_mul _, ?_, ?_⟩
  · unfold sampleProportion
    rw [integral_const_mul, integral_finsetSum _ (fun i _ => (hL2 i).integrable (by simp))]
    simp only [hmean, Finset.sum_const, Finset.card_range, nsmul_eq_mul]
    field_simp
  · have hFun :
        sampleProportion X n = fun w => (n : ℝ)⁻¹ * (∑ i ∈ Finset.range n, X i) w := by
      ext w
      simp [sampleProportion, Finset.sum_apply]
    rw [hFun, variance_const_mul, IndepFun.variance_sum (fun i _ => hL2 i)
      (fun _ _ _ _ hij => hind hij)]
    simp only [hvar, Finset.sum_const, Finset.card_range, nsmul_eq_mul]
    field_simp

theorem signed_sample_mean_sub_Op (X : ℕ → Ω → ℝ) (m V : ℝ)
    (hL2 : ∀ i, MemLp (X i) 2 P) (hmean : ∀ i, ∫ w, X i w ∂ P = m)
    (hvar : ∀ i, variance (X i) P = V)
    (hind : Pairwise fun i j => IndepFun (X i) (X j) P) :
    Op P (fun n w => sampleProportion X n w - m) inverseSquareRoot := by
  intro ε hε
  have hV : 0 ≤ V := hvar 0 ▸ variance_nonneg (μ := P) (X := X 0)
  let C := Real.sqrt ((V + 1) / ε)
  have hC : 0 < C := Real.sqrt_pos.2 (div_pos (by linarith) hε)
  refine ⟨C, hC, 1, ?_⟩
  intro n hn
  have hn' : 0 < n := hn
  have hv : (0 : ℝ) < n := by exact_mod_cast hn'
  obtain ⟨hLp, hm, hVar⟩ := signed_sample_mean_moments X m V hL2 hmean hvar hind hn'
  have hsqrt : inverseSquareRoot n = (Real.sqrt (n : ℝ))⁻¹ := by
    unfold inverseSquareRoot
    have hr := Real.rpow_neg (x := (n : ℝ)) hv.le (1 / 2)
    rw [Real.sqrt_eq_rpow, ← hr]
    congr 1
    ring
  have hc : 0 < C * inverseSquareRoot n := by
    rw [hsqrt]
    positivity
  refine (measure_mono (t := {w | C * inverseSquareRoot n ≤ |sampleProportion X n w -
      (∫ w, sampleProportion X n w ∂ P)|}) ?_).trans
      ((meas_ge_le_variance_div_sq hLp hc).trans (ENNReal.ofReal_le_ofReal ?_))
  · intro w hw
    rw [hm]
    change C * inverseSquareRoot n < |sampleProportion X n w - m| at hw
    exact le_of_lt hw
  · rw [hVar]
    apply (div_le_iff₀ (sq_pos_of_pos hc)).2
    have hCsq : C ^ 2 = (V + 1) / ε := Real.sq_sqrt (div_nonneg (by linarith) hε.le)
    have hs : (inverseSquareRoot n)^2 = (n : ℝ)⁻¹ := by
      rw [hsqrt, inv_pow, Real.sq_sqrt hv.le]
    rw [mul_pow, hCsq, hs, ← mul_assoc, mul_div_cancel₀ _ hε.ne']
    rw [div_eq_mul_inv]
    exact mul_le_mul_of_nonneg_right (by linarith) (inv_nonneg.mpr hv.le)

end SignedAverage

section ArmRatio

variable {Ω A : Type*} [MeasurableSpace Ω] {P : Measure Ω} [IsProbabilityMeasure P]

def signedArmValue [DecidableEq A] (T : ℕ → Ω → A) (Z : ℕ → Ω → ℝ)
    (a : A) (m : ℝ) (i : ℕ) (w : Ω) : ℝ :=
  if T i w = a then Z i w - m else 0

def armIndicesInRange [DecidableEq A] (T : ℕ → Ω → A) (a : A) (n : ℕ) (w : Ω) :
    Finset ℕ :=
  (Finset.range n).filter (fun i => T i w = a)

def centeredArmMean [DecidableEq A] (T : ℕ → Ω → A) (Z : ℕ → Ω → ℝ)
    (a : A) (m : ℝ) (n : ℕ) (w : Ω) : ℝ :=
  let s := armIndicesInRange T a n w
  (∑ i ∈ s, Z i w) / (s.card : ℝ) - m

omit [MeasurableSpace Ω] in
theorem armProportion_eq_count [DecidableEq A] (T : ℕ → Ω → A) (a : A)
    (n : ℕ) (w : Ω) :
    sampleProportion (treatmentIndicator T a) n w =
      (armIndicesInRange T a n w).card / (n : ℝ) := by
  unfold sampleProportion treatmentIndicator armIndicesInRange
  rw [← Finset.sum_filter]
  simp [div_eq_mul_inv, mul_comm]

omit [MeasurableSpace Ω] in
theorem armMean_eq_signed_ratio [DecidableEq A] (T : ℕ → Ω → A) (Z : ℕ → Ω → ℝ)
    (a : A) (m : ℝ) (n : ℕ) (w : Ω) (hn : 0 < n)
    (hs : 0 < (armIndicesInRange T a n w).card) :
    centeredArmMean T Z a m n w = sampleProportion (signedArmValue T Z a m) n w /
      sampleProportion (treatmentIndicator T a) n w := by
  have hn' : (n : ℝ) ≠ 0 := by exact_mod_cast hn.ne'
  have hs' : ((armIndicesInRange T a n w).card : ℝ) ≠ 0 := by exact_mod_cast hs.ne'
  rw [armProportion_eq_count]
  unfold centeredArmMean sampleProportion signedArmValue
  rw [← Finset.sum_filter]
  change (∑ i ∈ armIndicesInRange T a n w, Z i w) /
      ((armIndicesInRange T a n w).card : ℝ) - m =
    (n : ℝ)⁻¹ * (∑ i ∈ armIndicesInRange T a n w, (Z i w - m)) /
      (((armIndicesInRange T a n w).card : ℝ) / n)
  rw [Finset.sum_sub_distrib, Finset.sum_const, nsmul_eq_mul]
  field_simp

omit [IsProbabilityMeasure P] in
theorem armDenominator_highProbability [DecidableEq A] (T : ℕ → Ω → A)
    (a : A) {p : ℝ} (hp : 0 < p)
    (denRate : Op P (fun n w => sampleProportion (treatmentIndicator T a) n w - p)
      inverseSquareRoot) :
    HighProbability P (fun n => {w | p / 2 ≤ sampleProportion (treatmentIndicator T a) n w}) := by
  have h := Op_eventually_small denRate inverseSquareRoot_tendsto (show 0 < p / 2 by positivity)
  intro ε hε
  obtain ⟨N, hN⟩ := h ε hε
  refine ⟨N, fun n hn => (measure_mono ?_).trans (hN n hn)⟩
  intro w hw
  change ¬ p / 2 ≤ sampleProportion (treatmentIndicator T a) n w at hw
  change ¬ |sampleProportion (treatmentIndicator T a) n w - p| < p / 2
  have hl := neg_abs_le (sampleProportion (treatmentIndicator T a) n w - p)
  linarith only [hl, lt_of_not_ge hw]

omit [IsProbabilityMeasure P] in
theorem centeredArmMean_Op_of_sample_rates [DecidableEq A] (T : ℕ → Ω → A)
    (Z : ℕ → Ω → ℝ) (a : A) (m : ℝ) {p : ℝ} (hp : 0 < p)
    (denRate : Op P (fun n w => sampleProportion (treatmentIndicator T a) n w - p)
      inverseSquareRoot)
    (numRate : Op P (sampleProportion (signedArmValue T Z a m)) inverseSquareRoot) :
    Op P (centeredArmMean T Z a m) inverseSquareRoot := by
  have hden := armDenominator_highProbability T a hp denRate
  apply Op_dominate_on hden numRate (show 0 < 2 / p by positivity)
  intro n w hw
  change p / 2 ≤ sampleProportion (treatmentIndicator T a) n w at hw
  have hpos := (show 0 < p / 2 by positivity).trans_le hw
  have hn : 0 < n := by
    by_contra! h
    have heq : n = 0 := by omega
    simp [heq, sampleProportion] at hpos
  have hs : 0 < (armIndicesInRange T a n w).card := by
    by_contra! h
    have heq : (armIndicesInRange T a n w).card = 0 := by omega
    rw [armProportion_eq_count, heq] at hpos
    simp at hpos
  rw [armMean_eq_signed_ratio T Z a m n w hn hs, abs_div, abs_of_pos hpos]
  rw [div_eq_mul_inv, mul_comm |sampleProportion (signedArmValue T Z a m) n w|]
  have hinv := inv_anti₀ (show 0 < p / 2 by positivity) hw
  convert mul_le_mul_of_nonneg_right hinv (abs_nonneg
    (sampleProportion (signedArmValue T Z a m) n w)) using 1
  congr 1
  field_simp

end ArmRatio

end ITBoundArxivV3Terms.RatesV3

namespace ITBoundArxivV3Terms.RatesV3
open MeasureTheory ProbabilityTheory Filter
open scoped ENNReal

variable {Ω A : Type*} [MeasurableSpace Ω] {P : Measure Ω} [IsProbabilityMeasure P]
  [MeasurableSpace A] [MeasurableSingletonClass A] [DecidableEq A]

def armPopulationMean (P : Measure Ω) (T : Ω → A) (Z : Ω → ℝ) (a : A) : ℝ :=
  (∫ w in {w | T w = a}, Z w ∂ P) / P.real {w | T w = a}

omit [MeasurableSpace A] [MeasurableSingletonClass A] [DecidableEq A] in
theorem armPopulationMean_eq_conditional_integral (P : Measure Ω)
    (T : Ω → A) (Z : Ω → ℝ) (a : A) :
    armPopulationMean P T Z a =
      ∫ w, Z w ∂ ((P {w | T w = a})⁻¹ • P.restrict {w | T w = a}) := by
  rw [integral_smul_measure, smul_eq_mul, ENNReal.toReal_inv, armPopulationMean,
    measureReal_def, div_eq_mul_inv, mul_comm]

theorem iid_signed_centeredArmMean_Op (T : ℕ → Ω → A) (Z : ℕ → Ω → ℝ) (a : A)
    (hMeas : ∀ i, Measurable (fun w => (T i w, Z i w)))
    (hInd : iIndepFun (fun i w => (T i w, Z i w)) P)
    (hIdent : ∀ i, IdentDistrib (fun w => (T i w, Z i w))
      (fun w => (T 0 w, Z 0 w)) P P)
    (hZ : MemLp (Z 0) 2 P) (hp : 0 < P.real {w | T 0 w = a}) :
    Op P (centeredArmMean T Z a (armPopulationMean P (T 0) (Z 0) a))
      inverseSquareRoot := by
  let p := P.real {w | T 0 w = a}
  let m := armPopulationMean P (T 0) (Z 0) a
  have hSelect : Measurable (fun b : A × ℝ => if b.1 = a then b.2 - m else 0) :=
    Measurable.ite ((measurableSet_singleton a).preimage measurable_fst)
      (measurable_snd.sub measurable_const) measurable_const
  have hSame (i : ℕ) :
      IdentDistrib (signedArmValue T Z a m i) (signedArmValue T Z a m 0) P P :=
    (hIdent i).comp hSelect
  let S : Set Ω := {w | T 0 w = a}
  have hS : MeasurableSet S := (measurableSet_singleton a).preimage ((hMeas 0).fst)
  have hIndFun : signedArmValue T Z a m 0 = S.indicator (fun w => Z 0 w - m) := by
    ext w
    simp [signedArmValue, S, Set.indicator]
  have hZc : MemLp (signedArmValue T Z a m 0) 2 P := by
    rw [hIndFun]
    exact (hZ.sub (memLp_const m)).indicator hS.nullMeasurableSet
  have hZero : ∫ w, signedArmValue T Z a m 0 w ∂ P = 0 := by
    rw [hIndFun, integral_indicator hS,
      integral_sub ((hZ.integrable (by norm_num)).mono_measure Measure.restrict_le_self)
        (integrable_const m), integral_const, smul_eq_mul]
    have hrestrict : (P.restrict S).real Set.univ = p := by
      simp [p, S, measureReal_def]
    rw [hrestrict]
    change (∫ w in S, Z 0 w ∂ P) - p * ((∫ w in S, Z 0 w ∂ P) / p) = 0
    have hp' : 0 < p := hp
    field_simp
    ring
  have hT : iIndepFun T P := by
    exact hInd.comp (fun _ => Prod.fst) (fun _ => measurable_fst)
  have hProb (i : ℕ) : P.real {w | T i w = a} = p := by
    have h := ((hIdent i).comp measurable_fst).measure_mem_eq (measurableSet_singleton a)
    exact congrArg ENNReal.toReal h
  have hDen := iid_treatment_proportion_Op T a p (fun i => (hMeas i).fst) hT hProb
  have hNum := signed_sample_mean_sub_Op (signedArmValue T Z a m) 0
    (variance (signedArmValue T Z a m 0) P) (fun i => (hSame i).memLp_iff.mpr hZc)
    (fun i => (hSame i).integral_eq.trans hZero) (fun i => (hSame i).variance_eq)
    (fun _ _ hij => (hInd.indepFun hij).comp hSelect hSelect)
  have hNum' : Op P (sampleProportion (signedArmValue T Z a m)) inverseSquareRoot := by
    simpa only [sub_zero] using hNum
  exact centeredArmMean_Op_of_sample_rates T Z a m hp hDen hNum'

#print axioms armMean_eq_signed_ratio
#print axioms signed_sample_mean_sub_Op
#print axioms iid_signed_centeredArmMean_Op

end ITBoundArxivV3Terms.RatesV3

open MeasureTheory
open ITBoundArxivV3Terms.DivergenceV3
open scoped ENNReal NNReal

namespace ITBoundV4JensenShannon
noncomputable section
variable {Y : Type*} [MeasurableSpace Y]

def midpoint (P Q : Measure Y) : Measure Y := (1 / 2 : ℝ≥0∞) • (P + Q)

theorem midpoint_probability (P Q : Measure Y) [IsProbabilityMeasure P]
    [IsProbabilityMeasure Q] : IsProbabilityMeasure (midpoint P Q) := by
  constructor
  rw [midpoint, smul_apply, add_apply, smul_eq_mul, measure_univ, measure_univ]
  norm_num
  exact ENNReal.inv_mul_cancel two_ne_zero (by simp)

theorem midpoint_mixture_left (P Q : Measure Y) [IsProbabilityMeasure Q] :
    StructuralMixture (1/2) P (midpoint P Q) := by
  refine ⟨by norm_num, Q, inferInstance, ?_⟩
  have hhalf : (1 - (1/2 : ℝ≥0)) = 1/2 := tsub_eq_of_eq_add (by norm_num)
  rw [midpoint, smul_add, mixture, hhalf]
  simp only [ENNReal.coe_div (show (2 : ℝ≥0) ≠ 0 by norm_num), ENNReal.coe_one, ENNReal.coe_ofNat]

theorem midpoint_mixture_right (P Q : Measure Y) [IsProbabilityMeasure P] :
    StructuralMixture (1/2) Q (midpoint P Q) := by
  rw [show midpoint P Q = midpoint Q P by rw [midpoint, midpoint, add_comm P Q]]
  exact midpoint_mixture_left Q P

theorem midpoint_ac {P Q : Measure Y} (h : P ≪ Q) : midpoint P Q ≪ Q :=
  (h.add_left (Measure.AbsolutelyContinuous.rfl : Q ≪ Q)).smul_left _

theorem midpoint_density {P Q : Measure Y} [IsProbabilityMeasure P]
    [IsProbabilityMeasure Q] :
    density (midpoint P Q) Q =ᵐ[Q] fun y => (density P Q y + 1) / 2 := by
  unfold midpoint density
  filter_upwards [Measure.rnDeriv_smul_left_of_ne_top (P + Q) Q
      (r := (1 / 2 : ℝ≥0∞)) (by norm_num), Measure.rnDeriv_add P Q Q,
    Measure.rnDeriv_self Q, Measure.rnDeriv_ne_top P Q] with x hs ha hq hp
  simp only [hs, ha, Pi.smul_apply, Pi.add_apply, smul_eq_mul, hq,
    ENNReal.toReal_mul, ENNReal.toReal_add hp ENNReal.one_ne_top, ENNReal.toReal_one,
    ENNReal.toReal_div, ENNReal.toReal_ofNat]
  ring

theorem kl_integrable_half_mixture {P M : Measure Y} [IsProbabilityMeasure P]
    [IsProbabilityMeasure M] (h : StructuralMixture (1/2) P M) : CanIntegrate P M kl := by
  refine ⟨structural_ac (by norm_num) h, ?_⟩
  obtain ⟨C, hC⟩ := ((isCompact_Icc (a := (0 : ℝ)) (b := 2)).image
    Real.continuous_mul_log.norm).bddAbove
  have hd : Measurable (density P M) := (Measure.measurable_rnDeriv P M).ennreal_toReal
  refine Integrable.of_bound (Real.continuous_mul_log.measurable.comp hd).aestronglyMeasurable C ?_
  have hle := structural_density_le (show (0 : ℝ≥0) < 1/2 by norm_num) h
  filter_upwards [hle] with x hx
  apply hC
  refine ⟨density P M x, ⟨ENNReal.toReal_nonneg, ?_⟩, rfl⟩
  exact hx.trans_eq (by norm_num)

theorem js_scalar_kl_mixture {r : ℝ} (hr : 0 ≤ r) :
    js r = ((r+1)/2) * (kl (r / ((r+1)/2)) + kl (1 / ((r+1)/2))) / 2 := by
  let u := (r + 1)/2
  have hu : 0 < u := by dsimp [u]; linarith
  change (r * Real.log r - (r+1) * Real.log u) / 2 = _
  change _ = u * (kl (r/u) + kl (1/u)) / 2
  simp only [kl, mul_add]
  rw [show u * (r/u * Real.log (r/u)) = r * Real.log (r/u) by field_simp,
    show u * (1/u * Real.log (1/u)) = Real.log (1/u) by field_simp,
    Real.log_div one_ne_zero hu.ne', Real.log_one, zero_sub]
  rcases hr.eq_or_lt with h0 | hpos
  · have hr0 : r = 0 := h0.symm
    simp [hr0]
  · rw [Real.log_div hpos.ne' hu.ne']
    ring

private theorem kl_common_weighted {X M Q : Measure Y} [IsProbabilityMeasure X]
    [IsProbabilityMeasure M] [IsProbabilityMeasure Q]
    (hXQ : X ≪ Q) (hMQ : M ≪ Q) (h : CanIntegrate X M kl) :
    Integrable (fun y => density M Q y * kl (density X Q y / density M Q y)) Q ∧
    fDivergence X M kl h = ∫ y, density M Q y * kl (density X Q y / density M Q y) ∂Q := by
  have heq : (fun y => kl (density X M y)) =ᵐ[M]
      fun y => kl (density X Q y / density M Q y) := by
    filter_upwards [Measure.rnDeriv_eq_div hXQ hMQ] with y hy
    simp only [density, hy, ENNReal.toReal_div]
  refine ⟨(integrable_toReal_rnDeriv_mul_iff hMQ).2 (h.2.congr heq), ?_⟩
  unfold fDivergence
  exact (integral_congr_ae heq).trans (integral_toReal_rnDeriv_mul hMQ).symm

theorem js_is_average_kl {P Q : Measure Y} [IsProbabilityMeasure P]
    [IsProbabilityMeasure Q] (hPQ : P ≪ Q) :
    ∃ (hJS : CanIntegrate P Q js) (hP : CanIntegrate P (midpoint P Q) kl)
      (hQ : CanIntegrate Q (midpoint P Q) kl),
      fDivergence P Q js hJS =
        (fDivergence P (midpoint P Q) kl hP + fDivergence Q (midpoint P Q) kl hQ) / 2 := by
  let M := midpoint P Q
  let _ : IsProbabilityMeasure M := midpoint_probability P Q
  let F := fun y => density M Q y * kl (density P Q y / density M Q y)
  let G := fun y => density M Q y * kl (density Q Q y / density M Q y)
  have hMq : M ≪ Q := midpoint_ac hPQ
  have hP := kl_integrable_half_mixture (midpoint_mixture_left P Q)
  have hQ := kl_integrable_half_mixture (midpoint_mixture_right P Q)
  obtain ⟨hF, hFP⟩ := kl_common_weighted hPQ hMq hP
  obtain ⟨hG, hGQ⟩ := kl_common_weighted (Measure.AbsolutelyContinuous.rfl : Q ≪ Q) hMq hQ
  have hEq : (fun y => js (density P Q y)) =ᵐ[Q] fun y => (F y + G y) / 2 := by
    filter_upwards [midpoint_density (P := P) (Q := Q), Measure.rnDeriv_self Q] with y hy hs
    have hh : density M Q y = (density P Q y + 1) / 2 := hy
    have hself : density Q Q y = 1 := by simp [density, hs]
    rw [js_scalar_kl_mixture (r := density P Q y) ENNReal.toReal_nonneg]
    dsimp only [F, G]
    rw [hh, hself]
    ring
  change Integrable F Q at hF
  change Integrable G Q at hG
  have hInt : Integrable (fun y => js (density P Q y)) Q := ((hF.add hG).div_const 2).congr hEq.symm
  refine ⟨⟨hPQ, hInt⟩, hP, hQ, ?_⟩
  unfold fDivergence at hFP hGQ ⊢
  rw [integral_congr_ae hEq, integral_div, integral_add hF hG, ← hFP, ← hGQ]

end
end ITBoundV4JensenShannon

#print axioms ITBoundV4JensenShannon.js_is_average_kl

namespace ITBoundArxivV3Terms.RatesV3
open MeasureTheory ProbabilityTheory Filter
open scoped ENNReal

theorem centeredArmMean_eq_def9 {Ω A Y : Type*} [DecidableEq A]
    (data : ℕ → Ω → EstimatorV3.Observation A PUnit Y)
    (Z : ℕ → Ω → ℝ) (a : A) (m : ℝ) (n : ℕ) (w : Ω)
    (hs : 0 < (EstimatorV3.armIndices (fun i : Fin n => data i.val w) a).card) :
    centeredArmMean (fun i w => (data i w).treatment) Z a m n w =
      EstimatorV3.marginalMean (fun i : Fin n => data i.val w) a
        (fun i => Z i.val w) hs - m := by
  let S := armIndicesInRange (fun i w => (data i w).treatment) a n w
  let F := EstimatorV3.armIndices (fun i : Fin n => data i.val w) a
  have hSum (f : ℕ → ℝ) : (∑ i ∈ F, f i.val) = ∑ i ∈ S, f i := by
    dsimp [S, F, armIndicesInRange, EstimatorV3.armIndices]
    rw [Finset.sum_filter, Finset.sum_filter]
    exact Fin.sum_univ_eq_sum_range (fun i => if (data i w).treatment = a then f i else 0) n
  have hCard := hSum (fun _ => 1)
  simp only [Finset.sum_const, nsmul_eq_mul, mul_one] at hCard
  change (∑ i ∈ S, Z i w) / (S.card : ℝ) - m = (∑ i ∈ F, Z i.val w) / (F.card : ℝ) - m
  rw [← hCard, hSum (fun i => Z i w)]

theorem fitted_ArmMean_difference_bound {A Ω : Type*} [DecidableEq A]
    (T : ℕ → Ω → A) (Zfit Ztrue : ℕ → Ω → ℝ) (a : A) (n : ℕ) (w : Ω)
    (M : ℝ) (h : ∀ i ∈ armIndicesInRange T a n w, |Zfit i w - Ztrue i w| ≤ M)
    (hs : 0 < (armIndicesInRange T a n w).card) :
    |(∑ i ∈ armIndicesInRange T a n w, (Zfit i w - Ztrue i w)) /
      ((armIndicesInRange T a n w).card : ℝ)| ≤ M := by
  let S := armIndicesInRange T a n w
  have hs' : 0 < (S.card : ℝ) := by exact_mod_cast hs
  rw [abs_div, abs_of_pos hs']
  apply (div_le_iff₀ hs').mpr
  calc
    _ ≤ ∑ i ∈ S, |Zfit i w - Ztrue i w| := Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ _i ∈ S, M := Finset.sum_le_sum h
    _ = _ := by simp [nsmul_eq_mul, mul_comm]

#print axioms centeredArmMean_eq_def9
#print axioms fitted_ArmMean_difference_bound
end ITBoundArxivV3Terms.RatesV3

namespace ITBoundArxivV3Terms.RatesV3
open MeasureTheory ProbabilityTheory Filter
open scoped ENNReal

section WeightedRisk

variable {Ω A : Type*} [MeasurableSpace Ω] [MeasurableSpace A] [MeasurableSingletonClass A]
  [Fintype A] {P : Measure Ω} [IsProbabilityMeasure P]

/-- The part of the uncorrected marginal risk that varies with the propensity. -/
def marginalRiskWithRadius (P : Measure Ω) (T : Ω → A) (base : Ω → ℝ)
    (lam : A → ℝ) (B : ℝ → ℝ) (q : A → ℝ) : ℝ :=
  ∫ w, base w + lam (T w) * B (q (T w)) ∂ P

theorem marginal_risk_as_arm_sum (T : Ω → A) (hT : Measurable T) (base : Ω → ℝ)
    (hBase : Integrable base P) (lam : A → ℝ) (B : ℝ → ℝ) (q : A → ℝ) :
    marginalRiskWithRadius P T base lam B q =
      (∫ w, base w ∂ P) + ∑ a, P.real {w | T w = a} * (lam a * B (q a)) := by
  let F (a : A) := ({w | T w = a} : Set Ω).indicator (fun _ => lam a * B (q a))
  have hF (a : A) : MeasurableSet {w | T w = a} :=
    (measurableSet_singleton a).preimage hT
  have hInt (a : A) : Integrable (F a) P :=
    (integrable_const _).indicator (hF a)
  have h : (fun w => lam (T w) * B (q (T w))) = (fun w => ∑ a, F a w) := by
    ext w
    rw [Finset.sum_eq_single_of_mem (T w) (Finset.mem_univ _) (fun a _ hne => by
      simp [F, Set.indicator_of_notMem, Ne.symm hne])]
    simp [F]
  unfold marginalRiskWithRadius
  have hTotal : (fun w => base w + lam (T w) * B (q (T w))) =
      (fun w => base w + ∑ a, F a w) := by
    funext w
    exact congrArg (base w + ·) (congrFun h w)
  rw [hTotal, integral_add hBase (integrable_finsetSum _ (fun a _ => hInt a)),
    integral_finsetSum _ (fun a _ => hInt a)]
  congr 1
  refine Finset.sum_congr rfl (fun a _ => ?_)
  simp only [F, integral_indicator_const _ (hF a), smul_eq_mul]

theorem marginal_risk_difference (T : Ω → A) (hT : Measurable T) (base : Ω → ℝ)
    (hBase : Integrable base P) (lam : A → ℝ) (B : ℝ → ℝ) (q p : A → ℝ) :
    marginalRiskWithRadius P T base lam B q - marginalRiskWithRadius P T base lam B p =
      ∑ a, P.real {w | T w = a} * lam a * (B (q a) - B (p a)) := by
  rw [marginal_risk_as_arm_sum T hT base hBase, marginal_risk_as_arm_sum T hT base hBase]
  rw [add_sub_add_left_eq_sub, ← Finset.sum_sub_distrib]
  refine Finset.sum_congr rfl (fun a _ => ?_)
  ring

theorem marginal_risk_propensity_drift (T : Ω → A) (hT : Measurable T) (base : Ω → ℝ)
    (hBase : Integrable base P) (lam : A → ℝ) (B : ℝ → ℝ) (q p : A → ℝ)
    {I : Set ℝ} {W : ℝ} {L : ℝ≥0} (hW : 0 ≤ W)
    (hw : ∀ a, |P.real {w | T w = a} * lam a| ≤ W)
    (hq : ∀ a, q a ∈ I) (hp : ∀ a, p a ∈ I) (hLip : LipschitzOnWith L B I) :
    |marginalRiskWithRadius P T base lam B q - marginalRiskWithRadius P T base lam B p| ≤
      (W * (L : ℝ)) * ∑ a, |q a - p a| := by
  rw [marginal_risk_difference T hT base hBase]
  refine (Finset.abs_sum_le_sum_abs _ _).trans ?_
  rw [Finset.mul_sum]
  apply Finset.sum_le_sum
  intro a _
  rw [abs_mul]
  have hR : |B (q a) - B (p a)| ≤ (L : ℝ) * |q a - p a| := by
    simpa only [Real.dist_eq] using hLip.dist_le_mul _ (hq a) _ (hp a)
  calc
    _ ≤ W * ((L : ℝ) * |q a - p a|) :=
      mul_le_mul (hw a) hR (abs_nonneg _) hW
    _ = _ := by ring

theorem marginal_risk_exp_propensity_drift (T : Ω → A) (hT : Measurable T)
    (base : Ω → ℝ) (hBase : Integrable base P) (h : A → ℝ)
    (B : ℝ → ℝ) (q p : A → ℝ) {I : Set ℝ} {M : ℝ} {L : ℝ≥0}
    (hh : ∀ a, h a ≤ M)
    (hq : ∀ a, q a ∈ I) (hp : ∀ a, p a ∈ I) (hLip : LipschitzOnWith L B I) :
    |marginalRiskWithRadius P T base (fun a => Real.exp (h a)) B q -
      marginalRiskWithRadius P T base (fun a => Real.exp (h a)) B p| ≤
      (Real.exp M * (L : ℝ)) * ∑ a, |q a - p a| := by
  refine marginal_risk_propensity_drift T hT base hBase _ B q p (Real.exp_nonneg _) ?_ hq hp hLip
  intro a
  have hp0 : 0 ≤ P.real {w | T w = a} := ENNReal.toReal_nonneg
  have hp1 : P.real {w | T w = a} ≤ 1 := by
    rw [measureReal_def, ← ENNReal.toReal_one]
    exact ENNReal.toReal_mono ENNReal.one_ne_top (prob_le_one)
  rw [abs_of_nonneg (mul_nonneg hp0 (Real.exp_nonneg _))]
  have hmul := mul_le_mul hp1 (Real.exp_monotone (hh a)) (Real.exp_nonneg _) (by norm_num)
  simpa using hmul

end WeightedRisk

section FiniteArms

variable {Ω A : Type*} [MeasurableSpace Ω] {P : Measure Ω} [Fintype A]
  {rate : ℕ → ℝ}

theorem finite_sum_abs_Op (X : A → ℕ → Ω → ℝ)
    (hRate : ∀ n, 0 ≤ rate n) (hX : ∀ a, Op P (X a) rate) :
    Op P (fun n w => ∑ a, |X a n w|) rate := by
  classical
  have hAux (s : Finset A) : Op P (fun n w => ∑ a ∈ s, |X a n w|) rate := by
    induction s using Finset.induction_on with
    | empty =>
      intro ε hε
      refine ⟨1, zero_lt_one, 0, ?_⟩
      intro n hn
      simp only [Finset.sum_empty, abs_zero, one_mul]
      have hEmpty : {w : Ω | rate n < (0 : ℝ)} = ∅ := by
        ext w
        simp [not_lt_of_ge (hRate n)]
      rw [hEmpty, measure_empty]
      positivity
    | insert a s ha hs =>
      have ha' : Op P (fun n w => |X a n w|) rate := by
        simpa only [Op, abs_abs] using hX a
      have hsum := Op_add hRate hRate ha' hs
      have hsum' : Op P (fun n w => |X a n w| + ∑ b ∈ s, |X b n w|) rate :=
        Op_scale_dominate (K := 2) (by norm_num) hsum (fun n => by ring_nf; rfl)
      simpa only [Finset.sum_insert ha] using hsum'
  exact hAux Finset.univ

theorem finite_arm_L2_Op (X : A → ℕ → Ω → ℝ)
    (hRate : ∀ n, 0 ≤ rate n) (hX : ∀ a, Op P (X a) rate) :
    Op P (fun n w => ‖(WithLp.toLp 2 (fun a => X a n w) : EuclideanSpace ℝ A)‖) rate := by
  apply Op_dominate_on hp_univ (finite_sum_abs_Op X hRate hX) (show 0 < (1 : ℝ) by norm_num)
  intro n w _
  have hs : 0 ≤ ∑ a, |X a n w| := Finset.sum_nonneg (fun _ _ => abs_nonneg _)
  simp only [abs_of_nonneg (norm_nonneg _), abs_of_nonneg hs, one_mul]
  apply (sq_le_sq₀ (norm_nonneg _) hs).mp
  rw [EuclideanSpace.norm_sq_eq]
  simpa only [WithLp.ofLp_toLp, Real.norm_eq_abs] using
    (Finset.sum_sq_le_sq_sum_of_nonneg (s := Finset.univ)
      (f := fun a => |X a n w|) (fun _ _ => abs_nonneg _))

end FiniteArms

#print axioms marginal_risk_exp_propensity_drift
#print axioms finite_arm_L2_Op
end ITBoundArxivV3Terms.RatesV3

open MeasureTheory Set
open ITBoundArxivV3Terms.DivergenceV3
open scoped ENNReal

namespace ITBoundV4Bhattacharyya
noncomputable section
variable {Y : Type*} [MeasurableSpace Y]

def affinity (P Q m : Measure Y) :=
  ∫ y, Real.sqrt (density P m y * density Q m y) ∂m

def ratio (P Q m : Measure Y) (y : Y) : ℝ := density Q m y / density P m y

private theorem affinity_integrable (P Q m : Measure Y) [IsProbabilityMeasure P]
    [IsProbabilityMeasure Q] :
    Integrable (fun y => Real.sqrt (density P m y * density Q m y)) m := by
  have hPI : Integrable (density P m) m := Measure.integrable_toReal_rnDeriv
  have hQI : Integrable (density Q m) m := Measure.integrable_toReal_rnDeriv
  apply (hPI.add hQI).mono'
  · exact (Real.continuous_sqrt.measurable.comp
      ((DivergenceV4Formulas.density_measurable P m).mul
        (DivergenceV4Formulas.density_measurable Q m))).aestronglyMeasurable
  · filter_upwards with y
    have hp : 0 ≤ density P m y := ENNReal.toReal_nonneg
    have hq : 0 ≤ density Q m y := ENNReal.toReal_nonneg
    rw [Real.norm_eq_abs, abs_of_nonneg (Real.sqrt_nonneg _)]
    exact (Real.sqrt_le_left (add_nonneg hp hq)).2 (by nlinarith)

private theorem sqrtRatio_weighted (P Q m : Measure Y) (y : Y) :
    density P m y * Real.sqrt (ratio P Q m y) =
      Real.sqrt (density P m y * density Q m y) := by
  let p := density P m y
  let q := density Q m y
  change p * Real.sqrt (q / p) = Real.sqrt (p * q)
  have hp : 0 ≤ p := ENNReal.toReal_nonneg
  have hq : 0 ≤ q := ENNReal.toReal_nonneg
  by_cases h0 : p = 0
  · simp [h0]
  · rw [Real.sqrt_div hq, Real.sqrt_mul hp]
    have hsp : Real.sqrt p ≠ 0 := (Real.sqrt_pos.2 (lt_of_le_of_ne hp (Ne.symm h0))).ne'
    field_simp
    rw [Real.sq_sqrt hp, mul_comm]

theorem affinity_eq_expectation {P Q m : Measure Y} [IsProbabilityMeasure P]
    [IsProbabilityMeasure Q] [SigmaFinite m] (hP : P ≪ m) :
    Integrable (fun y => Real.sqrt (ratio P Q m y)) P ∧
      affinity P Q m = ∫ y, Real.sqrt (ratio P Q m y) ∂P := by
  have hae : (fun y => density P m y * Real.sqrt (ratio P Q m y)) =ᵐ[m]
      (fun y => Real.sqrt (density P m y * density Q m y)) :=
    ae_of_all m (sqrtRatio_weighted P Q m)
  exact ⟨(integrable_toReal_rnDeriv_mul_iff hP).1
    ((affinity_integrable P Q m).congr hae.symm),
    (integral_congr_ae hae.symm).trans (integral_toReal_rnDeriv_mul hP)⟩

theorem ratio_eq_inverse {P Q m : Measure Y} [IsProbabilityMeasure P]
    [IsProbabilityMeasure Q] [SigmaFinite m] (hPQ : P ≪ Q) (hP : P ≪ m) (hQ : Q ≪ m) :
    ratio P Q m =ᵐ[P] fun y => (density P Q y)⁻¹ := by
  filter_upwards [hPQ.ae_le (Measure.rnDeriv_eq_div hP hQ)] with y hy
  simp only [ratio, density, hy, ENNReal.toReal_div, inv_div]

theorem ratio_ae_pos {P Q m : Measure Y} [IsProbabilityMeasure P]
    [IsProbabilityMeasure Q] [SigmaFinite m] (hPQ : P ≪ Q) (hP : P ≪ m) (hQ : Q ≪ m) :
    ∀ᵐ y ∂P, 0 < ratio P Q m y := by
  filter_upwards [ratio_eq_inverse hPQ hP hQ, Measure.rnDeriv_pos hPQ,
    hPQ.ae_le (Measure.rnDeriv_ne_top P Q)] with y hy hpos hfin
  exact hy ▸ inv_pos.mpr (ENNReal.toReal_pos hpos.ne' hfin)

theorem ratio_log_integral {P Q m : Measure Y} [IsProbabilityMeasure P]
    [IsProbabilityMeasure Q] [SigmaFinite m] (hK : CanIntegrate P Q kl)
    (hP : P ≪ m) (hQ : Q ≪ m) :
    Integrable (fun y => Real.log (ratio P Q m y)) P ∧
      (∫ y, Real.log (ratio P Q m y) ∂P) = - fDivergence P Q kl hK := by
  have hlog : Integrable (fun y => Real.log (density P Q y)) P :=
    (integrable_toReal_rnDeriv_mul_iff hK.1).1 hK.2
  have heq : (fun y => Real.log (ratio P Q m y)) =ᵐ[P]
      fun y => -Real.log (density P Q y) := by
    filter_upwards [ratio_eq_inverse hK.1 hP hQ] with y hy
    simp only [hy, Real.log_inv]
  refine ⟨hlog.neg.congr heq.symm, ?_⟩
  unfold fDivergence kl
  rw [integral_congr_ae heq, integral_neg]
  congr 1
  exact (integral_toReal_rnDeriv_mul hK.1).symm

theorem sqrt_ratio_log_integral {P Q m : Measure Y} [IsProbabilityMeasure P]
    [IsProbabilityMeasure Q] [SigmaFinite m] (hK : CanIntegrate P Q kl)
    (hP : P ≪ m) (hQ : Q ≪ m) :
    Integrable (fun y => Real.log (Real.sqrt (ratio P Q m y))) P ∧
      (∫ y, Real.log (Real.sqrt (ratio P Q m y)) ∂P) = -(fDivergence P Q kl hK) / 2 := by
  obtain ⟨hlogI, hlog⟩ := ratio_log_integral hK hP hQ
  have heq : (fun y => Real.log (Real.sqrt (ratio P Q m y))) =
      fun y => Real.log (ratio P Q m y) / 2 := by
    funext y
    exact Real.log_sqrt (x := ratio P Q m y)
      (div_nonneg ENNReal.toReal_nonneg ENNReal.toReal_nonneg)
  rw [heq, integral_div, hlog]
  exact ⟨hlogI.div_const 2, rfl⟩

private theorem log_jensen_positive {P : Measure Y} [IsProbabilityMeasure P] {s : Y → ℝ}
    (hs : Integrable s P) (hlog : Integrable (fun y => Real.log (s y)) P)
    (hpos : ∀ᵐ y ∂P, 0 < s y) :
    0 < (∫ y, s y ∂P) ∧ (∫ y, Real.log (s y) ∂P) ≤ Real.log (∫ y, s y ∂P) := by
  have hnn : 0 ≤ᵐ[P] s := hpos.mono fun _ h => h.le
  have hb : 0 < ∫ y, s y ∂P := by
    rw [integral_pos_iff_support_of_nonneg_ae hnn hs]
    have heq : Function.support s =ᵐ[P] Set.univ := by
      filter_upwards [hpos] with y hy
      simp [Function.mem_support, hy.ne']
    simp [measure_congr heq]
  refine ⟨hb, ?_⟩
  let b : ℝ := ∫ y, s y ∂P
  have hI : Integrable (fun y => Real.log b + (s y / b - 1)) P :=
    (integrable_const _).add ((hs.div_const _).sub (integrable_const _))
  have hpoint : ∀ᵐ y ∂P, Real.log (s y) ≤ Real.log b + (s y / b - 1) := by
    filter_upwards [hpos] with y hy
    have hdiv := Real.log_le_sub_one_of_pos (div_pos hy hb)
    rw [Real.log_div hy.ne' hb.ne'] at hdiv
    linarith
  calc
    _ ≤ ∫ y, Real.log b + (s y / b - 1) ∂P := integral_mono_ae hlog hI hpoint
    _ = _ := by
      have hSi : Integrable (fun y => s y / b - 1) P :=
        (hs.div_const b).sub (integrable_const _)
      have hDi : Integrable (fun y => s y / b) P := hs.div_const b
      rw [integral_add (integrable_const _) hSi, integral_sub hDi (integrable_const _),
        integral_div]
      simp [b, hb.ne']

theorem affinity_jensen {P Q m : Measure Y} [IsProbabilityMeasure P]
    [IsProbabilityMeasure Q] [SigmaFinite m] (hK : CanIntegrate P Q kl)
    (hP : P ≪ m) (hQ : Q ≪ m) :
    0 < affinity P Q m ∧ -(fDivergence P Q kl hK) / 2 ≤ Real.log (affinity P Q m) := by
  obtain ⟨hI, hMean⟩ := affinity_eq_expectation (Q := Q) hP
  obtain ⟨hlI, hl⟩ := sqrt_ratio_log_integral hK hP hQ
  have hPos : ∀ᵐ y ∂P, 0 < Real.sqrt (ratio P Q m y) := by
    filter_upwards [ratio_ae_pos hK.1 hP hQ] with y hy using Real.sqrt_pos.2 hy
  obtain ⟨hMeanPos, hJensen⟩ := log_jensen_positive hI hlI hPos
  rw [hMean, ← hl]
  exact ⟨hMeanPos, hJensen⟩

theorem h2_via_affinity_and_exp {P Q m : Measure Y} [IsProbabilityMeasure P]
    [IsProbabilityMeasure Q] [SigmaFinite m] (hH : CanIntegrate P Q hellinger)
    (hK : CanIntegrate P Q kl) (hP : P ≪ m) (hQ : Q ≪ m) :
    fDivergence P Q hellinger hH = 1 - affinity P Q m ∧
    fDivergence P Q hellinger hH ≤ 1 - Real.exp (-(fDivergence P Q kl hK) / 2) ∧
    1 - Real.exp (-(fDivergence P Q kl hK) / 2) ≤ fDivergence P Q kl hK / 2 := by
  have hEq : fDivergence P Q hellinger hH = 1 - affinity P Q m :=
    DivergenceV4Formulas.hellinger_common hH.1 hP hQ
  obtain ⟨hBC, hj⟩ := affinity_jensen hK hP hQ
  refine ⟨hEq, ?_, ?_⟩
  · rw [hEq]
    exact sub_le_sub_left ((Real.exp_le_exp.mpr hj).trans_eq (Real.exp_log hBC)) _
  · linarith [Real.add_one_le_exp (-(fDivergence P Q kl hK) / 2)]


def bhattacharyyaDistance (P Q m : Measure Y) := -Real.log (affinity P Q m)

theorem hellinger_square_common {P Q m : Measure Y} [IsProbabilityMeasure P]
    [IsProbabilityMeasure Q] [SigmaFinite m] (hH : CanIntegrate P Q hellinger)
    (hP : P ≪ m) (hQ : Q ≪ m) :
    fDivergence P Q hellinger hH =
      (1/2 : ℝ) * ∫ y, (Real.sqrt (density P m y) - Real.sqrt (density Q m y))^2 ∂m := by
  change (∫ y, hellinger (DivergenceV4Formulas.density P Q y) ∂Q) = _
  rw [DivergenceV4Formulas.common_form hP hQ hellinger, ← integral_const_mul]
  apply integral_congr_ae
  filter_upwards [DivergenceV4Formulas.density_chain (m := m) hH.1] with y hy
  let p := density P m y
  let q := density Q m y
  change q * ((Real.sqrt (p / q) - 1)^2 / 2) = (1 / 2) * (Real.sqrt p - Real.sqrt q)^2
  have hp0 : 0 ≤ p := ENNReal.toReal_nonneg
  have hq0 : 0 ≤ q := ENNReal.toReal_nonneg
  by_cases hq : q = 0
  · have hp : p = 0 := by
      change p = density P Q y * q at hy
      rw [hy, hq, mul_zero]
    simp [hp, hq]
  · rw [Real.sqrt_div hp0]
    have hs : Real.sqrt q ≠ 0 := (Real.sqrt_pos.2 (lt_of_le_of_ne hq0 (Ne.symm hq))).ne'
    have alg (a b : ℝ) (hb : b ≠ 0) :
        b^2 * ((a / b - 1)^2 / 2) = (1/2 : ℝ) * (a-b)^2 := by
      field_simp
    simpa only [Real.sq_sqrt hq0] using alg (Real.sqrt p) (Real.sqrt q) hs

theorem ratio_log_common {P Q m : Measure Y} [IsProbabilityMeasure P]
    [IsProbabilityMeasure Q] [SigmaFinite m] (hK : CanIntegrate P Q kl)
    (hP : P ≪ m) (hQ : Q ≪ m) :
    ((∫ y, Real.log (ratio P Q m y) ∂P) =
      ∫ y, density P m y * Real.log (ratio P Q m y) ∂m) ∧
    ((∫ y, density P m y * Real.log (ratio P Q m y) ∂m) =
      -fDivergence P Q kl hK) := by
  have hchange : (∫ y, Real.log (ratio P Q m y) ∂P) =
      ∫ y, density P m y * Real.log (ratio P Q m y) ∂m :=
    (integral_toReal_rnDeriv_mul hP).symm
  exact ⟨hchange, hchange.symm.trans (ratio_log_integral hK hP hQ).2⟩

theorem sqrt_propensity_vs_kl_cap {e : ℝ} (he : 0 < e) :
    1 - Real.sqrt e ≤ -(1/2 : ℝ) * Real.log e := by
  have hs := Real.log_le_sub_one_of_pos (Real.sqrt_pos.2 he)
  rw [Real.log_sqrt he.le] at hs
  linarith

end
end ITBoundV4Bhattacharyya

#print axioms ITBoundV4Bhattacharyya.h2_via_affinity_and_exp

open MeasureTheory ProbabilityTheory Set Filter
open scoped ENNReal Topology ProbabilityTheory

noncomputable section

namespace V4DataProcessing
open ITBoundArxivV3Terms DivergenceV3

private theorem continuousOn_positive {f : ℝ → ℝ} (hf : ConvexOn ℝ (Ici 0) f) :
    ContinuousOn f (Ioi 0) :=
  (hf.subset (Ioi_subset_Ici_self) (convex_Ioi 0)).continuousOn isOpen_Ioi

private theorem measurable_nonnegative_extension {f : ℝ → ℝ} (hf : ConvexOn ℝ (Ici 0) f) :
    ∃ F : ℝ → ℝ, Measurable F ∧ ∀ x, 0 ≤ x → F x = f x := by
  classical
  refine ⟨(Ioi 0).piecewise f (fun _ => f 0), ?_, ?_⟩
  · exact (continuousOn_positive hf).measurable_piecewise continuousOn_const measurableSet_Ioi
  · intro x hx
    rcases hx.eq_or_lt with rfl | hx
    · simp
    · exact Set.piecewise_eq_of_mem _ _ _ hx

private theorem affine_lower {f : ℝ → ℝ} (hf : ConvexOn ℝ (Ici 0) f) :
    ∃ a b : ℝ, ∀ x, 0 ≤ x → a * x + b ≤ f x := by
  let S := (fun z : ℝ => (f 1 - f z) / (1 - z)) '' Ico 0 1
  have hnon : S.Nonempty := ⟨_, ⟨0, by norm_num, rfl⟩⟩
  have hbd : BddAbove S := by
    refine ⟨(f 2 - f 1) / (2 - 1), ?_⟩
    rintro _ ⟨z, hz, rfl⟩
    exact hf.slope_mono_adjacent hz.1 (by norm_num) hz.2 (by norm_num)
  let a := sSup S
  refine ⟨a, f 1 - a, fun x hx => ?_⟩
  rcases lt_trichotomy x 1 with hx' | rfl | hx'
  · have h : (f 1 - f x) / (1 - x) ≤ a :=
      le_csSup hbd ⟨x, ⟨hx, hx'⟩, rfl⟩
    have h' := (div_le_iff₀ (sub_pos.mpr hx')).mp h
    nlinarith
  · ring_nf
    exact le_rfl
  · have h : a ≤ (f x - f 1) / (x - 1) := by
      apply csSup_le hnon
      rintro _ ⟨z, hz, rfl⟩
      exact hf.slope_mono_adjacent hz.1 hx hz.2 hx'
    have h' := (le_div_iff₀ (sub_pos.mpr hx')).mp h
    nlinarith

private theorem zero_condExp_event {α : Type*} {m mα : MeasurableSpace α}
    {μ : MeasureTheory.Measure α} [IsFiniteMeasure μ] (hm : m ≤ mα)
    {r : α → ℝ} (hr : Integrable r μ) (hr₀ : ∀ᵐ x ∂μ, 0 ≤ r x) :
    ∀ᵐ x ∂μ, μ[r | m] x = 0 → r x = 0 := by
  let E : Set α := {x | μ[r | m] x = 0}
  have hEm : MeasurableSet[m] E :=
    stronglyMeasurable_condExp.measurable (measurableSet_singleton 0)
  have hE : MeasurableSet E := hm E hEm
  have hzero : ∫ x in E, r x ∂μ = 0 := by
    rw [← setIntegral_condExp hm hr hEm]
    exact setIntegral_congr_fun hE (fun x hx => hx) |>.trans (by simp)
  have h := (integral_eq_zero_iff_of_nonneg_ae (ae_restrict_of_ae hr₀) hr.restrict).mp hzero
  exact (ae_restrict_iff' hE).mp h

private theorem condExp_at_zero {α : Type*} {m mα : MeasurableSpace α}
    {μ : MeasureTheory.Measure α} [IsFiniteMeasure μ] (hm : m ≤ mα)
    {r : α → ℝ} (hr : Integrable r μ) (hr₀ : ∀ᵐ x ∂μ, 0 ≤ r x)
    (f : ℝ → ℝ) (hfr : Integrable (f ∘ r) μ) :
    ∀ᵐ x ∂μ, μ[r | m] x = 0 → μ[f ∘ r | m] x = f 0 := by
  let E : Set α := {x | μ[r | m] x = 0}
  have hEm : MeasurableSet[m] E :=
    stronglyMeasurable_condExp.measurable (measurableSet_singleton 0)
  have hE : MeasurableSet E := hm E hEm
  have hzero := zero_condExp_event hm hr hr₀
  have heq : E.indicator (f ∘ r) =ᵐ[μ] E.indicator (fun _ => f 0) := by
    filter_upwards [hzero] with x hx
    by_cases h : x ∈ E
    · simp [h, hx h]
    · simp [h]
  have hc := condExp_congr_ae (m := m) heq
  filter_upwards [condExp_indicator (μ := μ) (f := f ∘ r) hfr hEm,
    condExp_indicator (μ := μ) (f := fun _ => f 0) (integrable_const (f 0)) hEm, hc]
    with x h₁ h₂ h₃ hx
  have hx' : x ∈ E := hx
  rw [condExp_const hm] at h₂
  exact (by simpa [hx'] using h₁.symm.trans (h₃.trans h₂))


private def shifted (f : ℝ → ℝ) (t x : ℝ) : ℝ :=
  f ((1 - t) * max x 0 + t)

private theorem shifted_continuous {f : ℝ → ℝ} (hf : ConvexOn ℝ (Ici 0) f)
    {t : ℝ} (ht : 0 < t) (ht₁ : t ≤ 1) : Continuous (shifted f t) := by
  unfold shifted
  exact (continuousOn_positive hf).comp_continuous (by fun_prop)
    (fun x => by change 0 < (1 - t) * max x 0 + t
                 exact add_pos_of_nonneg_of_pos (mul_nonneg (sub_nonneg.mpr ht₁) (le_max_right _ _)) ht)

private theorem shifted_convex {f : ℝ → ℝ} (hf : ConvexOn ℝ (Ici 0) f)
    {t : ℝ} (ht : 0 ≤ t) (ht₁ : t ≤ 1) : ConvexOn ℝ (Ici 0) (shifted f t) := by
  refine ⟨convex_Ici 0, ?_⟩
  intro x hx y hy a b ha hb hab
  have hxy : 0 ≤ a * x + b * y := add_nonneg (mul_nonneg ha hx) (mul_nonneg hb hy)
  have hx' : 0 ≤ (1 - t) * x + t := add_nonneg (mul_nonneg (sub_nonneg.mpr ht₁) hx) ht
  have hy' : 0 ≤ (1 - t) * y + t := add_nonneg (mul_nonneg (sub_nonneg.mpr ht₁) hy) ht
  simp only [shifted, smul_eq_mul, max_eq_left (show 0 ≤ x from hx), max_eq_left (show 0 ≤ y from hy), max_eq_left hxy]
  have h := hf.2 hx' hy' ha hb hab
  simp only [smul_eq_mul] at h
  convert h using 2
  linear_combination -t * hab

private theorem shifted_le {f : ℝ → ℝ} (hf : IsGenerator f)
    {t x : ℝ} (ht : 0 ≤ t) (ht₁ : t ≤ 1) (hx : 0 ≤ x) :
    shifted f t x ≤ (1 - t) * f x := by
  have h := hf.1.2 hx (show (1 : ℝ) ∈ Ici 0 by norm_num) (sub_nonneg.mpr ht₁) ht
    (sub_add_cancel 1 t)
  simpa [shifted, max_eq_left hx, smul_eq_mul, hf.2] using h

private theorem shifted_condExp_le {α : Type*} {m mα : MeasurableSpace α}
    {μ : MeasureTheory.Measure α} [IsFiniteMeasure μ] (hm : m ≤ mα)
    {r : α → ℝ} (hr : Integrable r μ) (hr₀ : ∀ᵐ x ∂μ, 0 ≤ r x)
    {f : ℝ → ℝ} (hf : IsGenerator f) (hfr : Integrable (f ∘ r) μ)
    {t : ℝ} (ht : 0 < t) (ht₁ : t ≤ 1) :
    ∀ᵐ x ∂μ, shifted f t (μ[r | m] x) ≤ (1 - t) * μ[f ∘ r | m] x := by
  have hc := shifted_continuous hf.1 ht ht₁
  obtain ⟨a, b, hab⟩ := affine_lower hf.1
  have hlo : Integrable (fun x => (a * (1 - t)) * r x + (a * t + b)) μ :=
    (hr.const_mul _).add (integrable_const _)
  have hup : Integrable (fun x => (1 - t) * (f ∘ r) x) μ := hfr.const_mul _
  have hlow : (fun x => (a * (1 - t)) * r x + (a * t + b)) ≤ᵐ[μ] shifted f t ∘ r := by
    filter_upwards [hr₀] with x hx
    have h := hab ((1 - t) * r x + t)
      (add_nonneg (mul_nonneg (sub_nonneg.mpr ht₁) hx) ht.le)
    simpa [Function.comp, shifted, max_eq_left hx, mul_add, mul_assoc, add_assoc] using h
  have hupper : shifted f t ∘ r ≤ᵐ[μ] (fun x => (1 - t) * (f ∘ r) x) := by
    filter_upwards [hr₀] with x hx using shifted_le hf ht.le ht₁ hx
  have hInt : Integrable (shifted f t ∘ r) μ :=
    integrable_of_le_of_le (hc.measurable.comp_aemeasurable hr.aemeasurable).aestronglyMeasurable
      hlow hupper hlo hup
  have hJ := (shifted_convex hf.1 ht.le ht₁).map_condExp_le hm
    (hc.lowerSemicontinuous.lowerSemicontinuousOn (Ici 0))
    hr₀ isClosed_Ici hr hInt
  have hM := condExp_mono (m := m) hInt hup hupper
  have hC := condExp_smul (μ := μ) (1 - t) (f ∘ r) m
  filter_upwards [hJ, hM, hC] with x hxJ hxM hxC
  exact hxJ.trans (hxM.trans_eq hxC)

private theorem normalized_condExp_le {α : Type*} {m mα : MeasurableSpace α}
    {μ : MeasureTheory.Measure α} [IsFiniteMeasure μ] (hm : m ≤ mα)
    {r : α → ℝ} (hr : Integrable r μ) (hr₀ : ∀ᵐ x ∂μ, 0 ≤ r x)
    {f : ℝ → ℝ} (hf : IsGenerator f) (hfr : Integrable (f ∘ r) μ) :
    ∀ᵐ x ∂μ, f (μ[r | m] x) ≤ μ[f ∘ r | m] x := by
  let ε := fun n : ℕ => 1 / ((n : ℝ) + 2)
  have hε₀ (n : ℕ) : 0 < ε n := by dsimp [ε]; positivity
  have hε₁ (n : ℕ) : ε n ≤ 1 := by
    apply (div_le_iff₀ (show 0 < (n : ℝ) + 2 by positivity)).mpr
    have hn : 0 ≤ (n : ℝ) := Nat.cast_nonneg _
    linarith
  have hε : Tendsto ε atTop (𝓝 0) := by
    have h := tendsto_atTop_add_const_right _ 2 (tendsto_natCast_atTop_atTop (R := ℝ))
    simpa [ε, one_div, Function.comp_def] using tendsto_inv_atTop_zero.comp h
  have haux : ∀ᵐ x ∂μ, ∀ n, shifted f (ε n) (μ[r | m] x) ≤
       (1 - ε n) * μ[f ∘ r | m] x :=
    (ae_all_iff).mpr (fun n => shifted_condExp_le hm hr hr₀ hf hfr (hε₀ n) (hε₁ n))
  filter_upwards [haux, condExp_nonneg (m := m) hr₀, condExp_at_zero hm hr hr₀ f hfr]
    with x hx hpos hzero
  change 0 ≤ μ[r | m] x at hpos
  rcases eq_or_lt_of_le hpos with h | h
  · exact ((congrArg f h.symm).trans (hzero h.symm).symm).le
  · have h0 : Tendsto (fun n => (1 - ε n) * μ[r | m] x + ε n) atTop (𝓝 (μ[r | m] x)) := by
      simpa using ((((tendsto_const_nhds (x := (1 : ℝ))).sub hε).mul_const (μ[r | m] x)).add hε)
    have hm' : Ioi (0 : ℝ) ∈ 𝓝 (μ[r | m] x) := isOpen_Ioi.mem_nhds h
    have hc : ContinuousAt f (μ[r | m] x) :=
      (continuousOn_positive hf.1 (μ[r | m] x) h).continuousAt hm'
    have h1 : Tendsto (fun n => shifted f (ε n) (μ[r | m] x)) atTop (𝓝 (f (μ[r | m] x))) := by
      have hh : (fun n => shifted f (ε n) (μ[r | m] x)) =
          f ∘ (fun n => (1 - ε n) * μ[r | m] x + ε n) := by
        funext n
        simp only [shifted, max_eq_left h.le, Function.comp_apply]
      rw [hh]
      exact hc.tendsto.comp h0
    have h2 : Tendsto (fun n => (1 - ε n) * μ[f ∘ r | m] x)
        atTop (𝓝 (μ[f ∘ r | m] x)) := by
      simpa using (((tendsto_const_nhds (x := (1 : ℝ))).sub hε).mul_const (μ[f ∘ r | m] x))
    exact le_of_tendsto_of_tendsto' h1 h2 hx

private theorem measurable_generator_density {α : Type*} [MeasurableSpace α]
    (P Q : Measure α) {f : ℝ → ℝ} (hf : IsGenerator f) :
    Measurable (f ∘ density P Q) := by
  obtain ⟨F, hF, hEq⟩ := measurable_nonnegative_extension hf.1
  have hr : Measurable (density P Q) := (Measure.measurable_rnDeriv P Q).ennreal_toReal
  have h : f ∘ density P Q = F ∘ density P Q := funext (fun x => (hEq _ ENNReal.toReal_nonneg).symm)
  rw [h]
  exact hF.comp hr

private theorem map_canIntegrate_and_le {α β : Type*} [MeasurableSpace α]
    [mβ : MeasurableSpace β] (P Q : Measure α) [IsProbabilityMeasure P] [IsProbabilityMeasure Q]
    {g : α → β} (hg : Measurable g) {f : ℝ → ℝ} (hf : IsGenerator f)
    (h : CanIntegrate P Q f) :
    ∃ hi : CanIntegrate (P.map g) (Q.map g) f,
      fDivergence (P.map g) (Q.map g) f hi ≤ fDivergence P Q f h := by
  let s : β → ℝ := f ∘ density (P.map g) (Q.map g)
  have hs : Measurable s := measurable_generator_density _ _ hf
  have hμr : Integrable (density P Q) Q := Measure.integrable_toReal_rnDeriv
  have hR : s ∘ g ≤ᵐ[Q] Q[(f ∘ density P Q) | mβ.comap g] := by
    filter_upwards [toReal_rnDeriv_map h.1 hg,
      normalized_condExp_le hg.comap_le hμr (ae_of_all _ fun _ => ENNReal.toReal_nonneg) hf h.2]
      with x hρ hJ
    change f (density (P.map g) (Q.map g) (g x)) ≤ _
    calc f (density (P.map g) (Q.map g) (g x)) = f (Q[density P Q | mβ.comap g] x) :=
          congrArg f hρ
      _ ≤ _ := hJ
  obtain ⟨a, b, hab⟩ := affine_lower hf.1
  let lo := fun x => a * density (P.map g) (Q.map g) (g x) + b
  have hMean : Integrable (fun x => density (P.map g) (Q.map g) (g x)) Q := by
    exact (integrable_congr (toReal_rnDeriv_map h.1 hg)).mpr integrable_condExp
  have hLo : Integrable lo Q := (hMean.const_mul _).add (integrable_const _)
  have hLe : lo ≤ᵐ[Q] s ∘ g := ae_of_all _ (fun _ => hab _ ENNReal.toReal_nonneg)
  have hC : Integrable (s ∘ g) Q :=
    integrable_of_le_of_le (hs.comp hg).aestronglyMeasurable hLe hR hLo integrable_condExp
  have hi : CanIntegrate (P.map g) (Q.map g) f :=
    ⟨h.1.map hg, (integrable_map_measure hs.stronglyMeasurable.aestronglyMeasurable
      hg.aemeasurable).mpr hC⟩
  refine ⟨hi, ?_⟩
  change (∫ y, s y ∂Q.map g) ≤ ∫ x, (f ∘ density P Q) x ∂Q
  rw [integral_map hg.aemeasurable hs.stronglyMeasurable.aestronglyMeasurable]
  calc (∫ x, s (g x) ∂Q) ≤ ∫ x, Q[(f ∘ density P Q) | mβ.comap g] x ∂Q :=
      integral_mono_ae hC integrable_condExp hR
    _ = _ := integral_condExp hg.comap_le

/-- Appendix B, Data Processing Inequality on its finite branch, for the
actual common Markov kernel and with no continuity requirement at zero. -/
theorem markov_data_processing_finite {α β : Type*} [MeasurableSpace α] [MeasurableSpace β]
    (P Q : Measure α) [IsProbabilityMeasure P] [IsProbabilityMeasure Q]
    (K : Kernel α β) [IsMarkovKernel K] {f : ℝ → ℝ} (hf : IsGenerator f)
    (h : CanIntegrate P Q f) :
    ∃ hi : CanIntegrate (K ∘ₘ P) (K ∘ₘ Q) f,
      fDivergence (K ∘ₘ P) (K ∘ₘ Q) f hi ≤ fDivergence P Q f h := by
  let r : α → ℝ := f ∘ density P Q
  have hF : (Q ⊗ₘ K).map Prod.fst = Q := Measure.fst_compProd Q K
  have hR : (f ∘ density (P ⊗ₘ K) (Q ⊗ₘ K)) =ᵐ[Q ⊗ₘ K] r ∘ Prod.fst := by
    filter_upwards [ProbabilityTheory.rnDeriv_measure_compProd_left P Q K] with p hp
    exact congrArg (fun z : ℝ≥0∞ => f z.toReal) hp
  have hr : Measurable r := measurable_generator_density P Q hf
  have hJ : CanIntegrate (P ⊗ₘ K) (Q ⊗ₘ K) f := by
    refine ⟨h.1.compProd_left K, (integrable_congr hR).mpr ?_⟩
    refine (integrable_map_measure hr.stronglyMeasurable.aestronglyMeasurable
      measurable_fst.aemeasurable).mp ?_
    rw [hF]
    exact h.2
  have hD : fDivergence (P ⊗ₘ K) (Q ⊗ₘ K) f hJ = fDivergence P Q f h := by
    change (∫ z, (f ∘ density (P ⊗ₘ K) (Q ⊗ₘ K)) z ∂Q ⊗ₘ K) = ∫ x, r x ∂Q
    rw [integral_congr_ae hR]
    change (∫ z : α × β, r z.1 ∂Q ⊗ₘ K) = ∫ x, r x ∂Q
    rw [← integral_map measurable_fst.aemeasurable hr.stronglyMeasurable.aestronglyMeasurable, hF]
  obtain ⟨hi, hI⟩ := map_canIntegrate_and_le (P ⊗ₘ K) (Q ⊗ₘ K) measurable_snd hf hJ
  change ∃ hi' : CanIntegrate (K ∘ₘ P) (K ∘ₘ Q) f, _ ≤ _
  rw [← Measure.snd_compProd P K, ← Measure.snd_compProd Q K]
  exact ⟨hi, hI.trans_eq hD⟩

#print axioms markov_data_processing_finite

/-- Definition 1 with the Lebesgue integral interpreted in the extended reals. -/
def divergence {α : Type*} [MeasurableSpace α] (P Q : Measure α) (f : ℝ → ℝ) :
    EReal :=
  ConvexDualV3.extendedExpectation Q (fun x => (f (density P Q x) : EReal))

theorem divergence_negative_part_finite {α : Type*} [MeasurableSpace α]
    (P Q : Measure α) [IsProbabilityMeasure P] [IsProbabilityMeasure Q]
    {f : ℝ → ℝ} (hf : IsGenerator f) :
    (∫⁻ x, ENNReal.ofReal (-f (density P Q x)) ∂Q) < ⊤ := by
  obtain ⟨a, b, hab⟩ := affine_lower hf.1
  have hr : Integrable (density P Q) Q := Measure.integrable_toReal_rnDeriv
  have hn : Integrable (fun x => -(a * density P Q x + b)) Q :=
    ((hr.const_mul a).add (integrable_const b)).neg
  exact lt_of_le_of_lt (lintegral_mono (fun x => ENNReal.ofReal_le_ofReal
    (neg_le_neg (hab _ ENNReal.toReal_nonneg)))) hn.lintegral_lt_top

private theorem divergence_top_of_not_integrable {α : Type*} [MeasurableSpace α]
    (P Q : Measure α) [IsProbabilityMeasure P] [IsProbabilityMeasure Q]
    {f : ℝ → ℝ} (hf : IsGenerator f) (h : ¬ Integrable (f ∘ density P Q) Q) :
    divergence P Q f = ⊤ := by
  by_contra hne
  obtain ⟨η, hη, _⟩ := EReal.exists_between_coe_real (lt_top_iff_ne_top.mpr hne)
  exact h (ConvexDualV3.integrable_of_extendedExpectation_le Q _
    (measurable_generator_density P Q hf).aemeasurable
    (divergence_negative_part_finite P Q hf) hη.le)

/-- Appendix B, Data Processing Inequality. The inequality includes the
possibly infinite right-hand side of Definition 1. -/
theorem markov_data_processing {α β : Type*} [MeasurableSpace α] [MeasurableSpace β]
    (P Q : Measure α) [IsProbabilityMeasure P] [IsProbabilityMeasure Q]
    (K : Kernel α β) [IsMarkovKernel K] (hPQ : P ≪ Q) {f : ℝ → ℝ} (hf : IsGenerator f) :
    K ∘ₘ P ≪ K ∘ₘ Q ∧ divergence (K ∘ₘ P) (K ∘ₘ Q) f ≤ divergence P Q f := by
  constructor
  · rw [← Measure.snd_compProd P K, ← Measure.snd_compProd Q K]
    exact (hPQ.compProd_left K).map measurable_snd
  · by_cases hI : Integrable (f ∘ density P Q) Q
    · obtain ⟨h, hle⟩ := markov_data_processing_finite P Q K hf ⟨hPQ, hI⟩
      have hLeft : divergence (K ∘ₘ P) (K ∘ₘ Q) f =
          (fDivergence (K ∘ₘ P) (K ∘ₘ Q) f h : EReal) :=
        ConvexDualV3.extendedExpectation_coe_eq_integral _ _ h.2
      have hRight : divergence P Q f = (fDivergence P Q f ⟨hPQ, hI⟩ : EReal) :=
        ConvexDualV3.extendedExpectation_coe_eq_integral _ _ hI
      rw [hLeft, hRight]
      exact EReal.coe_le_coe_iff.mpr hle
    · rw [divergence_top_of_not_integrable P Q hf hI]
      exact le_top

#print axioms divergence_negative_part_finite
#print axioms markov_data_processing

end V4DataProcessing
end

namespace V4DataProcessing
open ITBoundArxivV3Terms DivergenceV3

theorem divergence_eq_v3_fdiv {α : Type*} [MeasurableSpace α]
    (f : ℝ → ℝ) (P Q : Measure α) :
    divergence P Q f = PolicyMetricsV3.fdiv f P Q := by
  simp only [divergence, ConvexDualV3.extendedExpectation, PolicyMetricsV3.fdiv, density,
    ← EReal.coe_neg, EReal.real_coe_toENNReal]

theorem v3_dataProcessingStatement {α β : Type*} [MeasurableSpace α] [MeasurableSpace β]
    (f : ℝ → ℝ) (P Q : Measure α) [IsProbabilityMeasure P] [IsProbabilityMeasure Q]
    (K : Kernel α β) [IsMarkovKernel K] :
    PolicyMetricsV3.DataProcessingStatement f P Q K := by
  intro hf hPQ
  have h := (markov_data_processing P Q K hPQ hf.2).2
  change PolicyMetricsV3.fdiv f (P ⊗ₘ K).snd (Q ⊗ₘ K).snd ≤ PolicyMetricsV3.fdiv f P Q
  rw [Measure.snd_compProd, Measure.snd_compProd]
  simpa only [divergence_eq_v3_fdiv] using h

#print axioms divergence_eq_v3_fdiv
#print axioms v3_dataProcessingStatement
end V4DataProcessing

open MeasureTheory Set Filter
open ITBoundArxivV3Terms
open scoped RealInnerProductSpace ENNReal NNReal

namespace ITBoundV4RKHS
noncomputable section
variable {Y H : Type*} [MeasurableSpace Y]
  [NormedAddCommGroup H] [InnerProductSpace ℝ H] [CompleteSpace H] [RKHS ℝ H Y ℝ]

def scalarKernel (H : Type*) [NormedAddCommGroup H] [InnerProductSpace ℝ H]
    [CompleteSpace H] [RKHS ℝ H Y ℝ] (x y : Y) : ℝ :=
  RKHS.kernel H x y 1

def measurableTests : Submodule ℝ H where
  carrier := {h | Measurable (fun y : Y => h y)}
  zero_mem' := by
    change Measurable (fun y : Y => (0 : H) y)
    simpa only [RKHS.coe_zero, Pi.zero_apply] using
      (measurable_const : Measurable (fun _ : Y => (0 : ℝ)))
  add_mem' := by
    intro f g hf hg
    change Measurable (fun y : Y => f y) at hf
    change Measurable (fun y : Y => g y) at hg
    change Measurable (fun y : Y => (f + g) y)
    simp only [RKHS.coe_add, Pi.add_apply]
    exact hf.add hg
  smul_mem' := by
    intro c f hf
    change Measurable (fun y : Y => f y) at hf
    change Measurable (fun y : Y => (c • f) y)
    simp only [RKHS.coe_smul, Pi.smul_apply, smul_eq_mul]
    exact measurable_const.mul hf

set_option maxHeartbeats 1000000 in
theorem evaluation_measurable_of_kernel
    (hm : Measurable (fun p : Y × Y => scalarKernel H p.1 p.2)) (f : H) :
    Measurable (fun y : Y => f y) := by
  let A : Set H := {RKHS.kerFun H y v | (y : Y) (v : ℝ)}
  have hspan : Submodule.span ℝ A ≤ measurableTests (Y := Y) := by
    apply Submodule.span_le.mpr
    rintro _ ⟨x, v, rfl⟩
    have h1 : Measurable (fun y : Y => (RKHS.kerFun H x (1 : ℝ)) y) := by
      simp only [RKHS.kerFun_apply]
      change Measurable (fun y : Y => scalarKernel H y x)
      have hc : Measurable (fun y : Y => (y, x)) := measurable_id.prodMk measurable_const
      simpa only [Function.comp_def] using hm.comp hc
    have heq : RKHS.kerFun H x v = v • RKHS.kerFun H x (1 : ℝ) := by
      simpa only [smul_eq_mul, mul_one] using (RKHS.kerFun H x).map_smul v (1 : ℝ)
    exact heq.symm ▸ (measurableTests (Y := Y) (H := H)).smul_mem v h1
  have hf : f ∈ closure (Submodule.span ℝ A : Set H) := by
    rw [← Submodule.topologicalClosure_coe, RKHS.kerFun_dense]
    exact Submodule.mem_top
  obtain ⟨seq, hseq, hlim⟩ := mem_closure_iff_seq_limit.1 hf
  apply measurable_of_tendsto_metrizable (fun n => hspan (hseq n))
  exact tendsto_pi_nhds.2 fun x =>
    ((RKHS.continuous_eval_const x).tendsto f).comp hlim

omit [MeasurableSpace Y] in
theorem scalarKernel_diag (y : Y) :
    scalarKernel H y y = ‖RKHS.kerFun H y (1 : ℝ)‖^2 := by
  have heq := RKHS.kernel_inner (H := H) y y (1 : ℝ) (1 : ℝ)
  simpa only [scalarKernel, Real.inner_apply, mul_one, real_inner_self_eq_norm_sq] using heq

omit [MeasurableSpace Y] in
theorem evaluation_bound {K : ℝ} (hK : 0 ≤ K) (hdiag : ∀ y : Y, scalarKernel H y y ≤ K)
    (f : H) (y : Y) : |f y| ≤ ‖f‖ * Real.sqrt K := by
  have hc : ‖RKHS.kerFun H y (1 : ℝ)‖ ≤ Real.sqrt K :=
    (Real.le_sqrt (norm_nonneg _) hK).2 ((scalarKernel_diag (H := H) y).symm.trans_le (hdiag y))
  have heq : ⟪RKHS.kerFun H y (1 : ℝ), f⟫ = f y := by
    simpa only [Real.inner_apply, one_mul] using RKHS.kerFun_inner (H := H) y (1 : ℝ) f
  calc
    |f y| = ‖⟪RKHS.kerFun H y (1 : ℝ), f⟫‖ := by rw [heq, Real.norm_eq_abs]
    _ ≤ ‖RKHS.kerFun H y (1 : ℝ)‖ * ‖f‖ := norm_inner_le_norm _ _
    _ ≤ ‖f‖ * Real.sqrt K := by rw [mul_comm ‖f‖]; exact mul_le_mul_of_nonneg_right hc (norm_nonneg _)

theorem evaluation_integrable {M : Measure Y} [IsProbabilityMeasure M]
    (hm : Measurable (fun p : Y × Y => scalarKernel H p.1 p.2))
    {K : ℝ} (hK : 0 ≤ K) (hdiag : ∀ y : Y, scalarKernel H y y ≤ K)
    (f : H) : Integrable (fun y : Y => f y) M := by
  refine Integrable.of_bound (evaluation_measurable_of_kernel hm f).aestronglyMeasurable
    (‖f‖ * Real.sqrt K) ?_
  exact ae_of_all M (fun y => by rw [Real.norm_eq_abs]; exact evaluation_bound hK hdiag f y)

def expectationFunctional (M : Measure Y) [IsProbabilityMeasure M]
    (hm : Measurable (fun p : Y × Y => scalarKernel H p.1 p.2))
    {K : ℝ} (hK : 0 ≤ K) (hdiag : ∀ y : Y, scalarKernel H y y ≤ K) :
    H →L[ℝ] ℝ :=
  LinearMap.mkContinuous
    { toFun := fun f => ∫ y, f y ∂M
      map_add' := by
        intro f g
        simp only [RKHS.coe_add, Pi.add_apply]
        exact integral_add (evaluation_integrable hm hK hdiag f)
          (evaluation_integrable hm hK hdiag g)
      map_smul' := by
        intro c f
        simp only [RKHS.coe_smul, Pi.smul_apply, smul_eq_mul, RingHom.id_apply]
        exact integral_const_mul c (fun y => f y) }
    (Real.sqrt K) (by
      intro f
      calc
        ‖∫ y, f y ∂M‖ ≤ ∫ y, ‖f y‖ ∂M := norm_integral_le_integral_norm _
        _ ≤ ∫ _ : Y, ‖f‖ * Real.sqrt K ∂M :=
          integral_mono_ae (evaluation_integrable hm hK hdiag f).norm
            (integrable_const _) (ae_of_all M (fun y => by
              change ‖f y‖ ≤ ‖f‖ * Real.sqrt K
              rw [Real.norm_eq_abs]
              exact evaluation_bound hK hdiag f y))
        _ = Real.sqrt K * ‖f‖ := by simp [mul_comm])

theorem mean_embedding_exists (M : Measure Y) [IsProbabilityMeasure M]
    (hm : Measurable (fun p : Y × Y => scalarKernel H p.1 p.2))
    {K : ℝ} (hK : 0 ≤ K) (hdiag : ∀ y : Y, scalarKernel H y y ≤ K) :
    ∃ mean : H, ∀ f : H, ⟪mean, f⟫ = ∫ y, f y ∂M := by
  refine ⟨(InnerProductSpace.toDual ℝ H).symm (expectationFunctional M hm hK hdiag), ?_⟩
  intro f
  exact InnerProductSpace.toDual_symm_apply

theorem ball_integrability (P Q : Measure Y) [IsProbabilityMeasure P] [IsProbabilityMeasure Q]
    (hm : Measurable (fun p : Y × Y => scalarKernel H p.1 p.2))
    {K : ℝ} (hK : 0 ≤ K) (hdiag : ∀ y : Y, scalarKernel H y y ≤ K) :
    ∀ f : H, ‖f‖ ≤ 1 → Integrable (fun y : Y => RKHS.eval H y f) P ∧
      Integrable (fun y : Y => RKHS.eval H y f) Q :=
  fun f _ => ⟨evaluation_integrable hm hK hdiag f, evaluation_integrable hm hK hdiag f⟩

theorem mmd_corollary_from_measurable_kernel (P Q : Measure Y)
    [IsProbabilityMeasure P] [IsProbabilityMeasure Q] {e : ℝ≥0}
    (he : 0 < e) (he1 : e ≤ 1) (hmix : DivergenceV3.StructuralMixture e P Q)
    (hm : Measurable (fun p : Y × Y => scalarKernel H p.1 p.2))
    {K : ℝ} (hK : 0 ≤ K) (hdiag : ∀ y : Y, scalarKernel H y y ≤ K) :
    PolicyMetricsV3.mmd P Q (ball_integrability P Q hm hK hdiag) ≤
      ENNReal.ofReal (2 * Real.sqrt K *
        min (1 - (e : ℝ)) (Real.sqrt (-(1/2 : ℝ) * Real.log (e : ℝ)))) :=
  ProofAudit.mmd_corollary_T1_3 P Q he he1 hmix hdiag (ball_integrability P Q hm hK hdiag)

theorem mmd_eq_norm_mean_difference (P Q : Measure Y)
    [IsProbabilityMeasure P] [IsProbabilityMeasure Q]
    (hF : ∀ f : H, ‖f‖ ≤ 1 → Integrable (fun y : Y => RKHS.eval H y f) P ∧
      Integrable (fun y : Y => RKHS.eval H y f) Q)
    (meanP meanQ : H)
    (hP : ∀ f : H, ⟪meanP, f⟫ = ∫ y, f y ∂P)
    (hQ : ∀ f : H, ⟪meanQ, f⟫ = ∫ y, f y ∂Q) :
    PolicyMetricsV3.mmd P Q hF = ENNReal.ofReal ‖meanP - meanQ‖ := by
  let d := meanP - meanQ
  have hdiff (f : H) : (∫ y, RKHS.eval H y f ∂P) - ∫ y, RKHS.eval H y f ∂Q = ⟪d, f⟫ := by
    change (∫ y, f y ∂P) - ∫ y, f y ∂Q = ⟪meanP - meanQ, f⟫
    rw [← hP f, ← hQ f, inner_sub_left]
  unfold PolicyMetricsV3.mmd
  apply le_antisymm
  · apply iSup_le
    intro f
    rw [hdiff]
    apply ENNReal.ofReal_le_ofReal
    rw [← Real.norm_eq_abs]
    exact (norm_inner_le_norm _ _).trans
      (by simpa only [mul_one] using mul_le_mul_of_nonneg_left f.property (norm_nonneg d))
  · by_cases hd : d = 0
    · change ENNReal.ofReal ‖d‖ ≤ _
      simp [hd]
    · let u : H := ‖d‖⁻¹ • d
      have hdNorm : ‖d‖ ≠ 0 := norm_ne_zero_iff.2 hd
      have hu : ‖u‖ ≤ 1 := by
        change ‖‖d‖⁻¹ • d‖ ≤ 1
        rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg (inv_nonneg.mpr (norm_nonneg d)),
          inv_mul_cancel₀ hdNorm]
      have hinner : ⟪d, u⟫ = ‖d‖ := by
        change ⟪d, ‖d‖⁻¹ • d⟫ = ‖d‖
        rw [real_inner_smul_right, real_inner_self_eq_norm_sq]
        field_simp
      calc
        ENNReal.ofReal ‖d‖ =
            ENNReal.ofReal |(∫ y, RKHS.eval H y u ∂P) - ∫ y, RKHS.eval H y u ∂Q| := by
          rw [hdiff, hinner, abs_of_nonneg (norm_nonneg d)]
        _ ≤ _ := le_iSup (fun f : {f : H // ‖f‖ ≤ 1} =>
          ENNReal.ofReal |(∫ y, RKHS.eval H y f.val ∂P) -
            ∫ y, RKHS.eval H y f.val ∂Q|) (⟨u, hu⟩ : {f : H // ‖f‖ ≤ 1})

end
end ITBoundV4RKHS

#print axioms ITBoundV4RKHS.evaluation_integrable
#print axioms ITBoundV4RKHS.mean_embedding_exists
#print axioms ITBoundV4RKHS.mmd_corollary_from_measurable_kernel
#print axioms ITBoundV4RKHS.mmd_eq_norm_mean_difference

namespace V4DataProcessing
open ITBoundArxivV3Terms DivergenceV3 MeasureTheory
open scoped ENNReal

theorem hellinger_canIntegrate {Y : Type*} [MeasurableSpace Y] (P Q : Measure Y)
    [IsProbabilityMeasure P] [IsProbabilityMeasure Q] (hPQ : P ≪ Q) :
    CanIntegrate P Q hellinger := by
  refine ⟨hPQ, ?_⟩
  have hdom : Integrable (fun y ↦ (density P Q y + 1) / 2) Q :=
    ((Measure.integrable_toReal_rnDeriv (μ := P) (ν := Q)).add (integrable_const _)).div_const 2
  refine hdom.mono' (measurable_generator_density P Q
    ITBoundV4Corollaries.hellinger_isGenerator).aestronglyMeasurable ?_
  refine ae_of_all Q (fun y ↦ ?_)
  have hr : 0 ≤ density P Q y := ENNReal.toReal_nonneg
  have hp : 0 ≤ hellinger (density P Q y) := by unfold hellinger; positivity
  rw [Real.norm_eq_abs, abs_of_nonneg hp, hellinger]
  nlinarith [Real.sqrt_nonneg (density P Q y), Real.sq_sqrt hr]

theorem hellinger_le_half_kl_extended {Y : Type*} [MeasurableSpace Y]
    (P Q : Measure Y) [IsProbabilityMeasure P] [IsProbabilityMeasure Q]
    (hPQ : P ≪ Q) :
    divergence P Q hellinger ≤ ((1 / 2 : ℝ) : EReal) * divergence P Q kl := by
  by_cases hK : Integrable (kl ∘ density P Q) Q
  · let hH := hellinger_canIntegrate P Q hPQ
    have hHext : divergence P Q hellinger = (fDivergence P Q hellinger hH : EReal) :=
      ConvexDualV3.extendedExpectation_coe_eq_integral _ _ hH.2
    have hKext : divergence P Q kl = (fDivergence P Q kl ⟨hPQ, hK⟩ : EReal) :=
      ConvexDualV3.extendedExpectation_coe_eq_integral _ _ hK
    rw [hHext, hKext, ← EReal.coe_mul, EReal.coe_le_coe_iff]
    linarith [hellinger_le_half_kl P Q hH ⟨hPQ, hK⟩]
  · rw [divergence_top_of_not_integrable P Q kl_isGenerator hK,
      EReal.coe_mul_top_of_pos (by norm_num : (0 : ℝ) < 1 / 2)]
    exact le_top

end V4DataProcessing
#print axioms V4DataProcessing.hellinger_le_half_kl_extended

namespace ITBoundV4RKHS
open MeasureTheory ProbabilityTheory Filter
open scoped ENNReal NNReal

theorem boundedTests_integrable {Y : Type*} [MeasurableSpace Y] (P Q : Measure Y)
    [IsProbabilityMeasure P] [IsProbabilityMeasure Q] {C : ℝ} :
    ∀ g ∈ PolicyMetricsV3.BoundedTests (Y := Y) C, Measurable g ∧ Integrable g P ∧ Integrable g Q := by
  intro g hg
  obtain ⟨hm,c,_,_,hb⟩ := hg
  have hn (y : Y) : ‖g y‖ ≤ c := by simpa only [Real.norm_eq_abs] using hb y
  exact ⟨hm, Integrable.of_bound hm.aestronglyMeasurable c (ae_of_all P hn),
    Integrable.of_bound hm.aestronglyMeasurable c (ae_of_all Q hn)⟩

section SCM
variable {U X Y E₀ E₁ E₂ E₃ H : Type*}
  [MeasurableSpace U] [MeasurableSpace X] [MeasurableSpace Y]
  [MeasurableSpace E₀] [MeasurableSpace E₁] [MeasurableSpace E₂] [MeasurableSpace E₃]
  [StandardBorelSpace Y] [Nonempty Y] [NormedAddCommGroup H] [InnerProductSpace ℝ H]
  [CompleteSpace H] [RKHS ℝ H Y ℝ]

local instance probability_observed_scm (M : CausalV3.SCM U X Y E₀ E₁ E₂ E₃)
    (a : Bool) (x : X) : IsProbabilityMeasure (M.P a x) := by
  unfold CausalV3.SCM.P CausalV3.SCM.observationalKernel
  infer_instance

local instance probability_interventional_scm (M : CausalV3.SCM U X Y E₀ E₁ E₂ E₃)
    (a : Bool) (x : X) : IsProbabilityMeasure (M.Q a x) := by
  unfold CausalV3.SCM.Q CausalV3.SCM.interventionalKernel
  infer_instance

/-- Corollary T1.3 for the observational and interventional SCM kernels. -/
theorem scm_corollary_T1_3 (M : CausalV3.SCM U X Y E₀ E₁ E₂ E₃) (a : Bool)
    {C K : ℝ} (hC : 0 < C) (hK : 0 ≤ K)
    (hm : Measurable (fun p : Y × Y => scalarKernel H p.1 p.2))
    (hdiag : ∀ y : Y, scalarKernel H y y ≤ K) :
    ∀ᵐ x ∂M.exogenousLaw.map M.covariate, 0 < M.propensity a x →
      PolicyMetricsV3.ipm (M.P a x) (M.Q a x) (PolicyMetricsV3.BoundedTests (Y := Y) C)
        (boundedTests_integrable (M.P a x) (M.Q a x)) ≤
        ENNReal.ofReal (2 * C * min (1 - M.propensity a x)
          (Real.sqrt (-(1/2 : ℝ) * Real.log (M.propensity a x)))) ∧
      PolicyMetricsV3.mmd (M.P a x) (M.Q a x)
        (ball_integrability (M.P a x) (M.Q a x) hm hK hdiag) ≤
        ENNReal.ofReal (2 * Real.sqrt K * min (1 - M.propensity a x)
          (Real.sqrt (-(1/2 : ℝ) * Real.log (M.propensity a x)))) := by
  filter_upwards [ITBoundV4Conditional.scm_conditional_structuralMixture M a] with x hmix he
  have he' : 0 < (M.propensityKernel x {a}).toNNReal := by exact_mod_cast he
  exact ⟨ProofAudit.ipm_corollary_T1_3 (M.P a x) (M.Q a x) he' hmix.1 hmix hC.le
      (boundedTests_integrable (M.P a x) (M.Q a x)),
    mmd_corollary_from_measurable_kernel (M.P a x) (M.Q a x) he' hmix.1 hmix hm hK hdiag⟩

end SCM
end ITBoundV4RKHS
#print axioms ITBoundV4RKHS.scm_corollary_T1_3

open MeasureTheory ProbabilityTheory Set Filter ITBoundArxivV3Terms
open scoped ENNReal NNReal MeasureTheory ProbabilityTheory

noncomputable section
namespace ITBoundArxivV4Policy

variable {X A Y : Type*} [MeasurableSpace X] [MeasurableSpace A] [MeasurableSpace Y]
  [Fintype A] [MeasurableSingletonClass A]
  (μ : Measure X) [IsProbabilityMeasure μ] (π : Kernel X A) [IsMarkovKernel π]

/-- Integrating against the policy kernel is an exact finite-action sum.
A zero policy mass contributes zero, including for an infinite integrand. -/
theorem policy_lintegral_eq_sum {g : X × A → ℝ≥0∞} (hg : Measurable g) :
    (∫⁻ z, g z ∂(μ ⊗ₘ π)) =
      ∫⁻ x, ∑ a ∈ Finset.univ.filter (fun a => 0 < π x {a}), π x {a} * g (x, a) ∂μ := by
  classical
  rw [Measure.lintegral_compProd hg]
  apply lintegral_congr
  intro x
  rw [lintegral_fintype]
  rw [Finset.sum_filter]
  apply Finset.sum_congr rfl
  intro a _
  by_cases h : 0 < π x {a}
  · simp [h, mul_comm]
  · have hz : π x {a} = 0 := nonpos_iff_eq_zero.mp (not_lt.mp h)
    simp [hz]

omit [Fintype A] [MeasurableSingletonClass A] in
/-- Policy joint reduces to the actual observational joint for the
observational treatment kernel. -/
theorem policyJoint_observational {W : Type*} [MeasurableSpace W] (ν : Measure W)
    [IsProbabilityMeasure ν] [StandardBorelSpace A] [Nonempty A]
    [StandardBorelSpace Y] [Nonempty Y]
    {X₀ : W → X} {A₀ : W → A} {Y₀ : W → Y}
    (hX : AEMeasurable X₀ ν) (hA : AEMeasurable A₀ ν) (hY : AEMeasurable Y₀ ν) :
    PolicyMetricsV3.policyJoint (ν.map X₀) (condDistrib A₀ X₀ ν)
      (condDistrib Y₀ (fun w => (X₀ w, A₀ w)) ν) =
      ν.map (fun w => ((X₀ w, A₀ w), Y₀ w)) := by
  unfold PolicyMetricsV3.policyJoint
  rw [compProd_map_condDistrib hX hA, compProd_map_condDistrib (hX.prodMk hA) hY]

omit [IsMarkovKernel π] in
private theorem measurable_policy_sum {g : X × A → ℝ≥0∞} (hg : Measurable g) :
    Measurable (fun x => ∑ a ∈ Finset.univ.filter (fun a => 0 < π x {a}), π x {a} * g (x, a)) := by
  classical
  have he : (fun x => ∑ a ∈ Finset.univ.filter (fun a => 0 < π x {a}), π x {a} * g (x, a)) =
      (fun x => ∑ a, π x {a} * g (x, a)) := by
    funext x
    rw [Finset.sum_filter]
    apply Finset.sum_congr rfl
    intro a _
    by_cases h : 0 < π x {a}
    · simp [h]
    · have hz : π x {a} = 0 := nonpos_iff_eq_zero.mp (not_lt.mp h)
      simp [hz]
  rw [he]
  exact Finset.measurable_sum _ (fun a _ => (π.measurable_coe (measurableSet_singleton a)).mul
    (hg.comp (measurable_id.prodMk measurable_const)))

variable (P Q : Kernel (X × A) Y) [IsMarkovKernel P] [IsMarkovKernel Q]

/-- Absolute continuity in supported conditional cells implies absolute
continuity of the actual policy joint measures. -/
theorem policyJoint_ac
    (hLocal : ∀ᵐ x ∂μ, ∀ a, 0 < π x {a} → P (x, a) ≪ Q (x, a)) :
    PolicyMetricsV3.policyJoint μ π P ≪ PolicyMetricsV3.policyJoint μ π Q := by
  let Pπ := PolicyMetricsV3.policyJoint μ π P
  let Qπ := PolicyMetricsV3.policyJoint μ π Q
  apply Measure.AbsolutelyContinuous.mk
  intro s hs hQ
  let FP := fun z : X × A => P z (Prod.mk z ⁻¹' s)
  let FQ := fun z : X × A => Q z (Prod.mk z ⁻¹' s)
  have hmP : Measurable FP := Kernel.measurable_kernel_prodMk_left hs
  have hmQ : Measurable FQ := Kernel.measurable_kernel_prodMk_left hs
  change Qπ s = 0 at hQ
  change ((μ ⊗ₘ π) ⊗ₘ Q) s = 0 at hQ
  change ((μ ⊗ₘ π) ⊗ₘ P) s = 0
  rw [Measure.compProd_apply hs, policy_lintegral_eq_sum μ π hmQ,
    lintegral_eq_zero_iff (measurable_policy_sum π hmQ)] at hQ
  rw [Measure.compProd_apply hs, policy_lintegral_eq_sum μ π hmP]
  apply lintegral_eq_zero_of_ae_eq_zero
  filter_upwards [hLocal, hQ] with x hx hxQ
  apply Finset.sum_eq_zero
  intro a ha
  have hpos := (Finset.mem_filter.mp ha).2
  have hQprod : π x {a} * FQ (x, a) = 0 :=
    (Finset.sum_eq_zero_iff.mp hxQ) a ha
  have hQcell := (mul_eq_zero.mp hQprod).resolve_left hpos.ne'
  have hPcell : FP (x, a) = 0 := hx a hpos hQcell
  rw [hPcell, mul_zero]

#print axioms policy_lintegral_eq_sum
#print axioms policyJoint_observational
#print axioms policyJoint_ac

open DivergenceV3

def normalizedGenerator (f : ℝ → ℝ) (b r : ℝ) : ℝ≥0∞ :=
  ENNReal.ofReal (f r - b * (r - 1))

private theorem measurable_for_nonnegative_input {W : Type*} [MeasurableSpace W]
    {r : W → ℝ} {f : ℝ → ℝ} (hf : IsGenerator f) (hr : Measurable r) (h₀ : ∀ x, 0 ≤ r x) :
    Measurable (f ∘ r) := by
  classical
  let F := (Ioi (0 : ℝ)).piecewise f (fun _ => f 0)
  have hc : ContinuousOn f (Ioi 0) := by simpa [interior_Ici] using hf.1.continuousOn_interior
  have hF : Measurable F := hc.measurable_piecewise continuousOn_const measurableSet_Ioi
  have he : f ∘ r = F ∘ r := by
    funext x
    rcases (h₀ x).eq_or_lt with h | h
    · simp [F, ← h]
    · simp [F, h]
  rw [he]
  exact hF.comp hr

private theorem generator_support_at_one {f : ℝ → ℝ} (hf : IsGenerator f) :
    ∃ b : ℝ, ∀ r : ℝ, 0 ≤ r → b * (r - 1) ≤ f r := by
  let b := derivWithin f (Iio 1) 1
  refine ⟨b, fun r hr => ?_⟩
  have h1 : (1 : ℝ) ∈ interior (Ici (0 : ℝ)) := by simp
  rcases lt_trichotomy r 1 with h | rfl | h
  · have hs := hf.1.slope_le_leftDeriv_of_mem_interior hr h1 h
    rw [slope_def_field, hf.2] at hs
    change (0 - f r) / (1 - r) ≤ b at hs
    have hs' := (div_le_iff₀ (sub_pos.mpr h)).mp hs
    nlinarith
  · simp [hf.2]
  · have hs := (hf.1.leftDeriv_le_rightDeriv_of_mem_interior h1).trans
      (hf.1.rightDeriv_le_slope_of_mem_interior h1 (Set.mem_Ici.mpr hr) h)
    rw [slope_def_field, hf.2] at hs
    change b ≤ (f r - 0) / (r - 1) at hs
    have hs' := (le_div_iff₀ (sub_pos.mpr h)).mp hs
    linarith

private theorem fdiv_eq_normalized_lintegral {W : Type*} [MeasurableSpace W]
    (L R : Measure W) [IsProbabilityMeasure L] [IsProbabilityMeasure R]
    (hac : L ≪ R) {f : ℝ → ℝ} (hf : IsGenerator f) {b : ℝ}
    (hb : ∀ r, 0 ≤ r → b * (r - 1) ≤ f r) :
    PolicyMetricsV3.fdiv f L R =
      ((∫⁻ y, normalizedGenerator f b (density L R y) ∂R) : EReal) := by
  have hm : Measurable (f ∘ density L R) :=
    measurable_for_nonnegative_input hf (Measure.measurable_rnDeriv L R).ennreal_toReal
      (fun _ => ENNReal.toReal_nonneg)
  let base := fun y => b * (density L R y - 1)
  have hd : Integrable (density L R) R := Measure.integrable_toReal_rnDeriv
  have hBase : Integrable base R := (hd.sub (integrable_const 1)).const_mul b
  have hmBase : (∫ y, base y ∂R) = 0 := by
    dsimp only [base]
    rw [integral_const_mul, integral_sub hd (integrable_const _), density_mean_one L R hac]
    simp
  have he := ConvexDualV3.extendedExpectation_eq_integral_add_lintegral R hBase
    hm.aemeasurable.coe_real_ereal (ae_of_all R fun y => EReal.coe_le_coe_iff.mpr
      (hb (density L R y) ENNReal.toReal_nonneg))
  have heq : PolicyMetricsV3.fdiv f L R =
      ConvexDualV3.extendedExpectation R (fun y => ((f ∘ density L R) y : EReal)) := by
    simp only [PolicyMetricsV3.fdiv, ConvexDualV3.extendedExpectation, density, Function.comp_apply,
      ← EReal.coe_neg, EReal.real_coe_toENNReal]
  rw [heq, he, hmBase, EReal.coe_zero, zero_add]
  simp only [Function.comp_apply, base, normalizedGenerator, ← EReal.coe_sub, EReal.real_coe_toENNReal]

variable [MeasurableSpace.CountableOrCountablyGenerated (X × A) Y]

def cellMoment (f : ℝ → ℝ) (b : ℝ) (z : X × A) : ℝ≥0∞ :=
  ∫⁻ y, normalizedGenerator f b ((P.rnDeriv Q z y).toReal) ∂Q z

omit [Fintype A] [MeasurableSingletonClass A] [IsMarkovKernel P] [IsMarkovKernel Q] in
private theorem measurable_normalized_kernel_density {f : ℝ → ℝ} (hf : IsGenerator f) (b : ℝ) :
    Measurable (fun zy : (X × A) × Y => normalizedGenerator f b ((P.rnDeriv Q zy.1 zy.2).toReal)) := by
  let r := fun zy : (X × A) × Y => (P.rnDeriv Q zy.1 zy.2).toReal
  have hr : Measurable r := (Kernel.measurable_rnDeriv P Q).ennreal_toReal
  have hfr := measurable_for_nonnegative_input hf hr (fun _ => ENNReal.toReal_nonneg)
  exact (hfr.sub (measurable_const.mul (hr.sub measurable_const))).ennreal_ofReal

omit [Fintype A] [MeasurableSingletonClass A] [IsMarkovKernel P] in
theorem measurable_cellMoment {f : ℝ → ℝ} (hf : IsGenerator f) (b : ℝ) :
    Measurable (cellMoment P Q f b) :=
  (measurable_normalized_kernel_density P Q hf b).lintegral_kernel_prod_right'

omit [Fintype A] [MeasurableSingletonClass A] in
theorem cellMoment_eq_fdiv {z : X × A} (hz : P z ≪ Q z) {f : ℝ → ℝ}
    (hf : IsGenerator f) {b : ℝ} (hb : ∀ r, 0 ≤ r → b * (r - 1) ≤ f r) :
    (cellMoment P Q f b z : EReal) = PolicyMetricsV3.fdiv f (P z) (Q z) := by
  rw [fdiv_eq_normalized_lintegral (P z) (Q z) hz hf hb]
  apply congrArg (fun k : ℝ≥0∞ => (k : EReal))
  apply lintegral_congr_ae
  filter_upwards [Kernel.rnDeriv_eq_rnDeriv_measure (κ := P) (η := Q) (a := z)] with y hy
  simp [hy, density]

/-- The policy joint and source finite-action sum agree even when the
integral of the nonnegative conditional divergence is infinite. -/
theorem policy_joint_divergence_extended {f : ℝ → ℝ} (hf : IsGenerator f)
    (hLocal : ∀ᵐ x ∂μ, ∀ a, 0 < π x {a} → P (x, a) ≪ Q (x, a)) :
    PolicyMetricsV3.fdiv f (PolicyMetricsV3.policyJoint μ π P)
      (PolicyMetricsV3.policyJoint μ π Q) =
    ((∫⁻ x, ∑ a ∈ Finset.univ.filter (fun a => 0 < π x {a}),
      π x {a} * (PolicyMetricsV3.fdiv f (P (x, a)) (Q (x, a))).toENNReal ∂μ) : EReal) := by
  obtain ⟨b, hb⟩ := generator_support_at_one hf
  let : IsProbabilityMeasure (PolicyMetricsV3.policyJoint μ π P) := by
    unfold PolicyMetricsV3.policyJoint
    infer_instance
  let : IsProbabilityMeasure (PolicyMetricsV3.policyJoint μ π Q) := by
    unfold PolicyMetricsV3.policyJoint
    infer_instance
  have h := policyJoint_ac μ π P Q hLocal
  rw [fdiv_eq_normalized_lintegral _ _ h hf hb]
  have hRN := rnDeriv_measure_compProd_right (μ ⊗ₘ π) P Q
  apply congrArg (fun k : ℝ≥0∞ => (k : EReal))
  have H :
      (fun zy => normalizedGenerator f b (density (PolicyMetricsV3.policyJoint μ π P)
        (PolicyMetricsV3.policyJoint μ π Q) zy)) =ᵐ[(μ ⊗ₘ π) ⊗ₘ Q]
      fun zy => normalizedGenerator f b ((P.rnDeriv Q zy.1 zy.2).toReal) := by
    filter_upwards [hRN] with zy hzy
    exact congrArg (fun r : ℝ≥0∞ => normalizedGenerator f b r.toReal) hzy
  change (∫⁻ zy, _ ∂((μ ⊗ₘ π) ⊗ₘ Q)) = _
  rw [lintegral_congr_ae H,
    Measure.lintegral_compProd (measurable_normalized_kernel_density P Q hf b)]
  change (∫⁻ z, cellMoment P Q f b z ∂(μ ⊗ₘ π)) = _
  rw [policy_lintegral_eq_sum μ π (measurable_cellMoment P Q hf b)]
  apply lintegral_congr_ae
  filter_upwards [hLocal] with x hx
  apply Finset.sum_congr rfl
  intro a ha
  rw [← cellMoment_eq_fdiv P Q (hx a (Finset.mem_filter.mp ha).2) hf hb,
    EReal.toENNReal_coe]

#print axioms cellMoment_eq_fdiv
#print axioms policy_joint_divergence_extended

private theorem fdiv_eq_finite {W : Type*} [MeasurableSpace W]
    (L R : Measure W) {f : ℝ → ℝ} (h : CanIntegrate L R f) :
    PolicyMetricsV3.fdiv f L R = (fDivergence L R f h : EReal) := by
  have he := ConvexDualV3.extendedExpectation_coe_eq_integral R _ h.2
  simpa only [PolicyMetricsV3.fdiv, ConvexDualV3.extendedExpectation, density, fDivergence,
    ← EReal.coe_neg, EReal.real_coe_toENNReal] using he

/-- Corollary T1.2 for arbitrary overlap on the supported actions. Its
joint inequality uses the actual kernel laws and allows an infinite radius
integral. A zero-mass arm is omitted from both sums. -/
theorem policy_joint_radius_le {f : ℝ → ℝ} (hf : IsGenerator f) (e : A → X → ℝ≥0)
    (hLocal : ∀ᵐ x ∂μ, ∀ a, 0 < π x {a} →
      0 < e a x ∧ StructuralMixture (e a x) (P (x, a)) (Q (x, a))) :
    PolicyMetricsV3.fdiv f (PolicyMetricsV3.policyJoint μ π P)
      (PolicyMetricsV3.policyJoint μ π Q) ≤
    ((∫⁻ x, ∑ a ∈ Finset.univ.filter (fun a => 0 < π x {a}),
      π x {a} * ENNReal.ofReal (radius f (e a x : ℝ)) ∂μ) : EReal) := by
  have hAC : ∀ᵐ x ∂μ, ∀ a, 0 < π x {a} → P (x, a) ≪ Q (x, a) :=
    hLocal.mono (fun x hx a ha => structural_ac (hx a ha).1.ne' (hx a ha).2)
  rw [policy_joint_divergence_extended μ π P Q hf hAC]
  apply EReal.coe_ennreal_le_coe_ennreal_iff.mpr
  apply lintegral_mono_ae
  filter_upwards [hLocal] with x hx
  apply Finset.sum_le_sum
  intro a ha
  obtain ⟨he, hm⟩ := hx a (Finset.mem_filter.mp ha).2
  have h := ITBoundV4Conditional.convex_canIntegrate_of_structuralMixture hf he hm
  rw [fdiv_eq_finite _ _ h, EReal.real_coe_toENNReal]
  exact mul_le_mul_of_nonneg_left (ENNReal.ofReal_le_ofReal (radius_bound f hf he hm h)) bot_le

#print axioms policy_joint_radius_le
end ITBoundArxivV4Policy
end

namespace ITBoundArxivV3Terms.ExponentialV3

open MeasureTheory ProbabilityTheory Set
open scoped ENNReal NNReal

noncomputable section

private theorem real_density_of_withDensity_mul
    {Y : Type*} [MeasurableSpace Y] {m : Measure Y} {p q r : Y → ℝ}
    (hqM : Measurable q) (hrM : Measurable r)
    (hq₀ : ∀ y, 0 ≤ q y) (hr₀ : ∀ y, 0 ≤ r y)
    (hprod : ∀ y, q y * r y = p y)
    [SigmaFinite (m.withDensity (fun y ↦ ENNReal.ofReal (q y)))] :
    DivergenceV3.density (m.withDensity (fun y ↦ ENNReal.ofReal (p y)))
      (m.withDensity (fun y ↦ ENNReal.ofReal (q y))) =ᵐ[
        m.withDensity (fun y ↦ ENNReal.ofReal (q y))] r := by
  have hm : m.withDensity (fun y ↦ ENNReal.ofReal (p y)) =
      (m.withDensity (fun y ↦ ENNReal.ofReal (q y))).withDensity
        (fun y ↦ ENNReal.ofReal (r y)) := by
    rw [← withDensity_mul m hqM.ennreal_ofReal hrM.ennreal_ofReal]
    congr 1
    funext y
    simp only [Pi.mul_apply, ← ENNReal.ofReal_mul (hq₀ y), hprod]
  rw [hm]
  refine (Measure.rnDeriv_withDensity _ hrM.ennreal_ofReal).mono fun y hy ↦ ?_
  rw [DivergenceV3.density, hy, ENNReal.toReal_ofReal (hr₀ y)]

private theorem measurable_family_density
    {Y Param Stat : Type*} [MeasurableSpace Y] (F : Family Y Param Stat) (p : Param)
    (hcarrier : Measurable F.carrier)
    (hscore : Measurable (fun y ↦ F.pairing p (F.statistic y))) :
    Measurable (F.density p) :=
  (hscore.sub_const _).exp.mul hcarrier

private theorem measurable_family_ratio
    {Y Param Stat : Type*} [MeasurableSpace Y] (F : Family Y Param Stat) (p q : Param)
    (hp : Measurable (fun y ↦ F.pairing p (F.statistic y)))
    (hq : Measurable (fun y ↦ F.pairing q (F.statistic y))) :
    Measurable (F.densityRatio p q) :=
  ((hp.sub hq).sub_const _).exp

theorem family_law_densityRatio
    {Y Param Stat : Type*} [MeasurableSpace Y] (F : Family Y Param Stat) (p q : Param)
    (hcarrier : Measurable F.carrier) (hcarrier₀ : ∀ y, 0 ≤ F.carrier y)
    (hp : Measurable (fun y ↦ F.pairing p (F.statistic y)))
    (hq : Measurable (fun y ↦ F.pairing q (F.statistic y)))
    [IsProbabilityMeasure (F.law q)] :
    DivergenceV3.density (F.law p) (F.law q) =ᵐ[F.law q] F.densityRatio p q := by
  let _ : SigmaFinite (F.dominating.withDensity (fun y ↦ ENNReal.ofReal (F.density q y))) := by
    change SigmaFinite (F.law q)
    infer_instance
  apply real_density_of_withDensity_mul (measurable_family_density F q hcarrier hq)
    (measurable_family_ratio F p q hp hq)
  · intro y
    exact mul_nonneg (Real.exp_pos _).le (hcarrier₀ y)
  · exact fun y ↦ (Real.exp_pos _).le
  · intro y
    unfold Family.density Family.densityRatio
    rw [mul_right_comm, ← Real.exp_add]
    congr 2
    ring

theorem family_law_fDivergence
    {Y Param Stat : Type*} [MeasurableSpace Y] (F : Family Y Param Stat) (p q : Param)
    (hcarrier : Measurable F.carrier) (hcarrier₀ : ∀ y, 0 ≤ F.carrier y)
    (hp : Measurable (fun y ↦ F.pairing p (F.statistic y)))
    (hq : Measurable (fun y ↦ F.pairing q (F.statistic y)))
    [IsProbabilityMeasure (F.law q)] (f : ℝ → ℝ)
    (h : DivergenceV3.CanIntegrate (F.law p) (F.law q) f) :
    DivergenceV3.fDivergence (F.law p) (F.law q) f h = F.divergenceFormula f p q :=
  integral_congr_ae ((family_law_densityRatio F p q hcarrier hcarrier₀ hp hq).mono
    fun _ hy ↦ congrArg f hy)

theorem family_law_normalized
    {Y Param Stat : Type*} [MeasurableSpace Y] (F : Family Y Param Stat) (θ : Param)
    (hcarrier : Measurable F.carrier) (hcarrier₀ : ∀ y, 0 ≤ F.carrier y)
    (hscore : Measurable (fun y ↦ F.pairing θ (F.statistic y)))
    (hInt : Integrable (fun y ↦ Real.exp (F.pairing θ (F.statistic y))) F.base)
    (hPos : 0 < F.partition θ) (hLog : F.logPartition θ = Real.log (F.partition θ)) :
    IsProbabilityMeasure (F.law θ) := by
  let Z := F.partition θ
  let g : Y → ℝ := fun y ↦ Real.exp (F.pairing θ (F.statistic y))
  have hg : Measurable g := hscore.exp
  have hLaw : F.law θ = F.base.withDensity (fun y ↦ ENNReal.ofReal (Z⁻¹ * g y)) := by
    unfold Family.law Family.base
    rw [← withDensity_mul _ hcarrier.ennreal_ofReal (hg.const_mul Z⁻¹).ennreal_ofReal]
    congr 1
    funext y
    unfold Family.density
    rw [Pi.mul_apply, ← ENNReal.ofReal_mul (hcarrier₀ y), hLog, Real.exp_sub, Real.exp_log hPos]
    congr 1
    dsimp only [Z, g]
    ring
  refine ⟨?_⟩
  rw [hLaw, withDensity_apply _ MeasurableSet.univ, Measure.restrict_univ]
  simp_rw [ENNReal.ofReal_mul (inv_nonneg.2 hPos.le : 0 ≤ Z⁻¹)]
  rw [lintegral_const_mul _ hg.ennreal_ofReal,
    ← ofReal_integral_eq_lintegral_ofReal hInt (ae_of_all _ fun y ↦ (Real.exp_pos _).le)]
  change ENNReal.ofReal Z⁻¹ * ENNReal.ofReal Z = 1
  rw [← ENNReal.ofReal_mul (inv_nonneg.2 hPos.le), inv_mul_cancel₀ hPos.ne', ENNReal.ofReal_one]

end

end ITBoundArxivV3Terms.ExponentialV3

namespace ITBoundArxivV3Terms.ExponentialV3

open MeasureTheory ProbabilityTheory Set
open scoped ENNReal NNReal

noncomputable section

def bernoulliLaw (p : Probability) : Measure Bool :=
  bernoulliMeasure true false ⟨p.val, ⟨p.property.1.le, p.property.2.le⟩⟩

theorem bernoulli_density_eq (p : Probability) (y : Bool) :
    bernoulliFamily.density p y = (if y then p.val else 1 - p.val) := by
  have h1 : 0 < 1 - p.val := sub_pos.mpr p.property.2
  have hp : 0 < p.val / (1 - p.val) := div_pos p.property.1 h1
  have hn : 1 + p.val / (1 - p.val) = 1 / (1 - p.val) := by
    field_simp [h1.ne']
    ring
  cases y <;> simp only [Family.density, bernoulliFamily, binaryValue, bernoulliNatural,
    Bool.false_eq_true, ↓reduceIte, mul_zero, mul_one, Real.exp_log hp, hn, Real.exp_sub, Real.exp_zero]
  all_goals
    rw [Real.exp_log (one_div_pos.mpr h1)]
    field_simp [h1.ne']

theorem bernoulli_family_law (p : Probability) : bernoulliFamily.law p = bernoulliLaw p := by
  apply Measure.ext_of_singleton
  intro y
  change (Measure.count.withDensity (fun b ↦ ENNReal.ofReal (bernoulliFamily.density p b))) {y} =
    bernoulliLaw p {y}
  rw [withDensity_apply _ (measurableSet_singleton y), lintegral_singleton,
    Measure.count_singleton, mul_one, bernoulli_density_eq]
  cases y <;> simp [bernoulliLaw, unitInterval.toNNReal]
  · change ENNReal.ofReal (1 - p.val) =
      ((NNReal.mk (1 - p.val) (sub_pos.mpr p.property.2).le) : ℝ≥0∞)
    exact ENNReal.ofReal_eq_coe_nnreal _
  · change ENNReal.ofReal p.val = ((NNReal.mk p.val p.property.1.le) : ℝ≥0∞)
    exact ENNReal.ofReal_eq_coe_nnreal _

instance bernoulli_family_probability (p : Probability) :
    IsProbabilityMeasure (bernoulliFamily.law p) := by
  rw [bernoulli_family_law]
  unfold bernoulliLaw
  infer_instance

theorem bernoulli_actual_densityRatio (p q : Probability) :
    DivergenceV3.density (bernoulliLaw p) (bernoulliLaw q) =ᵐ[bernoulliLaw q] bernoulliRatio p q := by
  rw [← bernoulli_family_law p, ← bernoulli_family_law q]
  refine (family_law_densityRatio bernoulliFamily p q Measurable.of_discrete
    (by intro; norm_num [bernoulliFamily]) Measurable.of_discrete Measurable.of_discrete).mono
      fun y hy ↦ ?_
  rw [hy, ← Family.density_div _ _ _ _ (by norm_num [bernoulliFamily])]
  exact bernoulli_printed_ratio p q y

def poissonLaw (p : Rate) : Measure ℕ := poissonMeasure (Real.toNNReal p.val)

theorem poisson_density_eq (p : Rate) (y : ℕ) :
    poissonFamily.density p y = Real.exp (-p.val) * p.val ^ y / (y.factorial : ℝ) := by
  change Real.exp (Real.log p.val * (y : ℝ) - p.val) * (1 / (y.factorial : ℝ)) = _
  rw [sub_eq_add_neg, Real.exp_add, mul_comm (Real.log p.val) (y : ℝ),
    Real.exp_nat_mul, Real.exp_log p.property]
  ring

theorem poisson_family_law (p : Rate) : poissonFamily.law p = poissonLaw p := by
  apply Measure.ext_of_singleton
  intro y
  change (Measure.count.withDensity (fun n ↦ ENNReal.ofReal (poissonFamily.density p n))) {y} =
    poissonLaw p {y}
  rw [withDensity_apply _ (measurableSet_singleton y), lintegral_singleton,
    Measure.count_singleton, mul_one, poisson_density_eq, poissonLaw, poissonMeasure_singleton,
    Real.toNNReal_of_nonneg p.property.le]
  rfl

instance poisson_family_probability (p : Rate) :
    IsProbabilityMeasure (poissonFamily.law p) := by
  rw [poisson_family_law]
  unfold poissonLaw
  infer_instance

theorem poisson_actual_densityRatio (p q : Rate) :
    DivergenceV3.density (poissonLaw p) (poissonLaw q) =ᵐ[poissonLaw q] poissonRatio p q := by
  rw [← poisson_family_law p, ← poisson_family_law q]
  refine (family_law_densityRatio poissonFamily p q Measurable.of_discrete
    (by intro; dsimp [poissonFamily]; positivity) Measurable.of_discrete
      Measurable.of_discrete).mono fun y hy ↦ ?_
  rw [hy, ← Family.density_div _ _ _ _ (by dsimp [poissonFamily]; positivity)]
  exact poisson_printed_ratio p q y

theorem exponential_density_eq (p : Rate) (y : ℝ) :
    exponentialFamily.density p y = p.val * Real.exp (-(p.val * y)) := by
  change Real.exp (-p.val * y - -Real.log p.val) * 1 = _
  rw [sub_neg_eq_add, Real.exp_add, Real.exp_log p.property, neg_mul]
  ring

theorem exponential_family_law (p : Rate) : exponentialFamily.law p = expMeasure p.val := by
  change ((volume : Measure ℝ).restrict (Set.Ici 0)).withDensity
      (fun y ↦ ENNReal.ofReal (exponentialFamily.density p y)) =
    volume.withDensity (exponentialPDF p.val)
  rw [← withDensity_indicator measurableSet_Ici]
  congr 1
  funext y
  by_cases hy : 0 ≤ y
  · rw [Set.indicator_of_mem hy, exponential_density_eq, exponentialPDF_of_nonneg hy]
  · rw [Set.indicator_of_notMem (show y ∉ Set.Ici (0 : ℝ) from hy),
      exponentialPDF_of_neg (lt_of_not_ge hy)]

instance exponential_family_probability (p : Rate) :
    IsProbabilityMeasure (exponentialFamily.law p) := by
  rw [exponential_family_law]
  exact isProbabilityMeasure_expMeasure p.property

theorem exponential_actual_densityRatio (p q : Rate) :
    DivergenceV3.density (expMeasure p.val) (expMeasure q.val) =ᵐ[expMeasure q.val]
      (fun y ↦ (p.val / q.val) * Real.exp (-(p.val - q.val) * y)) := by
  rw [← exponential_family_law p, ← exponential_family_law q]
  refine (family_law_densityRatio exponentialFamily p q measurable_const
    (by intro; norm_num [exponentialFamily]) ?_ ?_).mono fun y hy ↦ ?_
  · exact measurable_id.const_mul _
  · exact measurable_id.const_mul _
  · rw [hy]
    unfold Family.densityRatio
    change Real.exp (-p.val * y - -q.val * y - (-Real.log p.val - -Real.log q.val)) =
      (p.val / q.val) * Real.exp (-(p.val - q.val) * y)
    have hr := div_pos p.property q.property
    rw [← Real.exp_log hr, ← Real.exp_add, Real.log_div p.property.ne' q.property.ne']
    congr 1
    ring

end

end ITBoundArxivV3Terms.ExponentialV3

namespace ITBoundArxivV3Terms.ExponentialV3

open MeasureTheory ProbabilityTheory Set
open scoped ENNReal NNReal

noncomputable section

/-- The signed extended expectation used by the paper's density-ratio formula. -/
def extendedExpectation {Y : Type*} [MeasurableSpace Y] (Q : Measure Y) (g : Y → ℝ) :
    EReal :=
  ((∫⁻ y, ENNReal.ofReal (g y) ∂Q) : EReal) -
    ((∫⁻ y, ENNReal.ofReal (-g y) ∂Q) : EReal)

private theorem extended_divergence_of_ae_ratio
    {Y : Type*} [MeasurableSpace Y] {P Q : Measure Y} {r : Y → ℝ} (f : ℝ → ℝ)
    (h : DivergenceV3.density P Q =ᵐ[Q] r) :
    PolicyMetricsV3.fdiv f P Q = extendedExpectation Q (fun y ↦ f (r y)) := by
  unfold PolicyMetricsV3.fdiv extendedExpectation
  exact congrArg₂ (· - ·)
    (congrArg (fun z : ℝ≥0∞ ↦ (z : EReal))
      (lintegral_congr_ae (h.mono fun y hy ↦ congrArg (fun t ↦ ENNReal.ofReal (f t)) hy)))
    (congrArg (fun z : ℝ≥0∞ ↦ (z : EReal))
      (lintegral_congr_ae (h.mono fun y hy ↦ congrArg (fun t ↦ ENNReal.ofReal (-f t)) hy)))

theorem family_law_fdiv_extended
    {Y Param Stat : Type*} [MeasurableSpace Y] (F : Family Y Param Stat) (p q : Param)
    (hcarrier : Measurable F.carrier) (hcarrier₀ : ∀ y, 0 ≤ F.carrier y)
    (hp : Measurable (fun y ↦ F.pairing p (F.statistic y)))
    (hq : Measurable (fun y ↦ F.pairing q (F.statistic y)))
    [IsProbabilityMeasure (F.law q)] (f : ℝ → ℝ) :
    PolicyMetricsV3.fdiv f (F.law p) (F.law q) =
      extendedExpectation (F.law q) (fun y ↦ f (F.densityRatio p q y)) :=
  extended_divergence_of_ae_ratio f (family_law_densityRatio F p q hcarrier hcarrier₀ hp hq)

theorem bernoulli_actual_fdiv (p q : Probability) (f : ℝ → ℝ) :
    PolicyMetricsV3.fdiv f (bernoulliLaw p) (bernoulliLaw q) =
      extendedExpectation (bernoulliLaw q) (fun y ↦ f (bernoulliRatio p q y)) :=
  extended_divergence_of_ae_ratio f (bernoulli_actual_densityRatio p q)

theorem poisson_actual_fdiv (p q : Rate) (f : ℝ → ℝ) :
    PolicyMetricsV3.fdiv f (poissonLaw p) (poissonLaw q) =
      extendedExpectation (poissonLaw q) (fun y ↦ f (poissonRatio p q y)) :=
  extended_divergence_of_ae_ratio f (poisson_actual_densityRatio p q)

theorem exponential_actual_fdiv (p q : Rate) (f : ℝ → ℝ) :
    PolicyMetricsV3.fdiv f (expMeasure p.val) (expMeasure q.val) =
      extendedExpectation (expMeasure q.val)
        (fun y ↦ f ((p.val / q.val) * Real.exp (-(p.val - q.val) * y))) :=
  extended_divergence_of_ae_ratio f (exponential_actual_densityRatio p q)

end

end ITBoundArxivV3Terms.ExponentialV3

#print axioms ITBoundArxivV3Terms.ExponentialV3.family_law_normalized
#print axioms ITBoundArxivV3Terms.ExponentialV3.family_law_densityRatio
#print axioms ITBoundArxivV3Terms.ExponentialV3.family_law_fDivergence
#print axioms ITBoundArxivV3Terms.ExponentialV3.family_law_fdiv_extended
#print axioms ITBoundArxivV3Terms.ExponentialV3.bernoulli_family_law
#print axioms ITBoundArxivV3Terms.ExponentialV3.bernoulli_family_probability
#print axioms ITBoundArxivV3Terms.ExponentialV3.bernoulli_actual_densityRatio
#print axioms ITBoundArxivV3Terms.ExponentialV3.bernoulli_actual_fdiv
#print axioms ITBoundArxivV3Terms.ExponentialV3.poisson_family_law
#print axioms ITBoundArxivV3Terms.ExponentialV3.poisson_family_probability
#print axioms ITBoundArxivV3Terms.ExponentialV3.poisson_actual_densityRatio
#print axioms ITBoundArxivV3Terms.ExponentialV3.poisson_actual_fdiv
#print axioms ITBoundArxivV3Terms.ExponentialV3.exponential_family_law
#print axioms ITBoundArxivV3Terms.ExponentialV3.exponential_family_probability
#print axioms ITBoundArxivV3Terms.ExponentialV3.exponential_actual_densityRatio
#print axioms ITBoundArxivV3Terms.ExponentialV3.exponential_actual_fdiv

open MeasureTheory ProbabilityTheory Set Filter ITBoundArxivV3Terms
open scoped ENNReal NNReal MeasureTheory ProbabilityTheory

noncomputable section
namespace ITBoundArxivV4Policy

open DivergenceV3

variable {U X Y E₀ E₁ E₂ E₃ : Type*}
  [MeasurableSpace U] [MeasurableSpace X] [MeasurableSpace Y]
  [MeasurableSpace E₀] [MeasurableSpace E₁] [MeasurableSpace E₂] [MeasurableSpace E₃]
  [StandardBorelSpace Y] [Nonempty Y]
  (M : CausalV3.SCM U X Y E₀ E₁ E₂ E₃)

local instance : IsProbabilityMeasure (M.exogenousLaw.map M.covariate) :=
  (Measure.isProbabilityMeasure_map_iff M.measurable_covariate.aemeasurable).mpr inferInstance

local instance : IsMarkovKernel M.propensityKernel := by
  unfold CausalV3.SCM.propensityKernel
  infer_instance

/-- Observational outcome kernel with the manuscript's (X, A) input order. -/
def scmPolicyObservedKernel : Kernel (X × Bool) Y :=
  M.observationalKernel.comap Prod.swap MeasurableEquiv.prodComm.measurable

/-- Interventional outcome kernel with the action selected by the policy. -/
def scmPolicyInterventionalKernel : Kernel (X × Bool) Y := by
  classical
  exact Kernel.piecewise (measurable_snd (measurableSet_singleton true))
    ((M.interventionalKernel true).comap Prod.fst measurable_fst)
    ((M.interventionalKernel false).comap Prod.fst measurable_fst)

instance : IsMarkovKernel (scmPolicyObservedKernel M) := by
  refine ⟨fun z => ?_⟩
  change IsProbabilityMeasure (M.observationalKernel z.swap)
  unfold CausalV3.SCM.observationalKernel
  infer_instance

instance : IsMarkovKernel (scmPolicyInterventionalKernel M) := by
  classical
  let (a : Bool) : IsMarkovKernel (M.interventionalKernel a) := by
    unfold CausalV3.SCM.interventionalKernel
    infer_instance
  unfold scmPolicyInterventionalKernel
  infer_instance

@[simp] theorem scmPolicyObservedKernel_apply (x : X) (a : Bool) :
    scmPolicyObservedKernel M (x, a) = M.P a x := rfl

@[simp] theorem scmPolicyInterventionalKernel_apply (x : X) (a : Bool) :
    scmPolicyInterventionalKernel M (x, a) = M.Q a x := by
  classical
  cases a <;> simp [scmPolicyInterventionalKernel, Kernel.piecewise_apply,
    CausalV3.SCM.Q, Kernel.comap_apply]

private theorem scm_policy_mixture (π : Kernel X Bool) [IsMarkovKernel π]
    (hπ : ∀ᵐ x ∂M.exogenousLaw.map M.covariate, ∀ a, 0 < π x {a} → 0 < M.propensity a x) :
    ∀ᵐ x ∂M.exogenousLaw.map M.covariate, ∀ a, 0 < π x {a} →
      0 < (M.propensityKernel x {a}).toNNReal ∧
      StructuralMixture (M.propensityKernel x {a}).toNNReal
        (scmPolicyObservedKernel M (x, a)) (scmPolicyInterventionalKernel M (x, a)) := by
  filter_upwards [hπ, ITBoundV4Conditional.scm_conditional_structuralMixture M false,
    ITBoundV4Conditional.scm_conditional_structuralMixture M true] with x hx hF hT
  intro a ha
  have hpos : (0 : ℝ) < ((M.propensityKernel x {a}).toNNReal : ℝ) := hx a ha
  refine ⟨by exact_mod_cast hpos, ?_⟩
  simpa only [scmPolicyObservedKernel_apply, scmPolicyInterventionalKernel_apply] using
    (show StructuralMixture (M.propensityKernel x {a}).toNNReal (M.P a x) (M.Q a x) by
      cases a
      · exact hF
      · exact hT)

/-- The observational policy produces the original SCM observational joint law,
up to the product parentheses used by composition-product measures. -/
theorem scm_policy_observational :
    PolicyMetricsV3.policyJoint (M.exogenousLaw.map M.covariate) M.propensityKernel
      (scmPolicyObservedKernel M) =
    M.exogenousLaw.map (fun w => ((M.covariate w, M.treatment w), M.outcome w)) := by
  have hX := M.measurable_covariate
  have hA := M.measurable_treatment
  have hY := M.measurable_outcome
  have hswap : condDistrib M.outcome (fun w => (M.covariate w, M.treatment w)) M.exogenousLaw
      =ᵐ[M.exogenousLaw.map (fun w => (M.covariate w, M.treatment w))] scmPolicyObservedKernel M :=
    ITBoundV4Conditional.condDistrib_equiv_input (hA.prodMk hX) hY MeasurableEquiv.prodComm
  unfold PolicyMetricsV3.policyJoint CausalV3.SCM.propensityKernel
  rw [compProd_map_condDistrib hX.aemeasurable hA.aemeasurable,
    Measure.compProd_congr hswap.symm, compProd_map_condDistrib (hX.prodMk hA).aemeasurable hY.aemeasurable]

theorem scm_policy_map_observedLaw :
    (PolicyMetricsV3.policyJoint (M.exogenousLaw.map M.covariate) M.propensityKernel
      (scmPolicyObservedKernel M)).map (MeasurableEquiv.prodAssoc : (X × Bool) × Y ≃ᵐ X × Bool × Y) =
      M.observedLaw := by
  rw [scm_policy_observational, Measure.map_map MeasurableEquiv.prodAssoc.measurable
    ((M.measurable_covariate.prodMk M.measurable_treatment).prodMk M.measurable_outcome)]
  rfl

/-- Corollary T1.2 instantiated on the original SCM and arbitrary admissible policy. -/
theorem scm_policy_joint_radius {f : ℝ → ℝ} (hf : IsGenerator f)
    (π : Kernel X Bool) [IsMarkovKernel π]
    (hπ : ∀ᵐ x ∂M.exogenousLaw.map M.covariate, ∀ a, 0 < π x {a} → 0 < M.propensity a x) :
    let μ := M.exogenousLaw.map M.covariate
    let Pπ := PolicyMetricsV3.policyJoint μ π (scmPolicyObservedKernel M)
    let Qπ := PolicyMetricsV3.policyJoint μ π (scmPolicyInterventionalKernel M)
    Pπ ≪ Qπ ∧
    PolicyMetricsV3.fdiv f Pπ Qπ =
      ((∫⁻ x, ∑ a ∈ Finset.univ.filter (fun a => 0 < π x {a}),
        π x {a} * (PolicyMetricsV3.fdiv f (M.P a x) (M.Q a x)).toENNReal ∂μ) : EReal) ∧
    PolicyMetricsV3.fdiv f Pπ Qπ ≤
      ((∫⁻ x, ∑ a ∈ Finset.univ.filter (fun a => 0 < π x {a}),
        π x {a} * ENNReal.ofReal (radius f (M.propensity a x)) ∂μ) : EReal) := by
  have hM := scm_policy_mixture M π hπ
  have hAC : ∀ᵐ x ∂M.exogenousLaw.map M.covariate, ∀ a, 0 < π x {a} →
      scmPolicyObservedKernel M (x, a) ≪ scmPolicyInterventionalKernel M (x, a) :=
    hM.mono (fun x hx a ha => structural_ac (hx a ha).1.ne' (hx a ha).2)
  refine ⟨policyJoint_ac _ π _ _ hAC, ?_, ?_⟩
  · simpa only [scmPolicyObservedKernel_apply, scmPolicyInterventionalKernel_apply] using
      (policy_joint_divergence_extended _ π _ _ hf hAC)
  · exact policy_joint_radius_le _ π _ _ hf (fun a x => (M.propensityKernel x {a}).toNNReal) hM

#print axioms scm_policy_observational
#print axioms scm_policy_map_observedLaw
#print axioms scm_policy_joint_radius
end ITBoundArxivV4Policy
end



open MeasureTheory ProbabilityTheory Set Filter ITBoundArxivV3Terms
open scoped NNReal ENNReal ProbabilityTheory Topology Asymptotics BigOperators

noncomputable section
namespace ITBoundArxivV3Terms.V4DriftAudit

variable {A X Y : Type*} [Fintype A] [DecidableEq A]
  [MeasurableSpace A] [MeasurableSingletonClass A] [MeasurableSpace X] [MeasurableSpace Y]
  (μ : Measure X) [IsProbabilityMeasure μ] (γ : Kernel X A) [IsMarkovKernel γ]
  (κ : Kernel (X × A) Y) [IsMarkovKernel κ]

local notation "J" => ((μ ⊗ₘ γ) ⊗ₘ κ)
local notation "Z" => ((X × A) × Y)

omit [Fintype A] [DecidableEq A] [MeasurableSingletonClass A] in
private theorem map_covariate_eq : Measure.map (fun z : Z => z.1.1) J = μ := by
  rw [show (fun z : Z => z.1.1) = Prod.fst ∘ Prod.fst from rfl,
    ← Measure.map_map measurable_fst measurable_fst]
  change ((μ ⊗ₘ γ) ⊗ₘ κ).fst.fst = μ
  rw [Measure.fst_compProd, Measure.fst_compProd]

omit [DecidableEq A] [MeasurableSpace A] [MeasurableSingletonClass A] [IsProbabilityMeasure μ] in
private theorem integrate_scale_each (h : RiskV3.Nuisance A X)
    (hm : ∀ a, Measurable (h a))
    (hW : Integrable (fun x => ∑ a, RiskV3.scale h a x) μ) (a : A) :
    Integrable (RiskV3.scale h a) μ := by
  have hM : Measurable (RiskV3.scale h a) := Real.continuous_exp.measurable.comp (hm a)
  apply hW.mono' hM.aestronglyMeasurable
  exact ae_of_all _ (fun x => by
    rw [Real.norm_eq_abs, abs_of_pos (RiskV3.scale_pos h a x)]
    exact Finset.single_le_sum (f := fun a => RiskV3.scale h a x)
      (fun b _ => (RiskV3.scale_pos h b x).le) (Finset.mem_univ _))

private def overlapClip (l r q : ℝ) : ℝ := max l (min r q)

private theorem overlapClip_mem {l r : ℝ} (hlr : l ≤ r) (q : ℝ) :
    overlapClip l r q ∈ Icc l r :=
  ⟨le_max_left _ _, max_le hlr (min_le_left _ _)⟩

private theorem overlapClip_eq {l r q : ℝ} (hq : q ∈ Icc l r) :
    overlapClip l r q = q := by
  rw [overlapClip, min_eq_right hq.2, max_eq_right hq.1]

private theorem integrate_radius_and_correction (B B' : ℝ → ℝ) (h q : RiskV3.Nuisance A X)
    {l r MB MB' : ℝ} (hl : 0 ≤ l) (hlr : l ≤ r) (hr : r ≤ 1)
    (hB : ContinuousOn B (Icc l r)) (hB' : ContinuousOn B' (Icc l r))
    (hMB : ∀ z ∈ Icc l r, |B z| ≤ MB)
    (hMB' : ∀ z ∈ Icc l r, |B' z| ≤ MB')
    (hm : ∀ a, Measurable (h a)) (hqm : ∀ a, Measurable (q a))
    (hW : Integrable (fun x => ∑ a, RiskV3.scale h a x) μ)
    (hq : ∀ᵐ x ∂μ, ∀ a, q a x ∈ Icc l r) :
    Integrable (fun z : Z => RiskV3.scale h z.1.2 z.1.1 * B (q z.1.2 z.1.1)) J ∧
      Integrable (fun z : Z => RiskV3.biasCorrection B' h q z.1.2 z.1.1) J := by
  have hx : Measurable (fun z : Z => z.1.1) := measurable_fst.comp measurable_fst
  have hz : Measurable (fun z : Z => z.1.2) := measurable_snd.comp measurable_fst
  have hMap := map_covariate_eq μ γ κ
  have ha : ∀ᵐ z : Z ∂J, ∀ a, q a z.1.1 ∈ Icc l r :=
    ae_of_ae_map hx.aemeasurable (hMap.symm ▸ hq)
  let I (a : A) (z : Z) : ℝ := if z.1.2 = a then 1 else 0
  have hI (a : A) : Measurable (I a) :=
    Measurable.ite ((measurableSet_singleton a).preimage hz) measurable_const measurable_const
  have hI₀ (a : A) (z : Z) : 0 ≤ I a z := by
    change 0 ≤ if z.1.2 = a then 1 else 0
    split <;> norm_num
  have hI₁ (a : A) (z : Z) : I a z ≤ 1 := by
    change (if z.1.2 = a then (1 : ℝ) else 0) ≤ 1
    split <;> norm_num
  let Q (a : A) (z : Z) := overlapClip l r (q a z.1.1)
  have hQm (a : A) : Measurable (Q a) := by
    unfold Q overlapClip
    exact measurable_const.max (measurable_const.min ((hqm a).comp hx))
  have hQ₀ (a : A) (z : Z) : 0 ≤ Q a z := hl.trans (overlapClip_mem hlr _).1
  have hQ₁ (a : A) (z : Z) : Q a z ≤ 1 := (overlapClip_mem hlr _).2.trans hr
  have hQ (a : A) (z : Z) : Q a z ∈ Icc l r := overlapClip_mem hlr _
  have hBc : Continuous (fun q => B (overlapClip l r q)) := by
    unfold overlapClip
    exact hB.comp_continuous (by fun_prop) (overlapClip_mem hlr)
  have hB'c : Continuous (fun q => B' (overlapClip l r q)) := by
    unfold overlapClip
    exact hB'.comp_continuous (by fun_prop) (overlapClip_mem hlr)
  have hBm (a : A) : Measurable (fun z : Z => B (Q a z)) :=
    hBc.measurable.comp ((hqm a).comp hx)
  have hB'm (a : A) : Measurable (fun z : Z => B' (Q a z)) :=
    hB'c.measurable.comp ((hqm a).comp hx)
  have hLift (a : A) : Integrable (fun z : Z => RiskV3.scale h a z.1.1) J := by
    exact (hMap.symm ▸ integrate_scale_each μ h hm hW a).comp_measurable hx
  constructor
  · have hi : Integrable (fun z : Z => ∑ a, (I a z * B (Q a z)) * RiskV3.scale h a z.1.1) J := by
      apply integrable_finsetSum
      intro a ha
      apply (hLift a).bdd_mul (c := MB) ((hI a).mul (hBm a)).aestronglyMeasurable
      refine ae_of_all _ (fun z => ?_)
      simp only [Pi.mul_apply, Real.norm_eq_abs, abs_mul, abs_of_nonneg (hI₀ a z)]
      exact (mul_le_of_le_one_left (abs_nonneg _) (hI₁ a z)).trans (hMB _ (hQ a z))
    apply hi.congr
    filter_upwards [ha] with z hz'
    calc
      _ = (I z.1.2 z * B (Q z.1.2 z)) * RiskV3.scale h z.1.2 z.1.1 := by
        refine Finset.sum_eq_single z.1.2 ?_ (fun hn => (hn (Finset.mem_univ _)).elim)
        intro a _ hne
        simp [I, Ne.symm hne]
      _ = _ := by simp [I, Q, overlapClip_eq (hz' z.1.2), mul_comm]
  · have hi : Integrable (fun z : Z => ∑ a,
      (Q a z * B' (Q a z) * (I a z - Q a z)) * RiskV3.scale h a z.1.1) J := by
      apply integrable_finsetSum
      intro a ha
      apply (hLift a).bdd_mul (c := MB') ((((hQm a).mul (hB'm a)).mul ((hI a).sub (hQm a))).aestronglyMeasurable)
      refine ae_of_all _ (fun z => ?_)
      have hdiff : |I a z - Q a z| ≤ 1 := abs_le.mpr ⟨by linarith [hI₀ a z, hQ₁ a z],
        by linarith [hI₁ a z, hQ₀ a z]⟩
      simp only [Pi.mul_apply, Pi.sub_apply, Real.norm_eq_abs, abs_mul, abs_of_nonneg (hQ₀ a z)]
      exact ((mul_le_of_le_one_right (mul_nonneg (hQ₀ a z) (abs_nonneg _)) hdiff).trans
        (mul_le_of_le_one_left (abs_nonneg _) (hQ₁ a z))).trans (hMB' _ (hQ a z))
    apply hi.congr
    filter_upwards [ha] with z hz'
    unfold RiskV3.biasCorrection
    apply Finset.sum_congr rfl
    intro a _
    simp only [I, Q, overlapClip_eq (hz' a)]
    ring

private theorem compact_derivative_bound {f : ℝ → ℝ} {l r : ℝ}
    (hf : ContinuousOn f (Icc l r)) :
    ∃ M : ℝ, 0 ≤ M ∧ ∀ z ∈ Icc l r, |f z| ≤ M := by
  obtain ⟨M, hM⟩ := isCompact_Icc.bddAbove_image hf.abs
  exact ⟨max M 0, le_max_right _ _, fun z hz => (hM (mem_image_of_mem _ hz)).trans (le_max_left _ _)⟩

theorem lemma1_jointRisk_from_stated_conditions
    (B B' B₂ gStar : ℝ → ℝ) (φ : Y → ℝ) (h u d : RiskV3.Nuisance A X)
    {l r ε D : ℝ} (hl : 0 ≤ l) (hlr : l ≤ r) (hr : r ≤ 1) (hε : 0 < ε)
    (hB : ∀ z ∈ Icc l r, HasDerivAt B (B' z) z)
    (hB' : ∀ z ∈ Icc l r, HasDerivAt B' (B₂ z) z)
    (hB₂ : ContinuousOn B₂ (Icc l r))
    (hm : ∀ a, Measurable (h a)) (hdm : ∀ a, Measurable (d a))
    (hd : ∀ᵐ x ∂μ, ∀ a, |d a x| ≤ D)
    (hW : Integrable (fun x => ∑ a, RiskV3.scale h a x) μ)
    (hPath : ∀ t : ℝ, |t| < ε →
      ∀ᵐ x ∂μ, ∀ a, RiskV3.perturb (trueScore γ) d t a x ∈ Icc l r)
    (hLoss : Integrable (fun z : Z =>
      RiskV3.dualLoss B gStar φ h u (trueScore γ) (V4RiskAudit.asObs z)) J) :
    HasDerivAt (fun t =>
      jointRisk μ γ κ B B' gStar φ h u (RiskV3.perturb (trueScore γ) d t)) 0 0 := by
  let p := trueScore γ
  let F := fun t => jointRisk μ γ κ B B' gStar φ h u (RiskV3.perturb p d t)
  have h0 : |(0 : ℝ)| < ε := by simpa only [abs_zero] using hε
  have hp : ∀ᵐ x ∂μ, ∀ a, p a x ∈ Icc l r := by
    simpa [RiskV3.perturb, p] using hPath 0 h0
  have hpm (a : A) : Measurable (p a) :=
    ENNReal.measurable_toReal.comp (γ.measurable_coe (measurableSet_singleton a))
  have hBc : ContinuousOn B (Icc l r) := fun z hz => (hB z hz).continuousAt.continuousWithinAt
  have hB'c : ContinuousOn B' (Icc l r) := fun z hz => (hB' z hz).continuousAt.continuousWithinAt
  obtain ⟨M₀, _, hM₀⟩ := compact_derivative_bound hBc
  obtain ⟨M₁, hhM₁, hM₁⟩ := compact_derivative_bound hB'c
  obtain ⟨M₂, hhM₂, hM₂⟩ := compact_derivative_bound hB₂
  obtain ⟨hi₀, hpCorrection⟩ :=
    integrate_radius_and_correction μ γ κ B B' h p hl hlr hr hBc hB'c hM₀ hM₁ hm hpm hW hp
  have hbase : Integrable (fun z : Z => RiskV3.outcomeLoss gStar φ h u (V4RiskAudit.asObs z)) J := by
    apply (hLoss.sub hi₀).congr
    exact ae_of_all _ (fun z => by simp [RiskV3.dualLoss, V4RiskAudit.asObs, p])
  have hRiskP : Integrable (fun z : Z =>
      RiskV3.debiasedLoss B B' gStar φ h u p (V4RiskAudit.asObs z)) J :=
    hLoss.add hpCorrection
  have hRiskQ (t : ℝ) (ht : |t| < ε) :
      Integrable (fun z : Z => RiskV3.debiasedLoss B B' gStar φ h u
        (RiskV3.perturb p d t) (V4RiskAudit.asObs z)) J := by
    let q := RiskV3.perturb p d t
    have hqm (a : A) : Measurable (q a) := (hpm a).add (measurable_const.mul (hdm a))
    obtain ⟨hRadius, hCorrection⟩ :=
      integrate_radius_and_correction μ γ κ B B' h q hl hlr hr hBc hB'c hM₀ hM₁ hm hqm hW (hPath t ht)
    exact (hbase.add hRadius).add hCorrection
  let W := fun x => ∑ a, RiskV3.scale h a x
  let C := (M₂ + M₁) * D ^ 2
  have hquad (t : ℝ) (ht : |t| < ε) : |F t - F 0| ≤ C * t ^ 2 * ∫ x, W x ∂μ := by
    let q := RiskV3.perturb p d t
    have hF0 : F 0 = jointRisk μ γ κ B B' gStar φ h u p := by
      have he : RiskV3.perturb p d 0 = p := funext (fun a => funext (fun x => by simp [RiskV3.perturb]))
      simp only [F, he]
    have hFt : F t = jointRisk μ γ κ B B' gStar φ h u q := rfl
    rw [hFt, hF0]
    obtain ⟨he, hi⟩ := jointRisk_difference μ γ κ B B' gStar φ h u q (hRiskQ t ht) hRiskP
    rw [he]
    have hpoint : ∀ᵐ x ∂μ, |∑ a, armDrift γ B B' h q a x| ≤ C * t ^ 2 * W x := by
      filter_upwards [hp, hPath t ht, hd] with x hpx hqx hdx
      refine (Finset.abs_sum_le_sum_abs _ _).trans ?_
      rw [show W x = ∑ a, RiskV3.scale h a x from rfl, Finset.mul_sum]
      apply Finset.sum_le_sum
      intro a _
      let px := p a x
      let qx := q a x
      let w := RiskV3.scale h a x
      have hp₀ : 0 ≤ px := hl.trans (hpx a).1
      have hp₁ : px ≤ 1 := (hpx a).2.trans hr
      have hTaylor := radius_first_order_remainder B B' B₂ hhM₂ (hpx a) (hqx a) hB hB' hM₂
      have hw : 0 ≤ w := (RiskV3.scale_pos h a x).le
      have hD' : armDrift γ B B' h q a x =
          w * (px * (B qx - B px) + qx * B' qx * (px - qx)) := by
        simp only [armDrift, RiskV3.radiusPart, px, p, qx, w]
        ring
      rw [hD']
      have hz : qx - px = t * d a x := by
        dsimp [qx, px, q, RiskV3.perturb]
        ring
      have hDsq : d a x ^ 2 ≤ D ^ 2 := by
        rw [← sq_abs (d a x)]
        exact pow_le_pow_left₀ (abs_nonneg _) (hdx a) _
      calc
        _ ≤ w * (px * M₂ + M₁) * (qx - px) ^ 2 :=
          RatesV3.conditional_shift_le B B' px qx w M₂ M₁ hp₀ hw hTaylor (hM₁ qx (hqx a))
        _ ≤ w * (M₂ + M₁) * (t ^ 2 * D ^ 2) := by
          rw [hz, mul_pow]
          refine mul_le_mul (mul_le_mul_of_nonneg_left ?_ hw)
            (mul_le_mul_of_nonneg_left hDsq (sq_nonneg _)) (mul_nonneg (sq_nonneg _) (sq_nonneg _))
            (mul_nonneg hw (add_nonneg hhM₂ hhM₁))
          exact add_le_add (by simpa using (mul_le_mul_of_nonneg_right hp₁ hhM₂)) le_rfl
        _ = _ := by dsimp [C, w]; ring
    calc
      _ ≤ ∫ x, |∑ a, armDrift γ B B' h q a x| ∂μ := by
        simpa only [Real.norm_eq_abs] using
          (norm_integral_le_integral_norm (μ := μ) (fun x => ∑ a, armDrift γ B B' h q a x))
      _ ≤ ∫ x, C * t ^ 2 * W x ∂μ := integral_mono_ae hi.abs (hW.const_mul _) hpoint
      _ = _ := integral_const_mul _ _
  change HasDerivAt F 0 0
  rw [hasDerivAt_iff_isLittleO]
  have hBig : (fun t => F t - F 0) =O[𝓝 (0 : ℝ)] (fun t => t ^ (2 : ℕ)) := by
    refine Asymptotics.IsBigO.of_bound (C * ∫ x, W x ∂μ) ?_
    filter_upwards [Metric.ball_mem_nhds (0 : ℝ) hε] with t ht
    rw [Metric.mem_ball, Real.dist_eq, sub_zero] at ht
    simpa only [Real.norm_eq_abs, abs_of_nonneg (sq_nonneg t), mul_right_comm C] using hquad t ht
  have hSmall : (fun t : ℝ => t ^ (2 : ℕ)) =o[𝓝 0] (fun t => t) := by
    simpa only [sub_zero, Real.norm_eq_abs, sq_abs] using
      Asymptotics.isLittleO_pow_sub_sub (0 : ℝ) (m := 2) (by decide)
  simpa only [sub_zero, smul_zero] using hBig.trans_isLittleO hSmall

#print axioms lemma1_jointRisk_from_stated_conditions
end ITBoundArxivV3Terms.V4DriftAudit
end



namespace ITBoundArxivV3Terms.ExponentialV3

open MeasureTheory ProbabilityTheory Matrix
open scoped NNReal ENNReal MatrixOrder BigOperators

noncomputable section

private theorem transport_density {X Y : Type*} [MeasurableSpace X] [MeasurableSpace Y]
    (μ : Measure X) {T : X → Y} (hT : Measurable T)
    {g : Y → ℝ≥0∞} (hg : Measurable g) :
    (μ.withDensity (g ∘ T)).map T = (μ.map T).withDensity g := by
  ext s hs
  rw [Measure.map_apply hT hs, withDensity_apply _ (hT hs), withDensity_apply _ hs,
    ← lintegral_indicator (hT hs), ← lintegral_indicator hs,
    lintegral_map (hg.indicator hs) hT]
  apply lintegral_congr
  intro x
  by_cases hx : T x ∈ s <;> simp [Set.indicator, hx]

private theorem quad_dot {d : ℕ} (M : Square d) (x : Vector d) :
    quadratic M x = x ⬝ᵥ (M *ᵥ x) := by
  simp only [quadratic, dotProduct, mulVec, Finset.mul_sum, mul_assoc]

private theorem sqrt_quad {d : ℕ} (p : GaussianParam d) (x : Vector d) :
    quadratic p.covariance⁻¹ (CFC.sqrt p.covariance *ᵥ x) = ∑ i, x i ^ 2 := by
  let C := p.covariance
  let S := CFC.sqrt C
  have hSq : S * S = C := CFC.sqrt_mul_sqrt_self C p.positiveDefinite.posSemidef.nonneg
  have hSd : S.det = Real.sqrt C.det := by
    simpa using p.positiveDefinite.posSemidef.det_sqrt
  have hSu : IsUnit S.det := isUnit_iff_ne_zero.mpr
    (hSd ▸ (Real.sqrt_pos.2 p.positiveDefinite.det_pos).ne')
  have hCu : IsUnit C.det := isUnit_iff_ne_zero.mpr p.positiveDefinite.det_pos.ne'
  have hSs : S.IsSymm := (CFC.sqrt_nonneg C).posSemidef.isHermitian.isSymm
  have h1 : C⁻¹ * S = S⁻¹ := by
    calc
      C⁻¹ * S = C⁻¹ * S * (S * S⁻¹) := by rw [Matrix.mul_nonsing_inv _ hSu, mul_one]
      _ = (C⁻¹ * (S * S)) * S⁻¹ := by noncomm_ring
      _ = S⁻¹ := by rw [hSq, Matrix.nonsing_inv_mul _ hCu, one_mul]
  have h2 : S * C⁻¹ * S = 1 := by
    rw [Matrix.mul_assoc, h1, Matrix.mul_nonsing_inv _ hSu]
  change quadratic C⁻¹ (S *ᵥ x) = _
  rw [quad_dot, dotProduct_comm, dotProduct_mulVec, ← mulVec_transpose, hSs.eq,
    mulVec_mulVec, mulVec_mulVec, h2, one_mulVec]
  simp [dotProduct, pow_two]

private theorem standard_gaussian_prod_pdf {d : ℕ} (x : Vector d) :
    (∏ i, gaussianPDFReal 0 1 (x i)) =
      Real.exp (-((d : ℝ) * Real.log (2 * Real.pi)) / 2 - (∑ i, x i ^ 2) / 2) := by
  have hπ : 0 < 2 * Real.pi := by positivity
  rw [Real.exp_sub]
  simp only [gaussianPDFReal, NNReal.coe_one, mul_one, sub_zero, Finset.prod_mul_distrib,
    ← Real.exp_sum, Finset.prod_const, Finset.card_univ, Fintype.card_fin,
    Finset.sum_div]
  rw [show -((d : ℝ) * Real.log (2 * Real.pi)) / 2 =
    -((d : ℝ) * Real.log (Real.sqrt (2 * Real.pi))) by rw [Real.log_sqrt hπ.le]; ring,
    Real.exp_neg, Real.exp_nat_mul, Real.exp_log (Real.sqrt_pos.2 hπ)]
  rw [div_eq_mul_inv, ← Real.exp_neg, ← Finset.sum_neg_distrib, inv_pow]
  congr 2
  apply Finset.sum_congr rfl
  intro i _
  ring

private def standardProdDensity (d : ℕ) (x : Vector d) : ℝ :=
  ∏ i, gaussianPDFReal 0 1 (x i)

private theorem standardProdDensity_nonneg {d : ℕ} (x : Vector d) :
    0 ≤ standardProdDensity d x :=
  Finset.prod_nonneg (fun i _ => gaussianPDFReal_nonneg 0 1 (x i))

private theorem standardProdDensity_measurable (d : ℕ) : Measurable (standardProdDensity d) := by
  unfold standardProdDensity
  exact Finset.measurable_prod _ (fun i _ => (measurable_gaussianPDFReal 0 1).comp (measurable_pi_apply i))

private theorem standardProdLaw (d : ℕ) :
    (Measure.pi fun _ : Fin d => gaussianReal 0 1) =
      volume.withDensity (fun x ↦ ENNReal.ofReal (standardProdDensity d x)) := by
  refine Measure.pi_eq (fun s hs => ?_)
  rw [withDensity_apply _ (MeasurableSet.univ_pi hs), volume_pi, Measure.restrict_pi_pi]
  have hInt : Integrable (standardProdDensity d)
      (Measure.pi fun i : Fin d => (volume : Measure ℝ).restrict (s i)) := by
    exact Integrable.fintype_prod fun i => (integrable_gaussianPDFReal 0 1).restrict
  rw [← ofReal_integral_eq_lintegral_ofReal hInt (ae_of_all _ standardProdDensity_nonneg)]
  unfold standardProdDensity
  rw [integral_fintype_prod_eq_prod, ENNReal.ofReal_prod_of_nonneg]
  · apply Finset.prod_congr rfl
    intro i _
    rw [gaussianReal_of_var_ne_zero 0 one_ne_zero, withDensity_apply _ (hs i),
      gaussianPDF_def, ← ofReal_integral_eq_lintegral_ofReal
        (integrable_gaussianPDFReal 0 1).restrict (ae_of_all _ (gaussianPDFReal_nonneg 0 1))]
  · intro i _
    exact integral_nonneg (gaussianPDFReal_nonneg _ _)

private theorem gaussian_encoded_pdf {d : ℕ} (p : GaussianParam d) (y : Vector d) :
    (gaussianFamily d).density p y = (Real.sqrt p.covariance.det)⁻¹ *
      Real.exp (-((d : ℝ) * Real.log (2 * Real.pi)) / 2 -
        quadratic p.covariance⁻¹ (y - p.mean) / 2) := by
  have hd := p.positiveDefinite.det_pos
  unfold Family.density
  rw [gaussian_log_kernel]
  simp only [gaussianFamily, mul_one]
  rw [show -((d : ℝ) * Real.log (2 * Real.pi)) / 2 - Real.log p.covariance.det / 2 -
      quadratic p.covariance⁻¹ (y - p.mean) / 2 =
      -(Real.log p.covariance.det / 2) +
        (-((d : ℝ) * Real.log (2 * Real.pi)) / 2 -
          quadratic p.covariance⁻¹ (y - p.mean) / 2) by ring,
    Real.exp_add, ← Real.log_sqrt hd.le, Real.exp_neg, Real.exp_log (Real.sqrt_pos.2 hd)]

private def gaussianAffine {d : ℕ} (p : GaussianParam d) (x : Vector d) : Vector d :=
  (Matrix.toLin' (CFC.sqrt p.covariance)) x + p.mean

private theorem gaussian_score_measurable {d : ℕ} (p : GaussianParam d) :
    Measurable (fun y ↦ (gaussianFamily d).pairing p ((gaussianFamily d).statistic y)) := by
  simp only [gaussianFamily, gaussianStatistic]
  fun_prop

theorem gaussian_family_law_affine {d : ℕ} (p : GaussianParam d) :
    (gaussianFamily d).law p =
      (Measure.pi fun _ : Fin d => gaussianReal 0 1).map (gaussianAffine p) := by
  let T := gaussianAffine p
  let S := CFC.sqrt p.covariance
  let m : Measure (Vector d) := volume
  let g := fun y => ENNReal.ofReal ((gaussianFamily d).density p y)
  let h := fun x => ENNReal.ofReal (standardProdDensity d x)
  let c := ENNReal.ofReal ((Real.sqrt p.covariance.det)⁻¹)
  have hd := Real.sqrt_pos.2 p.positiveDefinite.det_pos
  have hS : S.det = Real.sqrt p.covariance.det := by
    simpa [S] using p.positiveDefinite.posSemidef.det_sqrt
  have hlinear : Measurable (Matrix.toLin' S) :=
    (Matrix.toLin' S).continuous_of_finiteDimensional.measurable
  have htranslate : Measurable (· + p.mean) := measurable_id.add_const _
  have hT : Measurable T := htranslate.comp hlinear
  have hg : Measurable g :=
    (((gaussian_score_measurable p).sub_const _).exp.mul
      (show Measurable (gaussianFamily d).carrier from measurable_const)).ennreal_ofReal
  have hh : Measurable h := (standardProdDensity_measurable d).ennreal_ofReal
  have hmap : m.map T = c • m := by
    change Measure.map ((· + p.mean) ∘ Matrix.toLin' S) volume = _
    rw [← Measure.map_map htranslate hlinear,
      Real.map_matrix_volume_pi_eq_smul_volume_pi (hS ▸ hd.ne'),
      Measure.map_smul _ htranslate.aemeasurable, map_add_right_eq_self, hS, abs_of_pos (inv_pos.2 hd)]
  have hcomp : g ∘ T = c • h := by
    funext x
    change ENNReal.ofReal ((gaussianFamily d).density p (T x)) =
      ENNReal.ofReal _ * ENNReal.ofReal _
    rw [gaussian_encoded_pdf]
    have hs : T x - p.mean = S *ᵥ x := by
      change S *ᵥ x + p.mean - p.mean = S *ᵥ x
      abel
    rw [hs, sqrt_quad, ← standard_gaussian_prod_pdf,
      ENNReal.ofReal_mul (inv_nonneg.2 hd.le)]
    rfl
  have htrans := transport_density m hT hg
  rw [hcomp, hmap, withDensity_smul _ hh, Measure.map_smul _ hT.aemeasurable, withDensity_smul_measure] at htrans
  have hcancel := congrArg (fun ν : Measure (Vector d) => c⁻¹ • ν) htrans
  have hc : c ≠ 0 := (ENNReal.ofReal_pos.2 (inv_pos.2 hd)).ne'
  have hct : c ≠ ⊤ := ENNReal.ofReal_ne_top
  simp only [smul_smul, ENNReal.inv_mul_cancel hc hct, one_smul] at hcancel
  rw [standardProdLaw]
  exact hcancel.symm

instance gaussian_family_probability {d : ℕ} (p : GaussianParam d) :
    IsProbabilityMeasure ((gaussianFamily d).law p) := by
  rw [gaussian_family_law_affine]
  infer_instance

theorem gaussian_actual_densityRatio {d : ℕ} (p q : GaussianParam d) :
    DivergenceV3.density ((gaussianFamily d).law p) ((gaussianFamily d).law q)
      =ᵐ[(gaussianFamily d).law q] gaussianRatio p q := by
  refine (family_law_densityRatio (gaussianFamily d) p q measurable_const
    (by intro; norm_num [gaussianFamily]) (gaussian_score_measurable p)
    (gaussian_score_measurable q)).mono fun y hy ↦ ?_
  rw [hy, ← Family.density_div _ _ _ _ (by norm_num [gaussianFamily])]
  exact gaussian_printed_ratio p q y


/-- Mathlib's multivariate Gaussian, expressed on the paper's coordinate space. -/
def gaussianLaw {d : ℕ} (p : GaussianParam d) : Measure (Vector d) :=
  (multivariateGaussian (WithLp.toLp 2 p.mean) p.covariance).map WithLp.ofLp

theorem gaussian_family_law {d : ℕ} (p : GaussianParam d) :
    (gaussianFamily d).law p = gaussianLaw p := by
  rw [gaussian_family_law_affine]
  unfold gaussianLaw multivariateGaussian
  rw [← map_pi_eq_stdGaussian]
  rw [Measure.map_map (WithLp.measurable_ofLp 2 (Vector d)) (by fun_prop)]
  rw [Measure.map_map (by fun_prop) (WithLp.measurable_toLp 2 (Vector d))]
  congr 1
  funext x
  simp only [Function.comp_apply, WithLp.ofLp_add, Matrix.ofLp_toEuclideanCLM]
  change (CFC.sqrt p.covariance *ᵥ x) + p.mean = p.mean + (CFC.sqrt p.covariance *ᵥ x)
  exact add_comm _ _

theorem gaussian_mathlib_actual_densityRatio {d : ℕ} (p q : GaussianParam d) :
    DivergenceV3.density (gaussianLaw p) (gaussianLaw q) =ᵐ[gaussianLaw q] gaussianRatio p q := by
  rw [← gaussian_family_law p, ← gaussian_family_law q]
  exact gaussian_actual_densityRatio p q

theorem gaussian_actual_fdiv {d : ℕ} (p q : GaussianParam d) (f : ℝ → ℝ) :
    PolicyMetricsV3.fdiv f (gaussianLaw p) (gaussianLaw q) =
      extendedExpectation (gaussianLaw q) (fun y ↦ f (gaussianRatio p q y)) := by
  have h := gaussian_mathlib_actual_densityRatio p q
  unfold PolicyMetricsV3.fdiv extendedExpectation
  exact congrArg₂ (· - ·)
    (congrArg (fun z : ℝ≥0∞ ↦ (z : EReal))
      (lintegral_congr_ae (h.mono fun y hy ↦ congrArg (fun t ↦ ENNReal.ofReal (f t)) hy)))
    (congrArg (fun z : ℝ≥0∞ ↦ (z : EReal))
      (lintegral_congr_ae (h.mono fun y hy ↦ congrArg (fun t ↦ ENNReal.ofReal (-f t)) hy)))

#print axioms gaussian_actual_fdiv
#print axioms gaussian_family_law
#print axioms gaussian_family_probability
#print axioms gaussian_mathlib_actual_densityRatio

end
end ITBoundArxivV3Terms.ExponentialV3

open MeasureTheory ProbabilityTheory Set ITBoundArxivV3Terms
open scoped ENNReal NNReal ProbabilityTheory

namespace ITBoundArxivV3Terms.ExperimentsV3
noncomputable section

local instance : IsProbabilityMeasure standardNormal := by
  unfold standardNormal
  infer_instance

private theorem standardNormal_product_difference (b : ℝ) :
    (standardNormal.prod standardNormal).map (fun z : ℝ × ℝ => z.2 - b * z.1) =
      gaussianReal 0 ⟨1 + b^2, by positivity⟩ := by
  let N := standardNormal
  let : IsProbabilityMeasure N := inferInstance
  have h₁ : HasLaw (Prod.fst : ℝ × ℝ → ℝ) (gaussianReal 0 1) (N.prod N) := by
    exact ⟨measurable_fst.aemeasurable, by simp [N, standardNormal]⟩
  have h₂ : HasLaw (Prod.snd : ℝ × ℝ → ℝ) (gaussianReal 0 1) (N.prod N) := by
    exact ⟨measurable_snd.aemeasurable, by simp [N, standardNormal]⟩
  have hi : IndepFun (fun z : ℝ × ℝ => (-b) * z.1) Prod.snd (N.prod N) :=
    indepFun_prod (μ := N) (ν := N) (X := fun u => -b * u) (Y := id) (by fun_prop) measurable_id
  have h := gaussianReal_add_gaussianReal_of_indepFun hi (gaussianReal_const_mul h₁ (-b)) h₂
  have hfun : (fun z : ℝ × ℝ => z.2 - b * z.1) =
      (fun z : ℝ × ℝ => -b * z.1) + Prod.snd := funext (fun z => by simp only [Pi.add_apply]; ring)
  rw [hfun, h]
  congr 1
  · ring
  · apply NNReal.eq
    simp only [NNReal.coe_add, NNReal.coe_mul, NNReal.coe_one, NNReal.coe_mk]
    change (-b)^2 * 1 + 1 = 1 + b^2
    ring

/-- Gaussian integration in Appendix A, allowing an arbitrary probit offset
and hidden-confounder coefficient. -/
theorem gaussian_cdf_marginalization (a b : ℝ) :
    (∫ u, normalCDF (a + b * u) ∂standardNormal) =
      normalCDF (a / Real.sqrt (1 + b^2)) := by
  let N := standardNormal
  let : IsProbabilityMeasure N := inferInstance
  let E : Set (ℝ × ℝ) := {z | z.2 ≤ a + b * z.1}
  have hE : MeasurableSet E := measurableSet_le measurable_snd (by fun_prop)
  have hM : Measurable (fun u : ℝ => normalCDF (a + b * u)) := by
    exact (monotone_cdf N).measurable.comp (by fun_prop)
  have hCDF : (∫ u, normalCDF (a + b * u) ∂N) = ((N.prod N) E).toReal := by
    have ha : ∀ᵐ u ∂N, 0 ≤ normalCDF (a + b * u) :=
      ae_of_all _ (fun _ => cdf_nonneg _ _)
    rw [integral_eq_lintegral_of_nonneg_ae ha hM.aestronglyMeasurable, Measure.prod_apply hE]
    apply congrArg ENNReal.toReal
    apply lintegral_congr
    intro u
    rw [show (Prod.mk u ⁻¹' E) = Iic (a + b * u) from rfl]
    exact ofReal_cdf _ _
  let v : ℝ≥0 := ⟨1 + b^2, by positivity⟩
  let W := gaussianReal 0 v
  have hDiff : (N.prod N).map (fun z : ℝ × ℝ => z.2 - b * z.1) = W :=
    standardNormal_product_difference b
  have hEM : (N.prod N) E = W (Iic a) := by
    rw [← hDiff, Measure.map_apply (by fun_prop) measurableSet_Iic]
    apply congrArg (N.prod N)
    ext z
    change z.2 ≤ a + b * z.1 ↔ z.2 - b * z.1 ≤ a
    exact Iff.symm (sub_le_iff_le_add)
  let s := Real.sqrt (1 + b^2)
  have hs : 0 < s := Real.sqrt_pos.mpr (by positivity)
  have hs₂ : s ^ 2 = (v : ℝ) := Real.sq_sqrt (by positivity)
  have hDiv : W.map (fun x => x / s) = N := by
    rw [gaussianReal_map_div_const]
    have hv : NNReal.mk (s ^ 2) (sq_nonneg s) = v := NNReal.eq hs₂
    have hv₀ : v ≠ 0 := by
      intro he
      have he' : 1 + b^2 = 0 := congrArg (fun y : ℝ≥0 => (y : ℝ)) he
      nlinarith only [he', sq_nonneg b]
    rw [hv, div_self hv₀, zero_div]
    rfl
  have hMaps : W (Iic a) = N (Iic (a / s)) := by
    rw [← hDiv, Measure.map_apply (by fun_prop) measurableSet_Iic]
    apply congrArg W
    ext z
    change z ≤ a ↔ z / s ≤ a / s
    exact (div_le_div_iff_of_pos_right hs).symm
  rw [hCDF, hEM, hMaps]
  exact (cdf_eq_real N _).symm

/-- Appendix A display D04: marginal propensity derived by integrating
the latent propensity over the independent standard Gaussian confounder. -/
theorem marginalPropensity_integral (x : ℝ) :
    (∫ u, latentPropensity x u ∂standardNormal) = marginalPropensity x := by
  have hC : Integrable (fun u : ℝ => normalCDF (alpha * x + beta * u)) standardNormal := by
    have hm : Measurable (fun u : ℝ => normalCDF (alpha * x + beta * u)) :=
      (monotone_cdf standardNormal).measurable.comp (by fun_prop)
    refine Integrable.of_bound hm.aestronglyMeasurable 1 (ae_of_all _ fun u => ?_)
    change ‖cdf standardNormal (alpha * x + beta * u)‖ ≤ 1
    rw [Real.norm_eq_abs, abs_of_nonneg (cdf_nonneg _ _)]
    exact cdf_le_one _ _
  unfold latentPropensity latentScore marginalPropensity
  rw [integral_add (integrable_const _) (hC.const_mul _), integral_const,
    integral_const_mul, gaussian_cdf_marginalization]
  simp

#print axioms gaussian_cdf_marginalization
#print axioms marginalPropensity_integral

/-- The usual independent-normal construction of the chi-square law
with three degrees of freedom. -/
def chiSquareThreeLaw : Measure ℝ :=
  (Measure.pi (fun _ : Fin 3 => standardNormal)).map (fun z => ∑ j : Fin 3, z j ^ 2)

/-- The usual normal-over-independent-chi-square characterization of
the standard Student t law with three degrees of freedom. -/
def studentTThreeLaw : Measure ℝ :=
  (standardNormal.prod chiSquareThreeLaw).map (fun zv => zv.1 / Real.sqrt (zv.2 / 3))

private theorem gaussian_three_sum_squares_positive :
    ∀ᵐ z : Fin 3 → ℝ ∂Measure.pi (fun _ : Fin 3 => standardNormal), 0 < ∑ j : Fin 3, z j ^ 2 := by
  have hN : standardNormal {0} = 0 := by
    unfold standardNormal
    let : NullSingletonClass (gaussianReal 0 1) := nullSingletonClass_gaussianReal (by norm_num)
    exact measure_singleton 0
  have hn : ∀ᵐ x ∂standardNormal, x ≠ (0 : ℝ) := by
    rw [ae_iff]
    simpa using hN
  have hmp := measurePreserving_eval (fun _ : Fin 3 => standardNormal) (0 : Fin 3)
  have h := ae_of_ae_map hmp.measurable.aemeasurable (hmp.map_eq.symm ▸ hn)
  filter_upwards [h] with z hz
  exact (sq_pos_of_ne_zero hz).trans_le
    (Finset.single_le_sum (f := fun j => z j ^ 2) (fun j _ => sq_nonneg _) (Finset.mem_univ _))

/-- The implementation uses an independent normal numerator and the
sum of squares of the other three independent normal draws. -/
theorem studentT3FromNormals_law :
    (Measure.pi (fun _ : Fin 4 => standardNormal)).map studentT3FromNormals = studentTThreeLaw := by
  let E := MeasurableEquiv.piFinSuccAbove (fun _ : Fin 4 => ℝ) (0 : Fin 4)
  let S := fun z : Fin 3 → ℝ => ∑ j : Fin 3, z j ^ 2
  let G := fun z : ℝ × (Fin 3 → ℝ) => (z.1, S z.2)
  let Q := fun zv : ℝ × ℝ => zv.1 / Real.sqrt (zv.2 / 3)
  have hE := measurePreserving_piFinSuccAbove (fun _ : Fin 4 => standardNormal) (0 : Fin 4)
  have hG : Measurable G := by unfold G S; fun_prop
  have hQ : Measurable Q := by unfold Q; fun_prop
  have hfun : studentT3FromNormals = Q ∘ G ∘ E := by
    funext z
    simp [studentT3FromNormals, Function.comp_def, Q, G, E, S, Fin.tail]
  rw [hfun, ← Measure.map_map hQ (hG.comp E.measurable), ← Measure.map_map hG E.measurable]
  change Measure.map Q (Measure.map G (Measure.map E (Measure.pi (fun _ => standardNormal)))) = _
  rw [hE.map_eq]
  have hGS : (standardNormal.prod (Measure.pi (fun _ : Fin 3 => standardNormal))).map G =
      standardNormal.prod chiSquareThreeLaw := by
    unfold G chiSquareThreeLaw
    change (standardNormal.prod (Measure.pi (fun _ : Fin 3 => standardNormal))).map
      (Prod.map id S) = standardNormal.prod ((Measure.pi (fun _ : Fin 3 => standardNormal)).map S)
    rw [← Measure.map_prod_map _ _ measurable_id (by unfold S; fun_prop), Measure.map_id]
  rw [hGS]
  rfl

theorem studentT3_denominator_positive :
    ∀ᵐ z : Fin 4 → ℝ ∂Measure.pi (fun _ : Fin 4 => standardNormal),
      0 < Real.sqrt ((∑ j : Fin 3, z j.succ ^ 2) / 3) := by
  let E := MeasurableEquiv.piFinSuccAbove (fun _ : Fin 4 => ℝ) (0 : Fin 4)
  have hE := measurePreserving_piFinSuccAbove (fun _ : Fin 4 => standardNormal) (0 : Fin 4)
  have h2 : ((Measure.pi (fun _ : Fin 4 => standardNormal)).map
      (fun z => (E z).2)) = (Measure.pi (fun _ : Fin 3 => standardNormal)) := by
    change (Measure.pi (fun _ : Fin 4 => standardNormal)).map (Prod.snd ∘ E) = _
    rw [← Measure.map_map measurable_snd E.measurable, hE.map_eq]
    simp
  have h := ae_of_ae_map (measurable_snd.comp E.measurable).aemeasurable
    (h2.symm ▸ gaussian_three_sum_squares_positive)
  filter_upwards [h] with z hz
  apply Real.sqrt_pos_of_pos
  have h' : 0 < ∑ j : Fin 3, z j.succ ^ 2 := by
    simpa [E, Fin.tail] using hz
  positivity

#print axioms studentT3FromNormals_law
#print axioms studentT3_denominator_positive

/-- The uniform cutoff in the generator has the stated conditional
Bernoulli success probability. -/
theorem treatment_cutoff_probability (x u : ℝ) :
    (volume.restrict (Icc (0 : ℝ) 1)).real {v : ℝ | v ≤ latentPropensity x u} =
      latentPropensity x u := by
  have h := latentPropensity_bounds x u
  have hp₀ : 0 ≤ latentPropensity x u := (by norm_num [c] : 0 ≤ c).trans h.1
  have hp₁ : latentPropensity x u ≤ 1 := h.2.trans (by norm_num [c])
  have hm : MeasurableSet {v : ℝ | v ≤ latentPropensity x u} :=
    measurableSet_le measurable_id measurable_const
  have hI : {v : ℝ | v ≤ latentPropensity x u} ∩ Icc 0 1 =
      Icc 0 (latentPropensity x u) := by
    ext v
    exact ⟨fun hv => ⟨hv.2.1, hv.1⟩, fun hv => ⟨hv.2, hv.1, hv.2.trans hp₁⟩⟩
  rw [measureReal_def, Measure.restrict_apply hm, hI, Real.volume_Icc, sub_zero,
    ENNReal.toReal_ofReal hp₀]

theorem primaryCovariateGaussianLaw :
    standardNormal.map (fun z => primaryScale * z) =
      gaussianReal 0 (NNReal.mk (primaryScale ^ 2) (sq_nonneg _)) := by
  unfold standardNormal
  simp [gaussianReal_map_const_mul]

/-- The causal contrast holds for each realization of the nuisance draws,
so its conditional expectation at fixed observed covariates is the same. -/
theorem cate_eq_integrated_individual_effect (x : ℝ) (ν : Measure (ℝ × ℝ))
    [IsProbabilityMeasure ν] :
    (∫ z, potentialOutcome x z.1 z.2 true - potentialOutcome x z.1 z.2 false ∂ν) =
      cate x := by
  simp [individualEffect]

#print axioms treatment_cutoff_probability
#print axioms primaryCovariateGaussianLaw
#print axioms cate_eq_integrated_individual_effect

end
end ITBoundArxivV3Terms.ExperimentsV3

open MeasureTheory Filter Set
open scoped Topology

namespace ITBoundArxivV3Terms.DivergenceV3

/-- Section 3's propensity-to-one radius limit. -/
theorem radius_tendsto_zero_at_one {f : ℝ → ℝ} (hf : IsGenerator f) :
    Tendsto (radius f) (𝓝 (1 : ℝ)) (𝓝 (0 : ℝ)) := by
  have h₀ : (1 : ℝ) ∈ interior (Ici (0 : ℝ)) := by
    rw [interior_Ici]
    exact Set.mem_Ioi.mpr (zero_lt_one : (0 : ℝ) < 1)
  have hF : ContinuousAt f 1 :=
    (hf.1.continuousOn_interior 1 h₀).continuousAt (isOpen_interior.mem_nhds h₀)
  have hInv : ContinuousAt (fun e : ℝ => 1 / e) 1 :=
    continuousAt_const.div continuousAt_id one_ne_zero
  have hRatio : ContinuousAt (fun e : ℝ => f (1 / e)) 1 := by
    have hF' : ContinuousAt f ((1 : ℝ) / 1) := by simpa using hF
    exact hF'.comp hInv
  have hRest : ContinuousAt (fun e : ℝ => (1 - e) * f 0) 1 := by fun_prop
  have hCont : ContinuousAt (radius f) 1 := by
    exact (continuousAt_id.mul hRatio).add hRest
  simpa only [radius_one hf] using hCont.tendsto

#print axioms radius_tendsto_zero_at_one
end ITBoundArxivV3Terms.DivergenceV3

open MeasureTheory ProbabilityTheory Filter Set ITBoundArxivV3Terms
open scoped ENNReal NNReal ProbabilityTheory

namespace ITBoundArxivV3Terms.V4EndpointRate
noncomputable section

variable {D Y : Type*} [MeasurableSpace D] [MeasurableSpace Y]
  (P : Measure D) [IsProbabilityMeasure P] (κ : Kernel D Y) [IsMarkovKernel κ]

/-- A population conjugate regression inherits its bound from the compact
conjugate domain under the actual joint outcome kernel. -/
theorem kernel_mean_bounded {Z : D × Y → ℝ} {C : ℝ}
    (hm : AEStronglyMeasurable Z (P ⊗ₘ κ)) (hZ : ∀ᵐ zy ∂(P ⊗ₘ κ), |Z zy| ≤ C) :
    AEStronglyMeasurable (fun z => ∫ y, Z (z, y) ∂κ z) P ∧
      ∀ᵐ z ∂P, |∫ y, Z (z, y) ∂κ z| ≤ C := by
  have hInt : Integrable Z (P ⊗ₘ κ) :=
    Integrable.of_bound hm C (by simpa only [Real.norm_eq_abs] using hZ)
  refine ⟨hInt.integral_compProd.aestronglyMeasurable, ?_⟩
  have h₁ := (Measure.integrable_compProd_iff hm).mp hInt
  filter_upwards [h₁.1, Measure.ae_ae_of_ae_compProd hZ] with z hzI hz
  calc
    _ ≤ ∫ y, |Z (z, y)| ∂κ z := by
      simpa only [Real.norm_eq_abs] using
        (norm_integral_le_integral_norm (μ := κ z) (fun y => Z (z, y)))
    _ ≤ ∫ _y, C ∂κ z := integral_mono_ae hzI.abs (integrable_const _) hz
    _ = C := by simp

theorem kernel_conjugateMean_of_compact {g : ℝ → ℝ}
    {lo hi : ℝ} (hI : lo ≤ hi) (hg : ContinuousOn g (Icc lo hi)) :
    ∃ C : ℝ, 0 ≤ C ∧ ∀ v : D × Y → ℝ, AEMeasurable v (P ⊗ₘ κ) →
      (∀ᵐ zy ∂(P ⊗ₘ κ), v zy ∈ Icc lo hi) →
      AEStronglyMeasurable (fun z => ∫ y, g (v (z, y)) ∂κ z) P ∧
      ∀ᵐ z ∂P, |∫ y, g (v (z, y)) ∂κ z| ≤ C := by
  obtain ⟨C, hC⟩ := isCompact_Icc.bddAbove_image hg.abs
  refine ⟨max C 0, le_max_right _ _, ?_⟩
  intro v hv harg
  let r := fun x : ℝ => max lo (min hi x)
  have hr : Continuous r := by unfold r; fun_prop
  have hrI (x : ℝ) : r x ∈ Icc lo hi :=
    ⟨le_max_left _ _, max_le hI (min_le_left _ _)⟩
  have hm : Measurable (g ∘ r) := (hg.comp_continuous hr hrI).measurable
  have hm' : AEStronglyMeasurable (g ∘ v) (P ⊗ₘ κ) := by
    apply (hm.comp_aemeasurable hv).aestronglyMeasurable.congr
    filter_upwards [harg] with zy hz
    simp [Function.comp_def, r, min_eq_right hz.2, max_eq_right hz.1]
  have hb : ∀ᵐ zy ∂(P ⊗ₘ κ), |(g ∘ v) zy| ≤ max C 0 :=
    harg.mono (fun zy hz => (hC (mem_image_of_mem _ hz)).trans (le_max_left _ _))
  exact kernel_mean_bounded P κ hm' hb


/-- A pathwise uniform bound gives the same bound on the L2 norm under a
probability law. -/
private theorem lpNorm_two_of_bound {f : D → ℝ} {c : ℝ} (hc : 0 ≤ c)
    (hm : AEStronglyMeasurable f P) (hf : ∀ᵐ x ∂P, |f x| ≤ c) :
    MemLp f 2 P ∧ lpNorm f 2 P ≤ c := by
  have hi : MemLp (fun _ : D => c) 2 P := memLp_const c
  have hdom : ∀ᵐ x ∂P, ‖f x‖ ≤ ‖(fun _ : D => c) x‖ := by
    simpa only [Real.norm_eq_abs, abs_of_nonneg hc] using hf
  exact ⟨hi.mono hm hdom, by
    calc
      lpNorm f 2 P ≤ lpNorm (fun _ : D => c) 2 P :=
        ENNReal.toReal_mono hi.eLpNorm_ne_top (eLpNorm_mono_ae hm hdom)
      _ = c := by simp [lpNorm_const', Real.norm_eq_abs, abs_of_nonneg hc]⟩

private theorem bounded_diff_from_param {f g : D → ℝ} {L d : ℝ} (hL : 0 ≤ L) (hd : 0 ≤ d)
    (hf : AEStronglyMeasurable f P) (hg : AEStronglyMeasurable g P)
    (hbound : ∀ᵐ x ∂P, |f x - g x| ≤ L * d) :
    MemLp (f - g) 2 P ∧ lpNorm (f - g) 2 P ≤ L * d :=
  lpNorm_two_of_bound P (mul_nonneg hL hd) (hf.sub hg) hbound

theorem endpointOtherGood_from_kernel_regularity
    (w : EndpointData D) (arg₀ argFit : D × Y → ℝ) (hk h0 : D → ℝ) (g : ℝ → ℝ)
    {M L Lm d lo hi R : ℝ} (hK : 0 ≤ L) (hd : 0 ≤ d) (hR : 0 ≤ R)
    (hI : lo ≤ hi) (hg : ContinuousOn g (Icc lo hi))
    (hhk : AEStronglyMeasurable hk P) (hh0 : AEStronglyMeasurable h0 P)
    (humK : AEStronglyMeasurable w.uK P) (hum0 : AEStronglyMeasurable w.u₀ P)
    (hetam : AEStronglyMeasurable w.η₀ P) (heta0 : ∀ᵐ x ∂P, |w.η₀ x| ≤ R)
    (hhkb : ∀ᵐ x ∂P, hk x ≤ M) (hh0b : ∀ᵐ x ∂P, h0 x ≤ M)
    (harg₀m : AEMeasurable arg₀ (P ⊗ₘ κ)) (harg₀ : ∀ᵐ zy ∂(P ⊗ₘ κ), arg₀ zy ∈ Icc lo hi)
    (hargFitm : AEMeasurable argFit (P ⊗ₘ κ)) (hargFit : ∀ᵐ zy ∂(P ⊗ₘ κ), argFit zy ∈ Icc lo hi)
    (hm₀ : w.m₀ = fun z => ∫ y, g (arg₀ (z, y)) ∂κ z)
    (hmFit : w.mFit = fun z => ∫ y, g (argFit (z, y)) ∂κ z)
    (hfitI : MemLp (w.mK - w.mFit) 2 P)
    (hlK : w.lK = Real.exp ∘ hk) (hl0 : w.l₀ = Real.exp ∘ h0)
    (hlip : ∀ᵐ x ∂P, |hk x - h0 x| + |w.uK x - w.u₀ x| ≤ L * d)
    (hmlip : lpNorm (w.mFit - w.m₀) 2 P ≤ Lm * d) :
    ∃ C : ℝ, 0 ≤ C ∧ EndpointOtherGood P w (Real.exp M) C
        (max (Real.exp M * L) (max L Lm)) d := by
  obtain ⟨C, hC, hCreg⟩ := kernel_conjugateMean_of_compact P κ hI hg
  obtain ⟨hMm, hMb⟩ := hCreg arg₀ harg₀m harg₀
  obtain ⟨hFmm, hFmb⟩ := hCreg argFit hargFitm hargFit
  rw [← hm₀] at hMm
  rw [← hmFit] at hFmm
  have hM0 : ∀ᵐ x ∂P, |w.m₀ x| ≤ C := by
    filter_upwards [hMb] with x hx
    simpa only [hm₀] using hx
  have hMF : ∀ᵐ x ∂P, |w.mFit x| ≤ C := by
    filter_upwards [hFmb] with x hx
    simpa only [hmFit] using hx
  have hlKm : AEStronglyMeasurable w.lK P := hlK ▸ Real.continuous_exp.comp_aestronglyMeasurable hhk
  have hl0m : AEStronglyMeasurable w.l₀ P := hl0 ▸ Real.continuous_exp.comp_aestronglyMeasurable hh0
  have hlKb : ∀ᵐ x ∂P, |w.lK x| ≤ Real.exp M := by
    filter_upwards [hhkb] with x hx
    rw [hlK, Function.comp_apply, abs_of_nonneg (Real.exp_nonneg _)]
    exact Real.exp_le_exp.mpr hx
  have hl0b : ∀ᵐ x ∂P, |w.l₀ x| ≤ Real.exp M := by
    filter_upwards [hh0b] with x hx
    rw [hl0, Function.comp_apply, abs_of_nonneg (Real.exp_nonneg _)]
    exact Real.exp_le_exp.mpr hx
  have hL := bounded_diff_from_param P (mul_nonneg (Real.exp_nonneg _) hK) hd hlKm hl0m (by
    filter_upwards [hhkb, hh0b, hlip] with x h1 h2 h3
    rw [hlK, hl0]
    have hh : |hk x - h0 x| ≤ L * d :=
      (le_add_of_nonneg_right (abs_nonneg _)).trans h3
    exact (RatesV3.abs_exp_sub_exp_le_of_le _ _ _ h1 h2).trans
      (by rw [mul_assoc]; exact mul_le_mul_of_nonneg_left hh (Real.exp_nonneg _)))
  have hU := bounded_diff_from_param P hK hd humK hum0 (by
    filter_upwards [hlip] with x hx
    exact (le_add_of_nonneg_left (abs_nonneg _)).trans hx)
  have hMdiff := (lpNorm_two_of_bound P (add_nonneg hC hC) (hFmm.sub hMm) (by
    filter_upwards [hMF, hM0] with x h1 h2
    exact (abs_sub _ _).trans (add_le_add h1 h2))).1
  refine ⟨R + C, add_nonneg hR hC, ⟨hlKm, hl0m, hlKb, hl0b, hetam.add hMm, ?_,
    hfitI, hMdiff, hU.1, ?_, ?_, ?_⟩⟩
  · filter_upwards [heta0, hM0] with x hx hy
    exact (abs_add_le _ _).trans (add_le_add hx hy)
  · exact hL.2.trans (mul_le_mul_of_nonneg_right (le_max_left _ _) hd)
  · exact hmlip.trans (mul_le_mul_of_nonneg_right ((le_max_right L Lm).trans (le_max_right _ _)) hd)
  · exact hU.2.trans (mul_le_mul_of_nonneg_right ((le_max_left L Lm).trans (le_max_right _ _)) hd)

omit [IsProbabilityMeasure P] in
theorem endpoint_baseline_eq_target (w : EndpointData D) (z0 : D × Y → ℝ) (target : D → ℝ)
    (hi : ∀ᵐ x ∂P, Integrable (fun y => z0 (x, y)) (κ x))
    (h0 : w.m₀ = fun x => ∫ y, z0 (x, y) ∂κ x)
    (hcorrect : ∀ᵐ x ∂P, (∫ y, w.l₀ x * (w.η₀ x + z0 (x, y)) + w.u₀ x ∂κ x) = target x) :
    w.endpointErr =ᵐ[P] fun x => w.lK x * (w.ηK x + w.mK x) + w.uK x - target x := by
  filter_upwards [hi, hcorrect] with x hx hxc
  have hterm : Integrable (fun y => w.l₀ x * (w.η₀ x + z0 (x, y))) (κ x) :=
    ((integrable_const _).add hx).const_mul _
  rw [integral_add hterm (integrable_const _), integral_const_mul, integral_add (integrable_const _) hx,
    integral_const, integral_const] at hxc
  simp only [measureReal_def, measure_univ, ENNReal.toReal_one, smul_eq_mul, one_mul] at hxc
  have hpoint : w.m₀ x = (∫ y, z0 (x, y) ∂κ x) := congrFun h0 x
  rw [← hpoint] at hxc
  rw [EndpointData.endpointErr, hxc]

omit [IsProbabilityMeasure P] in
theorem eq55_transfer_to_identified_target {Ω : Type*} [MeasurableSpace Ω] (S : Measure Ω)
    (w : ℕ → Ω → EndpointData D) (target : D → ℝ) (E : ℕ → Set Ω) (r s : ℕ → ℝ)
    (hE : RatesV3.HighProbability S E)
    (hRate : RatesV3.ConditionalEndpointRate S (fun n ω => lpNorm (w n ω).endpointErr 2 P ^ 2) r s)
    (hTarget : ∀ n ω, ω ∈ E n → (w n ω).endpointErr =ᵐ[P]
      fun x => (w n ω).lK x * ((w n ω).ηK x + (w n ω).mK x) + (w n ω).uK x - target x) :
    RatesV3.ConditionalEndpointRate S
      (fun n ω => lpNorm (fun x =>
        (w n ω).lK x * ((w n ω).ηK x + (w n ω).mK x) + (w n ω).uK x - target x) 2 P ^ 2) r s := by
  apply RatesV3.Op_dominate_on hE hRate (show (0 : ℝ) < 1 by norm_num)
  intro n ω hω
  have he : lpNorm (w n ω).endpointErr 2 P = lpNorm (fun x =>
      (w n ω).lK x * ((w n ω).ηK x + (w n ω).mK x) + (w n ω).uK x - target x) 2 P := by
    rw [← toReal_eLpNorm, ← toReal_eLpNorm, eLpNorm_congr_ae (hTarget n ω hω)]
  rw [he, one_mul]

#print axioms endpoint_baseline_eq_target
#print axioms eq55_transfer_to_identified_target

#print axioms kernel_mean_bounded
#print axioms kernel_conjugateMean_of_compact
#print axioms endpointOtherGood_from_kernel_regularity
end
end ITBoundArxivV3Terms.V4EndpointRate

namespace ITBoundArxivV3Terms.RatesV3
open MeasureTheory ProbabilityTheory Filter
open scoped ENNReal NNReal

noncomputable section

abbrev MarginalParams (A : Type*) [Fintype A] := EuclideanSpace ℝ (A × Bool)

def marginalFit {A : Type*} [Fintype A] (θ : MarginalParams A) : EstimatorV3.DualFit A PUnit.{1} :=
  ⟨fun a _ => θ.ofLp (a, false), fun a _ => θ.ofLp (a, true)⟩

def marginalArg {A Y : Type*} [Fintype A] (φ : Y → ℝ) (θ : MarginalParams A)
    (v : EstimatorV3.Observation A PUnit.{1} Y) : ℝ :=
  (φ v.outcome - (marginalFit θ).u v.treatment v.covariate) /
    EstimatorV3.lambda (marginalFit θ) v.treatment v.covariate

def marginalZ {A Y : Type*} [Fintype A] (gStar : ℝ → EReal) (φ : Y → ℝ)
    (θ : MarginalParams A) (v : EstimatorV3.Observation A PUnit.{1} Y) : ℝ :=
  (gStar (marginalArg φ θ v)).toReal

def BoundedMarginalFit {A : Type*} [Fintype A] (M : ℝ) (θ : MarginalParams A) : Prop :=
  ∀ a, |(marginalFit θ).h a PUnit.unit| ≤ M ∧ |(marginalFit θ).u a PUnit.unit| ≤ M

private theorem dualArgument_lipschitz (v u₁ u₀ h₁ h₀ M F d : ℝ)
    (hM : 0 ≤ M) (hF : 0 ≤ F)
    (hv : |v| ≤ F) (hu₁ : |u₁| ≤ M)
    (hh₁ : |-h₁| ≤ M) (hh₀ : |-h₀| ≤ M)
    (hu : |u₁ - u₀| ≤ d) (hh : |h₁ - h₀| ≤ d) :
    |(v-u₁) / Real.exp h₁ - (v-u₀) / Real.exp h₀| ≤
      (Real.exp M * (F + M + 1)) * d := by
  have harg : (v-u₁) / Real.exp h₁ - (v-u₀) / Real.exp h₀ =
      (v-u₁) * (Real.exp (-h₁) - Real.exp (-h₀)) +
        (u₀-u₁) * Real.exp (-h₀) := by
    rw [Real.exp_neg, Real.exp_neg, div_eq_mul_inv, div_eq_mul_inv]
    ring
  rw [harg]
  refine (abs_add_le _ _).trans ?_
  rw [abs_mul, abs_mul, abs_of_nonneg (Real.exp_nonneg _), abs_sub_comm u₀ u₁]
  have hsub : |v - u₁| ≤ F + M := (abs_sub _ _).trans (add_le_add hv hu₁)
  have hx₀ : Real.exp (-h₀) ≤ Real.exp M := Real.exp_monotone (le_abs_self _ |>.trans hh₀)
  have hexp : |Real.exp (-h₁) - Real.exp (-h₀)| ≤ Real.exp M * d := by
    have h := abs_exp_sub_exp_le_of_le (-h₁) (-h₀) M
      (le_abs_self _ |>.trans hh₁) (le_abs_self _ |>.trans hh₀)
    rw [show -h₁ - -h₀ = -(h₁ - h₀) by ring, abs_neg] at h
    exact h.trans (mul_le_mul_of_nonneg_left hh (Real.exp_nonneg _))
  calc
    _ ≤ (F+M) * (Real.exp M * d) + d * Real.exp M :=
      add_le_add (mul_le_mul hsub hexp (abs_nonneg _) (add_nonneg hF hM))
        (mul_le_mul hu hx₀ (Real.exp_nonneg _) ((abs_nonneg _).trans hu))
    _ = _ := by ring

theorem marginalZ_lipschitz_in_fit {A Y : Type*} [Fintype A]
    (φ : Y → ℝ) (gStar : ℝ → EReal) {I : Set ℝ} {L : ℝ≥0}
    (hLip : LipschitzOnWith L (fun t => (gStar t).toReal) I)
    {M F : ℝ} (hM : 0 ≤ M) (hF : 0 ≤ F)
    {θ₁ θ₀ : MarginalParams A} (hBound₁ : BoundedMarginalFit M θ₁)
    (hBound₀ : BoundedMarginalFit M θ₀)
    (v : EstimatorV3.Observation A PUnit.{1} Y) (hy : |φ v.outcome| ≤ F)
    (hI₁ : marginalArg φ θ₁ v ∈ I) (hI₀ : marginalArg φ θ₀ v ∈ I) :
    |marginalZ gStar φ θ₁ v - marginalZ gStar φ θ₀ v| ≤
      ((L : ℝ) * Real.exp M * (F + M + 1)) * ‖θ₁ - θ₀‖ := by
  have hh : |(marginalFit θ₁).h v.treatment v.covariate -
      (marginalFit θ₀).h v.treatment v.covariate| ≤ ‖θ₁ - θ₀‖ := by
    exact PiLp.norm_apply_le (θ₁-θ₀) (v.treatment, false)
  have hu : |(marginalFit θ₁).u v.treatment v.covariate -
      (marginalFit θ₀).u v.treatment v.covariate| ≤ ‖θ₁ - θ₀‖ := by
    exact PiLp.norm_apply_le (θ₁-θ₀) (v.treatment, true)
  have h₁ := hBound₁ v.treatment
  have h₀ := hBound₀ v.treatment
  have hx : v.covariate = PUnit.unit := Subsingleton.elim _ _
  have h := dualArgument_lipschitz _ _ _ _ _ M F _ hM hF hy (by simpa [hx] using h₁.2)
    (by simpa [hx] using h₁.1) (by simpa [hx] using h₀.1) hu hh
  calc
    _ ≤ (L : ℝ) * |marginalArg φ θ₁ v - marginalArg φ θ₀ v| := by
      simpa only [marginalZ, Real.dist_eq] using hLip.dist_le_mul _ hI₁ _ hI₀
    _ ≤ (L : ℝ) * ((Real.exp M * (F + M + 1)) * ‖θ₁ - θ₀‖) :=
      mul_le_mul_of_nonneg_left h L.coe_nonneg
    _ = _ := by ring

theorem marginal_endpoint_scalar_bound {A : Type*} [Fintype A]
    {θ₁ θ₀ : MarginalParams A} {M R G Lr : ℝ}
    (_hM : 0 ≤ M) (_hR : 0 ≤ R) (_hG : 0 ≤ G) (_hL : 0 ≤ Lr)
    (hBound₁ : BoundedMarginalFit M θ₁) (hBound₀ : BoundedMarginalFit M θ₀)
    (a : A) (η₁ η₀ m₁ m₀ e₁ e₀ : ℝ)
    (hr₀ : |η₀| ≤ R) (hm₀ : |m₀| ≤ G) (hη : |η₁ - η₀| ≤ Lr * |e₁ - e₀|) :
    |Real.exp ((marginalFit θ₁).h a PUnit.unit) * (η₁ + m₁) +
      (marginalFit θ₁).u a PUnit.unit -
      (Real.exp ((marginalFit θ₀).h a PUnit.unit) * (η₀ + m₀) +
        (marginalFit θ₀).u a PUnit.unit)| ≤
      (Real.exp M * (R+G) + 1) * ‖θ₁ - θ₀‖ +
        (Real.exp M * Lr) * |e₁ - e₀| + Real.exp M * |m₁ - m₀| := by
  let l₁ := Real.exp ((marginalFit θ₁).h a PUnit.unit)
  let l₀ := Real.exp ((marginalFit θ₀).h a PUnit.unit)
  let u₁ := (marginalFit θ₁).u a PUnit.unit
  let u₀ := (marginalFit θ₀).u a PUnit.unit
  change |l₁ * (η₁ + m₁) + u₁ - (l₀ * (η₀ + m₀) + u₀)| ≤ _
  rw [ProofAudit.marginal_endpoint_identity l₁ l₀ η₁ η₀ m₁ m₀ u₁ u₀]
  have hdiff : |l₁ - l₀| ≤ Real.exp M * ‖θ₁ - θ₀‖ := by
    have h := abs_exp_sub_exp_le_of_le _ _ M
      (le_abs_self _ |>.trans (hBound₁ a).1) (le_abs_self _ |>.trans (hBound₀ a).1)
    exact h.trans (mul_le_mul_of_nonneg_left
      (PiLp.norm_apply_le (θ₁ - θ₀) (a, false)) (Real.exp_nonneg _))
  have hl : |l₁| ≤ Real.exp M := by
    rw [abs_of_nonneg (Real.exp_nonneg _)]
    exact Real.exp_monotone (le_abs_self _ |>.trans (hBound₁ a).1)
  have hu : |u₁ - u₀| ≤ ‖θ₁ - θ₀‖ :=
    PiLp.norm_apply_le (θ₁ - θ₀) (a, true)
  have ha : |η₀+m₀| ≤ R+G := (abs_add_le _ _).trans (add_le_add hr₀ hm₀)
  have h1 := mul_le_mul hdiff ha (abs_nonneg _) (by positivity :
    0 ≤ Real.exp M * ‖θ₁ - θ₀‖)
  have h2 := mul_le_mul hl hη (abs_nonneg _) (Real.exp_nonneg M)
  have h3 := mul_le_mul_of_nonneg_right hl (abs_nonneg (m₁-m₀))
  calc
    _ ≤ |(l₁-l₀)*(η₀+m₀)| + |l₁*(η₁-η₀)| + |l₁*(m₁-m₀)| + |u₁-u₀| := by
      let x := (l₁-l₀)*(η₀+m₀)
      let y := l₁*(η₁-η₀)
      let z := l₁*(m₁-m₀)
      let t := u₁-u₀
      change |x+y+z+t| ≤ |x|+|y|+|z|+|t|
      linarith only [abs_add_le x y, abs_add_le (x+y) z, abs_add_le (x+y+z) t]
    _ ≤ (Real.exp M * ‖θ₁ - θ₀‖)*(R+G) +
        Real.exp M * (Lr * |e₁-e₀|) + Real.exp M * |m₁-m₀| + ‖θ₁-θ₀‖ := by
      rw [abs_mul, abs_mul, abs_mul]
      exact add_le_add (add_le_add (add_le_add h1 h2) h3) hu
    _ = _ := by ring
#print axioms marginalZ_lipschitz_in_fit
#print axioms marginal_endpoint_scalar_bound

end
end ITBoundArxivV3Terms.RatesV3

namespace ITBoundArxivV3Terms.RatesV3
open MeasureTheory ProbabilityTheory Filter
open scoped ENNReal NNReal

noncomputable section

variable {Ω A Y : Type*} [Fintype A] [DecidableEq A]

def sampleTreatment (data : ℕ → Ω → EstimatorV3.Observation A PUnit.{1} Y)
    (i : ℕ) (w : Ω) : A := (data i w).treatment

def rawMarginalMean (data : ℕ → Ω → EstimatorV3.Observation A PUnit.{1} Y)
    (gStar : ℝ → EReal) (φ : Y → ℝ) (θ : MarginalParams A) (a : A) (n : ℕ) (w : Ω) : ℝ :=
  centeredArmMean (sampleTreatment data) (fun i w => marginalZ gStar φ θ (data i w)) a 0 n w

def samplePropensity (data : ℕ → Ω → EstimatorV3.Observation A PUnit.{1} Y)
    (n : ℕ) (w : Ω) (a : A) : ℝ :=
  sampleProportion (treatmentIndicator (sampleTreatment data) a) n w

def rawMarginalEndpoint (data : ℕ → Ω → EstimatorV3.Observation A PUnit.{1} Y)
    (gStar : ℝ → EReal) (φ : Y → ℝ) (B : ℝ → ℝ) (θ : MarginalParams A)
    (a : A) (n : ℕ) (w : Ω) : ℝ :=
  EstimatorV3.pluginEndpoint B (marginalFit θ) (fun b _ => samplePropensity data n w b)
    (fun b _ => rawMarginalMean data gStar φ θ b n w) a PUnit.unit

def populationMarginalEndpoint (B : ℝ → ℝ) (θ : MarginalParams A)
    (p m : A → ℝ) (a : A) : ℝ :=
  EstimatorV3.pluginEndpoint B (marginalFit θ) (fun b _ => p b) (fun b _ => m b) a PUnit.unit

def armMeanNoise (data : ℕ → Ω → EstimatorV3.Observation A PUnit.{1} Y)
    (gStar : ℝ → EReal) (φ : Y → ℝ) (θ₀ : MarginalParams A) (m₀ : A → ℝ)
    (n : ℕ) (w : Ω) (a : A) : ℝ :=
  centeredArmMean (sampleTreatment data) (fun i w => marginalZ gStar φ θ₀ (data i w)) a (m₀ a) n w

theorem actual_Def9_eq_raw_endpoint
    (data : ℕ → Ω → EstimatorV3.Observation A PUnit.{1} Y)
    (gStar : ℝ → EReal) (φ : Y → ℝ) (B : ℝ → ℝ) (θ : MarginalParams A)
    (a : A) (n : ℕ) (w : Ω) (hn : 0 < n)
    (ha : 0 < (EstimatorV3.armIndices (fun i : Fin n => data i.val w) a).card)
    (hDef : ∀ i ∈ EstimatorV3.armIndices (fun i : Fin n => data i.val w) a,
      EstimatorV3.finiteValue
        (EstimatorV3.pseudoOutcome gStar φ (marginalFit θ) (data i.val w))) :
    EstimatorV3.marginalEndpoint (fun i : Fin n => data i.val w) hn a ha gStar φ B
      (marginalFit θ) hDef = rawMarginalEndpoint data gStar φ B θ a n w := by
  have hmean := centeredArmMean_eq_def9 data
    (fun i w => marginalZ gStar φ θ (data i w)) a 0 n w ha
  have hprop := marginalPropensity_eq_sampleProportion data a n hn w
  have hmean' : EstimatorV3.marginalMean (fun i : Fin n => data i.val w) a
      (fun i => (EstimatorV3.pseudoOutcome gStar φ (marginalFit θ) (data i.val w)).toReal) ha =
        rawMarginalMean data gStar φ θ a n w := by
    unfold rawMarginalMean sampleTreatment
    simpa only [sub_zero, marginalZ, marginalArg, EstimatorV3.pseudoOutcome] using hmean.symm
  have hprop' : EstimatorV3.marginalPropensity (fun i : Fin n => data i.val w) hn a =
      samplePropensity data n w a := hprop
  simp only [EstimatorV3.marginalEndpoint, rawMarginalEndpoint, EstimatorV3.pluginEndpoint,
    hmean', hprop']

theorem actual_armMean_error_bound
    (data : ℕ → Ω → EstimatorV3.Observation A PUnit.{1} Y)
    (gStar : ℝ → EReal) (φ : Y → ℝ) {I : Set ℝ} {Lg : ℝ≥0}
    (hLip : LipschitzOnWith Lg (fun t => (gStar t).toReal) I)
    {M F : ℝ} (hM : 0 ≤ M) (hF : 0 ≤ F) {θ₁ θ₀ : MarginalParams A}
    (hBound₁ : BoundedMarginalFit M θ₁) (hBound₀ : BoundedMarginalFit M θ₀)
    (a : A) (n : ℕ) (w : Ω) (m₀ : A → ℝ)
    (hcount : 0 < (armIndicesInRange (sampleTreatment data) a n w).card)
    (hData : ∀ i ∈ armIndicesInRange (sampleTreatment data) a n w,
      |φ (data i w).outcome| ≤ F ∧ marginalArg φ θ₁ (data i w) ∈ I ∧
        marginalArg φ θ₀ (data i w) ∈ I) :
    |rawMarginalMean data gStar φ θ₁ a n w - m₀ a| ≤
      ((Lg : ℝ) * Real.exp M * (F + M + 1)) * ‖θ₁ - θ₀‖ +
        |armMeanNoise data gStar φ θ₀ m₀ n w a| := by
  let S := armIndicesInRange (sampleTreatment data) a n w
  let z₁ (i : ℕ) := marginalZ gStar φ θ₁ (data i w)
  let z₀ (i : ℕ) := marginalZ gStar φ θ₀ (data i w)
  have h₁ : rawMarginalMean data gStar φ θ₁ a n w - m₀ a =
      (∑ i ∈ S, (z₁ i - z₀ i)) / (S.card : ℝ) + armMeanNoise data gStar φ θ₀ m₀ n w a := by
    simpa only [rawMarginalMean, armMeanNoise, centeredArmMean, sub_zero] using
      ProofAudit.marginal_two_term_identity S z₁ z₀ (m₀ a)
  rw [h₁]
  refine (abs_add_le _ _).trans (add_le_add_left ?_ _)
  exact fitted_ArmMean_difference_bound (sampleTreatment data)
    (fun i w => marginalZ gStar φ θ₁ (data i w))
    (fun i w => marginalZ gStar φ θ₀ (data i w)) a n w _
    (fun i hi => let ⟨hy, h₁i, h₀i⟩ := hData i hi
      marginalZ_lipschitz_in_fit φ gStar hLip hM hF hBound₁ hBound₀
        (data i w) hy h₁i h₀i) hcount

omit [DecidableEq A] in
theorem finite_euclidean_norm_le_sum_abs (x : A → ℝ) :
    ‖(WithLp.toLp 2 x : EuclideanSpace ℝ A)‖ ≤ ∑ a, |x a| := by
  have hs : 0 ≤ ∑ a, |x a| := Finset.sum_nonneg (fun _ _ => abs_nonneg _)
  apply (sq_le_sq₀ (norm_nonneg _) hs).mp
  rw [EuclideanSpace.norm_sq_eq]
  simpa only [WithLp.ofLp_toLp, Real.norm_eq_abs] using
    (Finset.sum_sq_le_sq_sum_of_nonneg (s := Finset.univ)
      (f := fun a => |x a|) (fun _ _ => abs_nonneg _))

theorem actual_marginal_endpoint_vector_bound
    (data : ℕ → Ω → EstimatorV3.Observation A PUnit.{1} Y)
    (gStar : ℝ → EReal) (φ : Y → ℝ) (B : ℝ → ℝ)
    {I J : Set ℝ} {Lg Lr : ℝ≥0}
    (hConj : LipschitzOnWith Lg (fun t => (gStar t).toReal) I)
    (hRadius : LipschitzOnWith Lr B J)
    {M F R G : ℝ} (hM : 0 ≤ M) (hF : 0 ≤ F) (hR : 0 ≤ R) (hG : 0 ≤ G)
    {θ₁ θ₀ : MarginalParams A} (hBound₁ : BoundedMarginalFit M θ₁)
    (hBound₀ : BoundedMarginalFit M θ₀) (n : ℕ) (w : Ω) (p₀ m₀ : A → ℝ)
    (hcount : ∀ a, 0 < (armIndicesInRange (sampleTreatment data) a n w).card)
    (hData : ∀ i ∈ Finset.range n, |φ (data i w).outcome| ≤ F ∧
      marginalArg φ θ₁ (data i w) ∈ I ∧ marginalArg φ θ₀ (data i w) ∈ I)
    (hRange : ∀ a, samplePropensity data n w a ∈ J ∧ p₀ a ∈ J)
    (hPop : ∀ a, |B (p₀ a)| ≤ R ∧ |m₀ a| ≤ G) :
    ‖(WithLp.toLp 2 (fun a => rawMarginalEndpoint data gStar φ B θ₁ a n w -
      populationMarginalEndpoint B θ₀ p₀ m₀ a) : EuclideanSpace ℝ A)‖ ≤
      ((Fintype.card A : ℝ) * (Real.exp M * (R+G) + 1 +
        Real.exp M * ((Lg : ℝ) * Real.exp M * (F+M+1)))) * ‖θ₁-θ₀‖ +
      (Real.exp M * (Lr : ℝ)) * (∑ a, |samplePropensity data n w a - p₀ a|) +
      Real.exp M * (∑ a, |armMeanNoise data gStar φ θ₀ m₀ n w a|) := by
  let Lθ := Real.exp M * (R+G) + 1 + Real.exp M * ((Lg : ℝ) * Real.exp M * (F+M+1))
  let r (a : A) := Real.exp M * (Lr : ℝ) * |samplePropensity data n w a - p₀ a|
  let z (a : A) := Real.exp M * |armMeanNoise data gStar φ θ₀ m₀ n w a|
  refine (finite_euclidean_norm_le_sum_abs _).trans ?_
  calc
    _ ≤ ∑ a, (Lθ * ‖θ₁ - θ₀‖ + r a + z a) := by
      apply Finset.sum_le_sum
      intro a _
      have hη : |B (samplePropensity data n w a) - B (p₀ a)| ≤
          (Lr : ℝ) * |samplePropensity data n w a-p₀ a| := by
        simpa only [Real.dist_eq] using hRadius.dist_le_mul _ (hRange a).1 _ (hRange a).2
      have h := marginal_endpoint_scalar_bound hM hR hG Lr.coe_nonneg hBound₁ hBound₀
        a _ _ (rawMarginalMean data gStar φ θ₁ a n w) (m₀ a)
        _ _ (hPop a).1 (hPop a).2 hη
      change |rawMarginalEndpoint data gStar φ B θ₁ a n w -
        populationMarginalEndpoint B θ₀ p₀ m₀ a| ≤ _
      have hm := actual_armMean_error_bound data gStar φ hConj hM hF
        hBound₁ hBound₀ a n w m₀ (hcount a) (fun i hi => hData i (Finset.mem_filter.mp hi).1)
      calc
        _ ≤ (Real.exp M * (R+G) + 1) * ‖θ₁-θ₀‖ + r a +
            Real.exp M * |rawMarginalMean data gStar φ θ₁ a n w - m₀ a| := h
        _ ≤ (Real.exp M * (R+G) + 1) * ‖θ₁-θ₀‖ + r a +
            Real.exp M * (((Lg : ℝ) * Real.exp M * (F+M+1)) * ‖θ₁-θ₀‖ +
              |armMeanNoise data gStar φ θ₀ m₀ n w a|) :=
          add_le_add_right (mul_le_mul_of_nonneg_left hm (Real.exp_nonneg _)) _
        _ = _ := by dsimp [Lθ, z]; ring
    _ = _ := by
      simp only [Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
      dsimp [r, z, Lθ]
      rw [Finset.mul_sum, Finset.mul_sum]
      ring

#print axioms actual_Def9_eq_raw_endpoint
#print axioms actual_armMean_error_bound
#print axioms actual_marginal_endpoint_vector_bound

end
end ITBoundArxivV3Terms.RatesV3

namespace ITBoundArxivV3Terms.RatesV3
open MeasureTheory ProbabilityTheory Filter
open scoped ENNReal NNReal

noncomputable section

variable {Ω A Y : Type*} [MeasurableSpace Ω] [Fintype A] [DecidableEq A]
  [MeasurableSpace A] [MeasurableSingletonClass A] [MeasurableSpace Y]
  {P : Measure Ω} [IsProbabilityMeasure P]

def margObs (b : A × Y) : EstimatorV3.Observation A PUnit.{1} Y := ⟨b.1, PUnit.unit, b.2⟩

def margData (V : ℕ → Ω → A × Y) (i : ℕ) (w : Ω) :
    EstimatorV3.Observation A PUnit.{1} Y := margObs (V i w)

theorem measurable_ereal_conjugate (f : ℝ → ℝ) :
    Measurable (ConvexDualV3.conjugate f) := by
  have h : LowerSemicontinuous (ConvexDualV3.conjugate f) := by
    change LowerSemicontinuous (fun t => ⨆ s : ConvexDualV3.PosReal,
      ((s.val * t : ℝ) : EReal) - (ConvexDualV3.perspective f s.val : EReal))
    simp_rw [← EReal.coe_sub]
    exact lowerSemicontinuous_iSup (fun s => (continuous_coe_real_ereal.comp
      ((continuous_const.mul continuous_id).sub continuous_const)).lowerSemicontinuous)
  exact h.measurable

omit [DecidableEq A] in
theorem marginalZ_measurable (gStar : ℝ → EReal) (hg : Measurable gStar)
    (φ : Y → ℝ) (hφ : Measurable φ) (θ : MarginalParams A) :
    Measurable (fun b : A × Y => marginalZ gStar φ θ (margObs b)) := by
  have hh : Measurable (fun a : A => θ.ofLp (a, false)) := measurable_of_finite _
  have hu : Measurable (fun a : A => θ.ofLp (a, true)) := measurable_of_finite _
  have ht := ((hφ.comp measurable_snd).sub (hu.comp measurable_fst)).div
    (Real.measurable_exp.comp (hh.comp measurable_fst))
  exact (hg.comp ht).ereal_toReal

theorem compact_conjugate_abs_bound {gStar : ℝ → EReal} {I : Set ℝ} {L : ℝ≥0}
    (hI : IsCompact I) (hLip : LipschitzOnWith L (fun t => (gStar t).toReal) I) :
    ∃ G : ℝ, 0 ≤ G ∧ ∀ t ∈ I, |(gStar t).toReal| ≤ G := by
  obtain ⟨C, hC⟩ := (hI.image_of_continuousOn hLip.continuousOn.abs).bddAbove
  exact ⟨max 0 C, le_max_left _ _, fun t ht => (hC ⟨t, ht, rfl⟩).trans (le_max_right _ _)⟩

omit [Fintype A] [DecidableEq A] [MeasurableSpace A] [MeasurableSingletonClass A] in
theorem bounded_armPopulationMean (T : Ω → A) (Z : Ω → ℝ) (a : A)
    (hZ : Integrable Z P) {G : ℝ} (hBounds : ∀ᵐ w ∂P, |Z w| ≤ G)
    (hp : 0 < P.real {w | T w = a}) :
    |armPopulationMean P T Z a| ≤ G := by
  let S : Set Ω := {w | T w = a}
  have hz' := hZ.abs.mono_measure (Measure.restrict_le_self : P.restrict S ≤ P)
  have hB' : ∀ᵐ w ∂ P.restrict S, |Z w| ≤ G :=
    ae_mono Measure.restrict_le_self hBounds
  have hInt := (abs_integral_le_integral_abs (μ := P.restrict S) (f := Z)).trans
    (integral_mono_ae hz' (integrable_const G) hB')
  rw [integral_const, smul_eq_mul] at hInt
  have hReal : (P.restrict S).real Set.univ = P.real S := by simp [measureReal_def]
  rw [hReal] at hInt
  rw [armPopulationMean, abs_div, abs_of_pos hp]
  apply (div_le_iff₀ hp).2
  exact hInt.trans_eq (mul_comm _ _)

def truePropensity (P : Measure Ω) (V : ℕ → Ω → A × Y) (a : A) : ℝ :=
  P.real {w | (V 0 w).1 = a}

def trueArmMean (P : Measure Ω) (V : ℕ → Ω → A × Y) (gStar : ℝ → EReal)
    (φ : Y → ℝ) (θ₀ : MarginalParams A) (a : A) : ℝ :=
  armPopulationMean P (fun w => (V 0 w).1) (fun w => marginalZ gStar φ θ₀ (margObs (V 0 w))) a

def propErrorL1 (P : Measure Ω) (V : ℕ → Ω → A × Y) (n : ℕ) (w : Ω) : ℝ :=
  ∑ a, |samplePropensity (margData V) n w a - truePropensity P V a|

def meanNoiseL1 (P : Measure Ω) (V : ℕ → Ω → A × Y) (gStar : ℝ → EReal) (φ : Y → ℝ)
    (θ₀ : MarginalParams A) (n : ℕ) (w : Ω) : ℝ :=
  ∑ a, |armMeanNoise (margData V) gStar φ θ₀ (trueArmMean P V gStar φ θ₀) n w a|

theorem iid_marginal_input_rates (V : ℕ → Ω → A × Y)
    (hMeas : ∀ i, Measurable (V i)) (hInd : iIndepFun V P)
    (hIdent : ∀ i, IdentDistrib (V i) (V 0) P P)
    (gStar : ℝ → EReal) (φ : Y → ℝ) (hg : Measurable gStar) (hφ : Measurable φ)
    {I : Set ℝ} {Lg : ℝ≥0} (hI : IsCompact I) (hLip : LipschitzOnWith Lg (fun t => (gStar t).toReal) I)
    (θ₀ : MarginalParams A)
    (hDom : ∀ᵐ w ∂P, marginalArg φ θ₀ (margObs (V 0 w)) ∈ I)
    (hPos : ∀ a, 0 < truePropensity P V a) :
    Op P (propErrorL1 P V) inverseSquareRoot ∧
      Op P (meanNoiseL1 P V gStar φ θ₀) inverseSquareRoot ∧
      ∃ G : ℝ, 0 ≤ G ∧ ∀ a, |trueArmMean P V gStar φ θ₀ a| ≤ G := by
  let T (i : ℕ) (w : Ω) := (V i w).1
  let Z (i : ℕ) (w : Ω) := marginalZ gStar φ θ₀ (margObs (V i w))
  let Φ (b : A × Y) : A × ℝ := (b.1, marginalZ gStar φ θ₀ (margObs b))
  have hΦ : Measurable Φ := measurable_fst.prodMk (marginalZ_measurable _ hg _ hφ θ₀)
  have hProb (i : ℕ) (a : A) : P.real {w | T i w = a} = truePropensity P V a := by
    have h := ((hIdent i).comp measurable_fst).measure_mem_eq (measurableSet_singleton a)
    exact congrArg ENNReal.toReal h
  obtain ⟨G,hG,hB⟩ := compact_conjugate_abs_bound hI hLip
  have hZB : ∀ᵐ w ∂ P, |Z 0 w| ≤ G := by
    filter_upwards [hDom] with w hw
    exact hB _ hw
  have hZ : MemLp (Z 0) 2 P := MemLp.of_bound
    (hΦ.comp (hMeas 0)).snd.aestronglyMeasurable G (by simpa [Real.norm_eq_abs] using hZB)
  refine ⟨?_, ?_, G, hG, ?_⟩
  · exact finite_sum_abs_Op _ inverseSquareRoot_nonneg (fun a =>
      iid_treatment_proportion_Op T a _ (fun i => (hMeas i).fst)
        (hInd.comp (fun _ => Prod.fst) (fun _ => measurable_fst)) (fun i => hProb i a))
  · exact finite_sum_abs_Op _ inverseSquareRoot_nonneg (fun a =>
      iid_signed_centeredArmMean_Op T Z a (fun i => hΦ.comp (hMeas i))
        (hInd.comp (fun _ => Φ) (fun _ => hΦ)) (fun i => (hIdent i).comp hΦ) hZ (hPos a))
  · intro a
    exact bounded_armPopulationMean (T 0) (Z 0) a (hZ.integrable (by norm_num)) hZB (hPos a)

#print axioms measurable_ereal_conjugate
#print axioms iid_marginal_input_rates

end
end ITBoundArxivV3Terms.RatesV3

namespace ITBoundArxivV3Terms.RatesV3
open MeasureTheory ProbabilityTheory Filter
open scoped ENNReal NNReal

noncomputable section

def marginalLoss {A Y : Type*} [Fintype A] (gStar : ℝ → EReal) (φ : Y → ℝ)
    (B : ℝ → ℝ) (θ : MarginalParams A) (q : A → ℝ) (v : EstimatorV3.Observation A PUnit.{1} Y) : ℝ :=
  EstimatorV3.lambda (marginalFit θ) v.treatment v.covariate *
    (B (q v.treatment) + marginalZ gStar φ θ v) + (marginalFit θ).u v.treatment v.covariate

def marginalPopulationRisk {Ω A Y : Type*} [MeasurableSpace Ω] [Fintype A]
    (P : Measure Ω) (V : ℕ → Ω → A × Y) (gStar : ℝ → EReal)
    (φ : Y → ℝ) (B : ℝ → ℝ) (q : A → ℝ) (θ : MarginalParams A) : ℝ :=
  ∫ w, marginalLoss gStar φ B θ q (margObs (V 0 w)) ∂ P

def marginalEmpiricalAvg {Ω A Y : Type*} [Fintype A] [DecidableEq A]
    (V : ℕ → Ω → A × Y) (gStar : ℝ → EReal) (φ : Y → ℝ) (B : ℝ → ℝ)
    (n : ℕ) (w : Ω) (θ : MarginalParams A) : ℝ :=
  (∑ i ∈ Finset.range n, marginalLoss gStar φ B θ
    (samplePropensity (margData V) n w) (margObs (V i w))) / (n : ℝ)

theorem marginalEmpiricalAvg_argmin_iff_sum {Ω A Y : Type*} [Fintype A] [DecidableEq A]
    (V : ℕ → Ω → A × Y) (gStar : ℝ → EReal) (φ : Y → ℝ) (B : ℝ → ℝ)
    {D : Set (MarginalParams A)} {θ : MarginalParams A} {n : ℕ} (hn : 0 < n) (w : Ω) :
    IsRiskMin D (marginalEmpiricalAvg V gStar φ B n w) θ ↔
      IsRiskMin D (fun t =>
        ∑ i ∈ Finset.range n, marginalLoss gStar φ B t
          (samplePropensity (margData V) n w) (margObs (V i w))) θ := by
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  unfold IsRiskMin marginalEmpiricalAvg
  constructor
  · intro h
    exact ⟨h.1, fun t ht => (div_le_div_iff_of_pos_right hn').mp (h.2 t ht)⟩
  · intro h
    exact ⟨h.1, fun t ht => (div_le_div_iff_of_pos_right hn').mpr (h.2 t ht)⟩

theorem eq60_marginal_def9_iid {Ω A Y : Type*} [MeasurableSpace Ω]
    [Fintype A] [MeasurableSpace A] [MeasurableSingletonClass A] [DecidableEq A] [MeasurableSpace Y]
    (P : Measure Ω) [IsProbabilityMeasure P] (V : ℕ → Ω → A × Y)
    (hMeas : ∀ i, Measurable (V i)) (hInd : iIndepFun V P)
    (hIdent : ∀ i, IdentDistrib (V i) (V 0) P P)
    (gStar : ℝ → EReal) (hgStar : Measurable gStar)
    (φ : Y → ℝ) (hφ : Measurable φ) (B : ℝ → ℝ)
    {D near : Set (MarginalParams A)} {θ₀ : MarginalParams A} (fit : ℕ → Ω → MarginalParams A)
    {I : Set ℝ} (hI : IsCompact I) {Lg Lr : ℝ≥0}
    (hConj : LipschitzOnWith Lg (fun t => (gStar t).toReal) I)
    {c M F Rmax : ℝ} (hc : 0 < c) (hM : 0 ≤ M) (hF : 0 ≤ F) (hRmax : 0 ≤ Rmax)
    (hTrue : ∀ a, truePropensity P V a ∈ Set.Icc c (1-c))
    (hBLip : LipschitzOnWith Lr B (Set.Icc (c/2) (1-c/2)))
    (hBmax : ∀ a, |B (truePropensity P V a)| ≤ Rmax)
    (hPar : ∀ θ ∈ D, BoundedMarginalFit M θ)
    (hSample : ∀ i, ∀ᵐ w ∂P, |φ (V i w).2| ≤ F ∧
      ∀ θ ∈ D, marginalArg φ θ (margObs (V i w)) ∈ I)
    (hOpt₀ : IsRiskMin D (marginalPopulationRisk P V gStar φ B (truePropensity P V)) θ₀)
    (hOpt : HighProbability P (fun n => {w |
      IsRiskMin D (marginalEmpiricalAvg V gStar φ B n w) (fit n w)}))
    (hDev : UniformDeviation P D (marginalEmpiricalAvg V gStar φ B)
      (fun n w => marginalPopulationRisk P V gStar φ B (samplePropensity (margData V) n w))
      inverseSquareRoot)
    {gap κ₁ κ₂ : ℝ} (hNear : near ⊆ D) (h₀Near : θ₀ ∈ near)
    (hSep : RiskSeparation D near (marginalPopulationRisk P V gStar φ B (truePropensity P V)) θ₀ gap)
    (hHess : HessianRegularity near (marginalPopulationRisk P V gStar φ B (truePropensity P V)) κ₁ κ₂) :
    MarginalSquaredErrorRates P (fun n w => ‖fit n w - θ₀‖ ^ 2)
      (fun n w => ‖(WithLp.toLp 2 (fun a =>
        rawMarginalEndpoint (margData V) gStar φ B (fit n w) a n w -
        populationMarginalEndpoint B θ₀ (truePropensity P V)
          (trueArmMean P V gStar φ θ₀) a) : EuclideanSpace ℝ A)‖ ^ 2) := by
  let p := truePropensity P V
  let m := trueArmMean P V gStar φ θ₀
  let q := samplePropensity (margData V)
  let J := Set.Icc (c/2) (1-c/2)
  have hp (a : A) : 0 < p a := hc.trans_le (hTrue a).1
  have hpJ (a : A) : p a ∈ J := ⟨by linarith [(hTrue a).1], by linarith [(hTrue a).2]⟩
  have hDom (θ : MarginalParams A) (hθ : θ ∈ D) :
      ∀ᵐ w ∂P, marginalArg φ θ (margObs (V 0 w)) ∈ I :=
    (hSample 0).mono fun _ h => h.2 θ hθ
  obtain ⟨hProp, hNoise, G, hG, hmB⟩ :=
    iid_marginal_input_rates V hMeas hInd hIdent gStar φ hgStar hφ hI hConj θ₀ (hDom θ₀ hOpt₀.1) hp
  obtain ⟨K, hK, hCompactBound⟩ := compact_conjugate_abs_bound hI hConj
  have hExpInt (θ : MarginalParams A) (hθ : θ ∈ D) :
      Integrable (fun w => EstimatorV3.lambda (marginalFit θ) (V 0 w).1 PUnit.unit *
        marginalZ gStar φ θ (margObs (V 0 w)) + (marginalFit θ).u (V 0 w).1 PUnit.unit) P := by
    have hLam : Measurable (fun a : A => EstimatorV3.lambda (marginalFit θ) a PUnit.unit) :=
      measurable_of_finite _
    have hu : Measurable (fun a : A => (marginalFit θ).u a PUnit.unit) := measurable_of_finite _
    have hz := (marginalZ_measurable gStar hgStar φ hφ θ).comp (hMeas 0)
    have hMeas' := ((hLam.comp (hMeas 0).fst).mul hz).add (hu.comp (hMeas 0).fst)
    have hB : ∀ᵐ w ∂P,
        ‖EstimatorV3.lambda (marginalFit θ) (V 0 w).1 PUnit.unit *
          marginalZ gStar φ θ (margObs (V 0 w)) + (marginalFit θ).u (V 0 w).1 PUnit.unit‖ ≤
          Real.exp M * K + M := by
      filter_upwards [hDom θ hθ] with w hw
      let a := (V 0 w).1
      have huM := (hPar θ hθ a).2
      have hhM := (hPar θ hθ a).1
      have hzM := hCompactBound _ hw
      have hLamB : |EstimatorV3.lambda (marginalFit θ) a PUnit.unit| ≤ Real.exp M := by
        unfold EstimatorV3.lambda
        rw [abs_of_nonneg (Real.exp_nonneg _)]
        exact Real.exp_monotone ((le_abs_self _).trans hhM)
      rw [Real.norm_eq_abs]
      refine (abs_add_le _ _).trans ?_
      rw [abs_mul]
      exact add_le_add (mul_le_mul hLamB hzM (abs_nonneg _) (Real.exp_nonneg _)) huM
    exact (MemLp.of_bound (p := 2) hMeas'.aestronglyMeasurable _ hB).integrable (by norm_num)
  let Efit (n : ℕ) := {w | IsRiskMin D (marginalEmpiricalAvg V gStar φ B n w) (fit n w)}
  let Edata (n : ℕ) := {w | ∀ i ∈ Finset.range n, |φ (V i w).2| ≤ F ∧
      ∀ θ ∈ D, marginalArg φ θ (margObs (V i w)) ∈ I}
  let Esmall (n : ℕ) := {w | |propErrorL1 P V n w| < c / 2}
  have hDataHP : HighProbability P Edata := by
    intro ε hε
    refine ⟨0, fun n _ => ?_⟩
    have hall := ae_all_iff.2 hSample
    have hn : ∀ᵐ w ∂P, w ∈ Edata n := hall.mono fun w hw i _ => hw i
    rw [show (Edata n)ᶜ = {w | ¬ w ∈ Edata n} from rfl, ae_iff.mp hn]
    positivity
  have hSmallHP : HighProbability P Esmall :=
    Op_eventually_small hProp inverseSquareRoot_tendsto (by positivity)
  let E (n : ℕ) := Efit n ∩ (Edata n ∩ Esmall n)
  have hE : HighProbability P E := hp_inter hOpt (hp_inter hDataHP hSmallHP)
  have hQJ : ∀ n w, w ∈ E n → ∀ a, q n w a ∈ J := by
    intro n w hw a
    obtain ⟨_, _, hsmall⟩ := hw
    have hprop0 : 0 ≤ propErrorL1 P V n w := Finset.sum_nonneg (fun _ _ => abs_nonneg _)
    change |propErrorL1 P V n w| < c/2 at hsmall
    rw [abs_of_nonneg hprop0] at hsmall
    have hOne : |q n w a-p a| ≤ propErrorL1 P V n w :=
      Finset.single_le_sum (f := fun b => |q n w b-p b|) (fun _ _ => abs_nonneg _)
        (Finset.mem_univ a)
    obtain ⟨hLo,hHi⟩ := abs_lt.mp (hOne.trans_lt hsmall)
    exact ⟨by linarith [(hTrue a).1], by linarith [(hTrue a).2]⟩
  have hcount : ∀ n w, w ∈ E n → ∀ a,
      0 < (armIndicesInRange (sampleTreatment (margData V)) a n w).card := by
    intro n w hw a
    have hq : 0 < q n w a := (show 0 < c/2 by positivity).trans_le (hQJ n w hw a).1
    change 0 < sampleProportion (treatmentIndicator (sampleTreatment (margData V)) a) n w at hq
    rw [armProportion_eq_count] at hq
    by_contra! hh
    have h0 : (armIndicesInRange (sampleTreatment (margData V)) a n w).card = 0 :=
      Nat.eq_zero_of_le_zero hh
    simp [h0] at hq
  let C := Real.exp M * (Lr : ℝ)
  let Lθ := (Fintype.card A : ℝ) * (Real.exp M * (Rmax+G) + 1 +
    Real.exp M * ((Lg : ℝ) * Real.exp M * (F+M+1)))
  let L := Lθ + C + Real.exp M + 1
  have hLθ : 0 ≤ Lθ := by dsimp [Lθ]; positivity
  have hC : 0 ≤ C := by dsimp [C]; positivity
  have hL : 0 < L := by dsimp [L]; positivity
  have hGrowth := localQuadraticGrowth_of_hessian_and_minimizer hHess h₀Near hNear hOpt₀
  refine thm4_of_marginal_inputs hOpt₀.1 hE (fun _ _ hw => hw.1) hDev hSep hGrowth hC hL
    ?_ hProp hNoise ?_
  · intro n w hw θ hθ
    let base := fun s => EstimatorV3.lambda (marginalFit θ) (V 0 s).1 PUnit.unit *
      marginalZ gStar φ θ (margObs (V 0 s)) + (marginalFit θ).u (V 0 s).1 PUnit.unit
    have hr (r : A → ℝ) : marginalPopulationRisk P V gStar φ B r θ =
        marginalRiskWithRadius P (fun s => (V 0 s).1) base
          (fun a => Real.exp ((marginalFit θ).h a PUnit.unit)) B r := by
      unfold marginalPopulationRisk marginalRiskWithRadius
      apply integral_congr_ae
      filter_upwards [] with s
      dsimp [base, marginalLoss, EstimatorV3.lambda, margObs]
      ring
    rw [hr, hr]
    have hd := marginal_risk_exp_propensity_drift (fun s => (V 0 s).1) (hMeas 0).fst
      base (hExpInt θ hθ) (fun a => (marginalFit θ).h a PUnit.unit) B (q n w) p
      (fun a => (le_abs_self _).trans (hPar θ hθ a).1) (hQJ n w hw) hpJ hBLip
    exact hd.trans (mul_le_mul_of_nonneg_left (le_abs_self _) hC)
  · intro n w hw
    have ht := actual_marginal_endpoint_vector_bound (margData V) gStar φ B hConj hBLip
      hM hF hRmax hG (hPar _ hw.1.1) (hPar _ hOpt₀.1) n w p m (hcount n w hw)
      (fun i hi => let hh := hw.2.1 i hi; ⟨hh.1, hh.2 _ hw.1.1, hh.2 _ hOpt₀.1⟩)
      (fun a => ⟨hQJ _ _ hw _, hpJ _⟩) (fun a => ⟨hBmax _, hmB _⟩)
    have hd := mul_le_mul_of_nonneg_right (show Lθ ≤ L by dsimp [L]; linarith [Real.exp_pos M])
      (norm_nonneg (fit n w - θ₀))
    have he := mul_le_mul_of_nonneg_right (show C ≤ L by dsimp [L]; linarith [Real.exp_pos M])
      (abs_nonneg (propErrorL1 P V n w))
    have hm := mul_le_mul_of_nonneg_right
      (show Real.exp M ≤ L by dsimp [L]; linarith)
      (abs_nonneg (meanNoiseL1 P V gStar φ θ₀ n w))
    refine ht.trans ?_
    change Lθ * ‖fit n w - θ₀‖ + C * propErrorL1 P V n w +
      Real.exp M * meanNoiseL1 P V gStar φ θ₀ n w ≤ _
    rw [mul_add, mul_add]
    have he' := mul_le_mul_of_nonneg_left (le_abs_self (propErrorL1 P V n w)) hC
    have hm' := mul_le_mul_of_nonneg_left (le_abs_self (meanNoiseL1 P V gStar φ θ₀ n w))
      (Real.exp_nonneg M)
    linarith only [hd, he, he', hm, hm']

#print axioms marginalEmpiricalAvg_argmin_iff_sum
#print axioms eq60_marginal_def9_iid

end
end ITBoundArxivV3Terms.RatesV3

namespace ITBoundArxivV3Terms.RatesV3
open MeasureTheory

noncomputable section

theorem actual_Def9_defined_on_sample_domain {Ω A Y : Type*} [Fintype A] [DecidableEq A]
    (data : ℕ → Ω → EstimatorV3.Observation A PUnit.{1} Y) (gStar : ℝ → EReal)
    (φ : Y → ℝ) (B : ℝ → ℝ) (θ : MarginalParams A) (a : A) (n : ℕ) (w : Ω)
    {I : Set ℝ} (hFin : ∀ t ∈ I, EstimatorV3.finiteValue (gStar t))
    (hDom : ∀ i ∈ Finset.range n, marginalArg φ θ (data i w) ∈ I)
    (hCount : 0 < (armIndicesInRange (sampleTreatment data) a n w).card) :
    ∃ (hn : 0 < n)
      (ha : 0 < (EstimatorV3.armIndices (fun i : Fin n => data i.val w) a).card)
      (hDef : ∀ i ∈ EstimatorV3.armIndices (fun i : Fin n => data i.val w) a,
        EstimatorV3.finiteValue
          (EstimatorV3.pseudoOutcome gStar φ (marginalFit θ) (data i.val w))),
      EstimatorV3.marginalEndpoint (fun i : Fin n => data i.val w) hn a ha gStar φ B
        (marginalFit θ) hDef = rawMarginalEndpoint data gStar φ B θ a n w := by
  have hn : 0 < n := by
    by_contra! h
    have h0 : n = 0 := Nat.eq_zero_of_le_zero h
    simp [h0, armIndicesInRange] at hCount
  have hq : 0 < samplePropensity data n w a := by
    change 0 < sampleProportion (treatmentIndicator (sampleTreatment data) a) n w
    rw [armProportion_eq_count]
    exact div_pos (by exact_mod_cast hCount) (by exact_mod_cast hn)
  have ha : 0 < (EstimatorV3.armIndices (fun i : Fin n => data i.val w) a).card := by
    have he := marginalPropensity_eq_sampleProportion data a n hn w
    change EstimatorV3.marginalPropensity (fun i : Fin n => data i.val w) hn a =
      samplePropensity data n w a at he
    rw [← he] at hq
    by_contra! h
    have h0 : (EstimatorV3.armIndices (fun i : Fin n => data i.val w) a).card = 0 :=
      Nat.eq_zero_of_le_zero h
    simp [EstimatorV3.marginalPropensity, h0] at hq
  have hDef : ∀ i ∈ EstimatorV3.armIndices (fun i : Fin n => data i.val w) a,
      EstimatorV3.finiteValue
        (EstimatorV3.pseudoOutcome gStar φ (marginalFit θ) (data i.val w)) := by
    intro i _
    exact hFin _ (hDom _ (Finset.mem_range.mpr i.isLt))
  exact ⟨hn, ha, hDef, actual_Def9_eq_raw_endpoint data gStar φ B θ a n w hn ha hDef⟩

#print axioms actual_Def9_defined_on_sample_domain

end
end ITBoundArxivV3Terms.RatesV3

open MeasureTheory ProbabilityTheory Filter Set ITBoundArxivV3Terms
open scoped ENNReal NNReal ProbabilityTheory

namespace ITBoundArxivV3Terms.V4EndpointRate
noncomputable section
set_option maxHeartbeats 420000

variable {D Y : Type*} [MeasurableSpace D] [MeasurableSpace Y]

private theorem ae_measurable_on_interval {T : Type*} [MeasurableSpace T] {P : Measure T}
    {v : T → ℝ} {g : ℝ → ℝ} {lo hi : ℝ} (hI : lo ≤ hi)
    (hg : ContinuousOn g (Icc lo hi)) (hv : AEMeasurable v P)
    (harg : ∀ᵐ x ∂P, v x ∈ Icc lo hi) : AEMeasurable (g ∘ v) P := by
  let clip (t : ℝ) := max lo (min hi t)
  have hclip : Continuous clip := by unfold clip; fun_prop
  have hclips (t : ℝ) : clip t ∈ Icc lo hi :=
    ⟨le_max_left _ _, max_le hI (min_le_left _ _)⟩
  apply ((hg.comp_continuous hclip hclips).measurable.comp_aemeasurable hv).congr
  filter_upwards [harg] with x hx
  simp [Function.comp_def, clip, min_eq_right hx.2, max_eq_right hx.1]

private theorem aemeasurable_fst_kernel (P : Measure D) [IsProbabilityMeasure P]
    (κ : Kernel D Y) [IsMarkovKernel κ] {f : D → ℝ} (h : AEMeasurable f P) :
    AEMeasurable (f ∘ Prod.fst) (P ⊗ₘ κ) := by
  refine (h.measurable_mk.comp measurable_fst).aemeasurable.congr ?_
  have h' : ∀ᵐ z ∂(P ⊗ₘ κ).map Prod.fst, h.mk f z = f z := by
    change ∀ᵐ z ∂(P ⊗ₘ κ).fst, h.mk f z = f z
    rw [Measure.fst_compProd]
    exact h.ae_eq_mk.symm
  exact ae_of_ae_map measurable_fst.aemeasurable h'

def reg2Argument (φ : Y → ℝ) (h u : D → ℝ) (zy : D × Y) : ℝ :=
  (φ zy.2 - u zy.1) / Real.exp (h zy.1)

def reg2ConjugateMean (κ : Kernel D Y) (g : ℝ → ℝ) (φ : Y → ℝ) (h u : D → ℝ) : D → ℝ :=
  fun z ↦ ∫ y, g (reg2Argument φ h u (z, y)) ∂κ z

private theorem reg2Argument_measurable (P : Measure D) [IsProbabilityMeasure P]
    (κ : Kernel D Y) [IsMarkovKernel κ] {φ : Y → ℝ} {h u : D → ℝ}
    (hφ : Measurable φ) (hh : AEMeasurable h P) (hu : AEMeasurable u P) :
    AEMeasurable (reg2Argument φ h u) (P ⊗ₘ κ) := by
  exact ((hφ.comp measurable_snd).aemeasurable.sub (aemeasurable_fst_kernel P κ hu)).div
    (Real.continuous_exp.measurable.comp_aemeasurable (aemeasurable_fst_kernel P κ hh))

private theorem reg2Conjugate_integrable (P : Measure D) [IsProbabilityMeasure P]
    (κ : Kernel D Y) [IsMarkovKernel κ] {v : D × Y → ℝ} {g : ℝ → ℝ} {lo hi : ℝ}
    (hI : lo ≤ hi) (hg : ContinuousOn g (Icc lo hi)) (hv : AEMeasurable v (P ⊗ₘ κ))
    (hi' : ∀ᵐ zy ∂(P ⊗ₘ κ), v zy ∈ Icc lo hi) : Integrable (g ∘ v) (P ⊗ₘ κ) := by
  obtain ⟨C, hC⟩ := isCompact_Icc.bddAbove_image hg.abs
  refine Integrable.of_bound (ae_measurable_on_interval hI hg hv hi').aestronglyMeasurable C ?_
  filter_upwards [hi'] with zy hzy
  rw [Real.norm_eq_abs]
  exact hC (mem_image_of_mem _ hzy)

section Endpoints
variable {A X Ω Θ : Type*} [Fintype A] [MeasurableSpace A] [MeasurableSingletonClass A]
  [MeasurableSpace X] [MeasurableSpace Ω] [NormedAddCommGroup Θ]
  (μ : Measure X) [IsProbabilityMeasure μ]
  (γ : Kernel X A) [IsMarkovKernel γ]
  (κ : Kernel (X × A) Y) [IsMarkovKernel κ]

omit [Fintype A] [MeasurableSingletonClass A] [IsProbabilityMeasure μ] [IsMarkovKernel γ]
  [IsMarkovKernel κ] in
def reg2EndpointData (B g : ℝ → ℝ) (φ : Y → ℝ)
    (h₀ u₀ hk uk : RiskV3.Nuisance A X) (q : RiskV3.Nuisance A X) (mk : X × A → ℝ) :
    EndpointData (X × A) where
  lK := Real.exp ∘ armEval hk
  l₀ := Real.exp ∘ armEval h₀
  ηK := B ∘ armEval q
  η₀ := B ∘ armEval (V4DriftAudit.trueScore γ)
  mK := mk
  mFit := reg2ConjugateMean κ g φ (armEval hk) (armEval uk)
  m₀ := reg2ConjugateMean κ g φ (armEval h₀) (armEval u₀)
  uK := armEval uk
  u₀ := armEval u₀

theorem eq55_identified_from_source_regularity
    (S : Measure Ω) (B g : ℝ → ℝ) (φ : Y → ℝ) (h u : Θ → RiskV3.Nuisance A X)
    (θ₀ : Θ) (fit : ℕ → Ω → Θ) (qHat : ℕ → Ω → RiskV3.Nuisance A X)
    (mHat : ℕ → Ω → (X × A → ℝ)) (target : X × A → ℝ)
    (E : ℕ → Set Ω) (r s : ℕ → ℝ) {c M L Lm lo hi : ℝ}
    (hc : 0 < c) (hc' : c ≤ 1 - c) (hL : 0 ≤ L) (_hLm : 0 ≤ Lm)
    (hr : ∀ n, 0 ≤ r n) (hs : ∀ n, 0 ≤ s n) (hE : RatesV3.HighProbability S E)
    (radius : RatesV3.RadiusRegularity c B) (hI : lo ≤ hi)
    (hG : ContinuousOn g (Icc lo hi)) (hφ : Measurable φ)
    (hp : V4DriftAudit.trueScore γ ∈ V4DriftAudit.ScoresInOverlap μ c)
    (hq : ∀ n ω, ω ∈ E n → qHat n ω ∈ V4DriftAudit.ScoresInOverlap μ c)
    (hqm : ∀ n ω, ω ∈ E n → ∀ a, AEMeasurable (qHat n ω a) μ)
    (h₀m : AEMeasurable (armEval (h θ₀)) (μ ⊗ₘ γ))
    (u₀m : AEMeasurable (armEval (u θ₀)) (μ ⊗ₘ γ))
    (hKm : ∀ n ω, ω ∈ E n → AEMeasurable (armEval (h (fit n ω))) (μ ⊗ₘ γ))
    (uKm : ∀ n ω, ω ∈ E n → AEMeasurable (armEval (u (fit n ω))) (μ ⊗ₘ γ))
    (h₀b : ∀ᵐ z ∂(μ ⊗ₘ γ), armEval (h θ₀) z ≤ M)
    (hKb : ∀ n ω, ω ∈ E n → ∀ᵐ z ∂(μ ⊗ₘ γ), armEval (h (fit n ω)) z ≤ M)
    (arg₀In : ∀ᵐ zy ∂((μ ⊗ₘ γ) ⊗ₘ κ),
      reg2Argument φ (armEval (h θ₀)) (armEval (u θ₀)) zy ∈ Icc lo hi)
    (argKIn : ∀ n ω, ω ∈ E n → ∀ᵐ zy ∂((μ ⊗ₘ γ) ⊗ₘ κ),
      reg2Argument φ (armEval (h (fit n ω))) (armEval (u (fit n ω))) zy ∈ Icc lo hi)
    (hLip : ∀ n ω, ω ∈ E n → ∀ᵐ z ∂(μ ⊗ₘ γ),
      |armEval (h (fit n ω)) z - armEval (h θ₀) z| +
        |armEval (u (fit n ω)) z - armEval (u θ₀) z| ≤ L * ‖fit n ω - θ₀‖)
    (mLip : ∀ n ω, ω ∈ E n →
      lpNorm (reg2ConjugateMean κ g φ (armEval (h (fit n ω))) (armEval (u (fit n ω))) -
        reg2ConjugateMean κ g φ (armEval (h θ₀)) (armEval (u θ₀))) 2 (μ ⊗ₘ γ) ≤
        Lm * ‖fit n ω - θ₀‖)
    (fitMem : ∀ n ω, ω ∈ E n →
      MemLp (mHat n ω - reg2ConjugateMean κ g φ (armEval (h (fit n ω)))
        (armEval (u (fit n ω)))) 2 (μ ⊗ₘ γ))
    (correct : ∀ᵐ z ∂(μ ⊗ₘ γ),
      (∫ y, RiskV3.dualLoss B g φ (h θ₀) (u θ₀) (V4DriftAudit.trueScore γ)
        ⟨z.2,z.1,y⟩ ∂κ z) = target z)
    (par : RatesV3.ConditionalParameterRate S (fun n ω ↦ ‖fit n ω - θ₀‖ ^ 2) r)
    (prop : RatesV3.Op S (fun n ω ↦ V4DriftAudit.scoreDistance μ γ (qHat n ω)) r)
    (reg : RatesV3.Op S (fun n ω ↦
      lpNorm (mHat n ω - reg2ConjugateMean κ g φ (armEval (h (fit n ω)))
        (armEval (u (fit n ω)))) 2 (μ ⊗ₘ γ)) s) :
    RatesV3.ConditionalEndpointRate S (fun n ω ↦ lpNorm (fun z ↦
      Real.exp (armEval (h (fit n ω)) z) *
        (B (armEval (qHat n ω) z) + mHat n ω z) + armEval (u (fit n ω)) z - target z)
      2 (μ ⊗ₘ γ) ^ 2) r s := by
  let Q := μ ⊗ₘ γ
  let d (n : ℕ) (ω : Ω) := ‖fit n ω - θ₀‖
  let arg₀ := reg2Argument φ (armEval (h θ₀)) (armEval (u θ₀))
  let argK (n : ℕ) (ω : Ω) :=
    reg2Argument φ (armEval (h (fit n ω))) (armEval (u (fit n ω)))
  let w (n : ℕ) (ω : Ω) :=
    reg2EndpointData γ κ B g φ (h θ₀) (u θ₀) (h (fit n ω)) (u (fit n ω))
      (qHat n ω) (mHat n ω)
  obtain ⟨M₁, _, hM₁, _, hB, _, hBound, _⟩ := V4DriftAudit.radius_regularity_data radius
  obtain ⟨⟨U, _, hU, hBC⟩, R', hR⟩ := radius
  let R := max R' 0
  let K := max (max (Real.exp M * L) (max L Lm)) M₁
  have hK : 0 ≤ K := hM₁.trans (le_max_right _ _)
  have hR₀ : 0 ≤ R := le_max_right _ _
  have harg₀m : AEMeasurable arg₀ (Q ⊗ₘ κ) := reg2Argument_measurable Q κ hφ h₀m u₀m
  have hargKm (n : ℕ) (ω : Ω) (hw : ω ∈ E n) : AEMeasurable (argK n ω) (Q ⊗ₘ κ) :=
    reg2Argument_measurable Q κ hφ (hKm n ω hw) (uKm n ω hw)
  have etaReg : ∀ᵐ z ∂Q, armEval (V4DriftAudit.trueScore γ) z ∈ Icc c (1-c) :=
    (ae_pullback_fst μ γ hp).mono fun z hz => hz z.2
  have hEtaMeas : AEStronglyMeasurable (B ∘ armEval (V4DriftAudit.trueScore γ)) Q :=
    (ae_measurable_on_interval hc' (hBC.continuousOn.mono hU)
      (aemeasurable_armEval μ γ (V4DriftAudit.trueScore γ)
        (fun a => V4DriftAudit.aemeasurable_trueScore μ γ a)) etaReg).aestronglyMeasurable
  have hEtaBound : ∀ᵐ z ∂Q, |B (armEval (V4DriftAudit.trueScore γ) z)| ≤ R := by
    filter_upwards [etaReg] with z hz
    have hb := hR _ hz
    exact ((show |B (armEval (V4DriftAudit.trueScore γ) z)| ≤ R' by
      linarith [abs_nonneg (deriv B (armEval (V4DriftAudit.trueScore γ) z)),
        abs_nonneg (deriv (deriv B) (armEval (V4DriftAudit.trueScore γ) z))])).trans
        (le_max_left _ _)
  obtain ⟨C, hC, hCreg⟩ := kernel_conjugateMean_of_compact Q κ hI hG
  obtain ⟨_, hm₀Bound⟩ := hCreg arg₀ harg₀m arg₀In
  have hOther (n : ℕ) (ω : Ω) (hw : ω ∈ E n) :
      EndpointOtherGood Q (w n ω) (Real.exp M) (R+C) K (d n ω) := by
    obtain ⟨_, _, v⟩ := endpointOtherGood_from_kernel_regularity Q κ (w n ω)
      arg₀ (argK n ω) (armEval (h (fit n ω))) (armEval (h θ₀)) g
      hL (norm_nonneg _) hR₀ hI hG (hKm n ω hw).aestronglyMeasurable h₀m.aestronglyMeasurable
      (uKm n ω hw).aestronglyMeasurable u₀m.aestronglyMeasurable hEtaMeas hEtaBound
      (hKb n ω hw) h₀b harg₀m arg₀In (hargKm n ω hw) (argKIn n ω hw)
      rfl rfl (fitMem n ω hw) rfl rfl (hLip n ω hw) (mLip n ω hw)
    have hKmul := mul_le_mul_of_nonneg_right
      (le_max_left (max (Real.exp M * L) (max L Lm)) M₁) (norm_nonneg (fit n ω - θ₀))
    refine ⟨v.lKm, v.l₀m, v.lK_bound, v.l₀_bound, v.base_meas, ?_,
      v.mFit_mem, v.m₀_mem, v.u_mem, v.lambda_L2.trans hKmul,
      v.regression_L2.trans hKmul, v.u_L2.trans hKmul⟩
    filter_upwards [hEtaBound, hm₀Bound] with z hz hmz
    exact (abs_add_le _ _).trans (add_le_add hz hmz)
  have rate := eq55_from_joint_nuisance_conditions S μ γ w qHat B E d r s hc hc'
    (Real.exp_nonneg M) (add_nonneg hR₀ hC) hK hr hs hE (fun _ _ _ => norm_nonneg _)
    hp hq hqm hB (fun t ht => (hBound t ht).trans (le_max_right _ _))
    (fun _ _ _ => rfl) hOther par prop reg
  have hZ : Integrable (g ∘ arg₀) (Q ⊗ₘ κ) :=
    reg2Conjugate_integrable Q κ hI hG harg₀m arg₀In
  have hT (n : ℕ) (ω : Ω) (_hw : ω ∈ E n) :
      (w n ω).endpointErr =ᵐ[Q] fun z ↦
        (w n ω).lK z * ((w n ω).ηK z + (w n ω).mK z) + (w n ω).uK z - target z := by
    refine endpoint_baseline_eq_target Q κ (w n ω) (g ∘ arg₀) target
      hZ.ae_of_compProd rfl ?_
    filter_upwards [correct] with z hz
    refine (integral_congr_ae (Eventually.of_forall (fun y => ?_))).trans hz
    dsimp only [w, reg2EndpointData, RiskV3.dualLoss, RiskV3.outcomeLoss,
      RiskV3.scale, armEval, arg₀, reg2Argument, Function.comp_apply]
    ring
  exact eq55_transfer_to_identified_target Q S w target E r s hE rate hT

end Endpoints
end
end ITBoundArxivV3Terms.V4EndpointRate

#print axioms ITBoundArxivV3Terms.V4EndpointRate.eq55_identified_from_source_regularity

open MeasureTheory ProbabilityTheory Filter Set ITBoundArxivV3Terms DivergenceV3
open scoped ENNReal NNReal ProbabilityTheory

noncomputable section
namespace ITBoundV4ClassicalDivergenceBounds

private theorem log_tilt_pointwise {r a : ℝ} (hr : 0 ≤ r) (ha : 0 < a) :
    r * Real.log a ≤ kl r - r + a := by
  rcases hr.eq_or_lt with he | h
  · subst r
    simpa [kl] using ha.le
  · have h' := Real.log_le_sub_one_of_pos (div_pos ha h)
    rw [Real.log_div ha.ne' h.ne'] at h'
    have hh := mul_le_mul_of_nonneg_left h' hr
    have hmul : r * (a / r - 1) = a - r := by field_simp
    rw [hmul] at hh
    unfold kl
    linarith only [mul_sub r (Real.log a) (Real.log r), hh]

variable {Y : Type*} [MeasurableSpace Y] (P Q : Measure Y)
  [IsProbabilityMeasure P] [IsProbabilityMeasure Q]

private theorem kl_variational_lower (hK : CanIntegrate P Q kl)
    {L : Y → ℝ} (hLm : Measurable L) {C : ℝ} (hL : ∀ y, |L y| ≤ C) :
    (∫ y, L y ∂P) - Real.log (∫ y, Real.exp (L y) ∂Q) ≤ fDivergence P Q kl hK := by
  let M := ∫ y, Real.exp (L y) ∂Q
  have hExp : Integrable (fun y => Real.exp (L y)) Q := by
    refine Integrable.of_bound (Real.continuous_exp.measurable.comp hLm).aestronglyMeasurable
      (Real.exp C) (ae_of_all _ fun y => ?_)
    rw [Real.norm_eq_abs, abs_of_nonneg (Real.exp_nonneg _)]
    exact Real.exp_le_exp.mpr ((le_abs_self _).trans (hL y))
  have hMP : 0 < M := by
    have hLe : Real.exp (-C) ≤ M := by
      calc
        Real.exp (-C) = ∫ _ : Y, Real.exp (-C) ∂Q := by simp
        _ ≤ _ := integral_mono_ae (integrable_const _) hExp (ae_of_all _ fun y =>
          Real.exp_le_exp.mpr ((abs_le.mp (hL y)).1))
    exact (Real.exp_pos _).trans_le hLe
  have hLP : Integrable L P :=
    Integrable.of_bound hLm.aestronglyMeasurable C (ae_of_all _ fun y => by
      simpa only [Real.norm_eq_abs] using hL y)
  let r := density P Q
  let a := fun y => Real.exp (L y) / M
  have hra : Integrable r Q := Measure.integrable_toReal_rnDeriv
  have ha : Integrable a Q := hExp.div_const _
  have haInt : ∫ y, a y ∂Q = 1 := by
    dsimp [a]
    rw [integral_div, div_self hMP.ne']
  have hLeft : Integrable (fun y => (L y - Real.log M) * r y) Q := by
    refine hra.bdd_mul (hLm.sub_const _).aestronglyMeasurable (c := C + |Real.log M|)
      (ae_of_all _ fun y => ?_)
    rw [Real.norm_eq_abs]
    exact (abs_sub (L y) (Real.log M)).trans (add_le_add (hL y) le_rfl)
  have hKQ : Integrable (fun y => kl (r y)) Q := hK.2
  have hh := integral_mono_ae hLeft ((hKQ.sub hra).add ha)
    (ae_of_all _ fun y => show (L y - Real.log M) * r y ≤ kl (r y) - r y + a y from by
      have hz := log_tilt_pointwise (r := r y) ENNReal.toReal_nonneg
        (show 0 < a y from div_pos (Real.exp_pos _) hMP)
      rw [show Real.log (a y) = L y - Real.log M from
        by simp [a, Real.log_div (Real.exp_ne_zero _) hMP.ne']] at hz
      simpa only [mul_comm] using hz)
  have hChange : (∫ y, (L y - Real.log M) * r y ∂Q) = ∫ y, L y - Real.log M ∂P := by
    simpa [r, density, mul_comm] using
      (integral_toReal_rnDeriv_mul hK.1 (f := fun y => L y - Real.log M))
  rw [hChange, integral_sub hLP (integrable_const _), integral_const] at hh
  change (∫ y, L y ∂P) - P.real univ • Real.log M ≤
    ∫ y, (kl (r y) - r y) + a y ∂Q at hh
  have hInt : Integrable (fun y => kl (r y) - r y) Q := hKQ.sub hra
  have hrOne : ∫ y, r y ∂Q = 1 := density_mean_one P Q hK.1
  rw [integral_add hInt ha, integral_sub hKQ hra, hrOne, haInt] at hh
  simpa [r, fDivergence, M, measureReal_def] using hh

theorem kl_ge_twice_event_gap_sq (hK : CanIntegrate P Q kl)
    {E : Set Y} (hE : MeasurableSet E) :
    2 * (P.real E - Q.real E) ^ 2 ≤ fDivergence P Q kl hK := by
  classical
  let F := E.indicator (fun _ : Y => (1 : ℝ))
  let q := Q.real E
  let d := P.real E - q
  let t := 4 * d
  let L := fun y => t * (F y - q)
  have hFm : Measurable F := measurable_const.indicator hE
  have hFB (y : Y) : F y ∈ Icc (0 : ℝ) 1 := by
    by_cases hy : y ∈ E <;> simp [F, hy]
  have hFI (R : Measure Y) : (∫ y, F y ∂R) = R.real E := by
    dsimp [F]
    rw [integral_indicator hE, setIntegral_const]
    simp [smul_eq_mul]
  have hL : ∀ y, |L y| ≤ |t| * (1 + |q|) := by
    intro y
    simp only [L, abs_mul]
    refine mul_le_mul_of_nonneg_left ((abs_sub (F y) q).trans ?_) (abs_nonneg _)
    rw [abs_of_nonneg (hFB y).1]
    exact add_le_add (hFB y).2 le_rfl
  have hLm : Measurable L := measurable_const.mul (hFm.sub_const _)
  have hKL := kl_variational_lower P Q hK hLm hL
  have hFIP : Integrable F P := Integrable.of_bound hFm.aestronglyMeasurable 1
    (ae_of_all _ fun y => by simpa only [Real.norm_eq_abs, abs_of_nonneg (hFB y).1] using (hFB y).2)
  have hLI : (∫ y, L y ∂P) = t * d := by
    dsimp [L, d]
    rw [integral_const_mul, integral_sub hFIP (integrable_const _), hFI P, integral_const]
    simp
  have hSG := hasSubgaussianMGF_of_mem_Icc hFm.aemeasurable (ae_of_all Q hFB)
  have hM : (∫ y, Real.exp (L y) ∂Q) ≤ Real.exp (t^2 / 8) := by
    have h := hSG.mgf_le t
    rw [show (∫ y, Real.exp (L y) ∂Q) = mgf (fun y => F y - ∫ y, F y ∂Q) Q t by
      rw [hFI Q]
      rfl]
    refine h.trans_eq ?_
    congr 1
    norm_num
    ring
  have hLog : Real.log (∫ y, Real.exp (L y) ∂Q) ≤ t^2 / 8 := by
    have hpos : 0 < (∫ y, Real.exp (L y) ∂Q) := by
      have hexp : Integrable (fun y => Real.exp (L y)) Q := by
        have H := hSG.integrable_exp_mul t
        rwa [hFI Q] at H
      have hh : Real.exp (-(|t| * (1 + |q|))) ≤ ∫ y, Real.exp (L y) ∂Q := by
        calc
          _ = ∫ _y : Y, Real.exp (-(|t| * (1 + |q|))) ∂Q := by simp
          _ ≤ _ := integral_mono_ae (integrable_const _) hexp
            (ae_of_all _ fun y => Real.exp_le_exp.mpr ((abs_le.mp (hL y)).1))
      exact (Real.exp_pos _).trans_le hh
    exact (Real.log_le_iff_le_exp hpos).mpr hM
  rw [hLI] at hKL
  calc
    2 * (P.real E - Q.real E)^2 = t * d - t^2 / 8 := by dsimp [t, d, q]; ring
    _ ≤ _ := (sub_le_sub_left hLog _).trans hKL

theorem pinsker_finite (hK : CanIntegrate P Q kl) (hTV : CanIntegrate P Q tv) :
    fDivergence P Q tv hTV ≤ Real.sqrt (fDivergence P Q kl hK / 2) := by
  have h := tv_isLUB_event_difference P Q hTV
  apply h.2
  intro z hz
  obtain ⟨E, hE, rfl⟩ := hz
  have he := kl_ge_twice_event_gap_sq P Q hK hE
  have hSq : |P.real E - Q.real E| ^ 2 ≤ fDivergence P Q kl hK / 2 := by
    rw [sq_abs]
    linarith
  exact (Real.le_sqrt (abs_nonneg _) (le_trans (sq_nonneg _) hSq)).mpr hSq

#print axioms kl_ge_twice_event_gap_sq
#print axioms pinsker_finite
/-- Cauchy–Schwarz step in the Bretagnolle–Huber inequality. -/
theorem tv_le_sqrt_one_sub_affinity_sq (hTV : CanIntegrate P Q tv) :
    fDivergence P Q tv hTV ≤
      Real.sqrt (1 - (∫ y, Real.sqrt (density P Q y) ∂Q)^2) := by
  let r := density P Q
  let s := fun y => Real.sqrt (r y)
  let u := fun y => |s y - 1|
  let v := fun y => s y + 1
  let B := ∫ y, s y ∂Q
  have hr : Integrable r Q := Measure.integrable_toReal_rnDeriv
  have hsM : Measurable s :=
    Real.continuous_sqrt.measurable.comp (Measure.measurable_rnDeriv P Q).ennreal_toReal
  have hs₂ (y : Y) : (s y)^2 = r y := Real.sq_sqrt ENNReal.toReal_nonneg
  have hsLp : MemLp s 2 Q := by
    apply (memLp_two_iff_integrable_sq hsM.aestronglyMeasurable).mpr
    exact hr.congr (ae_of_all Q fun y => (hs₂ y).symm)
  have hs : Integrable s Q := hsLp.integrable (by norm_num)
  have hrOne : ∫ y, r y ∂Q = 1 := density_mean_one P Q hTV.1
  have hSmul : Integrable (fun y => 2 * s y) Q := hs.const_mul 2
  have hu : MemLp u 2 Q := (hsLp.sub (memLp_const 1)).abs
  have hv : MemLp v 2 Q := hsLp.add (memLp_const 1)
  have hUSq : (∫ y, u y ^ 2 ∂Q) = 2 - 2 * B := by
    have hU (y : Y) : u y ^ 2 = r y - 2 * s y + 1 := by
      dsimp [u]
      rw [sq_abs]
      nlinarith only [hs₂ y]
    simp_rw [hU]
    have hi : Integrable (fun y => r y - 2 * s y) Q := hr.sub hSmul
    rw [integral_add hi (integrable_const _), integral_sub hr hSmul, integral_const_mul, hrOne,
      integral_const]
    simp [B, measureReal_def]; ring
  have hVSq : (∫ y, v y ^ 2 ∂Q) = 2 + 2 * B := by
    have hV (y : Y) : v y ^ 2 = r y + 2 * s y + 1 := by
      dsimp [v]
      nlinarith only [hs₂ y]
    simp_rw [hV]
    have hi : Integrable (fun y => r y + 2 * s y) Q := hr.add hSmul
    rw [integral_add hi (integrable_const _), integral_add hr hSmul, integral_const_mul, hrOne,
      integral_const]
    simp [B, measureReal_def]; ring
  have hU₀ : 0 ≤ 2 - 2 * B := by
    rw [← hUSq]
    exact integral_nonneg (fun _ => sq_nonneg _)
  have hUv (y : Y) : u y * v y = |r y - 1| := by
    dsimp [u, v]
    rw [← abs_of_nonneg (show 0 ≤ s y + 1 from by positivity), ← abs_mul]
    congr 1
    nlinarith only [hs₂ y]
  have hConj : (2 : ℝ).HolderConjugate 2 := by
    rw [Real.holderConjugate_iff]
    norm_num
  have hHolder := integral_mul_le_Lp_mul_Lq_of_nonneg hConj
    (ae_of_all Q fun y => show 0 ≤ u y from abs_nonneg _)
    (ae_of_all Q fun y => show 0 ≤ v y from add_nonneg (Real.sqrt_nonneg _) zero_le_one)
    (by simpa using hu) (by simpa using hv)
  have hP2 (x : ℝ) : x ^ (2 : ℝ) = x ^ (2 : ℕ) := by
    exact Real.rpow_natCast x 2
  simp_rw [hUv, hP2, ← Real.sqrt_eq_rpow, hUSq, hVSq] at hHolder
  rw [← Real.sqrt_mul hU₀, show (2 - 2 * B) * (2 + 2 * B) = 4 * (1 - B^2) by ring,
    Real.sqrt_mul (by norm_num : (0 : ℝ) ≤ 4), show Real.sqrt 4 = 2 by norm_num] at hHolder
  unfold fDivergence tv
  rw [integral_div]
  exact (div_le_div_of_nonneg_right hHolder (by norm_num : 0 ≤ (2 : ℝ))).trans_eq (by ring)

theorem bretagnolle_huber_from_affinity (hK : CanIntegrate P Q kl)
    (hTV : CanIntegrate P Q tv)
    (hAff : Real.exp (-(fDivergence P Q kl hK) / 2) ≤ ∫ y, Real.sqrt (density P Q y) ∂Q) :
    fDivergence P Q tv hTV ≤ Real.sqrt (1 - Real.exp (-(fDivergence P Q kl hK))) := by
  let a := Real.exp (-(fDivergence P Q kl hK) / 2)
  let b := ∫ y, Real.sqrt (density P Q y) ∂Q
  have hSq : a^2 ≤ b^2 := pow_le_pow_left₀ (Real.exp_nonneg _) hAff _
  have he : a^2 = Real.exp (-(fDivergence P Q kl hK)) := by
    dsimp [a]
    rw [pow_two, ← Real.exp_add]
    congr 1
    ring
  rw [he] at hSq
  exact (tv_le_sqrt_one_sub_affinity_sq P Q hTV).trans (Real.sqrt_le_sqrt (sub_le_sub_left hSq _))

theorem bretagnolle_huber_finite (hK : CanIntegrate P Q kl) (hTV : CanIntegrate P Q tv) :
    fDivergence P Q tv hTV ≤ Real.sqrt (1 - Real.exp (-(fDivergence P Q kl hK))) := by
  apply bretagnolle_huber_from_affinity P Q hK hTV
  obtain ⟨hPos, hLog⟩ :=
    ITBoundV4Bhattacharyya.affinity_jensen hK hK.1 Measure.AbsolutelyContinuous.rfl
  have he : ITBoundV4Bhattacharyya.affinity P Q Q = ∫ y, Real.sqrt (density P Q y) ∂Q := by
    unfold ITBoundV4Bhattacharyya.affinity
    apply integral_congr_ae
    filter_upwards [Q.rnDeriv_self] with y hy
    simp [density, hy]
  rw [← he]
  exact (Real.exp_le_exp.mpr hLog).trans_eq (Real.exp_log hPos)

theorem structural_tv_appendix_comparisons {e : ℝ≥0} (he : 0 < e)
    (hm : StructuralMixture e P Q) :
    ∃ hK : CanIntegrate P Q kl, ∃ hTV : CanIntegrate P Q tv,
      (fDivergence P Q tv hTV ≤ Real.sqrt (fDivergence P Q kl hK / 2) ∧
        Real.sqrt (fDivergence P Q kl hK / 2) ≤ Real.sqrt (-Real.log (e : ℝ) / 2)) ∧
      (fDivergence P Q tv hTV ≤ Real.sqrt (1 - Real.exp (-(fDivergence P Q kl hK))) ∧
        Real.sqrt (1 - Real.exp (-(fDivergence P Q kl hK))) ≤ Real.sqrt (1 - (e : ℝ))) := by
  let hK := ITBoundV4Conditional.convex_canIntegrate_of_structuralMixture kl_isGenerator he hm
  let hTV := ITBoundV4Conditional.convex_canIntegrate_of_structuralMixture
    ITBoundV4Corollaries.tv_isGenerator he hm
  have heR : 0 < (e : ℝ) := by exact_mod_cast he
  have hKCap := radius_bound kl kl_isGenerator he hm hK
  rw [ITBoundV4Corollaries.kl_radius_exact heR] at hKCap
  refine ⟨hK, hTV, ⟨pinsker_finite P Q hK hTV, ?_⟩, ⟨bretagnolle_huber_finite P Q hK hTV, ?_⟩⟩
  · exact Real.sqrt_le_sqrt (div_le_div_of_nonneg_right hKCap (by norm_num))
  · have hExp := Real.exp_le_exp.mpr (neg_le_neg hKCap)
    rw [neg_neg, Real.exp_log heR] at hExp
    exact Real.sqrt_le_sqrt (sub_le_sub_left hExp 1)

#print axioms bretagnolle_huber_finite
#print axioms structural_tv_appendix_comparisons

#print axioms tv_le_sqrt_one_sub_affinity_sq
#print axioms bretagnolle_huber_from_affinity
end ITBoundV4ClassicalDivergenceBounds
end

open MeasureTheory ITBoundArxivV3Terms
open scoped ENNReal BoundedContinuousFunction

noncomputable section
namespace ITBoundV4MetricSeparation

private theorem supremum_distances_eq_zero {F : Type*} (a b : F → ℝ) :
    (⨆ f : F, ENNReal.ofReal |a f - b f|) = 0 ↔ ∀ f, a f = b f := by
  constructor
  · intro h f
    have h₀ : ENNReal.ofReal |a f - b f| = 0 := by
      apply le_antisymm _ bot_le
      exact (le_iSup (fun g : F => ENNReal.ofReal |a g - b g|) f).trans_eq h
    exact sub_eq_zero.mp (abs_eq_zero.mp (le_antisymm (ENNReal.ofReal_eq_zero.mp h₀) (abs_nonneg _)))
  · intro h
    simp [h]

variable {Y : Type*} [MeasurableSpace Y] (P Q : Measure Y)
  [IsProbabilityMeasure P] [IsProbabilityMeasure Q]

theorem ipm_eq_zero_iff_of_separating (Φ : Set (Y → ℝ))
    (hΦ : ∀ g ∈ Φ, Measurable g ∧ Integrable g P ∧ Integrable g Q)
    (hSep : (∀ g ∈ Φ, (∫ y, g y ∂P) = ∫ y, g y ∂Q) → P = Q) :
    PolicyMetricsV3.ipm P Q Φ hΦ = 0 ↔ P = Q := by
  unfold PolicyMetricsV3.ipm
  rw [supremum_distances_eq_zero]
  constructor
  · intro h
    exact hSep (fun g hg => h ⟨g, hg⟩)
  · rintro rfl _
    rfl

theorem bounded_continuous_tests_separate [PseudoMetricSpace Y] [BorelSpace Y]
    (h : ∀ g : Y →ᵇ ℝ, (∫ y, g y ∂P) = ∫ y, g y ∂Q) :
    P = Q :=
  ext_of_forall_integral_eq_of_IsFiniteMeasure h

private theorem bounded_continuous_integrable [PseudoMetricSpace Y] [BorelSpace Y]
    (g : Y →ᵇ ℝ) : Integrable (fun y => g y) P :=
  Integrable.of_bound g.continuous.measurable.aestronglyMeasurable ‖g‖
    (ae_of_all _ g.norm_coe_le_norm)

def boundedContinuousTests (Y : Type*) [TopologicalSpace Y] : Set (Y → ℝ) :=
  Set.range (fun g : Y →ᵇ ℝ => (g : Y → ℝ))

theorem boundedContinuousTests_measurable_integrable [PseudoMetricSpace Y] [BorelSpace Y] :
    ∀ g ∈ boundedContinuousTests Y, Measurable g ∧ Integrable g P ∧ Integrable g Q := by
  rintro _ ⟨g, rfl⟩
  exact ⟨g.continuous.measurable, bounded_continuous_integrable P g,
    bounded_continuous_integrable Q g⟩

theorem ipm_boundedContinuous_eq_zero_iff [PseudoMetricSpace Y] [BorelSpace Y] :
    PolicyMetricsV3.ipm P Q (boundedContinuousTests Y)
      (boundedContinuousTests_measurable_integrable P Q) = 0 ↔ P = Q := by
  apply ipm_eq_zero_iff_of_separating
  intro h
  exact bounded_continuous_tests_separate P Q (fun g => h g ⟨g, rfl⟩)

theorem mmd_eq_zero_iff_of_characteristic {H : Type*}
    [NormedAddCommGroup H] [InnerProductSpace ℝ H] [CompleteSpace H] [RKHS ℝ H Y ℝ]
    (hBall : ∀ h : H, ‖h‖ ≤ 1 → Integrable (fun y : Y => RKHS.eval H y h) P ∧
      Integrable (fun y : Y => RKHS.eval H y h) Q)
    (hCharacteristic :
      (∀ h : H, (∫ y, RKHS.eval H y h ∂P) = ∫ y, RKHS.eval H y h ∂Q) → P = Q) :
    PolicyMetricsV3.mmd P Q hBall = 0 ↔ P = Q := by
  unfold PolicyMetricsV3.mmd
  rw [supremum_distances_eq_zero]
  constructor
  · intro hh
    apply hCharacteristic
    intro g
    let a : ℝ := (‖g‖ + 1)⁻¹
    have ha : 0 < a := inv_pos.mpr (by positivity)
    have hG : ‖a • g‖ ≤ 1 := by
      rw [norm_smul, Real.norm_eq_abs, abs_of_pos ha]
      change (‖g‖ + 1)⁻¹ * ‖g‖ ≤ 1
      rw [← div_eq_inv_mul]
      apply (div_le_iff₀ (show 0 < ‖g‖ + 1 by positivity)).mpr
      linarith
    have he := hh ⟨a • g, hG⟩
    simp only [map_smul, smul_eq_mul, integral_const_mul] at he
    exact mul_left_cancel₀ ha.ne' he
  · rintro rfl _
    rfl

#print axioms ipm_eq_zero_iff_of_separating
#print axioms bounded_continuous_tests_separate
#print axioms ipm_boundedContinuous_eq_zero_iff
#print axioms mmd_eq_zero_iff_of_characteristic
end ITBoundV4MetricSeparation
end

namespace ITBoundV4ClassicalDivergenceBounds

/-- The minimum of the three propensity-only TV radii in Appendix B. -/
theorem tv_radius_minimum {e : ℝ} (he : 0 < e) (he1 : e ≤ 1) :
    min (1 - e) (min (Real.sqrt (1 - e)) (Real.sqrt (-(1 / 2 : ℝ) * Real.log e))) =
      1 - e := by
  have ht : 0 ≤ 1 - e := sub_nonneg.mpr he1
  have hmul := mul_le_mul_of_nonneg_left (sub_le_self 1 he.le) ht
  have hsq : (1 - e) ^ 2 ≤ (Real.sqrt (1 - e)) ^ 2 := by
    rw [Real.sq_sqrt ht]
    simpa only [sq, mul_one] using hmul
  have hs := (sq_le_sq₀ ht (Real.sqrt_nonneg (1 - e))).mp hsq
  exact min_eq_left (le_min hs (ITBoundArxivV3Terms.ProofAudit.tv_radius_le_pinsker_radius he he1))

end ITBoundV4ClassicalDivergenceBounds
#print axioms ITBoundV4ClassicalDivergenceBounds.tv_radius_minimum


open MeasureTheory ProbabilityTheory Set Filter ITBoundArxivV3Terms
open scoped NNReal ENNReal ProbabilityTheory Topology BigOperators

noncomputable section
namespace ITBoundArxivV3Terms.V4DriftAudit

variable {A X Y : Type*} [Fintype A] [DecidableEq A]
  [MeasurableSpace A] [MeasurableSingletonClass A] [MeasurableSpace X] [MeasurableSpace Y]
  (μ : Measure X) [IsProbabilityMeasure μ] (γ : Kernel X A) [IsMarkovKernel γ]
  (κ : Kernel (X × A) Y) [IsMarkovKernel κ]

local notation "J" => ((μ ⊗ₘ γ) ⊗ₘ κ)
local notation "Z" => ((X × A) × Y)

private def armIndicator (a b : A) : ℝ := if a = b then 1 else 0

omit [Fintype A] [MeasurableSpace A] [MeasurableSingletonClass A] in
private theorem armIndicator_nonneg (a b : A) : 0 ≤ armIndicator a b := by
  unfold armIndicator
  split <;> norm_num

omit [Fintype A] [MeasurableSpace A] [MeasurableSingletonClass A] in
private theorem armIndicator_le_one (a b : A) : armIndicator a b ≤ 1 := by
  unfold armIndicator
  split <;> norm_num

omit [MeasurableSingletonClass A] [IsMarkovKernel γ] in
private theorem finite_arm_indicator_average (x : X) (a : A) :
    (∑ b, trueScore γ b x * armIndicator b a) = trueScore γ a x := by
  simp [armIndicator, mul_ite]

/-- The marked arm indicator has conditional mean equal to the true propensity. -/
theorem lemma1_conditioned_indicator (x : X) (a : A) :
    (∫ b, armIndicator b a - trueScore γ a x ∂(γ x)) = 0 := by
  rw [integral_fintype Integrable.of_finite]
  change (∑ b, trueScore γ b x * (armIndicator b a - trueScore γ a x)) = 0
  simp_rw [mul_sub]
  rw [Finset.sum_sub_distrib, finite_arm_indicator_average, ← Finset.sum_mul]
  rw [show (∑ b, trueScore γ b x) = 1 from V4RiskAudit.finite_arm_propensity_sums_to_one γ x]
  ring

/-- Appendix B D65. The derivative of U multiplied by the centered arm
indicator integrates to zero. -/
theorem lemma1_uDerivative_centering (H : RiskV3.Nuisance A X)
    (hH : Integrable (fun z : Z => ∑ a, H a z.1.1 *
      (armIndicator z.1.2 a - trueScore γ a z.1.1)) J) :
    (∫ z : Z, ∑ a, H a z.1.1 * (armIndicator z.1.2 a - trueScore γ a z.1.1) ∂J) =
      (∫ x, ∑ a, H a x * (∫ b, armIndicator b a - trueScore γ a x ∂(γ x)) ∂μ) ∧
    (∫ x, ∑ a, H a x * (∫ b, armIndicator b a - trueScore γ a x ∂(γ x)) ∂μ) = 0 := by
  constructor
  · rw [V4RiskAudit.finite_arm_kernel_tower μ γ κ _ hH]
    apply integral_congr_ae
    apply ae_of_all
    intro x
    have hκ (a : A) : (κ (x, a)).real univ = 1 := by simp [measureReal_def]
    simp only [integral_const, hκ, integral_fintype Integrable.of_finite,
      smul_eq_mul, trueScore]
    simp only [Finset.mul_sum]
    rw [Finset.sum_comm]
    apply Finset.sum_congr rfl
    intro a _
    exact Finset.sum_congr rfl (fun b _ => by ring)
  · simp [lemma1_conditioned_indicator]

omit [DecidableEq A] in
/-- Appendix B D66. The derivative of the residual part does not depend on
the sampled arm, so the marginal and joint expectations agree. -/
theorem lemma1_vDerivative_tower (H d : RiskV3.Nuisance A X)
    (hH : Integrable (fun z : Z => ∑ a, H a z.1.1 * (-d a z.1.1)) J) :
    (∫ z : Z, ∑ a, H a z.1.1 * (-d a z.1.1) ∂J) =
      -(∫ z : Z, ∑ a, H a z.1.1 * d a z.1.1 ∂J) ∧
    -(∫ z : Z, ∑ a, H a z.1.1 * d a z.1.1 ∂J) =
      -(∫ x, ∑ a, H a x * d a x ∂μ) := by
  have hsplit (x : X) : (∑ a, H a x * (-d a x)) = -(∑ a, H a x * d a x) := by
    simp [mul_neg, Finset.sum_neg_distrib]
  have hHi : Integrable (fun z : Z => ∑ a, H a z.1.1 * d a z.1.1) J := by
    apply hH.neg.congr
    exact ae_of_all _ (fun z => by simp only [Pi.neg_apply, hsplit, neg_neg])
  constructor
  · simp_rw [hsplit, integral_neg]
  · congr 1
    rw [V4RiskAudit.finite_arm_kernel_tower μ γ κ _ hHi]
    apply integral_congr_ae
    apply ae_of_all
    intro x
    have hκ (a : A) : (κ (x, a)).real univ = 1 := by simp [measureReal_def]
    simp only [integral_const, hκ, one_smul]
    rw [← Finset.sum_mul, V4RiskAudit.finite_arm_propensity_sums_to_one, one_mul]

omit [DecidableEq A] in
/-- The tower step for the selected-arm derivative in D67. -/
theorem lemma1_selectedDerivative_tower (H : RiskV3.Nuisance A X)
    (hH : Integrable (fun z : Z => H z.1.2 z.1.1) J) :
    (∫ z : Z, H z.1.2 z.1.1 ∂J) = ∫ x, ∑ a, trueScore γ a x * H a x ∂μ := by
  rw [V4RiskAudit.finite_arm_kernel_tower μ γ κ _ hH]
  simp [integral_const, trueScore]

#print axioms lemma1_conditioned_indicator
#print axioms lemma1_uDerivative_centering
#print axioms lemma1_vDerivative_tower
#print axioms lemma1_selectedDerivative_tower

omit [Fintype A] in
private theorem lemma1_weighted_arm_term_ae_meas
    (h q : RiskV3.Nuisance A X) (a : A) {G : ℝ → ℝ → ℝ} {l r : ℝ} (hlr : l ≤ r)
    (hG₀ : ContinuousOn (G 0) (Icc l r)) (hG₁ : ContinuousOn (G 1) (Icc l r))
    (hh : Measurable (h a)) (hq : Measurable (q a))
    (hpath : ∀ᵐ x ∂μ, q a x ∈ Icc l r) :
    AEStronglyMeasurable (fun z : Z =>
      RiskV3.scale h a z.1.1 * G (armIndicator z.1.2 a) (q a z.1.1)) J := by
  let Q (z : Z) : ℝ := overlapClip l r (q a z.1.1)
  have hx : Measurable (fun z : Z => z.1.1) := measurable_fst.comp measurable_fst
  have ha : Measurable (fun z : Z => z.1.2) := measurable_snd.comp measurable_fst
  have hGc₀ : Continuous (fun t => G 0 (overlapClip l r t)) :=
    hG₀.comp_continuous (by unfold overlapClip; fun_prop) (overlapClip_mem hlr)
  have hGc₁ : Continuous (fun t => G 1 (overlapClip l r t)) :=
    hG₁.comp_continuous (by unfold overlapClip; fun_prop) (overlapClip_mem hlr)
  have hm (i : ℝ) (hi : Continuous (fun t => G i (overlapClip l r t))) :
      Measurable (fun z : Z => G i (Q z)) := hi.measurable.comp (hq.comp hx)
  have hM : Measurable (fun z : Z => RiskV3.scale h a z.1.1 *
      (if z.1.2 = a then G 1 (Q z) else G 0 (Q z))) :=
    (Real.continuous_exp.measurable.comp (hh.comp hx)).mul
      (Measurable.ite ((measurableSet_singleton a).preimage ha) (hm 1 hGc₁) (hm 0 hGc₀))
  apply hM.aestronglyMeasurable.congr
  have hp : ∀ᵐ z : Z ∂J, q a z.1.1 ∈ Icc l r :=
    ae_of_ae_map hx.aemeasurable ((map_covariate_eq μ γ κ).symm ▸ hpath)
  filter_upwards [hp] with z hz
  by_cases h : z.1.2 = a <;> simp [h, Q, armIndicator, overlapClip_eq hz]

omit [Fintype A] [DecidableEq A] [MeasurableSpace A] [MeasurableSingletonClass A] [IsProbabilityMeasure μ] in
private theorem lemma1_path_uniform (p d : RiskV3.Nuisance A X) {l r ε : ℝ}
    (hε : 0 < ε) (hPath : ∀ t : ℝ, |t| < ε →
      ∀ᵐ x ∂μ, ∀ a, RiskV3.perturb p d t a x ∈ Icc l r) :
    ∀ᵐ x ∂μ, ∀ t ∈ Ioo (-(ε / 2)) (ε / 2),
      ∀ a, RiskV3.perturb p d t a x ∈ Icc l r := by
  have hhalf : |ε / 2| < ε := by rw [abs_of_pos (half_pos hε)]; linarith
  have hn : |-(ε / 2)| < ε := by simpa only [abs_neg] using hhalf
  filter_upwards [hPath (-(ε / 2)) hn, hPath (ε / 2) hhalf] with x hx₀ hx₁
  intro t ht a
  change -(ε / 2) < t ∧ t < ε / 2 at ht
  have h₀ := hx₀ a
  have h₁ := hx₁ a
  change l ≤ p a x + (-(ε / 2)) * d a x ∧ p a x + (-(ε / 2)) * d a x ≤ r at h₀
  rw [neg_mul] at h₀
  change l ≤ p a x + (ε / 2) * d a x ∧ p a x + (ε / 2) * d a x ≤ r at h₁
  change l ≤ p a x + t * d a x ∧ p a x + t * d a x ≤ r
  by_cases hd : 0 ≤ d a x
  · have hb := mul_le_mul_of_nonneg_right ht.1.le hd
    have hb' := mul_le_mul_of_nonneg_right ht.2.le hd
    rw [neg_mul] at hb
    exact ⟨by linarith [h₀.1], by linarith [h₁.2]⟩
  · have hd' := le_of_not_ge hd
    have hb := mul_le_mul_of_nonpos_right ht.1.le hd'
    have hb' := mul_le_mul_of_nonpos_right ht.2.le hd'
    rw [neg_mul] at hb
    exact ⟨by linarith [h₁.1], by linarith [h₀.2]⟩

private theorem lemma1_integral_arm_sum_hasDerivAt
    (h d : RiskV3.Nuisance A X) (G G' : ℝ → ℝ → ℝ)
    {l r ε D : ℝ} (hlr : l ≤ r) (hε : 0 < ε)
    (hder : ∀ i z, z ∈ Icc l r → HasDerivAt (G i) (G' i z) z)
    (hG' : ∀ i, ContinuousOn (G' i) (Icc l r))
    (hm : ∀ a, Measurable (h a)) (hdm : ∀ a, Measurable (d a))
    (hd : ∀ᵐ x ∂μ, ∀ a, |d a x| ≤ D)
    (hW : Integrable (fun x => ∑ a, RiskV3.scale h a x) μ)
    (hPath : ∀ t : ℝ, |t| < ε →
      ∀ᵐ x ∂μ, ∀ a, RiskV3.perturb (trueScore γ) d t a x ∈ Icc l r)
    (hF₀ : Integrable (fun z : Z => ∑ a, RiskV3.scale h a z.1.1 *
      G (armIndicator z.1.2 a) (trueScore γ a z.1.1)) J) :
    Integrable (fun z : Z => ∑ a, RiskV3.scale h a z.1.1 *
      G' (armIndicator z.1.2 a) (trueScore γ a z.1.1) * d a z.1.1) J ∧
    HasDerivAt (fun t => ∫ z : Z, ∑ a, RiskV3.scale h a z.1.1 *
      G (armIndicator z.1.2 a) (RiskV3.perturb (trueScore γ) d t a z.1.1) ∂J)
      (∫ z : Z, ∑ a, RiskV3.scale h a z.1.1 *
        G' (armIndicator z.1.2 a) (trueScore γ a z.1.1) * d a z.1.1 ∂J) 0 := by
  let p := trueScore γ
  let Q := RiskV3.perturb p d
  let F (t : ℝ) (z : Z) := ∑ a, RiskV3.scale h a z.1.1 *
    G (armIndicator z.1.2 a) (Q t a z.1.1)
  let F' (t : ℝ) (z : Z) := ∑ a, RiskV3.scale h a z.1.1 *
    G' (armIndicator z.1.2 a) (Q t a z.1.1) * d a z.1.1
  have hQ₀ : Q 0 = p := by ext a x; simp [Q, RiskV3.perturb]
  have h0 : |(0 : ℝ)| < ε := by simpa only [abs_zero] using hε
  have hp (a : A) : ∀ᵐ x ∂μ, p a x ∈ Icc l r := by
    have hh := hPath 0 h0
    change ∀ᵐ x ∂μ, ∀ a, Q 0 a x ∈ Icc l r at hh
    rw [hQ₀] at hh
    exact hh.mono (fun x hx => hx a)
  have hpm (a : A) : Measurable (p a) :=
    ENNReal.measurable_toReal.comp (γ.measurable_coe (measurableSet_singleton a))
  have hQm (t : ℝ) (a : A) : Measurable (Q t a) :=
    (hpm a).add (measurable_const.mul (hdm a))
  have hGc (i : ℝ) : ContinuousOn (G i) (Icc l r) :=
    fun z hz => (hder i z hz).continuousAt.continuousWithinAt
  have hF_meas : ∀ᶠ t : ℝ in 𝓝 0, AEStronglyMeasurable (F t) J := by
    filter_upwards [Ioo_mem_nhds (neg_lt_zero.mpr hε) hε] with t ht
    apply Finset.aestronglyMeasurable_fun_sum
    intro a _
    exact lemma1_weighted_arm_term_ae_meas μ γ κ h (Q t) a hlr (hGc 0) (hGc 1)
      (hm a) (hQm t a) ((hPath t (abs_lt.mpr ht)).mono (fun x hx => hx a))
  have hx : Measurable (fun z : Z => z.1.1) := measurable_fst.comp measurable_fst
  have hF'_meas : AEStronglyMeasurable (F' 0) J := by
    simp only [F', hQ₀]
    apply Finset.aestronglyMeasurable_fun_sum
    intro a _
    exact (lemma1_weighted_arm_term_ae_meas μ γ κ h p a hlr (hG' 0) (hG' 1)
      (hm a) (hpm a) (hp a)).mul ((hdm a).comp hx).aestronglyMeasurable
  have haux := lemma1_path_uniform μ p d hε hPath
  have hXin : ∀ᵐ z : Z ∂J, ∀ t ∈ Ioo (-(ε / 2)) (ε / 2), ∀ a, Q t a z.1.1 ∈ Icc l r :=
    ae_of_ae_map hx.aemeasurable ((map_covariate_eq μ γ κ).symm ▸ haux)
  have hdJ : ∀ᵐ z : Z ∂J, ∀ a, |d a z.1.1| ≤ D :=
    ae_of_ae_map hx.aemeasurable ((map_covariate_eq μ γ κ).symm ▸ hd)
  have ht₀ : (0 : ℝ) ∈ Ioo (-(ε / 2)) (ε / 2) :=
    ⟨neg_lt_zero.mpr (half_pos hε), half_pos hε⟩
  have hs : Ioo (-(ε / 2)) (ε / 2) ∈ 𝓝 (0 : ℝ) := isOpen_Ioo.mem_nhds ht₀
  have hdiff : ∀ᵐ z : Z ∂J, ∀ t ∈ Ioo (-(ε / 2)) (ε / 2), HasDerivAt (F · z) (F' t z) t := by
    filter_upwards [hXin] with z hz
    intro t ht
    apply HasDerivAt.fun_sum
    intro a _
    have hq : HasDerivAt (fun s : ℝ => Q s a z.1.1) (d a z.1.1) t := by
      have hh : HasDerivAt (fun s : ℝ => s * d a z.1.1) (d a z.1.1) t := by
        simpa only [one_mul] using ((hasDerivAt_id' t).mul_const (d a z.1.1))
      exact hh.const_add (p a z.1.1)
    have hh := ((hder (armIndicator z.1.2 a) (Q t a z.1.1) (hz t ht a)).comp t hq).const_mul (RiskV3.scale h a z.1.1)
    simpa only [Function.comp_apply, mul_assoc] using hh
  obtain ⟨M₀, hM₀, hm₀⟩ := compact_derivative_bound (hG' 0)
  obtain ⟨M₁, _, hm₁⟩ := compact_derivative_bound (hG' 1)
  let M := max M₀ M₁
  have hM : 0 ≤ M := hM₀.trans (le_max_left _ _)
  let W (z : Z) := ∑ a, RiskV3.scale h a z.1.1
  let C := M * |D|
  have hWJ : Integrable W J :=
    ((map_covariate_eq μ γ κ).symm ▸ hW).comp_measurable hx
  have hbound : ∀ᵐ z : Z ∂J, ∀ t ∈ Ioo (-(ε / 2)) (ε / 2), ‖F' t z‖ ≤ C * W z := by
    filter_upwards [hXin, hdJ] with z hz hd'
    intro t ht
    rw [Real.norm_eq_abs]
    refine (Finset.abs_sum_le_sum_abs _ _).trans ?_
    unfold W
    rw [Finset.mul_sum]
    apply Finset.sum_le_sum
    intro a _
    have hi : |G' (armIndicator z.1.2 a) (Q t a z.1.1)| ≤ M := by
      by_cases h : z.1.2 = a
      · simpa only [armIndicator, ite_eq_left h] using (hm₁ _ (hz t ht a)).trans (le_max_right M₀ M₁)
      · simpa only [armIndicator, ite_eq_right h] using (hm₀ _ (hz t ht a)).trans (le_max_left M₀ M₁)
    have hw := (RiskV3.scale_pos h a z.1.1).le
    rw [abs_mul, abs_mul, abs_of_nonneg hw]
    calc
      _ ≤ RiskV3.scale h a z.1.1 * M * |D| :=
        mul_le_mul (mul_le_mul_of_nonneg_left hi hw) ((hd' a).trans (le_abs_self D))
          (abs_nonneg _) (mul_nonneg hw hM)
      _ = _ := by unfold C; ring
  have hInt : Integrable (F 0) J := by simpa only [F, hQ₀] using hF₀
  have hh := hasDerivAt_integral_of_dominated_loc_of_deriv_le hs hF_meas hInt
    hF'_meas hbound (hWJ.const_mul C) hdiff
  simpa only [F, F', hQ₀] using hh

omit [MeasurableSpace A] [MeasurableSingletonClass A] [MeasurableSpace X] in
private theorem selected_arm_sum (w : RiskV3.Nuisance A X) (a : A) (x : X) :
    (∑ b, w b x * armIndicator a b) = w a x := by
  simp [armIndicator, mul_ite]

/-- Appendix B D63. Differentiate the expected original dual loss through
the actual joint law. -/
theorem lemma1_dualLoss_integral_hasDerivAt
    (B B' gStar : ℝ → ℝ) (φ : Y → ℝ) (h u d : RiskV3.Nuisance A X)
    {l r ε D : ℝ} (hl : 0 ≤ l) (hlr : l ≤ r) (hr : r ≤ 1) (hε : 0 < ε)
    (hB : ∀ z ∈ Icc l r, HasDerivAt B (B' z) z) (hB' : ContinuousOn B' (Icc l r))
    (hm : ∀ a, Measurable (h a)) (hdm : ∀ a, Measurable (d a))
    (hd : ∀ᵐ x ∂μ, ∀ a, |d a x| ≤ D)
    (hW : Integrable (fun x => ∑ a, RiskV3.scale h a x) μ)
    (hPath : ∀ t : ℝ, |t| < ε →
      ∀ᵐ x ∂μ, ∀ a, RiskV3.perturb (trueScore γ) d t a x ∈ Icc l r)
    (hLoss : Integrable (fun z : Z =>
      RiskV3.dualLoss B gStar φ h u (trueScore γ) (V4RiskAudit.asObs z)) J) :
    Integrable (fun z : Z => RiskV3.scale h z.1.2 z.1.1 * B' (trueScore γ z.1.2 z.1.1) *
      d z.1.2 z.1.1) J ∧
    HasDerivAt (fun t => ∫ z : Z, RiskV3.dualLoss B gStar φ h u
      (RiskV3.perturb (trueScore γ) d t) (V4RiskAudit.asObs z) ∂J)
      (∫ z : Z, RiskV3.scale h z.1.2 z.1.1 * B' (trueScore γ z.1.2 z.1.1) *
        d z.1.2 z.1.1 ∂J) 0 := by
  let p := trueScore γ
  let Q := RiskV3.perturb p d
  let F (t : ℝ) (z : Z) := RiskV3.scale h z.1.2 z.1.1 * B (Q t z.1.2 z.1.1)
  let G (i z : ℝ) := i * B z
  let G' (i z : ℝ) := i * B' z
  let R (z : Z) := RiskV3.scale h z.1.2 z.1.1 * B' (p z.1.2 z.1.1) * d z.1.2 z.1.1
  have hQ₀ : Q 0 = p := by ext a x; simp [Q, RiskV3.perturb]
  have h0 : |(0 : ℝ)| < ε := by simpa only [abs_zero] using hε
  have hpm (a : A) : Measurable (p a) :=
    ENNReal.measurable_toReal.comp (γ.measurable_coe (measurableSet_singleton a))
  have hBc : ContinuousOn B (Icc l r) := fun z hz => (hB z hz).continuousAt.continuousWithinAt
  obtain ⟨M₀, _, hM₀⟩ := compact_derivative_bound hBc
  obtain ⟨M₁, _, hM₁⟩ := compact_derivative_bound hB'
  have hFInt (t : ℝ) (ht : |t| < ε) : Integrable (F t) J := by
    have hmQ (a : A) : Measurable (Q t a) := (hpm a).add (measurable_const.mul (hdm a))
    exact (integrate_radius_and_correction μ γ κ B B' h (Q t) hl hlr hr hBc hB' hM₀ hM₁
      hm hmQ hW (hPath t ht)).1
  have hbase : Integrable (fun z : Z => RiskV3.outcomeLoss gStar φ h u (V4RiskAudit.asObs z)) J := by
    have hRadius : Integrable (fun z : Z => RiskV3.scale h z.1.2 z.1.1 * B (p z.1.2 z.1.1)) J := by
      simpa only [F, hQ₀] using hFInt 0 h0
    apply (hLoss.sub hRadius).congr
    exact ae_of_all _ (fun z => by simp [RiskV3.dualLoss, V4RiskAudit.asObs, p])
  have hG (i z : ℝ) (hz : z ∈ Icc l r) : HasDerivAt (G i) (G' i z) z :=
    (hB z hz).const_mul i
  have hGc (i : ℝ) : ContinuousOn (G' i) (Icc l r) := continuousOn_const.mul hB'
  have hsum (t : ℝ) (z : Z) :
      (∑ a, RiskV3.scale h a z.1.1 * G (armIndicator z.1.2 a) (Q t a z.1.1)) = F t z := by
    simpa only [G, F, mul_left_comm, mul_comm, mul_assoc] using
      (selected_arm_sum (fun a x => RiskV3.scale h a x * B (Q t a x)) z.1.2 z.1.1)
  have hrsum (z : Z) :
      (∑ a, RiskV3.scale h a z.1.1 * G' (armIndicator z.1.2 a) (p a z.1.1) * d a z.1.1) =
        R z := by
    simpa only [G', R, mul_left_comm, mul_comm, mul_assoc] using
      (selected_arm_sum (fun a x => RiskV3.scale h a x * B' (p a x) * d a x) z.1.2 z.1.1)
  have hF₀ : Integrable (fun z : Z => ∑ a, RiskV3.scale h a z.1.1 *
      G (armIndicator z.1.2 a) (p a z.1.1)) J := by
    apply (hFInt 0 h0).congr
    exact ae_of_all _ (fun z => by rw [← hsum, hQ₀])
  obtain ⟨hRi, hD⟩ := lemma1_integral_arm_sum_hasDerivAt μ γ κ h d G G'
    hlr hε hG hGc hm hdm hd hW hPath hF₀
  refine ⟨?_, ?_⟩
  · exact hRi.congr (ae_of_all _ hrsum)
  have hDerivF : HasDerivAt (fun t => ∫ z, F t z ∂J) (∫ z, R z ∂J) 0 := by
    simpa only [show trueScore γ = p from rfl, show RiskV3.perturb p d = Q from rfl, hsum, hrsum] using hD
  have hDeriv := hDerivF.const_add
    (∫ z : Z, RiskV3.outcomeLoss gStar φ h u (V4RiskAudit.asObs z) ∂J)
  apply hDeriv.congr_of_eventuallyEq
  filter_upwards [Ioo_mem_nhds (neg_lt_zero.mpr hε) hε] with t ht
  exact integral_add hbase (hFInt t (abs_lt.mpr ht))

/-- The factor U in the correction term of Appendix B. -/
def lemma1_correctionU (B' : ℝ → ℝ) (h : RiskV3.Nuisance A X) (a : A) (x : X) : ℝ :=
  trueScore γ a x * RiskV3.scale h a x * B' (trueScore γ a x)

/-- The path derivative at zero of the factor U in Appendix B. -/
def lemma1_correctionUDeriv (B' B₂ : ℝ → ℝ) (h d : RiskV3.Nuisance A X)
    (a : A) (x : X) : ℝ :=
  RiskV3.scale h a x * (B' (trueScore γ a x) + trueScore γ a x * B₂ (trueScore γ a x)) * d a x

/-- Appendix B D64. Differentiate the expected correction term through the
actual joint law and expose the two product-rule summands. -/
theorem lemma1_correction_integral_hasDerivAt
    (B' B₂ : ℝ → ℝ) (h d : RiskV3.Nuisance A X)
    {l r ε D : ℝ} (hl : 0 ≤ l) (hlr : l ≤ r) (hr : r ≤ 1) (hε : 0 < ε)
    (hB' : ∀ z ∈ Icc l r, HasDerivAt B' (B₂ z) z) (hB₂ : ContinuousOn B₂ (Icc l r))
    (hm : ∀ a, Measurable (h a)) (hdm : ∀ a, Measurable (d a))
    (hd : ∀ᵐ x ∂μ, ∀ a, |d a x| ≤ D)
    (hW : Integrable (fun x => ∑ a, RiskV3.scale h a x) μ)
    (hPath : ∀ t : ℝ, |t| < ε →
      ∀ᵐ x ∂μ, ∀ a, RiskV3.perturb (trueScore γ) d t a x ∈ Icc l r) :
    Integrable (fun z : Z => ∑ a,
      (lemma1_correctionUDeriv γ B' B₂ h d a z.1.1 * (armIndicator z.1.2 a - trueScore γ a z.1.1) +
        lemma1_correctionU γ B' h a z.1.1 * (-d a z.1.1))) J ∧
    HasDerivAt (fun t => ∫ z : Z,
      RiskV3.biasCorrection B' h (RiskV3.perturb (trueScore γ) d t) z.1.2 z.1.1 ∂J)
      (∫ z : Z, ∑ a, (lemma1_correctionUDeriv γ B' B₂ h d a z.1.1 *
        (armIndicator z.1.2 a - trueScore γ a z.1.1) +
        lemma1_correctionU γ B' h a z.1.1 * (-d a z.1.1)) ∂J) 0 := by
  let p := trueScore γ
  let Q := RiskV3.perturb p d
  let G (i z : ℝ) := z * B' z * (i - z)
  let G' (i z : ℝ) := (B' z + z * B₂ z) * (i - z) - z * B' z
  have hG (i z : ℝ) (hz : z ∈ Icc l r) : HasDerivAt (G i) (G' i z) z := by
    have ha := ((hasDerivAt_id' z).mul (hB' z hz)).mul
      ((hasDerivAt_const z i).sub (hasDerivAt_id' z))
    convert ha using 1
    simp only [G', one_mul, zero_sub, Pi.mul_apply, Pi.sub_apply]
    ring
  have hB'c : ContinuousOn B' (Icc l r) := fun z hz => (hB' z hz).continuousAt.continuousWithinAt
  have hGc (i : ℝ) : ContinuousOn (G' i) (Icc l r) :=
    (hB'c.add (continuousOn_id.mul hB₂)).mul (continuousOn_const.sub continuousOn_id)
      |>.sub (continuousOn_id.mul hB'c)
  have hpm (a : A) : Measurable (p a) :=
    ENNReal.measurable_toReal.comp (γ.measurable_coe (measurableSet_singleton a))
  have hQ₀ : Q 0 = p := by ext a x; simp [Q, RiskV3.perturb]
  have h0 : |(0 : ℝ)| < ε := by simpa only [abs_zero] using hε
  have hp : ∀ᵐ x ∂μ, ∀ a, p a x ∈ Icc l r := by
    have hh := hPath 0 h0
    change ∀ᵐ x ∂μ, ∀ a, Q 0 a x ∈ Icc l r at hh
    rwa [hQ₀] at hh
  obtain ⟨M₁, _, hM₁⟩ := compact_derivative_bound hB'c
  have hC₀ : ContinuousOn (fun _ : ℝ => (0 : ℝ)) (Icc l r) := continuousOn_const
  have hBound₀ : ∀ z ∈ Icc l r, |(0 : ℝ)| ≤ 0 := by simp
  have hF₀ := (integrate_radius_and_correction μ γ κ (fun _ => 0) B' h p hl hlr hr
    hC₀ hB'c hBound₀ hM₁ hm hpm hW hp).2
  have hsum (t : ℝ) (z : Z) :
      (∑ a, RiskV3.scale h a z.1.1 * G (armIndicator z.1.2 a) (Q t a z.1.1)) =
        RiskV3.biasCorrection B' h (Q t) z.1.2 z.1.1 := by
    unfold RiskV3.biasCorrection
    apply Finset.sum_congr rfl
    intro a _
    unfold G armIndicator
    ring
  have hDsum (z : Z) :
      (∑ a, RiskV3.scale h a z.1.1 * G' (armIndicator z.1.2 a) (p a z.1.1) * d a z.1.1) =
        (∑ a, (lemma1_correctionUDeriv γ B' B₂ h d a z.1.1 *
          (armIndicator z.1.2 a - p a z.1.1) + lemma1_correctionU γ B' h a z.1.1 * (-d a z.1.1))) := by
    apply Finset.sum_congr rfl
    intro a _
    dsimp only [G', lemma1_correctionUDeriv, lemma1_correctionU, p]
    ring
  have hInt : Integrable (fun z : Z => ∑ a, RiskV3.scale h a z.1.1 *
      G (armIndicator z.1.2 a) (p a z.1.1)) J := by
    apply hF₀.congr
    exact ae_of_all _ (fun z => by simpa only [hQ₀] using (hsum 0 z).symm)
  obtain ⟨hi, hD⟩ := lemma1_integral_arm_sum_hasDerivAt μ γ κ h d G G'
    hlr hε hG hGc hm hdm hd hW hPath hInt
  exact ⟨hi.congr (ae_of_all _ hDsum), by simpa only [show trueScore γ = p from rfl, show RiskV3.perturb p d = Q from rfl, hsum, hDsum] using hD⟩

#print axioms lemma1_dualLoss_integral_hasDerivAt
#print axioms lemma1_correction_integral_hasDerivAt

private theorem lemma1_integrable_weighted_direction
    (h d : RiskV3.Nuisance A X) (G : ℝ → ℝ → ℝ)
    {l r D : ℝ} (hlr : l ≤ r)
    (hG : ∀ i, ContinuousOn (G i) (Icc l r))
    (hm : ∀ a, Measurable (h a)) (hdm : ∀ a, Measurable (d a))
    (hd : ∀ᵐ x ∂μ, ∀ a, |d a x| ≤ D)
    (hW : Integrable (fun x => ∑ a, RiskV3.scale h a x) μ)
    (hp : ∀ᵐ x ∂μ, ∀ a, trueScore γ a x ∈ Icc l r) :
    Integrable (fun z : Z => ∑ a, RiskV3.scale h a z.1.1 *
      G (armIndicator z.1.2 a) (trueScore γ a z.1.1) * d a z.1.1) J := by
  let p := trueScore γ
  let W (z : Z) := ∑ a, RiskV3.scale h a z.1.1
  have hx : Measurable (fun z : Z => z.1.1) := measurable_fst.comp measurable_fst
  have hpm (a : A) : Measurable (p a) :=
    ENNReal.measurable_toReal.comp (γ.measurable_coe (measurableSet_singleton a))
  have hWJ : Integrable W J := ((map_covariate_eq μ γ κ).symm ▸ hW).comp_measurable hx
  obtain ⟨M₀, hM₀, hm₀⟩ := compact_derivative_bound (hG 0)
  obtain ⟨M₁, _, hm₁⟩ := compact_derivative_bound (hG 1)
  let M := max M₀ M₁
  have hM : 0 ≤ M := hM₀.trans (le_max_left _ _)
  apply (hWJ.const_mul (M * |D|)).mono'
  · apply Finset.aestronglyMeasurable_fun_sum
    intro a _
    exact (lemma1_weighted_arm_term_ae_meas μ γ κ h p a hlr (hG 0) (hG 1)
      (hm a) (hpm a) (hp.mono (fun x hh => hh a))).mul ((hdm a).comp hx).aestronglyMeasurable
  · have hBoth : ∀ᵐ x ∂μ, ∀ a, p a x ∈ Icc l r ∧ |d a x| ≤ D :=
      (hp.and hd).mono (fun x h a => ⟨h.1 a, h.2 a⟩)
    have hAll : ∀ᵐ z : Z ∂J, ∀ a, p a z.1.1 ∈ Icc l r ∧ |d a z.1.1| ≤ D :=
      ae_of_ae_map hx.aemeasurable ((map_covariate_eq μ γ κ).symm ▸ hBoth)
    filter_upwards [hAll] with z hz
    rw [Real.norm_eq_abs]
    refine (Finset.abs_sum_le_sum_abs _ _).trans ?_
    unfold W
    rw [Finset.mul_sum]
    apply Finset.sum_le_sum
    intro a _
    have hi : |G (armIndicator z.1.2 a) (p a z.1.1)| ≤ M := by
      by_cases h₀ : z.1.2 = a
      · simpa only [armIndicator, ite_eq_left h₀] using (hm₁ _ (hz a).1).trans (le_max_right M₀ M₁)
      · simpa only [armIndicator, ite_eq_right h₀] using (hm₀ _ (hz a).1).trans (le_max_left M₀ M₁)
    have hw := (RiskV3.scale_pos h a z.1.1).le
    rw [abs_mul, abs_mul, abs_of_nonneg hw]
    calc
      _ ≤ RiskV3.scale h a z.1.1 * M * |D| :=
        mul_le_mul (mul_le_mul_of_nonneg_left hi hw) ((hz a).2.trans (le_abs_self D))
          (abs_nonneg _) (mul_nonneg hw hM)
      _ = _ := by ring

/-- Appendix B D65–D66 for the exact factors of the differentiated
correction. The product-rule terms are separately integrable. -/
theorem lemma1_correction_derivative_tower
    (B' B₂ : ℝ → ℝ) (h d : RiskV3.Nuisance A X)
    {l r D : ℝ} (hlr : l ≤ r)
    (hB' : ContinuousOn B' (Icc l r)) (hB₂ : ContinuousOn B₂ (Icc l r))
    (hm : ∀ a, Measurable (h a)) (hdm : ∀ a, Measurable (d a))
    (hd : ∀ᵐ x ∂μ, ∀ a, |d a x| ≤ D)
    (hW : Integrable (fun x => ∑ a, RiskV3.scale h a x) μ)
    (hp : ∀ᵐ x ∂μ, ∀ a, trueScore γ a x ∈ Icc l r) :
    (∫ z : Z, ∑ a, lemma1_correctionUDeriv γ B' B₂ h d a z.1.1 *
      (armIndicator z.1.2 a - trueScore γ a z.1.1) ∂J) =
        (∫ x, ∑ a, lemma1_correctionUDeriv γ B' B₂ h d a x *
          (∫ b, armIndicator b a - trueScore γ a x ∂(γ x)) ∂μ) ∧
    (∫ x, ∑ a, lemma1_correctionUDeriv γ B' B₂ h d a x *
      (∫ b, armIndicator b a - trueScore γ a x ∂(γ x)) ∂μ) = 0 ∧
    (∫ z : Z, ∑ a, lemma1_correctionU γ B' h a z.1.1 * (-d a z.1.1) ∂J) =
      -(∫ z : Z, ∑ a, lemma1_correctionU γ B' h a z.1.1 * d a z.1.1 ∂J) ∧
    -(∫ z : Z, ∑ a, lemma1_correctionU γ B' h a z.1.1 * d a z.1.1 ∂J) =
      -(∫ x, ∑ a, lemma1_correctionU γ B' h a x * d a x ∂μ) ∧
    (∫ z : Z, ∑ a, (lemma1_correctionUDeriv γ B' B₂ h d a z.1.1 *
      (armIndicator z.1.2 a - trueScore γ a z.1.1) +
      lemma1_correctionU γ B' h a z.1.1 * (-d a z.1.1)) ∂J) =
      -(∫ x, ∑ a, lemma1_correctionU γ B' h a x * d a x ∂μ) := by
  let G₀ (i z : ℝ) := (B' z + z * B₂ z) * (i - z)
  let G₁ (_ z : ℝ) := -(z * B' z)
  have hG₀ (i : ℝ) : ContinuousOn (G₀ i) (Icc l r) :=
    (hB'.add (continuousOn_id.mul hB₂)).mul (continuousOn_const.sub continuousOn_id)
  have hG₁ (i : ℝ) : ContinuousOn (G₁ i) (Icc l r) := (continuousOn_id.mul hB').neg
  let F₀ (z : Z) := ∑ a, lemma1_correctionUDeriv γ B' B₂ h d a z.1.1 *
    (armIndicator z.1.2 a - trueScore γ a z.1.1)
  let F₁ (z : Z) := ∑ a, lemma1_correctionU γ B' h a z.1.1 * (-d a z.1.1)
  have hi₀ : Integrable F₀ J := by
    apply (lemma1_integrable_weighted_direction μ γ κ h d G₀ hlr hG₀ hm hdm hd hW hp).congr
    apply ae_of_all
    intro z
    apply Finset.sum_congr rfl
    intro a _
    unfold G₀ lemma1_correctionUDeriv
    ring
  have hi₁ : Integrable F₁ J := by
    apply (lemma1_integrable_weighted_direction μ γ κ h d G₁ hlr hG₁ hm hdm hd hW hp).congr
    apply ae_of_all
    intro z
    apply Finset.sum_congr rfl
    intro a _
    unfold G₁ lemma1_correctionU
    ring
  obtain ⟨hD65₀, hD65₁⟩ := lemma1_uDerivative_centering μ γ κ
    (lemma1_correctionUDeriv γ B' B₂ h d) hi₀
  obtain ⟨hD66₀, hD66₁⟩ := lemma1_vDerivative_tower μ γ κ
    (lemma1_correctionU γ B' h) d hi₁
  refine ⟨hD65₀, hD65₁, hD66₀, hD66₁, ?_⟩
  simp only [Finset.sum_add_distrib]
  change (∫ z, F₀ z + F₁ z ∂J) = _
  rw [integral_add hi₀ hi₁, hD65₀, hD65₁, hD66₀, hD66₁, zero_add]

#print axioms lemma1_correction_derivative_tower

end ITBoundArxivV3Terms.V4DriftAudit
end

namespace ITBoundArxivV3Terms.RatesV3

open MeasureTheory ProbabilityTheory Filter
open ConvexDualV3
open scoped ENNReal NNReal

noncomputable section

variable {Ω A Y : Type*} [MeasurableSpace Ω] [Fintype A] [DecidableEq A]
  [MeasurableSpace A] [MeasurableSingletonClass A] [MeasurableSpace Y]

/-- The observational outcome law conditional on the event that treatment is a. -/
def marginalObservedLaw (P : Measure Ω) (V : ℕ → Ω → A × Y) (a : A) : Measure Y :=
  (ProbabilityTheory.cond P {w | (V 0 w).1 = a}).map (fun w => (V 0 w).2)

omit [Fintype A] [DecidableEq A] [MeasurableSingletonClass A] in
theorem marginalObservedLaw_apply (P : Measure Ω) (V : ℕ → Ω → A × Y)
    (hV : Measurable (V 0)) (a : A) {E : Set Y} (hE : MeasurableSet E) :
    marginalObservedLaw P V a E = (P {w | (V 0 w).1 = a})⁻¹ *
      P ({w | (V 0 w).1 = a} ∩ {w | (V 0 w).2 ∈ E}) := by
  rw [marginalObservedLaw, Measure.map_apply hV.snd hE, cond_apply' (hV.snd hE)]
  rfl

omit [Fintype A] [DecidableEq A] [MeasurableSingletonClass A] in
theorem marginalObservedLaw_prob (P : Measure Ω) [IsProbabilityMeasure P]
    (V : ℕ → Ω → A × Y) (hV : Measurable (V 0))
    (a : A) (hp : 0 < truePropensity P V a) :
    IsProbabilityMeasure (marginalObservedLaw P V a) := by
  have hne : P {w | (V 0 w).1 = a} ≠ 0 := by
    intro h
    simp [truePropensity, measureReal_def, h] at hp
  unfold marginalObservedLaw
  exact (Measure.isProbabilityMeasure_map_iff hV.snd.aemeasurable).2
    (cond_isProbabilityMeasure hne)

omit [Fintype A] [DecidableEq A] in
theorem marginal_cond_ae_arm (P : Measure Ω) (V : ℕ → Ω → A × Y)
    (hV : Measurable (V 0)) (a : A) :
    ∀ᵐ w ∂ ProbabilityTheory.cond P {w | (V 0 w).1 = a}, (V 0 w).1 = a := by
  change ∀ᵐ w ∂ (P {w | (V 0 w).1 = a})⁻¹ • P.restrict {w | (V 0 w).1 = a},
    w ∈ {w | (V 0 w).1 = a}
  exact Measure.smul_absolutelyContinuous.ae_le
    (ae_restrict_mem (hV.fst (measurableSet_singleton a)))

omit [DecidableEq A] in
/-- Appendix B. The arm conditional expectation is the integral of the arm pseudo-outcome
against the arm conditional observational law. The integrands agree on the selected arm. -/
theorem trueArmMean_eq_marginalObservedLaw_integral
    (P : Measure Ω) (V : ℕ → Ω → A × Y) (hV : Measurable (V 0))
    (gStar : ℝ → EReal) (hgStar : Measurable gStar) (φ : Y → ℝ) (hφ : Measurable φ)
    (θ : MarginalParams A) (a : A) :
    trueArmMean P V gStar φ θ a =
      ∫ y, (gStar ((φ y - (marginalFit θ).u a PUnit.unit) /
        EstimatorV3.lambda (marginalFit θ) a PUnit.unit)).toReal
          ∂ (marginalObservedLaw P V a) := by
  let Q := ProbabilityTheory.cond P {w | (V 0 w).1 = a}
  let z : Y → ℝ := fun y => (gStar ((φ y - (marginalFit θ).u a PUnit.unit) /
    EstimatorV3.lambda (marginalFit θ) a PUnit.unit)).toReal
  have hz : Measurable z :=
    (hgStar.comp ((hφ.sub measurable_const).div measurable_const)).ereal_toReal
  rw [trueArmMean, armPopulationMean_eq_conditional_integral]
  change (∫ w, marginalZ gStar φ θ (margObs (V 0 w)) ∂Q) =
    ∫ y, z y ∂ (Q.map fun w => (V 0 w).2)
  rw [integral_map hV.snd.aemeasurable hz.aestronglyMeasurable]
  apply integral_congr_ae
  filter_upwards [marginal_cond_ae_arm P V hV a] with w hw
  change (gStar ((φ (V 0 w).2 - (marginalFit θ).u (V 0 w).1 PUnit.unit) /
    EstimatorV3.lambda (marginalFit θ) (V 0 w).1 PUnit.unit)).toReal = z (V 0 w).2
  simp only [hw, z]

omit [DecidableEq A] in
theorem marginalObservedLaw_domain
    (P : Measure Ω) (V : ℕ → Ω → A × Y) (hV : Measurable (V 0)) (φ : Y → ℝ)
    (hφ : Measurable φ) (θ : MarginalParams A) (a : A) {I : Set ℝ} {F : ℝ}
    (hI : MeasurableSet I)
    (hObs : ∀ᵐ w ∂P, |φ (V 0 w).2| ≤ F ∧ marginalArg φ θ (margObs (V 0 w)) ∈ I) :
    ∀ᵐ y ∂ marginalObservedLaw P V a, |φ y| ≤ F ∧
      (φ y - (marginalFit θ).u a PUnit.unit) / EstimatorV3.lambda (marginalFit θ) a PUnit.unit ∈ I := by
  let S : Set Ω := {w | (V 0 w).1 = a}
  let Q := ProbabilityTheory.cond P S
  let arg : Y → ℝ := fun y => (φ y - (marginalFit θ).u a PUnit.unit) /
    EstimatorV3.lambda (marginalFit θ) a PUnit.unit
  have harg : Measurable arg := (hφ.sub measurable_const).div measurable_const
  have hM : MeasurableSet {y | |φ y| ≤ F ∧ arg y ∈ I} :=
    (measurableSet_le hφ.abs measurable_const).inter (harg hI)
  change ∀ᵐ y ∂ Q.map (fun w => (V 0 w).2), |φ y| ≤ F ∧ arg y ∈ I
  rw [ae_map_iff hV.snd.aemeasurable hM]
  have hObsQ : ∀ᵐ w ∂ Q, |φ (V 0 w).2| ≤ F ∧ marginalArg φ θ (margObs (V 0 w)) ∈ I :=
    Measure.smul_absolutelyContinuous.ae_le (ae_mono Measure.restrict_le_self hObs)
  filter_upwards [hObsQ, marginal_cond_ae_arm P V hV a] with w hw ha
  refine ⟨hw.1, ?_⟩
  have hargw := hw.2
  change (φ (V 0 w).2 - (marginalFit θ).u (V 0 w).1 PUnit.unit) /
    EstimatorV3.lambda (marginalFit θ) (V 0 w).1 PUnit.unit ∈ I at hargw
  simpa only [ha, arg] using hargw

/-- The positive multiplier associated with a finite fitted log-multiplier. -/
def marginalPosMultiplier (θ : MarginalParams A) (a : A) : PosReal :=
  ⟨EstimatorV3.lambda (marginalFit θ) a PUnit.unit, Real.exp_pos _⟩

omit [DecidableEq A] in
/-- Regularity 3 and Appendix B. The actual armwise population endpoint formula evaluates
the unrestricted dual at the population minimizer and equals the ambiguity-set upper bound. -/
theorem populationMarginalEndpoint_eq_paperAmbiguityUpper
    (P : Measure Ω) [IsProbabilityMeasure P]
    (V : ℕ → Ω → A × Y) (hV : Measurable (V 0))
    (f : ℝ → ℝ) (hf : ConvexDualV3.IsGenerator f) (φ : Y → ℝ) (hφ : Measurable φ)
    (θ₀ : MarginalParams A) (a : A) (hp : 0 < truePropensity P V a)
    (hη : 0 < DivergenceV3.radius f (truePropensity P V a))
    {I : Set ℝ} (hI : IsCompact I) {L : ℝ≥0}
    (hConj : LipschitzOnWith L (fun t => (conjugate f t).toReal) I)
    (hFin : ∀ t ∈ I, EstimatorV3.finiteValue (conjugate f t))
    {F : ℝ} (hF : 0 ≤ F)
    (hObs : ∀ᵐ w ∂P, |φ (V 0 w).2| ≤ F ∧ marginalArg φ θ₀ (margObs (V 0 w)) ∈ I)
    (hAtt : dualObjective (marginalObservedLaw P V a) f φ
      (DivergenceV3.radius f (truePropensity P V a)) (marginalPosMultiplier θ₀ a)
        ((marginalFit θ₀).u a PUnit.unit) =
      dualValue (marginalObservedLaw P V a) f φ (DivergenceV3.radius f (truePropensity P V a))) :
    (populationMarginalEndpoint (DivergenceV3.radius f) θ₀ (truePropensity P V)
      (trueArmMean P V (conjugate f) φ θ₀) a : EReal) =
      paperAmbiguityUpper (marginalObservedLaw P V a) f φ (DivergenceV3.radius f (truePropensity P V a)) := by
  let Q := marginalObservedLaw P V a
  let η := DivergenceV3.radius f (truePropensity P V a)
  let lam₀ := marginalPosMultiplier θ₀ a
  let u₀ := (marginalFit θ₀).u a PUnit.unit
  let arg : Y → ℝ := fun y => (φ y - u₀) / lam₀.val
  let score : Y → EReal := fun y => conjugate f (arg y)
  let z : Y → ℝ := fun y => (score y).toReal
  let _ : IsProbabilityMeasure Q := marginalObservedLaw_prob P V hV a hp
  have hDomain : ∀ᵐ y ∂Q, |φ y| ≤ F ∧ arg y ∈ I :=
    marginalObservedLaw_domain P V hV φ hφ θ₀ a hI.isClosed.measurableSet hObs
  obtain ⟨G, _, hG⟩ := compact_conjugate_abs_bound hI hConj
  have hInt : Integrable z Q := by
    apply (integrable_const G).mono'
    · exact ((measurable_ereal_conjugate f).comp
        ((hφ.sub measurable_const).div measurable_const)).ereal_toReal.aestronglyMeasurable
    · filter_upwards [hDomain] with y hy
      simpa only [Real.norm_eq_abs, z, score] using hG _ hy.2
  have hFinite : ∀ᵐ y ∂Q, (z y : EReal) = score y :=
    hDomain.mono fun y hy => EReal.coe_toReal (hFin _ hy.2).1 (hFin _ hy.2).2
  have hExp : extendedExpectation Q score = ((∫ y, z y ∂Q : ℝ) : EReal) := by
    rw [← extendedExpectation_coe_eq_integral Q z hInt]
    unfold extendedExpectation
    rw [lintegral_congr_ae (hFinite.mono fun y hy => congrArg EReal.toENNReal hy.symm),
      lintegral_congr_ae (hFinite.mono fun y hy => congrArg (fun e : EReal => (-e).toENNReal) hy.symm)]
  have hMean : trueArmMean P V (conjugate f) φ θ₀ a = ∫ y, z y ∂Q :=
    trueArmMean_eq_marginalObservedLaw_integral P V hV (conjugate f)
      (measurable_ereal_conjugate f) φ hφ θ₀ a
  have hDual := paper_theorem2_extended Q f φ η hf hη hφ
    ⟨F, hF, hDomain.mono fun _ hy => hy.1⟩
  calc
    (populationMarginalEndpoint (DivergenceV3.radius f) θ₀ (truePropensity P V)
        (trueArmMean P V (conjugate f) φ θ₀) a : EReal) =
        dualObjective Q f φ η lam₀ u₀ := by
      change ((lam₀.val * (η + trueArmMean P V (conjugate f) φ θ₀ a) + u₀ : ℝ) : EReal) = _
      change _ = ((u₀ + lam₀.val * η : ℝ) : EReal) + (lam₀.val : EReal) * extendedExpectation Q score
      rw [hMean, hExp, ← EReal.coe_mul, ← EReal.coe_add]
      congr 1
      ring
    _ = dualValue Q f φ η := hAtt
    _ = paperAmbiguityUpper Q f φ η := (hDual.1.trans hDual.2).symm

end

#print axioms populationMarginalEndpoint_eq_paperAmbiguityUpper

end ITBoundArxivV3Terms.RatesV3

namespace ITBoundArxivV3Terms.RatesV3

open MeasureTheory ProbabilityTheory Filter
open ConvexDualV3
open scoped ENNReal NNReal

noncomputable section

/-- Eq. (60), with the Def. 9 estimator compared to the armwise
causal ambiguity-set upper endpoints from Theorem 3. -/
theorem eq60_marginal_def9_iid_paperAmbiguityUpper
    {Ω A Y : Type*} [MeasurableSpace Ω]
    [Fintype A] [MeasurableSpace A] [MeasurableSingletonClass A] [DecidableEq A] [MeasurableSpace Y]
    (P : Measure Ω) [IsProbabilityMeasure P] (V : ℕ → Ω → A × Y)
    (hMeas : ∀ i, Measurable (V i)) (hInd : iIndepFun V P)
    (hIdent : ∀ i, IdentDistrib (V i) (V 0) P P)
    (f : ℝ → ℝ) (hf : ConvexDualV3.IsGenerator f) (φ : Y → ℝ) (hφ : Measurable φ)
    {D near : Set (MarginalParams A)} {θ₀ : MarginalParams A} (fit : ℕ → Ω → MarginalParams A)
    {I : Set ℝ} (hI : IsCompact I) {Lg Lr : ℝ≥0}
    (hConj : LipschitzOnWith Lg (fun t => (conjugate f t).toReal) I)
    (hFin : ∀ t ∈ I, EstimatorV3.finiteValue (conjugate f t))
    {c M F Rmax : ℝ} (hc : 0 < c) (hM : 0 ≤ M) (hF : 0 ≤ F) (hRmax : 0 ≤ Rmax)
    (hTrue : ∀ a, truePropensity P V a ∈ Set.Icc c (1-c))
    (hη : ∀ a, 0 < DivergenceV3.radius f (truePropensity P V a))
    (hBLip : LipschitzOnWith Lr (DivergenceV3.radius f) (Set.Icc (c/2) (1-c/2)))
    (hBmax : ∀ a, |DivergenceV3.radius f (truePropensity P V a)| ≤ Rmax)
    (hPar : ∀ θ ∈ D, BoundedMarginalFit M θ)
    (hSample : ∀ i, ∀ᵐ w ∂P, |φ (V i w).2| ≤ F ∧
      ∀ θ ∈ D, marginalArg φ θ (margObs (V i w)) ∈ I)
    (hAtt : ∀ a, dualObjective (marginalObservedLaw P V a) f φ
      (DivergenceV3.radius f (truePropensity P V a)) (marginalPosMultiplier θ₀ a)
        ((marginalFit θ₀).u a PUnit.unit) =
      dualValue (marginalObservedLaw P V a) f φ (DivergenceV3.radius f (truePropensity P V a)))
    (hOpt₀ : IsRiskMin D
      (marginalPopulationRisk P V (conjugate f) φ (DivergenceV3.radius f) (truePropensity P V)) θ₀)
    (hOpt : HighProbability P (fun n => {w |
      IsRiskMin D (marginalEmpiricalAvg V (conjugate f) φ (DivergenceV3.radius f) n w) (fit n w)}))
    (hDev : UniformDeviation P D (marginalEmpiricalAvg V (conjugate f) φ (DivergenceV3.radius f))
      (fun n w => marginalPopulationRisk P V (conjugate f) φ (DivergenceV3.radius f)
        (samplePropensity (margData V) n w)) inverseSquareRoot)
    {gap κ₁ κ₂ : ℝ} (hNear : near ⊆ D) (h₀Near : θ₀ ∈ near)
    (hSep : RiskSeparation D near
      (marginalPopulationRisk P V (conjugate f) φ (DivergenceV3.radius f) (truePropensity P V)) θ₀ gap)
    (hHess : HessianRegularity near
      (marginalPopulationRisk P V (conjugate f) φ (DivergenceV3.radius f) (truePropensity P V)) κ₁ κ₂) :
    MarginalSquaredErrorRates P (fun n w => ‖fit n w - θ₀‖ ^ 2)
      (fun n w => ‖(WithLp.toLp 2 (fun a =>
        rawMarginalEndpoint (margData V) (conjugate f) φ (DivergenceV3.radius f) (fit n w) a n w -
        (paperAmbiguityUpper (marginalObservedLaw P V a) f φ
          (DivergenceV3.radius f (truePropensity P V a))).toReal) : EuclideanSpace ℝ A)‖ ^ 2) := by
  have hEndpoint (a : A) :
      populationMarginalEndpoint (DivergenceV3.radius f) θ₀ (truePropensity P V)
        (trueArmMean P V (conjugate f) φ θ₀) a =
      (paperAmbiguityUpper (marginalObservedLaw P V a) f φ
        (DivergenceV3.radius f (truePropensity P V a))).toReal := by
    have hObs : ∀ᵐ w ∂P, |φ (V 0 w).2| ≤ F ∧ marginalArg φ θ₀ (margObs (V 0 w)) ∈ I :=
      (hSample 0).mono fun _ hw => ⟨hw.1, hw.2 θ₀ hOpt₀.1⟩
    have h := populationMarginalEndpoint_eq_paperAmbiguityUpper P V (hMeas 0) f hf φ hφ θ₀ a
      (hc.trans_le (hTrue a).1) (hη a) hI hConj hFin hF hObs (hAtt a)
    simpa only [EReal.toReal_coe] using congrArg EReal.toReal h
  simpa only [hEndpoint] using eq60_marginal_def9_iid P V hMeas hInd hIdent
    (conjugate f) (measurable_ereal_conjugate f) φ hφ (DivergenceV3.radius f) fit
    hI hConj hc hM hF hRmax hTrue hBLip hBmax hPar hSample hOpt₀ hOpt hDev
    hNear h₀Near hSep hHess

end

#print axioms eq60_marginal_def9_iid_paperAmbiguityUpper

end ITBoundArxivV3Terms.RatesV3


open Set Filter ITBoundArxivV3Terms DivergenceV3
open scoped Topology

noncomputable section
namespace ITBoundV4ConjugateCalculations

theorem kl_perspective_formula {s : ℝ} (hs : 0 < s) :
    ConvexDualV3.perspective kl s = -Real.log s := by
  unfold ConvexDualV3.perspective kl
  rw [one_div, Real.log_inv]
  field_simp

theorem kl_objective_derivative (t : ℝ) {s : ℝ} (hs : 0 < s) :
    HasDerivAt (fun x => x * t + Real.log x) (t + 1/s) s := by
  have h := ((hasDerivAt_id' s).mul_const t).add (Real.hasDerivAt_log hs.ne')
  convert h using 1
  simp [one_div]

theorem hellinger_objective_derivative (t s : ℝ) :
    HasDerivAt (fun x => (t - 1/2)*x^2 + x - 1/2) (2 * (t - 1/2) * s + 1) s := by
  have h := ((((hasDerivAt_id' s).pow 2).const_mul (t - 1/2)).add (hasDerivAt_id' s)).sub_const (1/2)
  convert h using 1
  simp
  ring

theorem hellinger_stationary_value {t : ℝ} (ht : t < 1/2) :
    let s := 1/(1 - 2*t)
    (2 * (t - 1/2) * s + 1 = 0) ∧ (t - 1/2)*s^2 + s - 1/2 = t/(1 - 2*t) := by
  dsimp
  let d := 1 - 2 * t
  have hz : d ≠ 0 := by dsimp [d]; linarith
  have hlin : t - 1/2 = -d/2 := by dsimp [d]; ring
  have ht' : t = (1-d)/2 := by dsimp [d]; ring
  change (2*(t-1/2)*(1/d)+1=0) ∧ (t-1/2)*(1/d)^2+1/d-1/2=t/d
  rw [hlin, ht']
  constructor
  · field_simp
    ring
  · field_simp
    ring

theorem chi_square_objective_formula (t : ℝ) {s : ℝ} (hs : 0 < s) :
    s*t - (1/2) * (1/s - 2 + s) = 1 + s * (t - 1/2) - 1/(2*s) := by
  field_simp
  ring

theorem chi_square_objective_derivative (t : ℝ) {s : ℝ} (hs : 0 < s) :
    HasDerivAt (fun x => 1 + x*(t - 1/2) - 1/(2*x)) ((t - 1/2) + 1/(2*s^2)) s := by
  have hinv := (hasDerivAt_inv hs.ne').const_mul (1/2 : ℝ)
  have h := (((hasDerivAt_id' s).mul_const (t - 1/2)).const_add 1).sub hinv
  convert h using 1
  · funext x
    simp only [Pi.sub_apply]
    ring
  · field_simp
    ring

theorem chi_square_stationary_value {t : ℝ} (ht : t < 1/2) :
    let s := 1 / Real.sqrt (1 - 2*t)
    ((t - 1/2) + 1/(2*s^2) = 0) ∧
      1 + s*(t - 1/2) - 1/(2*s) = 1 - Real.sqrt (1 - 2*t) := by
  dsimp
  let a := Real.sqrt (1 - 2*t)
  have ha : 0 < a := Real.sqrt_pos.mpr (by linarith)
  have ha₂ : a^2 = 1 - 2*t := Real.sq_sqrt (by linarith)
  change ((t - 1/2) + 1/(2*(1/a)^2) = 0) ∧ 1 + (1/a)*(t - 1/2) - 1/(2*(1/a)) = 1 - a
  constructor <;> field_simp [ha.ne'] <;> nlinarith only [ha₂]

theorem tv_affine_objectives (t s : ℝ) :
    (1 ≤ s → s*t - |1-s|/2 = s*(t - 1/2) + 1/2) ∧
    (s ≤ 1 → s*t - |1-s|/2 = s*(t + 1/2) - 1/2) := by
  constructor
  · intro h
    rw [abs_of_nonpos (sub_nonpos.mpr h)]
    ring
  · intro h
    rw [abs_of_nonneg (sub_nonneg.mpr h)]
    ring

theorem js_perspective_formula {s : ℝ} (hs : 0 < s) :
    ConvexDualV3.perspective js s =
      (s * Real.log s - (1+s) * Real.log (1+s) + (1+s) * Real.log 2) / 2 := by
  unfold ConvexDualV3.perspective js
  have hn : (1+s) ≠ 0 := by positivity
  have h2 : (2*s) ≠ 0 := by positivity
  rw [show (1/s+1)/2 = (1+s)/(2*s) by field_simp, Real.log_div hn h2,
    Real.log_mul (by norm_num : (2 : ℝ) ≠ 0) hs.ne', one_div, Real.log_inv]
  field_simp
  ring

theorem js_perspective_derivative {s : ℝ} (hs : 0 < s) :
    HasDerivAt (ConvexDualV3.perspective js) (1/2 * Real.log (2*s/(1+s))) s := by
  have h1 : 0 < 1 + s := by positivity
  have hi := hasDerivAt_id' s
  have hj := hi.const_add (1 : ℝ)
  have hlog := Real.hasDerivAt_log hs.ne'
  have hlog' := (Real.hasDerivAt_log h1.ne').comp s hj
  have ht := (((hi.mul hlog).sub (hj.mul hlog')).add (hj.mul_const (Real.log 2))).div_const 2
  have hd : HasDerivAt (fun x => (x * Real.log x - (1+x) * Real.log (1+x) +
      (1+x) * Real.log 2) / 2) (1/2 * Real.log (2*s/(1+s))) s := by
    convert ht using 1
    · rfl
    · simp only [one_mul, mul_one, Function.comp_apply, mul_inv_cancel₀ hs.ne', mul_inv_cancel₀ h1.ne']
      rw [Real.log_div (by positivity : 2*s ≠ 0) h1.ne',
        Real.log_mul (by norm_num : (2:ℝ) ≠ 0) hs.ne']
      ring
  apply hd.congr_of_eventuallyEq
  filter_upwards [eventually_gt_nhds hs] with x hx
  exact js_perspective_formula hx

theorem js_stationary_iff (t : ℝ) {s : ℝ} (hs : 0 < s) :
    2*t = Real.log (2*s/(1+s)) ↔ Real.exp (2*t) = 2*s/(1+s) := by
  have hr : 0 < 2*s/(1+s) := by positivity
  constructor
  · intro h
    rw [h, Real.exp_log hr]
  · intro h
    rw [← h, Real.log_exp]

theorem js_stationary_logs (t : ℝ) (ht : t < Real.log 2/2) :
    let z := Real.exp (2*t)
    let s := z/(2-z)
    Real.exp (2*t) * (1+s) = 2*s ∧
      Real.log s = Real.log z - Real.log (2-z) ∧
      Real.log (1+s) = Real.log 2 - Real.log (2-z) ∧
      ConvexDualV3.perspective js s = t * s + (1/2) * Real.log (2-z) := by
  let z := Real.exp (2*t)
  have hz : 0 < z := Real.exp_pos _
  have hz₂ : z < 2 := by
    rw [← Real.exp_log (by norm_num : 0 < (2 : ℝ))]
    apply Real.exp_lt_exp.mpr
    linarith
  have hm : 0 < 2-z := sub_pos.mpr hz₂
  let s := z/(2-z)
  have hs : 0 < s := div_pos hz hm
  have hS : 1+s = 2/(2-z) := by dsimp [s]; field_simp; linarith
  have h1 : Real.log s = Real.log z - Real.log (2-z) := Real.log_div hz.ne' hm.ne'
  have h2 : Real.log (1+s) = Real.log 2 - Real.log (2-z) := by
    rw [hS, Real.log_div (by norm_num) hm.ne']
  refine ⟨?_, h1, h2, ?_⟩
  · change z * (1+s) = 2*s
    rw [hS]
    unfold s
    ring
  · change ConvexDualV3.perspective js s = t*s + (1/2)*Real.log (2-z)
    rw [js_perspective_formula hs, h1, h2, show Real.log z = 2*t from Real.log_exp _]
    ring

theorem kl_stationary_value {t : ℝ} (ht : t < 0) :
    let s := -(1/t)
    0 < s ∧ (t + 1/s = 0) ∧ s*t + Real.log s = -1 - Real.log (-t) := by
  have htn : t ≠ 0 := ht.ne
  have hs : 0 < -(1/t) := neg_pos.mpr (one_div_neg.mpr ht)
  refine ⟨hs, ?_, ?_⟩
  · field_simp
    ring
  · have h1 : -(1/t) = 1/(-t) := by ring
    rw [h1, one_div, Real.log_inv]
    field_simp
    ring

theorem hellinger_perspective_formula {s : ℝ} (hs : 0 < s) :
    ConvexDualV3.perspective hellinger s = (1 - 2*Real.sqrt s + s) / 2 := by
  unfold ConvexDualV3.perspective hellinger
  let u := Real.sqrt s
  have hu : 0 < u := Real.sqrt_pos.mpr hs
  have hu₂ : u^2 = s := Real.sq_sqrt hs.le
  rw [Real.sqrt_div zero_le_one, Real.sqrt_one]
  change s * ((1/u - 1)^2 / 2) = (1-2*u+s)/2
  rw [← hu₂]
  field_simp [hu.ne']
  ring

theorem chi_square_perspective_formula {s : ℝ} (hs : 0 < s) :
    ConvexDualV3.perspective chiSquared s = (1-s)^2/(2*s) ∧
      (1-s)^2/(2*s) = (1/2)*(1/s-2+s) := by
  unfold ConvexDualV3.perspective chiSquared
  constructor
  · field_simp [hs.ne']
  · field_simp [hs.ne']
    ring

theorem tv_perspective_formula {s : ℝ} (hs : 0 < s) :
    ConvexDualV3.perspective tv s = |1-s|/2 := by
  unfold ConvexDualV3.perspective tv
  rw [show 1/s-1 = (1-s)/s by field_simp, abs_div, abs_of_pos hs]
  field_simp

theorem chi_square_unique_objective_maximizer {t s : ℝ} (ht : t < 1/2) (hs : 0 < s) :
    let a := Real.sqrt (1 - 2*t)
    1 + s*(t - 1/2) - 1/(2*s) ≤ 1-a ∧
      (1 + s*(t - 1/2) - 1/(2*s) = 1-a ↔ s = 1/a) := by
  let a := Real.sqrt (1 - 2*t)
  have ha : 0 < a := Real.sqrt_pos.mpr (by linarith)
  have ha₂ : a^2 = 1 - 2*t := Real.sq_sqrt (by linarith)
  have ht' : t-1/2 = -a^2/2 := by linarith only [ha₂]
  have hd : (1-a) - (1 + s*(t-1/2) - 1/(2*s)) = (a*s-1)^2/(2*s) := by
    rw [ht']
    field_simp
    ring
  have hn : 0 ≤ (a*s-1)^2/(2*s) := by positivity
  change _ ≤ 1-a ∧ (_ = 1-a ↔ s = 1/a)
  refine ⟨sub_nonneg.mp (hd ▸ hn), ?_⟩
  have hz : (1 + s*(t-1/2) - 1/(2*s) = 1-a) ↔ (1-a) - (1 + s*(t-1/2) - 1/(2*s)) = 0 :=
    ⟨fun h => sub_eq_zero.mpr h.symm, fun h => (sub_eq_zero.mp h).symm⟩
  rw [hz, hd, div_eq_zero_iff, or_iff_left (by positivity : 2*s ≠ 0),
    pow_eq_zero_iff (by norm_num), sub_eq_zero]
  exact (by rw [mul_comm a s, eq_div_iff ha.ne'])

theorem js_boundary_objective {s : ℝ} (hs : 0 < s) :
    s*(Real.log 2/2) - ConvexDualV3.perspective js s =
      (1/2)*(Real.log ((1+s)/2) + s*Real.log (1+1/s)) := by
  have hn : 1+s ≠ 0 := by positivity
  rw [js_perspective_formula hs, show 1+1/s = (1+s)/s by field_simp; ring,
    Real.log_div hn hs.ne', Real.log_div hn (by norm_num)]
  ring

#print axioms kl_perspective_formula
#print axioms kl_stationary_value
#print axioms hellinger_perspective_formula
#print axioms chi_square_perspective_formula
#print axioms chi_square_unique_objective_maximizer
#print axioms tv_perspective_formula
#print axioms js_boundary_objective

#print axioms kl_objective_derivative
#print axioms hellinger_objective_derivative
#print axioms hellinger_stationary_value
#print axioms chi_square_objective_derivative
#print axioms chi_square_stationary_value
#print axioms tv_affine_objectives
#print axioms js_perspective_derivative
#print axioms js_stationary_iff
#print axioms js_stationary_logs
end ITBoundV4ConjugateCalculations
end


open MeasureTheory Filter Set ITBoundArxivV3Terms
open scoped ENNReal Interval

noncomputable section
namespace ITBoundArxivV3Terms.RatesV3

theorem scalar_taylor_with_first_derivative (g : ℝ → ℝ) (d : ℝ)
    (hg : ContDiffOn ℝ 2 g (Icc 0 1)) (hd : HasDerivAt g d 0) :
    g 1 = g 0 + d + ∫ t in (0 : ℝ)..1, (1 - t) * iteratedDerivWithin 2 g (Icc 0 1) t := by
  have h := taylor_integral_remainder (f := g) (n := 1) (x₀ := 0) (x := 1)
    (by simpa [uIcc_of_le (zero_le_one' ℝ)] using hg)
  have hu := uniqueDiffOn_Icc (show (0 : ℝ) < 1 by norm_num)
  have hder := hd.hasDerivWithinAt.derivWithin
    (hu 0 (show (0 : ℝ) ∈ Icc 0 1 from ⟨le_rfl, zero_le_one⟩))
  rw [uIcc_of_le (zero_le_one' ℝ), taylorWithinEval_succ] at h
  have he : g 1 - (g 0 + d) =
      ∫ t in (0 : ℝ)..1, (1 - t) * iteratedDerivWithin 2 g (Icc 0 1) t := by
    simpa [taylor_within_zero_eval, taylorCoeffWithin, iteratedDerivWithin_one, hder,
      Nat.factorial] using h
  linarith only [he]

/-- Exact five-term population excess risk telescope used in both rate proofs. -/
theorem risk_excess_telescope {Θ : Type*} (R fittedRisk empiricalRisk : Θ → ℝ) (θ θ₀ : Θ) :
    R θ - R θ₀ =
      (R θ - fittedRisk θ) + (fittedRisk θ - empiricalRisk θ) +
      (empiricalRisk θ - empiricalRisk θ₀) + (empiricalRisk θ₀ - fittedRisk θ₀) +
      (fittedRisk θ₀ - R θ₀) := by
  ring

variable {Ω Θ : Type*} [MeasurableSpace Ω] (P : Measure Ω)
  (D : Set Θ) (empirical fittedPopulation : ℕ → Ω → Θ → ℝ)

def uniformErrorValues (n : ℕ) (ω : Ω) : Set ℝ :=
  (fun θ => |empirical n ω θ - fittedPopulation n ω θ|) '' D

def uniformErrorSup (n : ℕ) (ω : Ω) : ℝ :=
  sSup (uniformErrorValues D empirical fittedPopulation n ω)

omit [MeasurableSpace Ω] in
/-- The two sampling differences are bounded by twice the literal supremum
of the absolute empirical deviations. -/
theorem sampling_errors_le_twice_uniformErrorSup (n : ℕ) (ω : Ω) {θ θ₀ : Θ}
    (hθ : θ ∈ D) (hθ₀ : θ₀ ∈ D)
    (hB : BddAbove (uniformErrorValues D empirical fittedPopulation n ω)) :
    (fittedPopulation n ω θ - empirical n ω θ) +
      (empirical n ω θ₀ - fittedPopulation n ω θ₀) ≤
      2 * uniformErrorSup D empirical fittedPopulation n ω := by
  have hx := le_csSup hB (mem_image_of_mem (fun x => |empirical n ω x - fittedPopulation n ω x|) hθ)
  have h0 := le_csSup hB (mem_image_of_mem (fun x => |empirical n ω x - fittedPopulation n ω x|) hθ₀)
  rw [abs_sub_comm] at hx
  unfold uniformErrorSup
  exact (add_le_add ((le_abs_self _).trans hx) ((le_abs_self _).trans h0)).trans_eq (by ring)

/-- The literal supremum is bounded on a high-probability event and is
Oₚ at the stated uniform-law rate. -/
theorem uniformErrorSup_rate {a : ℕ → ℝ} (hD : D.Nonempty)
    (hdev : UniformDeviation P D empirical fittedPopulation a) :
    HighProbability P (fun n => {ω | BddAbove (uniformErrorValues D empirical fittedPopulation n ω)}) ∧
      Op P (uniformErrorSup D empirical fittedPopulation) a := by
  have hPoint {C : ℝ} {n : ℕ} {ω : Ω} (h : ¬ ∃ θ ∈ D,
      C * a n < |empirical n ω θ - fittedPopulation n ω θ|) :
      BddAbove (uniformErrorValues D empirical fittedPopulation n ω) ∧
        |uniformErrorSup D empirical fittedPopulation n ω| ≤ C * a n := by
    have hall : ∀ θ ∈ D, |empirical n ω θ - fittedPopulation n ω θ| ≤ C * a n := by
      intro θ hθ
      exact le_of_not_gt (fun hlt => h ⟨θ, hθ, hlt⟩)
    have hab : ∀ z ∈ uniformErrorValues D empirical fittedPopulation n ω, z ≤ C * a n := by
      rintro _ ⟨θ, hθ, rfl⟩
      exact hall θ hθ
    have hbd : BddAbove (uniformErrorValues D empirical fittedPopulation n ω) := ⟨_, hab⟩
    have hnon : (uniformErrorValues D empirical fittedPopulation n ω).Nonempty :=
      hD.image _
    have hpos : 0 ≤ uniformErrorSup D empirical fittedPopulation n ω := by
      obtain ⟨θ, hθ⟩ := hD
      exact (abs_nonneg (empirical n ω θ - fittedPopulation n ω θ)).trans
        (le_csSup hbd (mem_image_of_mem _ hθ))
    refine ⟨hbd, ?_⟩
    rw [abs_of_nonneg hpos]
    exact csSup_le hnon hab
  constructor
  · intro ε hε
    obtain ⟨C, _, N, hN⟩ := hdev ε hε
    refine ⟨N, fun n hn => (measure_mono ?_).trans (hN n hn)⟩
    intro ω hω
    by_contra hBad
    exact hω (hPoint hBad).1
  · intro ε hε
    obtain ⟨C, hC, N, hN⟩ := hdev ε hε
    refine ⟨C, hC, N, fun n hn => (measure_mono ?_).trans (hN n hn)⟩
    intro ω hω
    by_contra hBad
    exact (not_lt.mpr (hPoint hBad).2) hω

/-- The absolute drift of both fitted-score risk evaluations combines
without changing the number of terms in the manuscript telescope. -/
theorem two_nuisance_errors_le (R fittedRisk : Θ → ℝ) {θ θ₀ : Θ} {c : ℝ}
    (hθ : |fittedRisk θ - R θ| ≤ c) (hθ₀ : |fittedRisk θ₀ - R θ₀| ≤ c) :
    |R θ - fittedRisk θ| + |fittedRisk θ₀ - R θ₀| ≤ 2 * c := by
  rw [abs_sub_comm (R θ)]
  exact (add_le_add hθ hθ₀).trans_eq (by ring)

theorem population_excess_risk_rate {θ₀ : Θ} {R : Θ → ℝ} (fit : ℕ → Ω → Θ)
    (E : ℕ → Set Ω) (δ : ℕ → Ω → ℝ) {a b : ℕ → ℝ}
    (ha : ∀ n, 0 ≤ a n) (hb : ∀ n, 0 ≤ b n) (hE : HighProbability P E)
    (hMin : IsRiskMin D R θ₀)
    (hFit : ∀ n ω, ω ∈ E n → IsRiskMin D (empirical n ω) (fit n ω))
    (hdev : UniformDeviation P D empirical fittedPopulation a) (hδ : Op P δ b)
    (hd : ∀ n ω, ω ∈ E n → ∀ θ ∈ D, |fittedPopulation n ω θ - R θ| ≤ |δ n ω|) :
    Op P (fun n ω => R (fit n ω) - R θ₀) (fun n => a n + b n) := by
  obtain ⟨hbd, hs⟩ := uniformErrorSup_rate P D empirical fittedPopulation ⟨θ₀, hMin.1⟩ hdev
  have hδabs : Op P (fun n ω => |δ n ω|) b := by simpa only [Op, abs_abs] using hδ
  have hsum := Op_add ha hb hs hδabs
  apply Op_dominate_on (hp_inter hE hbd) hsum (show (0 : ℝ) < 2 by norm_num)
  intro n ω hw
  have hf := hFit n ω hw.1
  have hsmp := sampling_errors_le_twice_uniformErrorSup D empirical fittedPopulation n ω hf.1 hMin.1 hw.2
  have hnuis := two_nuisance_errors_le R (fittedPopulation n ω)
    (hd n ω hw.1 _ hf.1) (hd n ω hw.1 _ hMin.1)
  have mid := hf.2 θ₀ hMin.1
  have hpos := hMin.2 _ hf.1
  have ht := risk_excess_telescope R (fittedPopulation n ω) (empirical n ω) (fit n ω) θ₀
  rw [abs_of_nonneg (sub_nonneg.mpr hpos)]
  linarith only [ht, hsmp, hnuis, mid, le_abs_self (R (fit n ω) - fittedPopulation n ω (fit n ω)),
    le_abs_self (fittedPopulation n ω θ₀ - R θ₀),
    le_abs_self (uniformErrorSup D empirical fittedPopulation n ω + |δ n ω|)]

theorem conditional_population_excess_risk_rate {θ₀ : Θ} {R : Θ → ℝ}
    (fit : ℕ → Ω → Θ) (E : ℕ → Set Ω) (propensityError : ℕ → Ω → ℝ)
    (r : ℕ → ℝ) {C : ℝ} (hC : 0 ≤ C) (hr : ∀ n, 0 ≤ r n)
    (hE : HighProbability P E) (hMin : IsRiskMin D R θ₀)
    (hFit : ∀ n ω, ω ∈ E n → IsRiskMin D (empirical n ω) (fit n ω))
    (hdev : UniformDeviation P D empirical fittedPopulation inverseSquareRoot)
    (hProp : Op P propensityError r)
    (hd : ∀ n ω, ω ∈ E n → ∀ θ ∈ D,
      |fittedPopulation n ω θ - R θ| ≤ C * propensityError n ω ^ 2) :
    Op P (fun n ω => R (fit n ω) - R θ₀)
      (fun n => inverseSquareRoot n + (r n)^2) := by
  let δ := fun n ω => C * propensityError n ω ^ 2
  have hδ : Op P δ (fun n => (r n)^2) := Op_mul_const hC (Op_square hr hProp)
  refine population_excess_risk_rate P D empirical fittedPopulation fit E δ
    inverseSquareRoot_nonneg (fun n => sq_nonneg (r n)) hE hMin hFit hdev hδ ?_
  intro n ω hw θ hθ
  exact (hd n ω hw θ hθ).trans (le_abs_self _)

theorem marginal_population_excess_risk_rate {θ₀ : Θ} {R : Θ → ℝ}
    (fit : ℕ → Ω → Θ) (E : ℕ → Set Ω) (propensityError : ℕ → Ω → ℝ)
    {C : ℝ} (hC : 0 ≤ C)
    (hE : HighProbability P E) (hMin : IsRiskMin D R θ₀)
    (hFit : ∀ n ω, ω ∈ E n → IsRiskMin D (empirical n ω) (fit n ω))
    (hdev : UniformDeviation P D empirical fittedPopulation inverseSquareRoot)
    (hProp : Op P propensityError inverseSquareRoot)
    (hd : ∀ n ω, ω ∈ E n → ∀ θ ∈ D,
      |fittedPopulation n ω θ - R θ| ≤ C * |propensityError n ω|) :
    Op P (fun n ω => R (fit n ω) - R θ₀) inverseSquareRoot := by
  let δ := fun n ω => C * |propensityError n ω|
  have hPA : Op P (fun n ω => |propensityError n ω|) inverseSquareRoot := by
    simpa only [Op, abs_abs] using hProp
  have hδ : Op P δ inverseSquareRoot := Op_mul_const hC hPA
  have h := population_excess_risk_rate P D empirical fittedPopulation fit E δ
    inverseSquareRoot_nonneg inverseSquareRoot_nonneg hE hMin hFit hdev hδ
    (fun n ω hw θ hθ => (hd n ω hw θ hθ).trans (le_abs_self _))
  refine Op_scale_dominate (K := 2) (by norm_num) h (fun n => ?_)
  rw [two_mul]

#print axioms conditional_population_excess_risk_rate
#print axioms marginal_population_excess_risk_rate

#print axioms scalar_taylor_with_first_derivative
#print axioms risk_excess_telescope
#print axioms sampling_errors_le_twice_uniformErrorSup
#print axioms uniformErrorSup_rate
#print axioms two_nuisance_errors_le
#print axioms population_excess_risk_rate
end ITBoundArxivV3Terms.RatesV3
end


open ITBoundArxivV3Terms DivergenceV3

noncomputable section
namespace ITBoundV4ConjugateCalculations

/-- Each intermediate algebraic equality in Appendix B's JS radius display. -/
theorem js_radius_display_chain {e : ℝ} (he : 0 < e) :
    let a := e/2 * ((1/e)*Real.log (1/e) - (1/e+1)*Real.log ((1+e)/(2*e))) +
        (1-e)/2*Real.log 2
    let b := (1/2)*(-Real.log e-(1+e)*Real.log ((1+e)/(2*e))+(1-e)*Real.log 2)
    let c := (1/2)*(-Real.log e-(1+e)*(Real.log (1+e)-Real.log e-Real.log 2) +
        Real.log 2-e*Real.log 2)
    let d := (1/2)*(-Real.log e-(1+e)*Real.log (1+e)+Real.log e+
        e*Real.log e+2*Real.log 2+e*Real.log 2-e*Real.log 2)
    let v := (1/2)*(e*Real.log e-(1+e)*Real.log (1+e)+2*Real.log 2)
    radius js e = a ∧ a = b ∧ b = c ∧ c = d ∧ d = v ∧
      v = (1/2)*Real.log (4*(e^e)/((1+e)^(1+e))) := by
  have hn : 1+e ≠ 0 := by positivity
  have h2e : 2*e ≠ 0 := by positivity
  have h1 : (1/e+1)/2 = (1+e)/(2*e) := by field_simp
  dsimp
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩
  · unfold radius js
    simp only [h1, zero_add, Real.log_zero, mul_zero, zero_sub, one_mul]
    have hLog : Real.log ((1 : ℝ)/2) = -Real.log 2 := by rw [one_div, Real.log_inv]
    rw [hLog]
    ring
  · rw [one_div, Real.log_inv]
    field_simp
  · rw [Real.log_div hn h2e, Real.log_mul (by norm_num : (2 : ℝ) ≠ 0) he.ne']
    ring
  · ring
  · ring
  · have hn' : 0 < 1+e := by positivity
    rw [Real.log_div (by positivity) (by positivity), Real.log_mul (by norm_num) (by positivity),
      Real.log_rpow he, Real.log_rpow hn']
    have h4 : Real.log (4 : ℝ) = 2 * Real.log 2 := by
      rw [show (4 : ℝ) = 2^2 by norm_num, Real.log_pow]
      norm_num
    rw [h4]
    ring

#print axioms js_radius_display_chain
end ITBoundV4ConjugateCalculations
end

open Set Filter ITBoundArxivV3Terms DivergenceV3
open scoped Topology

noncomputable section
namespace ITBoundV4ConjugateCalculations

theorem hellinger_perspective_middle {s : ℝ} (hs : 0 < s) :
    ConvexDualV3.perspective hellinger s =
      (1/2) * s * (1/s - 2/Real.sqrt s + 1) := by
  rw [hellinger_perspective_formula hs]
  let u := Real.sqrt s
  have hu : 0 < u := Real.sqrt_pos.mpr hs
  have hu₂ : u^2 = s := Real.sq_sqrt hs.le
  change (1-2*u+s)/2 = (1/2)*s*(1/s-2/u+1)
  rw [← hu₂]
  field_simp [hu.ne']

theorem chi_square_stationary_substitution {t : ℝ} (ht : t < 1/2) :
    let a := Real.sqrt (1 - 2*t)
    let s := 1/a
    1 + s*(t - 1/2) - 1/(2*s) = 1 - a/2 - a/2 := by
  let a := Real.sqrt (1 - 2*t)
  have ha : 0 < a := Real.sqrt_pos.mpr (by linarith)
  have ha₂ : a^2 = 1 - 2*t := Real.sq_sqrt (by linarith)
  have ht' : t-1/2 = -a^2/2 := by linarith only [ha₂]
  change 1 + (1/a)*(t-1/2) - 1/(2*(1/a)) = 1 - a/2 - a/2
  rw [ht']
  field_simp [ha.ne']
  ring

theorem js_stationary_solution {t s : ℝ} (hs : 0 < s)
    (h : Real.exp (2*t) * (1+s) = 2*s) :
    s = Real.exp (2*t)/(2-Real.exp (2*t)) := by
  have hm : (2 - Real.exp (2*t)) * s = Real.exp (2*t) := by linarith only [h]
  have hmPos : 0 < (2 - Real.exp (2*t)) * s := by
    rw [hm]
    exact Real.exp_pos _
  have hp : 0 < 2 - Real.exp (2*t) := pos_of_mul_pos_left hmPos hs.le
  apply (eq_div_iff hp.ne').mpr
  simpa only [mul_comm s (2 - Real.exp (2*t))] using hm

theorem js_stationary_value_intermediate (t : ℝ) (ht : t < Real.log 2/2) :
    let z := Real.exp (2*t)
    let s := z/(2-z)
    ConvexDualV3.perspective js s = (s * Real.log z + Real.log (2-z)) / 2 := by
  have h := (js_stationary_logs t ht).2.2.2
  dsimp at h ⊢
  rw [h, Real.log_exp]
  ring

#print axioms hellinger_perspective_middle
#print axioms chi_square_stationary_substitution
#print axioms js_stationary_solution
#print axioms js_stationary_value_intermediate
end ITBoundV4ConjugateCalculations
end


open MeasureTheory Set Filter ITBoundArxivV3Terms
open scoped ENNReal

noncomputable section
namespace ITBoundV4AdditionalDisplays

private theorem ordered_measure_test_difference {Y : Type*} [MeasurableSpace Y]
    {μ ν : Measure Y} [IsFiniteMeasure μ] [IsFiniteMeasure ν]
    {g : Y → ℝ} {L : ℝ} (hm : μ ≤ ν)
    (hμ : Integrable g μ) (hν : Integrable g ν)
    (hB : ∀ y, 0 ≤ g y ∧ g y ≤ L) :
    0 ≤ (∫ y, g y ∂ν) - ∫ y, g y ∂μ ∧
    (∫ y, g y ∂ν) - (∫ y, g y ∂μ) ≤ L * (ν.real univ - μ.real univ) := by
  have hlo := integral_mono_measure hm (ae_of_all ν fun y => (hB y).1) hν
  have hup := integral_mono_measure hm (ae_of_all ν fun y => sub_nonneg.mpr (hB y).2)
    ((integrable_const L).sub hν)
  change (∫ y, L-g y ∂μ) ≤ ∫ y, L-g y ∂ν at hup
  rw [integral_sub (integrable_const _) hμ, integral_sub (integrable_const _) hν,
    integral_const, integral_const] at hup
  simp only [smul_eq_mul] at hup
  constructor
  · exact sub_nonneg.mpr hlo
  · linarith only [hup, mul_sub L (ν.real univ) (μ.real univ)]

/-- Appendix B D25 for arbitrary probability measures, via their Hahn
decomposition. Mathlib total variation is twice the manuscript convention. -/
theorem bounded_range_expectations_le_tv {Y : Type*} [MeasurableSpace Y]
    (P Q : Measure Y) [IsProbabilityMeasure P] [IsProbabilityMeasure Q]
    {f : Y → ℝ} {a b : ℝ} (hm : Measurable f) (hR : ∀ y, f y ∈ Icc a b) :
    |(∫ y, f y ∂P) - (∫ y, f y ∂Q)| ≤ (b-a) * (tvDist P Q / 2) := by
  let g := fun y => f y - a
  have hg : Measurable g := hm.sub_const _
  have hG (y : Y) : 0 ≤ g y ∧ g y ≤ b-a :=
    ⟨sub_nonneg.mpr (hR y).1, sub_le_sub_right (hR y).2 a⟩
  have hFInt (μ : Measure Y) [IsFiniteMeasure μ] : Integrable f μ := by
    refine Integrable.of_bound hm.aestronglyMeasurable (max |a| |b|) (ae_of_all _ fun y => ?_)
    rw [Real.norm_eq_abs]
    exact abs_le_max_abs_abs (hR y).1 (hR y).2
  have hInt (μ : Measure Y) [IsFiniteMeasure μ] : Integrable g μ :=
    (hFInt μ).sub (integrable_const _)
  have hdiff : (∫ y, g y ∂P) - (∫ y, g y ∂Q) = (∫ y, f y ∂P) - (∫ y, f y ∂Q) := by
    dsimp [g]
    rw [integral_sub (hFInt P) (integrable_const _), integral_sub (hFInt Q) (integrable_const _),
      integral_const, integral_const]
    simp [measureReal_def]
  rw [← hdiff]
  obtain ⟨E, hE⟩ := exists_isHahnDecomposition P Q
  obtain ⟨hS₀, hS⟩ := ordered_measure_test_difference hE.le_on (hInt (P.restrict E))
    (hInt (Q.restrict E)) hG
  obtain ⟨hC₀, hC⟩ := ordered_measure_test_difference hE.ge_on_compl
    (hInt (Q.restrict Eᶜ)) (hInt (P.restrict Eᶜ)) hG
  have hE' : P.real Eᶜ - Q.real Eᶜ = Q.real E - P.real E := by
    rw [probReal_compl_eq_one_sub hE.measurableSet, probReal_compl_eq_one_sub hE.measurableSet]
    ring
  have hM (μ : Measure Y) (S : Set Y) : (μ.restrict S).real univ = μ.real S := by
    simp [measureReal_def]
  rw [hM, hM] at hS hC
  rw [hE'] at hC
  rw [hE.tvDist_eq, hE']
  rw [← integral_add_compl hE.measurableSet (hInt P),
    ← integral_add_compl hE.measurableSet (hInt Q)]
  apply abs_le.mpr
  constructor <;> linarith only [hS₀,hS,hC₀,hC]

theorem infimum_negated_upper_step {F : Type*} (f : F → ℝ) [Nonempty F]
    (hb : BddBelow (range f)) :
    (∀ x, -f x ≤ -sInf (range f)) ∧ sInf (range f) ≤ -sSup (range (fun x => -f x)) := by
  have h (x : F) : -f x ≤ -sInf (range f) :=
    neg_le_neg (csInf_le hb (mem_range_self x))
  refine ⟨h, ?_⟩
  have hsup : sSup (range (fun x => -f x)) ≤ -sInf (range f) := by
    apply csSup_le (range_nonempty _)
    intro z hz
    obtain ⟨x, hx⟩ := hz
    rw [← hx]
    exact h x
  linarith

theorem infimum_epsilon_witness {F : Type*} (f : F → ℝ) [Nonempty F]
    (_hb : BddBelow (range f)) {ε : ℝ} (hε : 0 < ε) :
    ∃ x, f x ≤ sInf (range f) + ε := by
  obtain ⟨v, ⟨x, rfl⟩, hx⟩ := exists_lt_of_csInf_lt (range_nonempty f)
    (lt_add_of_pos_right _ hε)
  exact ⟨x, hx.le⟩

theorem negated_upper_epsilon_step {F : Type*} (f : F → ℝ) [Nonempty F]
    (hb : BddBelow (range f)) {ε : ℝ} (hε : 0 < ε) :
    ∃ x, -sInf (range f) - ε ≤ -f x ∧ -f x ≤ sSup (range (fun x => -f x)) := by
  obtain ⟨x, hx⟩ := infimum_epsilon_witness f hb hε
  have hB : BddAbove (range (fun x => -f x)) := by
    refine ⟨-sInf (range f), ?_⟩
    intro z hz
    obtain ⟨y, hy⟩ := hz
    rw [← hy]
    exact neg_le_neg (csInf_le hb (mem_range_self y))
  exact ⟨x, by linarith, le_csSup hB (mem_range_self x)⟩

theorem negated_upper_infimum_limit {F : Type*} (f : F → ℝ) [Nonempty F]
    (hb : BddBelow (range f)) :
    -sInf (range f) ≤ sSup (range (fun x => -f x)) := by
  by_contra! h
  let ε := (-sInf (range f) - sSup (range (fun x => -f x))) / 2
  have hε : 0 < ε := by dsimp [ε]; linarith
  obtain ⟨x, h₁, h₂⟩ := negated_upper_epsilon_step f hb hε
  dsimp [ε] at h₁
  linarith only [h, h₁, h₂]

#print axioms negated_upper_infimum_limit
#print axioms bounded_range_expectations_le_tv
#print axioms infimum_negated_upper_step
#print axioms infimum_epsilon_witness
#print axioms negated_upper_epsilon_step
end ITBoundV4AdditionalDisplays
end


open MeasureTheory Filter Set ITBoundArxivV3Terms DivergenceV3
open scoped ENNReal

noncomputable section
namespace ITBoundV4ExtendedDisplayedDivergences

variable {Y : Type*} [MeasurableSpace Y]

private theorem signed_integral_congr_ae (μ : Measure Y) {g h : Y → ℝ} (he : g =ᵐ[μ] h) :
    ConvexDualV3.extendedExpectation μ (fun y => (g y : EReal)) =
      ConvexDualV3.extendedExpectation μ (fun y => (h y : EReal)) := by
  simp only [ConvexDualV3.extendedExpectation, ← EReal.coe_neg, EReal.real_coe_toENNReal]
  rw [lintegral_congr_ae (he.mono fun _ h => congrArg ENNReal.ofReal h),
    lintegral_congr_ae (he.mono fun _ h => congrArg (fun z => ENNReal.ofReal (-z)) h)]

private theorem lintegral_ofReal_density_mul {P Q : Measure Y}
    [IsProbabilityMeasure P] [SigmaFinite Q] (hPQ : P ≪ Q) {g : Y → ℝ} (hg : Measurable g) :
    (∫⁻ y, ENNReal.ofReal (density P Q y * g y) ∂Q) =
      ∫⁻ y, ENNReal.ofReal (g y) ∂P := by
  rw [← lintegral_rnDeriv_mul hPQ hg.ennreal_ofReal.aemeasurable]
  apply lintegral_congr_ae
  filter_upwards [Measure.rnDeriv_ne_top P Q] with y hy
  unfold density
  rw [ENNReal.ofReal_mul ENNReal.toReal_nonneg, ENNReal.ofReal_toReal hy]

theorem signed_weight_change_measure {P Q : Measure Y} [IsProbabilityMeasure P] [SigmaFinite Q]
    (hPQ : P ≪ Q) {g : Y → ℝ} (hg : Measurable g) :
    ConvexDualV3.extendedExpectation Q (fun y => ((density P Q y * g y : ℝ) : EReal)) =
      ConvexDualV3.extendedExpectation P (fun y => (g y : EReal)) := by
  have hpos := lintegral_ofReal_density_mul hPQ hg
  have hneg := lintegral_ofReal_density_mul hPQ hg.neg
  simp only [ConvexDualV3.extendedExpectation, ← EReal.coe_neg, EReal.real_coe_toENNReal]
  rw [hpos]
  simp_rw [← mul_neg]
  simp only [Pi.neg_apply] at hneg
  rw [hneg]

/-- Definition 1, KL equalities including when KL is infinite. -/
theorem kl_displayed_extended_forms {P Q m : Measure Y} [IsProbabilityMeasure P]
    [IsProbabilityMeasure Q] [SigmaFinite m] (hPQ : P ≪ Q) (hPm : P ≪ m) (hQm : Q ≪ m) :
    PolicyMetricsV3.fdiv kl P Q =
      ConvexDualV3.extendedExpectation P (fun y => (Real.log (density P Q y) : EReal)) ∧
    ConvexDualV3.extendedExpectation P (fun y => (Real.log (density P Q y) : EReal)) =
      ConvexDualV3.extendedExpectation m
        (fun y => ((density P m y * Real.log (density P m y / density Q m y) : ℝ) : EReal)) := by
  have hDm : Measurable (density P Q) := (Measure.measurable_rnDeriv P Q).ennreal_toReal
  have hRat : Measurable (fun y => density P m y / density Q m y) :=
    (Measure.measurable_rnDeriv P m).ennreal_toReal.div
      (Measure.measurable_rnDeriv Q m).ennreal_toReal
  constructor
  · have h := signed_weight_change_measure hPQ (Real.measurable_log.comp hDm)
    simpa only [PolicyMetricsV3.fdiv, ConvexDualV3.extendedExpectation, kl, density,
      ← EReal.coe_neg, EReal.real_coe_toENNReal, Function.comp_apply] using h
  · calc
      _ = ConvexDualV3.extendedExpectation P
          (fun y => (Real.log (density P m y / density Q m y) : EReal)) := by
        apply signed_integral_congr_ae
        filter_upwards [hPQ.ae_le (Measure.rnDeriv_eq_div hPm hQm)] with y hy
        simp only [density, hy, ENNReal.toReal_div]
      _ = _ := (signed_weight_change_measure hPm (Real.measurable_log.comp hRat)).symm

/-- Definition 1, the Pearson form also includes an infinite squared integral. -/
theorem chi_square_displayed_extended_forms {P Q m : Measure Y} [IsProbabilityMeasure P]
    [IsProbabilityMeasure Q] [SigmaFinite m] (hPm : P ≪ m) (hQm : Q ≪ m) :
    PolicyMetricsV3.fdiv chiSquared P Q =
      ((∫⁻ y, ENNReal.ofReal ((1/2) * ((density P m y - density Q m y)^2 / density Q m y))
        ∂m) : EReal) := by
  let g := fun y => chiSquared (density P m y / density Q m y)
  have hg : Measurable g := by
    unfold g chiSquared density
    exact ((((Measure.measurable_rnDeriv P m).ennreal_toReal.div
      (Measure.measurable_rnDeriv Q m).ennreal_toReal).sub_const _).pow_const _).div_const _
  have hD : PolicyMetricsV3.fdiv chiSquared P Q =
      ConvexDualV3.extendedExpectation Q (fun y => (chiSquared (density P Q y) : EReal)) := by
    simp only [PolicyMetricsV3.fdiv, ConvexDualV3.extendedExpectation, density,
      ← EReal.coe_neg, EReal.real_coe_toENNReal]
  rw [hD, signed_integral_congr_ae Q (h := g) ?_,
    ← signed_weight_change_measure hQm hg]
  · have hn (y : Y) : 0 ≤ density Q m y * g y :=
      mul_nonneg ENNReal.toReal_nonneg (div_nonneg (sq_nonneg _) (by norm_num))
    simp only [ConvexDualV3.extendedExpectation, EReal.real_coe_toENNReal, ← EReal.coe_neg]
    simp_rw [ENNReal.ofReal_eq_zero.mpr (neg_nonpos.mpr (hn _)), lintegral_zero, EReal.coe_ennreal_zero,
      sub_zero]
    apply congrArg (fun x : ℝ≥0∞ => (x : EReal))
    apply lintegral_congr
    intro y
    apply congrArg ENNReal.ofReal
    let p := density P m y
    let q := density Q m y
    change q*((p/q-1)^2/2) = (1/2)*((p-q)^2/q)
    by_cases hq : q = 0
    · simp [hq]
    · field_simp
  · filter_upwards [Measure.rnDeriv_eq_div hPm hQm] with y hy
    simp only [g, density, hy, ENNReal.toReal_div]

#print axioms signed_weight_change_measure
#print axioms kl_displayed_extended_forms
#print axioms chi_square_displayed_extended_forms
end ITBoundV4ExtendedDisplayedDivergences
end


open MeasureTheory Filter Set ProbabilityTheory ITBoundArxivV3Terms DivergenceV3
open scoped ENNReal NNReal

noncomputable section
namespace ITBoundV4FurtherDisplayedEquations

theorem reciprocal_le_iff_affine {f : ℝ → EReal} (r : ConvexDualV3.PosReal) (t v : ℝ)
    (h : f r.val ≠ ⊥) :
    ProofAudit.reciprocalObjective f t r ≤ (v : EReal) ↔
      ((t - v*r.val : ℝ) : EReal) ≤ f r.val := by
  unfold ProofAudit.reciprocalObjective
  generalize f r.val = z at h ⊢
  induction z using EReal.rec with
  | bot => exact (h rfl).elim
  | top => simp [sub_eq_add_neg, EReal.coe_mul_bot_of_pos (inv_pos.mpr r.property)]
  | coe x =>
    rw [← EReal.coe_sub, ← EReal.coe_mul, EReal.coe_le_coe_iff, EReal.coe_le_coe_iff,
      one_div_mul_eq_div, div_le_iff₀ r.property]
    constructor <;> intro h' <;> linarith

theorem hellinger_le_half_log_propensity_from_mixture {Y : Type*} [MeasurableSpace Y]
    (P Q : Measure Y) [IsProbabilityMeasure P] [IsProbabilityMeasure Q]
    {e : ℝ≥0} (he : 0 < e) (hm : StructuralMixture e P Q) :
    ∃ hH : CanIntegrate P Q hellinger, fDivergence P Q hellinger hH ≤ -Real.log (e : ℝ) / 2 := by
  let hH := ITBoundV4Conditional.convex_canIntegrate_of_structuralMixture
    ITBoundV4Corollaries.hellinger_isGenerator he hm
  let hKL := ITBoundV4Conditional.convex_canIntegrate_of_structuralMixture kl_isGenerator he hm
  have heR : 0 < (e : ℝ) := by exact_mod_cast he
  have hle := radius_bound kl kl_isGenerator he hm hKL
  rw [ITBoundV4Corollaries.kl_radius_exact heR] at hle
  exact ⟨hH, (hellinger_le_half_kl P Q hH hKL).trans
    (div_le_div_of_nonneg_right hle (by norm_num))⟩

theorem scm_conditional_causal_interval {U X Y E₀ E₁ E₂ E₃ : Type*}
    [MeasurableSpace U] [MeasurableSpace X] [MeasurableSpace Y] [StandardBorelSpace Y] [Nonempty Y]
    [MeasurableSpace E₀] [MeasurableSpace E₁] [MeasurableSpace E₂] [MeasurableSpace E₃]
    (M : CausalV3.SCM U X Y E₀ E₁ E₂ E₃) (a : Bool) {f : ℝ → ℝ}
    (hf : IsGenerator f) (φ : Y → ℝ) (hφ : Measurable φ) :
    ∀ᵐ x ∂M.exogenousLaw.map M.covariate, 0 < M.propensity a x →
      M.Q a x ≪ M.P a x → BoundsV3.EssentiallyBoundedTarget (M.P a x) φ →
      let S := ConvexDualV3.paperAmbiguity (M.P a x) f (radius f (M.propensity a x))
      M.Q a x ∈ S ∧ Integrable φ (M.Q a x) ∧
        BoundsV3.lower S φ ≤ (BoundsV3.expect (M.Q a x) φ : EReal) ∧
        (BoundsV3.expect (M.Q a x) φ : EReal) ≤
          ConvexDualV3.paperAmbiguityUpper (M.P a x) f φ (radius f (M.propensity a x)) := by
  filter_upwards [ITBoundV4Conditional.scm_conditional_divergence_radius M a f hf] with x hx
  intro he hQP hb
  obtain ⟨h, hle⟩ := hx he
  let S := ConvexDualV3.paperAmbiguity (M.P a x) f (radius f (M.propensity a x))
  let : IsMarkovKernel (M.interventionalKernel a) := by
    unfold CausalV3.SCM.interventionalKernel
    infer_instance
  let : IsProbabilityMeasure (M.Q a x) := by
    unfold CausalV3.SCM.Q
    infer_instance
  have hext : ConvexDualV3.extendedExpectation (M.Q a x)
      (fun y => (f (BoundsV3.density (M.Q a x) (M.P a x) y) : EReal)) =
        (fDivergence (M.P a x) (M.Q a x) f h : EReal) :=
    ConvexDualV3.extendedExpectation_coe_eq_integral _ _ h.2
  have hQ : M.Q a x ∈ S := ⟨inferInstance, h.1, hQP, hext.trans_le (EReal.coe_le_coe_iff.mpr hle)⟩
  have hi : Integrable φ (M.Q a x) :=
    BoundsV3.essentiallyBoundedTarget_integrable_ac hφ hb hQP
  refine ⟨hQ, hi, (BoundsV3.mem_interval hQ hi).1, ?_⟩
  exact le_sSup ⟨M.Q a x, hQ, rfl⟩

theorem log_affinity_exp_comparison_iff {k b : ℝ} (hb : 0 < b) :
    -k/2 ≤ Real.log b ↔ 1 - b ≤ 1 - Real.exp (-k/2) := by
  calc
    _ ↔ Real.exp (-k/2) ≤ Real.exp (Real.log b) := Real.exp_le_exp.symm
    _ ↔ Real.exp (-k/2) ≤ b := by rw [Real.exp_log hb]
    _ ↔ _ := (sub_le_sub_iff_left 1).symm

#print axioms log_affinity_exp_comparison_iff
#print axioms reciprocal_le_iff_affine
#print axioms hellinger_le_half_log_propensity_from_mixture
#print axioms scm_conditional_causal_interval
end ITBoundV4FurtherDisplayedEquations
end


namespace ITBoundArxivV3Terms.DivergenceV3
open MeasureTheory ProbabilityTheory Filter
open scoped ENNReal
noncomputable section

variable {Y : Type*} [MeasurableSpace Y] (P : Measure Y) [IsProbabilityMeasure P]

/-- Appendix B D03: real mass of a measurable set under the conditioned law. -/
theorem conditionalEvent_setIntegral_density (E B : Set Y) (hB : MeasurableSet B) :
    (cond P E).real B = ∫ y in B, density (cond P E) P y ∂P := by
  have hAC : cond P E ≪ P := by
    unfold ProbabilityTheory.cond
    exact (Measure.restrict_le_self (s := E)).absolutelyContinuous.smul_left _
  have h := setIntegral_toReal_rnDeriv_mul hAC (f := fun _ : Y => (1 : ℝ)) hB
  simpa [density, integral_const, Measure.restrict_apply_univ, Measure.real] using h.symm

/-- Appendix B D04: the explicit conditional-density normalization on a measurable set. -/
theorem conditionalEvent_setIntegral_indicator_chain (E B : Set Y) (hE : MeasurableSet E)
    (hB : MeasurableSet B) (hp : P E ≠ 0) :
    (∫ y in B, E.indicator (fun _ => 1 / P.real E) y ∂P) =
      (1 / P.real E) * P.real (B ∩ E) ∧
    (1 / P.real E) * P.real (B ∩ E) = P.real (B ∩ E) / P.real E ∧
    P.real (B ∩ E) / P.real E = (cond P E).real B := by
  have hQ : (cond P E).real B = (1 / P.real E) * P.real (B ∩ E) := by
    simp only [Measure.real, ProbabilityTheory.cond_apply hE, ENNReal.toReal_mul,
      ENNReal.toReal_inv, one_div, Set.inter_comm E B]
  have hRatio : (1 / P.real E) * P.real (B ∩ E) = P.real (B ∩ E) / P.real E := by
    rw [one_div, div_eq_mul_inv, mul_comm]
  refine ⟨?_, hRatio, (hQ.trans hRatio).symm⟩
  calc
    _ = ∫ y in B, density (cond P E) P y ∂P :=
      integral_congr_ae (ae_restrict_of_ae (density_cond_event P hE hp).symm)
    _ = (cond P E).real B := (conditionalEvent_setIntegral_density P E B hB).symm
    _ = _ := hQ

end
end ITBoundArxivV3Terms.DivergenceV3

#print axioms ITBoundArxivV3Terms.DivergenceV3.conditionalEvent_setIntegral_density
#print axioms ITBoundArxivV3Terms.DivergenceV3.conditionalEvent_setIntegral_indicator_chain



namespace ITBoundArxivV3Terms.V4DriftAudit

open MeasureTheory ProbabilityTheory Set Filter
open scoped ProbabilityTheory Topology

noncomputable section

variable {A X Y : Type*} [Fintype A] [DecidableEq A]
  [MeasurableSpace A] [MeasurableSingletonClass A] [MeasurableSpace X] [MeasurableSpace Y]
  (μ : Measure X) [IsProbabilityMeasure μ] (γ : Kernel X A) [IsMarkovKernel γ]
  (κ : Kernel (X × A) Y) [IsMarkovKernel κ]

local notation "J" => ((μ ⊗ₘ γ) ⊗ₘ κ)
local notation "Z" => ((X × A) × Y)

/-- Appendix B D67: the exact selected-arm expectation minus the covariate
expectation, then two identical covariate expectations, then zero. -/
theorem lemma1_total_derivative_display_chain
    (B B' B₂ gStar : ℝ → ℝ) (φ : Y → ℝ) (h u d : RiskV3.Nuisance A X)
    {l r ε D : ℝ} (hl : 0 ≤ l) (hlr : l ≤ r) (hr : r ≤ 1) (hε : 0 < ε)
    (hB : ∀ z ∈ Icc l r, HasDerivAt B (B' z) z)
    (hB' : ∀ z ∈ Icc l r, HasDerivAt B' (B₂ z) z)
    (hB₂ : ContinuousOn B₂ (Icc l r))
    (hm : ∀ a, Measurable (h a)) (hdm : ∀ a, Measurable (d a))
    (hd : ∀ᵐ x ∂μ, ∀ a, |d a x| ≤ D)
    (hW : Integrable (fun x => ∑ a, RiskV3.scale h a x) μ)
    (hPath : ∀ t : ℝ, |t| < ε →
      ∀ᵐ x ∂μ, ∀ a, RiskV3.perturb (trueScore γ) d t a x ∈ Icc l r)
    (hLoss : Integrable (fun z : Z =>
      RiskV3.dualLoss B gStar φ h u (trueScore γ) (V4RiskAudit.asObs z)) J) :
    let selected := ∫ z : Z,
      RiskV3.scale h z.1.2 z.1.1 * B' (trueScore γ z.1.2 z.1.1) * d z.1.2 z.1.1 ∂J
    let centered := ∫ x, ∑ a, trueScore γ a x * RiskV3.scale h a x *
      B' (trueScore γ a x) * d a x ∂μ
    HasDerivAt (fun t =>
      jointRisk μ γ κ B B' gStar φ h u (RiskV3.perturb (trueScore γ) d t))
      (selected - centered) 0 ∧
    selected - centered = centered - centered ∧ centered - centered = 0 := by
  let H : RiskV3.Nuisance A X :=
    fun a x => RiskV3.scale h a x * B' (trueScore γ a x) * d a x
  let selected := ∫ z : Z, H z.1.2 z.1.1 ∂J
  let centered := ∫ x, ∑ a, trueScore γ a x * RiskV3.scale h a x *
    B' (trueScore γ a x) * d a x ∂μ
  change HasDerivAt (fun t =>
      jointRisk μ γ κ B B' gStar φ h u (RiskV3.perturb (trueScore γ) d t))
      (selected - centered) 0 ∧
    selected - centered = centered - centered ∧ centered - centered = 0
  have hB'c : ContinuousOn B' (Icc l r) :=
    fun z hz => (hB' z hz).continuousAt.continuousWithinAt
  have hInt := (lemma1_dualLoss_integral_hasDerivAt μ γ κ B B' gStar φ h u d
    hl hlr hr hε hB hB'c hm hdm hd hW hPath hLoss).1
  have hTower : selected = centered := by
    calc
      selected = ∫ x, ∑ a, trueScore γ a x * H a x ∂μ :=
        lemma1_selectedDerivative_tower μ γ κ H hInt
      _ = centered := by
        apply integral_congr_ae
        filter_upwards [] with x
        apply Finset.sum_congr rfl
        intro a _
        dsimp only [H]
        ring
  have hTotal := lemma1_jointRisk_from_stated_conditions μ γ κ B B' B₂ gStar φ
    h u d hl hlr hr hε hB hB' hB₂ hm hdm hd hW hPath hLoss
  refine ⟨?_, congrArg (fun x : ℝ => x - centered) hTower, sub_self _⟩
  rw [hTower, sub_self]
  exact hTotal

end
end ITBoundArxivV3Terms.V4DriftAudit
#print axioms ITBoundArxivV3Terms.V4DriftAudit.lemma1_total_derivative_display_chain



open MeasureTheory Filter Set ITBoundArxivV3Terms ConvexDualV3
open scoped ENNReal

noncomputable section
namespace ITBoundV4DualExpectation

private theorem affine_diff {c lam b : ℝ} (hl : 0 < lam) (x : EReal) :
    ((c : EReal) + (lam : EReal)*x) - ((c + lam*b : ℝ) : EReal) =
      (lam : EReal)*(x - (b : EReal)) := by
  induction x using EReal.rec with
  | bot => simp [EReal.mul_bot_of_pos (EReal.coe_pos.mpr hl), sub_eq_add_neg]
  | top => rw [EReal.mul_top_of_pos (EReal.coe_pos.mpr hl),
      EReal.add_top_of_ne_bot (EReal.coe_ne_bot c), EReal.top_sub (EReal.coe_ne_top (c+lam*b)),
      EReal.top_sub (EReal.coe_ne_top b), EReal.mul_top_of_pos (EReal.coe_pos.mpr hl)]
  | coe x =>
    rw [← EReal.coe_mul, ← EReal.coe_add, ← EReal.coe_sub, ← EReal.coe_sub, ← EReal.coe_mul]
    congr 1
    ring

theorem extendedExpectation_affine_of_lower {Y : Type*} [MeasurableSpace Y] (P : Measure Y)
    [IsProbabilityMeasure P] {G : Y → EReal} {b : Y → ℝ}
    (hG : Measurable G) (hb : Integrable b P) (hLower : ∀ᵐ y ∂P, (b y : EReal) ≤ G y)
    (c : ℝ) {lam : ℝ} (hl : 0 < lam) :
    extendedExpectation P (fun y => (c : EReal) + (lam : EReal)*G y) =
      (c : EReal) + (lam : EReal) * extendedExpectation P G := by
  let b' := fun y => c+lam*b y
  have hB' : Integrable b' P := (integrable_const c).add (hb.const_mul lam)
  have hLower' : ∀ᵐ y ∂P, (b' y : EReal) ≤ (c : EReal) + (lam : EReal)*G y := by
    filter_upwards [hLower] with y hy
    exact (by
      simp only [b', EReal.coe_add, EReal.coe_mul]
      exact add_le_add_right (mul_le_mul_of_nonneg_left hy (EReal.coe_nonneg.mpr hl.le)) _)
  have hG' : Measurable (fun y => (c : EReal) + (lam : EReal)*G y) :=
    measurable_const.add (measurable_const.mul hG)
  rw [extendedExpectation_eq_integral_add_lintegral P hB' hG'.aemeasurable hLower',
    extendedExpectation_eq_integral_add_lintegral P hb hG.aemeasurable hLower]
  have hI : (∫ y, b' y ∂P) = c + lam * ∫ y, b y ∂P := by
    dsimp only [b']
    rw [integral_add (integrable_const _) (hb.const_mul _), integral_const, integral_const_mul]
    simp [measureReal_def]
  have hAff :
      (fun y => ((c : EReal) + (lam : EReal)*G y - (b' y : EReal)).toENNReal) =
      (fun y => ENNReal.ofReal lam * (G y - (b y : EReal)).toENNReal) := by
    funext y
    rw [affine_diff hl]
    rw [EReal.toENNReal_mul (EReal.coe_nonneg.mpr hl.le), EReal.real_coe_toENNReal]
  have hm : AEMeasurable (fun y => (G y - (b y : EReal)).toENNReal) P :=
    (hG.aemeasurable.sub hb.aemeasurable.coe_real_ereal).ereal_toENNReal
  rw [hI, hAff, lintegral_const_mul'' _ hm, EReal.coe_add, EReal.coe_mul,
    EReal.left_distrib_of_nonneg_of_ne_top (EReal.coe_nonneg.mpr hl.le) (EReal.coe_ne_top _),
    add_assoc, EReal.coe_ennreal_mul]
  simp only [EReal.coe_ennreal_ofReal, max_eq_left hl.le]

open DivergenceV3

theorem dual_objective_eq_expected_loss {Y : Type*} [MeasurableSpace Y] (P : Measure Y)
    [IsProbabilityMeasure P] {f : ℝ → ℝ} (hf : ConvexDualV3.IsGenerator f) {φ : Y → ℝ}
    (hφm : Measurable φ) (hφ : Integrable φ P) (η : ℝ) (lam : PosReal) (u : ℝ) :
    dualObjective P f φ η lam u =
      extendedExpectation P (fun y =>
        (lam.val : EReal) * ((η : EReal) + conjugate f ((φ y-u)/lam.val)) + (u : EReal)) := by
  let t := fun y => (φ y-u)/lam.val
  let G := fun y => conjugate f (t y)
  have ht : Measurable t := (hφm.sub_const _).div_const _
  have hI : Integrable t P := (hφ.sub (integrable_const _)).div_const _
  have hG : Measurable G := by
    unfold G
    simp_rw [conjugate_eq_sup_ratios f hf]
    exact Measurable.iSup (fun n => measurable_coe_real_ereal.comp
      ((measurable_const.mul ht).sub measurable_const))
  have hL (y : Y) : (t y : EReal) ≤ G y := by
    unfold G conjugate
    refine le_iSup_of_le (⟨1, zero_lt_one⟩ : PosReal) ?_
    simp [perspective, hf.2]
  have h := extendedExpectation_affine_of_lower P hG hI (ae_of_all P hL)
    (u + lam.val * η) lam.property
  have he : (fun y => (lam.val : EReal)*((η : EReal)+G y)+(u : EReal)) =
      (fun y => ((u + lam.val*η : ℝ) : EReal) + (lam.val : EReal)*G y) := by
    funext y
    rw [EReal.left_distrib_of_nonneg_of_ne_top (EReal.coe_nonneg.mpr lam.property.le)
      (EReal.coe_ne_top _), EReal.coe_add, EReal.coe_mul]
    ac_rfl
  change _ = extendedExpectation P (fun y => (lam.val : EReal)*((η : EReal)+G y)+(u : EReal))
  rw [he, h]
  rfl

theorem eq42_literal_exp_expected_loss {Y : Type*} [MeasurableSpace Y] (P : Measure Y)
    [IsProbabilityMeasure P] {f : ℝ → ℝ} (hf : ConvexDualV3.IsGenerator f) {φ : Y → ℝ}
    (hφm : Measurable φ) (hφ : Integrable φ P) (η : ℝ) :
    dualValue P f φ η =
      ⨅ h : ℝ, ⨅ u : ℝ, extendedExpectation P (fun y =>
        (Real.exp h : EReal)*((η : EReal) + conjugate f ((φ y-u)/Real.exp h)) + (u : EReal)) := by
  rw [V4RiskAudit.eq42_exp_reparameterization]
  apply iInf_congr
  intro h
  apply iInf_congr
  intro u
  exact dual_objective_eq_expected_loss P hf hφm hφ η ⟨Real.exp h, Real.exp_pos h⟩ u

theorem eq42_causal_upper_expected_loss {Y : Type*} [MeasurableSpace Y] (P : Measure Y)
    [IsProbabilityMeasure P] {f : ℝ → ℝ} (hf : ConvexDualV3.IsGenerator f) {φ : Y → ℝ}
    (hφm : Measurable φ) (hφb : BoundsV3.EssentiallyBoundedTarget P φ)
    {η : ℝ} (hη : 0 < η) :
    paperAmbiguityUpper P f φ η =
      ⨅ h : ℝ, ⨅ u : ℝ, extendedExpectation P (fun y =>
        (Real.exp h : EReal)*((η : EReal) + conjugate f ((φ y-u)/Real.exp h)) + (u : EReal)) := by
  have hI : Integrable φ P :=
    BoundsV3.essentiallyBoundedTarget_integrable_ac hφm hφb Measure.AbsolutelyContinuous.rfl
  have h := paper_theorem2_extended P f φ η hf hη hφm hφb
  exact (h.1.trans h.2).trans (eq42_literal_exp_expected_loss P hf hφm hI η)

#print axioms eq42_causal_upper_expected_loss
#print axioms extendedExpectation_affine_of_lower
#print axioms dual_objective_eq_expected_loss
#print axioms eq42_literal_exp_expected_loss
end ITBoundV4DualExpectation
end



open MeasureTheory Filter Set
open scoped ENNReal

namespace ITBoundArxivV3Terms.RatesV3

variable {Ω : Type*} [MeasurableSpace Ω]

/-- A stochastic order relative to a random comparator, including on samples
where the comparator vanishes. -/
def RelativeOp (P : Measure Ω) (X Y : ℕ → Ω → ℝ) : Prop :=
  ∀ ε : ℝ, 0 < ε → ∃ C : ℝ, 0 < C ∧ ∃ N : ℕ, ∀ n ≥ N,
    P {ω | C * |Y n ω| < |X n ω|} ≤ ENNReal.ofReal ε

theorem relativeOp_of_highProbability_bound {P : Measure Ω} {E : ℕ → Set Ω}
    {X Y : ℕ → Ω → ℝ} {C : ℝ} (hC : 0 < C)
    (hE : HighProbability P E)
    (h : ∀ n ω, ω ∈ E n → |X n ω| ≤ C * |Y n ω|) : RelativeOp P X Y := by
  intro ε hε
  obtain ⟨N, hN⟩ := hE ε hε
  refine ⟨C, hC, N, fun n hn => (measure_mono ?_).trans (hN n hn)⟩
  intro ω hω hmem
  exact (not_lt_of_ge (h n ω hmem)) hω

end ITBoundArxivV3Terms.RatesV3

namespace ITBoundArxivV3Terms.V4EndpointRate
noncomputable section

variable {D Ω : Type*} [MeasurableSpace D] [MeasurableSpace Ω]

private theorem bound_square {x y : ℝ} (hx : 0 ≤ x) (hy : 0 ≤ y) (h : x ≤ y) :
    x ^ 2 ≤ y ^ 2 := (sq_le_sq₀ hx hy).mpr h

private theorem lpNorm_square_le {Q : Measure D} {F : D → ℝ} {a b : ℝ}
    (ha : 0 ≤ a) (hb : 0 ≤ b) (h : lpNorm F 2 Q ≤ a * b) :
    lpNorm F 2 Q ^ 2 ≤ a^2 * b^2 := by
  rw [← mul_pow]
  exact bound_square lpNorm_nonneg (mul_nonneg ha hb) h

theorem L2_multiplier_essSup (Q : Measure D) {F G : D → ℝ}
    (hF : MemLp F ∞ Q) (hG : MemLp G 2 Q) :
    MemLp (fun x ↦ F x * G x) 2 Q ∧
      lpNorm (fun x ↦ F x * G x) 2 Q ^ 2 ≤ lpNorm F ∞ Q ^ 2 * lpNorm G 2 Q ^ 2 := by
  have h := RatesV3.bounded_multiplier_lpNorm Q lpNorm_nonneg hF.aestronglyMeasurable
    (by simpa only [Real.norm_eq_abs] using ae_le_lpNorm_exponent_top hF) hG
  exact ⟨h.1, lpNorm_square_le lpNorm_nonneg lpNorm_nonneg h.2⟩

theorem conditional_D83_exact_essSup (Q : Measure D) [IsFiniteMeasure Q]
    (w : EndpointData D) {L : ℝ} (hL : 0 ≤ L)
    (hKm : AEStronglyMeasurable w.lK Q) (h₀m : AEStronglyMeasurable w.l₀ Q)
    (hK : ∀ᵐ x ∂Q, |w.lK x| ≤ L) (h₀ : ∀ᵐ x ∂Q, |w.l₀ x| ≤ L)
    (hη : MemLp (w.ηK - w.η₀) 2 Q) :
    (lpNorm w.t₂ 2 Q ^ 2 ≤
      lpNorm (w.lK - w.l₀) ∞ Q ^ 2 * lpNorm (w.ηK - w.η₀) 2 Q ^ 2) ∧
    lpNorm (w.lK - w.l₀) ∞ Q ≤ 2 * L := by
  have hb : ∀ᵐ x ∂Q, ‖(w.lK - w.l₀) x‖ ≤ 2 * L := by
    filter_upwards [hK, h₀] with x hk h0
    change |w.lK x - w.l₀ x| ≤ 2 * L
    exact (abs_sub _ _).trans (by linarith)
  have hi : MemLp (w.lK - w.l₀) ∞ Q := MemLp.of_bound (hKm.sub h₀m) _ hb
  refine ⟨(L2_multiplier_essSup Q hi hη).2, ?_⟩
  rw [← toReal_eLpNorm, eLpNorm_exponent_top hi.aestronglyMeasurable]
  exact (ENNReal.toReal_mono ENNReal.ofReal_ne_top (eLpNormEssSup_le_of_ae_bound hb)).trans_eq
    (ENNReal.toReal_ofReal (by positivity))

theorem conditional_D80_term5_RelativeOp (P : Measure Ω) (Q : Measure D)
    (w : ℕ → Ω → EndpointData D) (E : ℕ → Set Ω) (d : ℕ → Ω → ℝ) {K : ℝ}
    (hK : 0 ≤ K) (hE : RatesV3.HighProbability P E)
    (hd : ∀ n ω, ω ∈ E n → 0 ≤ d n ω)
    (hu : ∀ n ω, ω ∈ E n → lpNorm ((w n ω).uK - (w n ω).u₀) 2 Q ≤ K * d n ω) :
    RatesV3.RelativeOp P (fun n ω ↦ lpNorm (w n ω).t₅ 2 Q ^ 2)
      (fun n ω ↦ d n ω ^ 2) := by
  apply RatesV3.relativeOp_of_highProbability_bound
    (C := K^2 + 1) (by positivity) hE
  intro n ω hw
  rw [abs_of_nonneg (sq_nonneg _), abs_of_nonneg (sq_nonneg _)]
  exact (lpNorm_square_le hK (hd n ω hw) (hu n ω hw)).trans
    (mul_le_mul_of_nonneg_right (by linarith) (sq_nonneg _))

theorem conditional_D81_pathwise (Q : Measure D) [IsFiniteMeasure Q]
    (w : EndpointData D) {L C K d e : ℝ} (hL : 0 ≤ L) (hC : 0 ≤ C) (hK : 0 ≤ K)
    (hd : 0 ≤ d) (h : EndpointGood Q w L C K d e) :
    lpNorm w.t₁ 2 Q ^ 2 ≤ C^2 * lpNorm (w.lK - w.l₀) 2 Q ^ 2 ∧
      C^2 * lpNorm (w.lK - w.l₀) 2 Q ^ 2 ≤ (C^2*K^2) * d^2 := by
  have hb := RatesV3.endpoint_five_term_L2 Q hL hC h.lKm h.l₀m h.lK_bound h.l₀_bound
    h.base_meas h.base_bound h.eta_mem h.mFit_mem h.m₀_mem h.u_mem
  refine ⟨hb.2.1, ?_⟩
  rw [mul_assoc]
  exact mul_le_mul_of_nonneg_left (lpNorm_square_le hK hd h.lambda_L2) (sq_nonneg _)

theorem conditional_D81_term1_RelativeOp (P : Measure Ω) (Q : Measure D) [IsFiniteMeasure Q]
    (w : ℕ → Ω → EndpointData D) (E : ℕ → Set Ω) (d e : ℕ → Ω → ℝ) {L C K : ℝ}
    (hL : 0 ≤ L) (hC : 0 ≤ C) (hK : 0 ≤ K)
    (hE : RatesV3.HighProbability P E) (hd : ∀ n ω, ω ∈ E n → 0 ≤ d n ω)
    (hg : ∀ n ω, ω ∈ E n → EndpointGood Q (w n ω) L C K (d n ω) (e n ω)) :
    RatesV3.RelativeOp P (fun n ω ↦ lpNorm (w n ω).t₁ 2 Q ^ 2) (fun n ω ↦ d n ω ^ 2) := by
  have hcoef : 0 ≤ C^2*K^2 := by positivity
  apply RatesV3.relativeOp_of_highProbability_bound (C := C^2*K^2 + 1) (by linarith) hE
  intro n ω hw
  rw [abs_of_nonneg (sq_nonneg _), abs_of_nonneg (sq_nonneg _)]
  have h := conditional_D81_pathwise Q (w n ω) hL hC hK (hd n ω hw) (hg n ω hw)
  exact (h.1.trans h.2).trans (mul_le_mul_of_nonneg_right (by linarith) (sq_nonneg _))

theorem conditional_D82_D83_rhs_and_terms_Op (P : Measure Ω) (Q : Measure D) [IsFiniteMeasure Q]
    (w : ℕ → Ω → EndpointData D) (E : ℕ → Set Ω) (d e : ℕ → Ω → ℝ) (r : ℕ → ℝ)
    {L C K : ℝ} (hL : 0 ≤ L) (hC : 0 ≤ C) (hK : 0 ≤ K)
    (hr : ∀ n, 0 ≤ r n) (hE : RatesV3.HighProbability P E)
    (he : ∀ n ω, ω ∈ E n → 0 ≤ e n ω)
    (hg : ∀ n ω, ω ∈ E n → EndpointGood Q (w n ω) L C K (d n ω) (e n ω))
    (prop : RatesV3.Op P e r) :
    RatesV3.Op P (fun n ω ↦ L^2 * lpNorm ((w n ω).ηK - (w n ω).η₀) 2 Q ^ 2) (fun n ↦ r n ^2) ∧
    RatesV3.Op P (fun n ω ↦ lpNorm (w n ω).t₃ 2 Q ^ 2) (fun n ↦ r n ^2) ∧
    RatesV3.Op P (fun n ω ↦ lpNorm ((w n ω).lK - (w n ω).l₀) ∞ Q ^ 2 *
      lpNorm ((w n ω).ηK - (w n ω).η₀) 2 Q ^ 2) (fun n ↦ r n ^2) ∧
    RatesV3.Op P (fun n ω ↦ lpNorm (w n ω).t₂ 2 Q ^ 2) (fun n ↦ r n ^2) := by
  let ηsq (n : ℕ) (ω : Ω) := lpNorm ((w n ω).ηK - (w n ω).η₀) 2 Q ^ 2
  let supDiff (n : ℕ) (ω : Ω) := lpNorm ((w n ω).lK - (w n ω).l₀) ∞ Q
  have ηrate : RatesV3.Op P ηsq (fun n ↦ r n^2) := by
    apply RatesV3.Op_dominate_on hE (RatesV3.Op_square hr prop)
      (show 0 < K^2 + 1 by positivity)
    intro n ω hw
    rw [abs_of_nonneg (sq_nonneg _), abs_of_nonneg (sq_nonneg _)]
    exact (lpNorm_square_le hK (he n ω hw) (hg n ω hw).radius_L2).trans
      (mul_le_mul_of_nonneg_right (by linarith) (sq_nonneg _))
  have D82rhs : RatesV3.Op P (fun n ω ↦ L^2 * ηsq n ω) (fun n ↦ r n^2) :=
    RatesV3.Op_mul_const (sq_nonneg _) ηrate
  have D82lhs : RatesV3.Op P (fun n ω ↦ lpNorm (w n ω).t₃ 2 Q ^ 2) (fun n ↦ r n^2) := by
    apply RatesV3.Op_dominate_on hE D82rhs (show 0 < (1:ℝ) by norm_num)
    intro n ω hw
    have h := hg n ω hw
    have hb := RatesV3.endpoint_five_term_L2 Q hL hC h.lKm h.l₀m h.lK_bound h.l₀_bound
      h.base_meas h.base_bound h.eta_mem h.mFit_mem h.m₀_mem h.u_mem
    rw [abs_of_nonneg (sq_nonneg _), one_mul, abs_of_nonneg (by dsimp [ηsq]; positivity)]
    exact hb.2.2.2.1
  have D83path (n : ℕ) (ω : Ω) (hw : ω ∈ E n) :=
    conditional_D83_exact_essSup Q (w n ω) hL (hg n ω hw).lKm (hg n ω hw).l₀m
      (hg n ω hw).lK_bound (hg n ω hw).l₀_bound (hg n ω hw).eta_mem
  have D83rhs : RatesV3.Op P (fun n ω ↦ (supDiff n ω)^2 * ηsq n ω) (fun n ↦ r n^2) := by
    apply RatesV3.Op_dominate_on hE ηrate (show 0 < (2*L)^2 + 1 by positivity)
    intro n ω hw
    rw [abs_of_nonneg (by dsimp [ηsq]; positivity), abs_of_nonneg (sq_nonneg _)]
    have h := bound_square lpNorm_nonneg (by positivity) (D83path n ω hw).2
    exact mul_le_mul_of_nonneg_right (h.trans (by linarith)) (sq_nonneg _)
  have D83lhs : RatesV3.Op P (fun n ω ↦ lpNorm (w n ω).t₂ 2 Q ^ 2) (fun n ↦ r n^2) := by
    apply RatesV3.Op_dominate_on hE D83rhs (show 0 < (1:ℝ) by norm_num)
    intro n ω hw
    rw [abs_of_nonneg (sq_nonneg _), one_mul, abs_of_nonneg (by dsimp [ηsq]; positivity)]
    exact (D83path n ω hw).1
  exact ⟨D82rhs, D82lhs, D83rhs, D83lhs⟩

/-- The exact right-hand expression in the first line of D84. -/
def D84Rhs (Q : Measure D) (w : EndpointData D) (L : ℝ) : ℝ :=
  L^2 * (w.regressionErr Q + lpNorm (w.mFit - w.m₀) 2 Q)^2

theorem conditional_D84_product_triangle (Q : Measure D) [IsFiniteMeasure Q]
    (w : EndpointData D) {L C K d e : ℝ} (hL : 0 ≤ L) (hC : 0 ≤ C)
    (h : EndpointGood Q w L C K d e) :
    (w.mK - w.m₀) = (w.mK - w.mFit) + (w.mFit - w.m₀) ∧
      lpNorm w.t₄ 2 Q ^ 2 ≤ D84Rhs Q w L := by
  have hb := RatesV3.endpoint_five_term_L2 Q hL hC h.lKm h.l₀m h.lK_bound h.l₀_bound
    h.base_meas h.base_bound h.eta_mem h.mFit_mem h.m₀_mem h.u_mem
  refine ⟨?_, hb.2.2.2.2⟩
  ext x
  simp only [Pi.sub_apply, Pi.add_apply]
  ring

theorem conditional_D84_rhs_stochastic_split (P : Measure Ω) (Q : Measure D) [IsFiniteMeasure Q]
    (w : ℕ → Ω → EndpointData D) (E : ℕ → Set Ω) (d e : ℕ → Ω → ℝ) (s : ℕ → ℝ)
    {L C K : ℝ} (hL : 0 ≤ L) (hC : 0 ≤ C) (hK : 0 ≤ K)
    (hs : ∀ n, 0 ≤ s n) (hE : RatesV3.HighProbability P E)
    (hd : ∀ n ω, ω ∈ E n → 0 ≤ d n ω)
    (hg : ∀ n ω, ω ∈ E n → EndpointGood Q (w n ω) L C K (d n ω) (e n ω))
    (reg : RatesV3.Op P (fun n ω ↦ (w n ω).regressionErr Q) s) :
    ∃ U V : ℕ → Ω → ℝ,
      (∀ n ω, D84Rhs Q (w n ω) L = U n ω + V n ω) ∧
      (∀ n ω, ω ∈ E n → lpNorm (w n ω).t₄ 2 Q ^ 2 ≤ U n ω + V n ω) ∧
      RatesV3.Op P U (fun n ↦ s n ^2) ∧
      RatesV3.RelativeOp P V (fun n ω ↦ d n ω ^ 2) := by
  let T (n : ℕ) (ω : Ω) := D84Rhs Q (w n ω) L
  let A (n : ℕ) (ω : Ω) := 2 * L^2 * (w n ω).regressionErr Q ^ 2
  let U (n : ℕ) (ω : Ω) := min (T n ω) (A n ω)
  let V (n : ℕ) (ω : Ω) := T n ω - U n ω
  have hT (n : ℕ) (ω : Ω) : 0 ≤ T n ω := by dsimp [T, D84Rhs]; positivity
  have hA (n : ℕ) (ω : Ω) : 0 ≤ A n ω := by dsimp [A]; positivity
  have hU (n : ℕ) (ω : Ω) : 0 ≤ U n ω := le_min (hT n ω) (hA n ω)
  have hV (n : ℕ) (ω : Ω) : 0 ≤ V n ω := sub_nonneg.mpr (min_le_left _ _)
  have split (n : ℕ) (ω : Ω) : T n ω = U n ω + V n ω := by dsimp only [V]; ring
  refine ⟨U, V, split, ?_, ?_, ?_⟩
  · intro n ω hw
    rw [← split n ω]
    exact (conditional_D84_product_triangle Q (w n ω) hL hC (hg n ω hw)).2
  · apply RatesV3.Op_dominate_on hE (RatesV3.Op_square hs reg)
      (show 0 < 2 * L^2 + 1 by positivity)
    intro n ω hw
    rw [abs_of_nonneg (hU n ω), abs_of_nonneg (sq_nonneg _)]
    exact (min_le_right _ _).trans (mul_le_mul_of_nonneg_right (by linarith) (sq_nonneg _))
  · let coef := 2 * L^2 * K^2
    have hc : 0 ≤ coef := by dsimp [coef]; positivity
    apply RatesV3.relativeOp_of_highProbability_bound (C := coef + 1) (by linarith) hE
    intro n ω hw
    rw [abs_of_nonneg (hV n ω), abs_of_nonneg (sq_nonneg _)]
    let z := (w n ω).regressionErr Q
    let y := lpNorm ((w n ω).mFit - (w n ω).m₀) 2 Q
    have hz : 0 ≤ z := lpNorm_nonneg
    have hy : 0 ≤ y := lpNorm_nonneg
    have hkd : 0 ≤ K * d n ω := mul_nonneg hK (hd n ω hw)
    have hsame : T n ω ≤ A n ω + coef * (d n ω)^2 := by
      have hm := bound_square (add_nonneg hz hy) (add_nonneg hz hkd)
        (add_le_add (le_refl z) (hg n ω hw).regression_L2)
      have hsq : (z + K*d n ω)^2 ≤ 2 * (z^2 + (K*d n ω)^2) := by
        nlinarith only [sq_nonneg (z - K*d n ω)]
      calc
        T n ω = L^2 * (z + y)^2 := rfl
        _ ≤ L^2 * (2 * (z^2 + (K*d n ω)^2)) :=
          mul_le_mul_of_nonneg_left (hm.trans hsq) (sq_nonneg _)
        _ = A n ω + coef * (d n ω)^2 := by dsimp only [A, z, coef]; ring
    dsimp only [V, U]
    rw [min_def]
    split
    · simp only [sub_self]
      positivity
    · have hh : T n ω - A n ω ≤ coef * d n ω ^2 := by linarith only [hsame]
      exact hh.trans (mul_le_mul_of_nonneg_right (by linarith) (sq_nonneg _))

end
end ITBoundArxivV3Terms.V4EndpointRate

#print axioms ITBoundArxivV3Terms.V4EndpointRate.conditional_D80_term5_RelativeOp
#print axioms ITBoundArxivV3Terms.V4EndpointRate.conditional_D81_pathwise
#print axioms ITBoundArxivV3Terms.V4EndpointRate.conditional_D81_term1_RelativeOp
#print axioms ITBoundArxivV3Terms.V4EndpointRate.conditional_D83_exact_essSup
#print axioms ITBoundArxivV3Terms.V4EndpointRate.conditional_D82_D83_rhs_and_terms_Op
#print axioms ITBoundArxivV3Terms.V4EndpointRate.conditional_D84_product_triangle
#print axioms ITBoundArxivV3Terms.V4EndpointRate.conditional_D84_rhs_stochastic_split


namespace ITBoundArxivV3Terms.RatesV3

open MeasureTheory ProbabilityTheory Filter
open scoped ENNReal NNReal
set_option maxHeartbeats 1000000
noncomputable section

private def negativePower (p : ℝ) (n : ℕ) : ℝ := Real.rpow (n : ℝ) p

private theorem negativePower_nonneg (p : ℝ) (n : ℕ) : 0 ≤ negativePower p n :=
  Real.rpow_nonneg (by positivity) _

private theorem negativePower_square (p : ℝ) (n : ℕ) :
    negativePower p n ^ 2 = negativePower (p * 2) n := by
  exact (Real.rpow_two _).symm.trans (Real.rpow_mul (by positivity) p 2).symm

private theorem negativePower_add (p q : ℝ) (hn : p + q ≠ 0) (n : ℕ) :
    negativePower p n * negativePower q n = negativePower (p + q) n := by
  unfold negativePower
  exact (Real.rpow_add' (by positivity) hn).symm

private theorem marginal_root_le_quarter (n : ℕ) :
    inverseSquareRoot n ≤ negativePower (-1/4) n := by
  by_cases hn : n = 0
  · rw [hn]
    norm_num [inverseSquareRoot, negativePower, Real.zero_rpow]
  · exact Real.rpow_le_rpow_of_exponent_le
      (by exact_mod_cast Nat.one_le_iff_ne_zero.mpr hn) (by norm_num)

variable {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω}

theorem Op_mul {X Y : ℕ → Ω → ℝ} {a b : ℕ → ℝ}
    (ha : ∀ n, 0 ≤ a n) (_hb : ∀ n, 0 ≤ b n)
    (hX : Op P X a) (hY : Op P Y b) :
    Op P (fun n w => X n w * Y n w) (fun n => a n * b n) := by
  intro ε hε
  obtain ⟨C, hC, N, hN⟩ := hX (ε / 2) (by linarith)
  obtain ⟨D, hD, M, hM⟩ := hY (ε / 2) (by linarith)
  refine ⟨C * D, mul_pos hC hD, max N M, ?_⟩
  intro n hn
  have hsub : {w | C * D * (a n * b n) < |X n w * Y n w|} ⊆
      {w | C * a n < |X n w|} ∪ {w | D * b n < |Y n w|} := by
    intro w hw
    by_cases h₁ : C * a n < |X n w|
    · exact Or.inl h₁
    by_cases h₂ : D * b n < |Y n w|
    · exact Or.inr h₂
    exfalso
    have hx : |X n w| ≤ C * a n := le_of_not_gt h₁
    have hy : |Y n w| ≤ D * b n := le_of_not_gt h₂
    change C * D * (a n * b n) < |X n w * Y n w| at hw
    rw [abs_mul, show C * D * (a n * b n) = (C * a n) * (D * b n) by ring] at hw
    exact hw.not_ge (mul_le_mul hx hy (abs_nonneg _) (mul_nonneg hC.le (ha n)))
  calc
    _ ≤ P ({w | C * a n < |X n w|} ∪ {w | D * b n < |Y n w|}) :=
      measure_mono hsub
    _ ≤ P {w | C * a n < |X n w|} + P {w | D * b n < |Y n w|} :=
      measure_union_le _ _
    _ ≤ ENNReal.ofReal (ε / 2) + ENNReal.ofReal (ε / 2) :=
      add_le_add (hN n ((le_max_left _ _).trans hn)) (hM n ((le_max_right _ _).trans hn))
    _ = _ := by rw [← ENNReal.ofReal_add (by linarith) (by linarith)]; congr 1; ring

private theorem Op_squared_negativePower {X : ℕ → Ω → ℝ} {p : ℝ}
    (h : Op P X (negativePower p)) :
    Op P (fun n w => X n w ^ 2) (negativePower (p * 2)) := by
  have hscale : (fun n => negativePower p n ^ 2) = negativePower (p * 2) :=
    funext (negativePower_square p)
  simpa only [hscale] using Op_square (negativePower_nonneg p) h

variable {A : Type*} [Fintype A]

private def vec (g : A → ℝ) : EuclideanSpace ℝ A := WithLp.toLp 2 g

private theorem vec_mul_bound (x y : A → ℝ) {C : ℝ}
    (hC : 0 ≤ C) (hy : ∀ a, |y a| ≤ C) :
    ‖vec (fun a => x a * y a)‖ ≤ C * ‖vec x‖ := by
  apply (sq_le_sq₀ (norm_nonneg _) (mul_nonneg hC (norm_nonneg _))).mp
  rw [mul_pow, EuclideanSpace.norm_sq_eq, EuclideanSpace.norm_sq_eq, Finset.mul_sum]
  apply Finset.sum_le_sum
  intro a _
  simp only [vec, WithLp.ofLp_toLp, Real.norm_eq_abs, abs_mul, mul_pow]
  rw [mul_comm (C ^ 2)]
  exact mul_le_mul_of_nonneg_left
    ((sq_le_sq₀ (abs_nonneg _) hC).mpr (hy a)) (sq_nonneg _)

/-- The five actual vectors in the Appendix B proof of Eq. (60), in order. -/
structure MarginalEndpointTerms (A : Type*) [Fintype A] where
  first : EuclideanSpace ℝ A
  second : EuclideanSpace ℝ A
  third : EuclideanSpace ℝ A
  fourth : EuclideanSpace ℝ A
  fifth : EuclideanSpace ℝ A

/-- Rate bounds asserted separately for terms (I) to (V) in the proof of Eq. (60). -/
def MarginalInlineRates (P : Measure Ω) (T : ℕ → Ω → MarginalEndpointTerms A) : Prop :=
  Op P (fun n w => ‖(T n w).first‖^2) inverseSquareRoot ∧
  Op P (fun n w => ‖(T n w).second‖) (fun n => Real.rpow (n : ℝ) (-3/4)) ∧
  Op P (fun n w => ‖(T n w).second‖^2) (fun n => Real.rpow (n : ℝ) (-3/2)) ∧
  Op P (fun n w => ‖(T n w).third‖^2) (fun n => Real.rpow (n : ℝ) (-1)) ∧
  Op P (fun n w => ‖(T n w).fourth‖^2) inverseSquareRoot ∧
  Op P (fun n w => ‖(T n w).fifth‖^2) inverseSquareRoot

/-- The termwise stochastic composition, with no independence requirement on the rates. -/
theorem marginal_inline_rates_of_bounds
    {T : ℕ → Ω → MarginalEndpointTerms A} {d e z : ℕ → Ω → ℝ} {E : ℕ → Set Ω}
    {C : ℝ} (hC : 0 < C) (hE : HighProbability P E)
    (hd : Op P (fun n w => d n w ^ 2) inverseSquareRoot)
    (he : Op P e inverseSquareRoot) (hz : Op P z inverseSquareRoot)
    (hbound : ∀ n w, w ∈ E n →
      ‖(T n w).first‖ ≤ C * |d n w| ∧
      ‖(T n w).second‖ ≤ C * |d n w| * |e n w| ∧
      ‖(T n w).third‖ ≤ C * |e n w| ∧
      ‖(T n w).fourth‖ ≤ C * (|d n w| + |z n w|) ∧
      ‖(T n w).fifth‖ ≤ C * |d n w|) :
    MarginalInlineRates P T := by
  have hq : Op P d (negativePower (-1/4)) := by
    apply Op_of_square (negativePower_nonneg _)
    have hscale : (fun n => negativePower (-1/4) n ^ 2) = inverseSquareRoot := by
      funext n
      rw [negativePower_square]
      norm_num [negativePower, inverseSquareRoot]
    simpa only [hscale] using hd
  have de : Op P (fun n w => d n w * e n w) (negativePower (-3/4)) := by
    have hscale : (fun n => negativePower (-1/4) n * inverseSquareRoot n) =
        negativePower (-3/4) := by
      funext n
      change negativePower (-1/4) n * negativePower (-1/2) n = _
      rw [negativePower_add _ _ (by norm_num)]
      norm_num
    simpa only [hscale] using Op_mul (negativePower_nonneg _) inverseSquareRoot_nonneg hq he
  have ha : Op P (fun n w => |d n w| + |z n w|) (negativePower (-1/4)) := by
    have hda : Op P (fun n w => |d n w|) (negativePower (-1/4)) := by
      simpa only [Op, abs_abs] using hq
    have hza : Op P (fun n w => |z n w|) inverseSquareRoot := by
      simpa only [Op, abs_abs] using hz
    refine Op_scale_dominate (K := 2) (by norm_num)
      (Op_add (negativePower_nonneg _) inverseSquareRoot_nonneg hda hza) ?_
    intro n
    linarith only [marginal_root_le_quarter n]
  have h₁ : Op P (fun n w => ‖(T n w).first‖) (negativePower (-1/4)) :=
    Op_dominate_on hE hq hC fun n w hw => by
      simpa only [abs_of_nonneg (norm_nonneg _)] using (hbound n w hw).1
  have h₂ : Op P (fun n w => ‖(T n w).second‖) (negativePower (-3/4)) :=
    Op_dominate_on hE de hC fun n w hw => by
      simpa only [abs_of_nonneg (norm_nonneg _), abs_mul, mul_assoc] using (hbound n w hw).2.1
  have h₃ : Op P (fun n w => ‖(T n w).third‖) (negativePower (-1/2)) :=
    Op_dominate_on hE he hC fun n w hw => by
      simpa only [abs_of_nonneg (norm_nonneg _)] using (hbound n w hw).2.2.1
  have h₄ : Op P (fun n w => ‖(T n w).fourth‖) (negativePower (-1/4)) :=
    Op_dominate_on hE ha hC fun n w hw => by
      rw [abs_of_nonneg (norm_nonneg _), abs_of_nonneg (show 0 ≤ |d n w| + |z n w| by positivity)]
      exact (hbound n w hw).2.2.2.1
  have h₅ : Op P (fun n w => ‖(T n w).fifth‖) (negativePower (-1/4)) :=
    Op_dominate_on hE hq hC fun n w hw => by
      simpa only [abs_of_nonneg (norm_nonneg _)] using (hbound n w hw).2.2.2.2
  refine ⟨?_, h₂, ?_, ?_, ?_, ?_⟩
  · have H := Op_squared_negativePower h₁
    rw [show (-1/4 : ℝ) * 2 = -1/2 by norm_num] at H
    exact H
  · have H := Op_squared_negativePower h₂
    rw [show (-3/4 : ℝ) * 2 = -3/2 by norm_num] at H
    exact H
  · have H := Op_squared_negativePower h₃
    rw [show (-1/2 : ℝ) * 2 = -1 by norm_num] at H
    exact H
  · have H := Op_squared_negativePower h₄
    rw [show (-1/4 : ℝ) * 2 = -1/2 by norm_num] at H
    exact H
  · have H := Op_squared_negativePower h₅
    rw [show (-1/4 : ℝ) * 2 = -1/2 by norm_num] at H
    exact H

variable {Y : Type*} [DecidableEq A]

/-- Actual Eq. (60) vectors, using the fitted and population quantities in Definition 9. -/
def marginalFiveEndpointTerms
    (data : ℕ → Ω → EstimatorV3.Observation A PUnit.{1} Y)
    (gStar : ℝ → EReal) (φ : Y → ℝ) (B : ℝ → ℝ) (θ₁ θ₀ : MarginalParams A)
    (p₀ m₀ : A → ℝ) (n : ℕ) (w : Ω) : MarginalEndpointTerms A :=
  let l₁ a := EstimatorV3.lambda (marginalFit θ₁) a PUnit.unit
  let l₀ a := EstimatorV3.lambda (marginalFit θ₀) a PUnit.unit
  let η₁ a := B (samplePropensity data n w a)
  let η₀ a := B (p₀ a)
  let m₁ a := rawMarginalMean data gStar φ θ₁ a n w
  let u₁ a := (marginalFit θ₁).u a PUnit.unit
  let u₀ a := (marginalFit θ₀).u a PUnit.unit
  ⟨vec (fun a => (l₁ a - l₀ a) * (η₀ a + m₀ a)),
   vec (fun a => (l₁ a - l₀ a) * (η₁ a - η₀ a)),
   vec (fun a => l₀ a * (η₁ a - η₀ a)),
   vec (fun a => l₁ a * (m₁ a - m₀ a)),
   vec (fun a => u₁ a - u₀ a)⟩

omit [MeasurableSpace Ω] in
theorem marginal_five_terms_eq_def9
    (data : ℕ → Ω → EstimatorV3.Observation A PUnit.{1} Y)
    (gStar : ℝ → EReal) (φ : Y → ℝ) (B : ℝ → ℝ) (θ₁ θ₀ : MarginalParams A)
    (p₀ m₀ : A → ℝ) (n : ℕ) (w : Ω) :
    let T := marginalFiveEndpointTerms data gStar φ B θ₁ θ₀ p₀ m₀ n w
    T.first + T.second + T.third + T.fourth + T.fifth =
      WithLp.toLp 2 (fun a => rawMarginalEndpoint data gStar φ B θ₁ a n w -
        populationMarginalEndpoint B θ₀ p₀ m₀ a) := by
  intro T
  apply (WithLp.addEquiv 2 (A → ℝ)).injective
  funext a
  change (T.first + T.second + T.third + T.fourth + T.fifth).ofLp a =
    rawMarginalEndpoint data gStar φ B θ₁ a n w - populationMarginalEndpoint B θ₀ p₀ m₀ a
  simp only [T, marginalFiveEndpointTerms, vec, PiLp.add_apply,
    rawMarginalEndpoint, populationMarginalEndpoint, EstimatorV3.pluginEndpoint]
  ring

omit [MeasurableSpace Ω] in
theorem marginal_five_terms_bounds
    (data : ℕ → Ω → EstimatorV3.Observation A PUnit.{1} Y)
    (gStar : ℝ → EReal) (φ : Y → ℝ) (B : ℝ → ℝ)
    {I J : Set ℝ} {Lg Lr : ℝ≥0}
    (hConj : LipschitzOnWith Lg (fun t => (gStar t).toReal) I)
    (hRadius : LipschitzOnWith Lr B J)
    {M F R G : ℝ} (hM : 0 ≤ M) (hF : 0 ≤ F) (hR : 0 ≤ R) (hG : 0 ≤ G)
    {θ₁ θ₀ : MarginalParams A} (hBound₁ : BoundedMarginalFit M θ₁)
    (hBound₀ : BoundedMarginalFit M θ₀) (n : ℕ) (w : Ω) (p₀ m₀ : A → ℝ)
    (hcount : ∀ a, 0 < (armIndicesInRange (sampleTreatment data) a n w).card)
    (hData : ∀ i ∈ Finset.range n, |φ (data i w).outcome| ≤ F ∧
      marginalArg φ θ₁ (data i w) ∈ I ∧ marginalArg φ θ₀ (data i w) ∈ I)
    (hRange : ∀ a, samplePropensity data n w a ∈ J ∧ p₀ a ∈ J)
    (hPop : ∀ a, |B (p₀ a)| ≤ R ∧ |m₀ a| ≤ G) :
    let T := marginalFiveEndpointTerms data gStar φ B θ₁ θ₀ p₀ m₀ n w
    let L := Real.exp M
    let H := (Fintype.card A : ℝ)
    let K := (Lg : ℝ) * L * (F+M+1)
    let d := ‖θ₁ - θ₀‖
    let e := ∑ a, |samplePropensity data n w a-p₀ a|
    let z := ∑ a, |armMeanNoise data gStar φ θ₀ m₀ n w a|
    ‖T.first‖ ≤ (R + G) * (H * L * d) ∧
    ‖T.second‖ ≤ ((Lr : ℝ) * e) * (H * L * d) ∧
    ‖T.third‖ ≤ L * ((Lr : ℝ) * e) ∧
    ‖T.fourth‖ ≤ L * (H * K * d + z) ∧
    ‖T.fifth‖ ≤ H * d := by
  intro T L H K d e z
  let l₁ a := EstimatorV3.lambda (marginalFit θ₁) a PUnit.unit
  let l₀ a := EstimatorV3.lambda (marginalFit θ₀) a PUnit.unit
  let dl a := l₁ a - l₀ a
  let dη a := B (samplePropensity data n w a) - B (p₀ a)
  let dm a := rawMarginalMean data gStar φ θ₁ a n w - m₀ a
  let du a := (marginalFit θ₁).u a PUnit.unit - (marginalFit θ₀).u a PUnit.unit
  have hlambda {θ : MarginalParams A} (hθ : BoundedMarginalFit M θ) (a : A) :
      |EstimatorV3.lambda (marginalFit θ) a PUnit.unit| ≤ L := by
    rw [EstimatorV3.lambda, abs_of_pos (Real.exp_pos _)]
    exact Real.exp_monotone ((le_abs_self _).trans (hθ a).1)
  have hdl : ‖vec dl‖ ≤ H * L * d := by
    refine (finite_euclidean_norm_le_sum_abs dl).trans ?_
    calc
      (∑ a, |dl a|) ≤ ∑ _a : A, L * d := by
        apply Finset.sum_le_sum
        intro a _
        have he := abs_exp_sub_exp_le_of_le ((marginalFit θ₁).h a PUnit.unit)
          ((marginalFit θ₀).h a PUnit.unit) M ((le_abs_self _).trans (hBound₁ a).1)
          ((le_abs_self _).trans (hBound₀ a).1)
        exact he.trans (mul_le_mul_of_nonneg_left
          (PiLp.norm_apply_le (θ₁-θ₀) (a, false)) (Real.exp_nonneg _))
      _ = H * L * d := by simp [H, mul_assoc]
  have hη a : |dη a| ≤ (Lr : ℝ) * |samplePropensity data n w a - p₀ a| := by
    simpa only [dη, Real.dist_eq] using hRadius.dist_le_mul _ (hRange a).1 _ (hRange a).2
  have hηnorm : ‖vec dη‖ ≤ (Lr : ℝ) * e := by
    refine (finite_euclidean_norm_le_sum_abs dη).trans ?_
    dsimp [e]
    rw [Finset.mul_sum]
    exact Finset.sum_le_sum fun a _ => hη a
  have hmnorm : ‖vec dm‖ ≤ H * K * d + z := by
    refine (finite_euclidean_norm_le_sum_abs dm).trans ?_
    calc
      (∑ a, |dm a|) ≤ ∑ a, (K * d +
          |armMeanNoise data gStar φ θ₀ m₀ n w a|) := by
        apply Finset.sum_le_sum
        intro a _
        exact actual_armMean_error_bound data gStar φ hConj hM hF hBound₁ hBound₀ a n w
          m₀ (hcount a) (fun i hi => hData i (Finset.mem_filter.mp hi).1)
      _ = H * K * d + z := by rw [Finset.sum_add_distrib]; simp [H, z, mul_assoc]
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · have hbase (a : A) : |B (p₀ a) + m₀ a| ≤ R + G :=
      (abs_add_le _ _).trans (add_le_add (hPop a).1 (hPop a).2)
    exact (vec_mul_bound dl (fun a => B (p₀ a) + m₀ a)
      (add_nonneg hR hG) hbase).trans (mul_le_mul_of_nonneg_left hdl (add_nonneg hR hG))
  · have he (a : A) : |dη a| ≤ (Lr : ℝ) * e :=
      (hη a).trans (mul_le_mul_of_nonneg_left
        (Finset.single_le_sum (f := fun b : A => |samplePropensity data n w b - p₀ b|)
          (fun _ _ => abs_nonneg _) (Finset.mem_univ a)) Lr.coe_nonneg)
    exact (vec_mul_bound dl dη (mul_nonneg Lr.coe_nonneg
      (Finset.sum_nonneg fun _ _ => abs_nonneg _)) he).trans
      (mul_le_mul_of_nonneg_left hdl (mul_nonneg Lr.coe_nonneg
        (Finset.sum_nonneg fun _ _ => abs_nonneg _)))
  · have hh := (vec_mul_bound dη l₀ (Real.exp_nonneg M) (hlambda hBound₀)).trans
      (mul_le_mul_of_nonneg_left hηnorm (Real.exp_nonneg M))
    change ‖vec (fun a => l₀ a * dη a)‖ ≤ _
    rwa [show (fun a => l₀ a * dη a) = (fun a => dη a * l₀ a) from funext fun _ => mul_comm _ _]
  · have hh := (vec_mul_bound dm l₁ (Real.exp_nonneg M) (hlambda hBound₁)).trans
      (mul_le_mul_of_nonneg_left hmnorm (Real.exp_nonneg M))
    change ‖vec (fun a => l₁ a * dm a)‖ ≤ _
    rwa [show (fun a => l₁ a * dm a) = (fun a => dm a * l₁ a) from funext fun _ => mul_comm _ _]
  · refine (finite_euclidean_norm_le_sum_abs du).trans ?_
    calc
      (∑ a, |du a|) ≤ ∑ _a : A, d := Finset.sum_le_sum
        fun a _ => PiLp.norm_apply_le (θ₁-θ₀) (a, true)
      _ = H * d := by simp [H]

/-- Appendix B lines 640–661 using the actual Definition 9 fit and sample.
The already-proved parameter conclusion of Eq. (60) is the only rate input. -/
theorem eq60_inline_terms_of_def9_parameter_rate
    [MeasurableSpace A] [MeasurableSingletonClass A] [MeasurableSpace Y]
    (P : Measure Ω) [IsProbabilityMeasure P] (V : ℕ → Ω → A × Y)
    (hMeas : ∀ i, Measurable (V i)) (hInd : iIndepFun V P)
    (hIdent : ∀ i, IdentDistrib (V i) (V 0) P P)
    (gStar : ℝ → EReal) (hgStar : Measurable gStar)
    (φ : Y → ℝ) (hφ : Measurable φ) (B : ℝ → ℝ)
    {D : Set (MarginalParams A)} {θ₀ : MarginalParams A} (fit : ℕ → Ω → MarginalParams A)
    {I : Set ℝ} (hI : IsCompact I) {Lg Lr : ℝ≥0}
    (hConj : LipschitzOnWith Lg (fun t => (gStar t).toReal) I)
    {c M F Rmax : ℝ} (hc : 0 < c) (hM : 0 ≤ M) (hF : 0 ≤ F) (hRmax : 0 ≤ Rmax)
    (hTrue : ∀ a, truePropensity P V a ∈ Set.Icc c (1-c))
    (hBLip : LipschitzOnWith Lr B (Set.Icc (c/2) (1-c/2)))
    (hBmax : ∀ a, |B (truePropensity P V a)| ≤ Rmax)
    (hPar : ∀ θ ∈ D, BoundedMarginalFit M θ)
    (hSample : ∀ i, ∀ᵐ w ∂P, |φ (V i w).2| ≤ F ∧
      ∀ θ ∈ D, marginalArg φ θ (margObs (V i w)) ∈ I)
    (h₀ : θ₀ ∈ D)
    (hFit : HighProbability P (fun n => {w | fit n w ∈ D}))
    (hFitRate : Op P (fun n w => ‖fit n w - θ₀‖ ^ 2) inverseSquareRoot) :
    MarginalInlineRates P (fun n w =>
      marginalFiveEndpointTerms (margData V) gStar φ B (fit n w) θ₀
        (truePropensity P V) (trueArmMean P V gStar φ θ₀) n w) := by
  let p := truePropensity P V
  let m := trueArmMean P V gStar φ θ₀
  let q := samplePropensity (margData V)
  let J := Set.Icc (c/2) (1-c/2)
  have hp (a : A) : 0 < p a := hc.trans_le (hTrue a).1
  have hpJ (a : A) : p a ∈ J := ⟨by linarith [(hTrue a).1], by linarith [(hTrue a).2]⟩
  have hDom : ∀ᵐ w ∂P, marginalArg φ θ₀ (margObs (V 0 w)) ∈ I :=
    (hSample 0).mono fun _ h => h.2 θ₀ h₀
  obtain ⟨hProp, hNoise, G, hG, hmB⟩ :=
    iid_marginal_input_rates V hMeas hInd hIdent gStar φ hgStar hφ hI hConj θ₀ hDom hp
  let Efit (n : ℕ) := {w | fit n w ∈ D}
  let Edata (n : ℕ) := {w | ∀ i ∈ Finset.range n, |φ (V i w).2| ≤ F ∧
    ∀ θ ∈ D, marginalArg φ θ (margObs (V i w)) ∈ I}
  let Esmall (n : ℕ) := {w | |propErrorL1 P V n w| < c / 2}
  let E (n : ℕ) := Efit n ∩ (Edata n ∩ Esmall n)
  have hDataHP : HighProbability P Edata := by
    intro ε hε
    refine ⟨0, fun n _ => ?_⟩
    have hall := ae_all_iff.2 hSample
    have hn : ∀ᵐ w ∂P, w ∈ Edata n := hall.mono fun _ hw i _ => hw i
    rw [show (Edata n)ᶜ = {w | ¬ w ∈ Edata n} from rfl, ae_iff.mp hn]
    positivity
  have hSmallHP : HighProbability P Esmall :=
    Op_eventually_small hProp inverseSquareRoot_tendsto (by positivity)
  have hE : HighProbability P E := hp_inter hFit (hp_inter hDataHP hSmallHP)
  have hQJ (n : ℕ) (w : Ω) (hw : w ∈ E n) (a : A) : q n w a ∈ J := by
    obtain ⟨_, _, hsmall⟩ := hw
    have hOne : |q n w a-p a| ≤ propErrorL1 P V n w :=
      Finset.single_le_sum (f := fun b => |q n w b-p b|) (fun _ _ => abs_nonneg _)
        (Finset.mem_univ a)
    change |propErrorL1 P V n w| < c/2 at hsmall
    have hprop0 : 0 ≤ propErrorL1 P V n w := Finset.sum_nonneg fun _ _ => abs_nonneg _
    rw [abs_of_nonneg hprop0] at hsmall
    obtain ⟨hLo,hHi⟩ := abs_lt.mp (hOne.trans_lt hsmall)
    exact ⟨by linarith [(hTrue a).1], by linarith [(hTrue a).2]⟩
  have hcount (n : ℕ) (w : Ω) (hw : w ∈ E n) (a : A) :
      0 < (armIndicesInRange (sampleTreatment (margData V)) a n w).card := by
    have hq : 0 < q n w a := (show 0 < c/2 by positivity).trans_le (hQJ n w hw a).1
    change 0 < sampleProportion (treatmentIndicator (sampleTreatment (margData V)) a) n w at hq
    rw [armProportion_eq_count] at hq
    by_contra! hh
    have h0 : (armIndicesInRange (sampleTreatment (margData V)) a n w).card = 0 :=
      Nat.eq_zero_of_le_zero hh
    simp [h0] at hq
  let L := Real.exp M
  let H := (Fintype.card A : ℝ)
  let K := (Lg : ℝ) * L * (F+M+1)
  let C := (Rmax+G)*H*L + (Lr : ℝ)*H*L + L*(Lr : ℝ) + L*H*K + L + H + 1
  have hC : 0 < C := by dsimp [C, H, K, L]; positivity
  have hL : 0 ≤ L := Real.exp_nonneg _
  have hH : 0 ≤ H := by dsimp [H]; positivity
  have hK : 0 ≤ K := by dsimp [K]; positivity
  have hRC₁ : (Rmax+G)*H*L ≤ C := by
    dsimp [C]
    linarith [show 0 ≤ (Lr : ℝ)*H*L by positivity,
      show 0 ≤ L*(Lr : ℝ) by positivity, show 0 ≤ L*H*K by positivity]
  have hRC₂ : (Lr : ℝ)*H*L ≤ C := by
    dsimp [C]
    linarith [show 0 ≤ (Rmax+G)*H*L by positivity,
      show 0 ≤ L*(Lr : ℝ) by positivity, show 0 ≤ L*H*K by positivity]
  have hRC₃ : L*(Lr : ℝ) ≤ C := by
    dsimp [C]
    linarith [show 0 ≤ (Rmax+G)*H*L by positivity,
      show 0 ≤ (Lr : ℝ)*H*L by positivity, show 0 ≤ L*H*K by positivity]
  have hRC₄ : L*H*K ≤ C := by
    dsimp [C]
    linarith [show 0 ≤ (Rmax+G)*H*L by positivity,
      show 0 ≤ (Lr : ℝ)*H*L by positivity, show 0 ≤ L*(Lr : ℝ) by positivity]
  have hRC₅ : L ≤ C := by
    dsimp [C]
    linarith [show 0 ≤ (Rmax+G)*H*L by positivity,
      show 0 ≤ (Lr : ℝ)*H*L by positivity, show 0 ≤ L*(Lr : ℝ) by positivity,
      show 0 ≤ L*H*K by positivity]
  have hRC₆ : H ≤ C := by
    dsimp [C]
    linarith [show 0 ≤ (Rmax+G)*H*L by positivity,
      show 0 ≤ (Lr : ℝ)*H*L by positivity, show 0 ≤ L*(Lr : ℝ) by positivity,
      show 0 ≤ L*H*K by positivity]
  apply marginal_inline_rates_of_bounds hC hE hFitRate hProp hNoise
  intro n w hw
  have ht := marginal_five_terms_bounds (margData V) gStar φ B hConj hBLip
    hM hF hRmax hG (hPar _ hw.1) (hPar _ h₀) n w p m (hcount n w hw)
    (fun i hi => let hh := hw.2.1 i hi; ⟨hh.1, hh.2 _ hw.1, hh.2 _ h₀⟩)
    (fun a => ⟨hQJ _ _ hw _, hpJ _⟩) (fun a => ⟨hBmax _, hmB _⟩)
  let d := ‖fit n w - θ₀‖
  let e := propErrorL1 P V n w
  let z := meanNoiseL1 P V gStar φ θ₀ n w
  have hd : 0 ≤ d := norm_nonneg _
  have he : 0 ≤ e := Finset.sum_nonneg fun _ _ => abs_nonneg _
  have hz : 0 ≤ z := Finset.sum_nonneg fun _ _ => abs_nonneg _
  change _ ≤ C*|d| ∧ _ ≤ C*|d| * |e| ∧ _ ≤ C*|e| ∧
    _ ≤ C*(|d|+|z|) ∧ _ ≤ C*|d|
  rw [abs_of_nonneg hd, abs_of_nonneg he, abs_of_nonneg hz]
  refine ⟨ht.1.trans ?_, ht.2.1.trans ?_, ht.2.2.1.trans ?_,
    ht.2.2.2.1.trans ?_, ht.2.2.2.2.trans ?_⟩
  · calc
      (Rmax+G)*(H*L*d) = ((Rmax+G)*H*L)*d := by ring
      _ ≤ C*d := mul_le_mul_of_nonneg_right hRC₁ hd
  · calc
      ((Lr : ℝ)*e)*(H*L*d) = ((Lr : ℝ)*H*L)*d*e := by ring
      _ ≤ C*d*e := mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right hRC₂ hd) he
  · calc
      L*((Lr : ℝ)*e) = (L*(Lr : ℝ))*e := by ring
      _ ≤ C*e := mul_le_mul_of_nonneg_right hRC₃ he
  · calc
      L*(H*K*d+z) = (L*H*K)*d + L*z := by ring
      _ ≤ C*d + C*z := add_le_add (mul_le_mul_of_nonneg_right hRC₄ hd)
        (mul_le_mul_of_nonneg_right hRC₅ hz)
      _ = C*(d+z) := by ring
  · exact mul_le_mul_of_nonneg_right hRC₆ hd

/-- All five marginal endpoint summands have their asserted rates under the
same assumptions as Eq. (60). -/
theorem eq60_marginal_def9_iid_inline_rates {Ω A Y : Type*} [MeasurableSpace Ω]
    [Fintype A] [MeasurableSpace A] [MeasurableSingletonClass A] [DecidableEq A] [MeasurableSpace Y]
    (P : Measure Ω) [IsProbabilityMeasure P] (V : ℕ → Ω → A × Y)
    (hMeas : ∀ i, Measurable (V i)) (hInd : iIndepFun V P)
    (hIdent : ∀ i, IdentDistrib (V i) (V 0) P P)
    (gStar : ℝ → EReal) (hgStar : Measurable gStar)
    (φ : Y → ℝ) (hφ : Measurable φ) (B : ℝ → ℝ)
    {D near : Set (MarginalParams A)} {θ₀ : MarginalParams A} (fit : ℕ → Ω → MarginalParams A)
    {I : Set ℝ} (hI : IsCompact I) {Lg Lr : ℝ≥0}
    (hConj : LipschitzOnWith Lg (fun t => (gStar t).toReal) I)
    {c M F Rmax : ℝ} (hc : 0 < c) (hM : 0 ≤ M) (hF : 0 ≤ F) (hRmax : 0 ≤ Rmax)
    (hTrue : ∀ a, truePropensity P V a ∈ Set.Icc c (1-c))
    (hBLip : LipschitzOnWith Lr B (Set.Icc (c/2) (1-c/2)))
    (hBmax : ∀ a, |B (truePropensity P V a)| ≤ Rmax)
    (hPar : ∀ θ ∈ D, BoundedMarginalFit M θ)
    (hSample : ∀ i, ∀ᵐ w ∂P, |φ (V i w).2| ≤ F ∧
      ∀ θ ∈ D, marginalArg φ θ (margObs (V i w)) ∈ I)
    (hOpt₀ : IsRiskMin D (marginalPopulationRisk P V gStar φ B (truePropensity P V)) θ₀)
    (hOpt : HighProbability P (fun n => {w |
      IsRiskMin D (marginalEmpiricalAvg V gStar φ B n w) (fit n w)}))
    (hDev : UniformDeviation P D (marginalEmpiricalAvg V gStar φ B)
      (fun n w => marginalPopulationRisk P V gStar φ B (samplePropensity (margData V) n w))
      inverseSquareRoot)
    {gap κ₁ κ₂ : ℝ} (hNear : near ⊆ D) (h₀Near : θ₀ ∈ near)
    (hSep : RiskSeparation D near (marginalPopulationRisk P V gStar φ B (truePropensity P V)) θ₀ gap)
    (hHess : HessianRegularity near (marginalPopulationRisk P V gStar φ B (truePropensity P V)) κ₁ κ₂) :
    MarginalInlineRates P (fun n w =>
      marginalFiveEndpointTerms (margData V) gStar φ B (fit n w) θ₀
        (truePropensity P V) (trueArmMean P V gStar φ θ₀) n w) := by
  have hFit : HighProbability P (fun n => {w | fit n w ∈ D}) := by
    intro ε hε
    obtain ⟨N, hN⟩ := hOpt ε hε
    refine ⟨N, fun n hn => (measure_mono ?_).trans (hN n hn)⟩
    intro w hw hmin
    exact hw hmin.1
  have hSQ := eq60_marginal_def9_iid P V hMeas hInd hIdent gStar hgStar φ hφ B fit
    hI hConj hc hM hF hRmax hTrue hBLip hBmax hPar hSample hOpt₀ hOpt hDev hNear h₀Near hSep hHess
  exact eq60_inline_terms_of_def9_parameter_rate P V hMeas hInd hIdent gStar hgStar φ hφ B fit
    hI hConj hc hM hF hRmax hTrue hBLip hBmax hPar hSample hOpt₀.1 hFit hSQ.1

#print axioms eq60_marginal_def9_iid_inline_rates

#print axioms eq60_inline_terms_of_def9_parameter_rate

#print axioms Op_mul
#print axioms marginal_inline_rates_of_bounds
#print axioms marginal_five_terms_eq_def9
#print axioms marginal_five_terms_bounds

end
end ITBoundArxivV3Terms.RatesV3


namespace ITBoundArxivV3Terms.RatesV3

open MeasureTheory
open scoped NNReal
noncomputable section

variable {A : Type*} [Fintype A]

/-- Each arm-by-parameter block projection has Euclidean operator norm at most one. -/
theorem marginal_coordinate_difference_norm_le (θ₁ θ₀ : MarginalParams A) (b : Bool) :
    ‖(WithLp.toLp 2 (fun a => θ₁.ofLp (a,b) - θ₀.ofLp (a,b))
      : EuclideanSpace ℝ A)‖ ≤ ‖θ₁-θ₀‖ := by
  apply (sq_le_sq₀ (norm_nonneg _) (norm_nonneg _)).mp
  rw [EuclideanSpace.norm_sq_eq, EuclideanSpace.norm_sq_eq, Fintype.sum_prod_type]
  simp only [PiLp.sub_apply]
  exact Finset.sum_le_sum fun a _ =>
    Finset.single_le_sum (f := fun j : Bool => ‖θ₁.ofLp (a,j) - θ₀.ofLp (a,j)‖^2)
      (fun _ _ => sq_nonneg _) (Finset.mem_univ b)

/-- Appendix B lines 640–642 with the exact Euclidean projections and exp derivative bound. -/
theorem marginal_fit_euclidean_projections {M : ℝ} {θ₁ θ₀ : MarginalParams A}
    (hBound₁ : BoundedMarginalFit M θ₁) (hBound₀ : BoundedMarginalFit M θ₀) :
    let dh := (WithLp.toLp 2 (fun a => (marginalFit θ₁).h a PUnit.unit -
      (marginalFit θ₀).h a PUnit.unit) : EuclideanSpace ℝ A)
    let du := (WithLp.toLp 2 (fun a => (marginalFit θ₁).u a PUnit.unit -
      (marginalFit θ₀).u a PUnit.unit) : EuclideanSpace ℝ A)
    let dl := (WithLp.toLp 2 (fun a => EstimatorV3.lambda (marginalFit θ₁) a PUnit.unit -
      EstimatorV3.lambda (marginalFit θ₀) a PUnit.unit) : EuclideanSpace ℝ A)
    ‖dl‖ ≤ Real.exp M * ‖dh‖ ∧ ‖dh‖ ≤ ‖θ₁-θ₀‖ ∧ ‖du‖ ≤ ‖θ₁-θ₀‖ := by
  intro dh du dl
  refine ⟨?_, marginal_coordinate_difference_norm_le θ₁ θ₀ false,
    marginal_coordinate_difference_norm_le θ₁ θ₀ true⟩
  apply (sq_le_sq₀ (norm_nonneg _) (mul_nonneg (Real.exp_nonneg _) (norm_nonneg _))).mp
  rw [mul_pow, EuclideanSpace.norm_sq_eq, EuclideanSpace.norm_sq_eq, Finset.mul_sum]
  apply Finset.sum_le_sum
  intro a _
  dsimp [dh, dl]
  simp only [← mul_pow, EstimatorV3.lambda]
  apply (sq_le_sq₀ (abs_nonneg _) (by positivity)).mpr
  exact abs_exp_sub_exp_le_of_le _ _ M ((le_abs_self _).trans (hBound₁ a).1)
    ((le_abs_self _).trans (hBound₀ a).1)

/-- Appendix B line 647 with the unweighted ℓ∞ norm over the finite arms. -/
theorem marginal_euclidean_product_le_sup (x y : A → ℝ) :
    ‖(WithLp.toLp 2 (fun a => x a * y a) : EuclideanSpace ℝ A)‖ ≤
      ‖(WithLp.toLp 2 x : EuclideanSpace ℝ A)‖ *
        (↑(Finset.univ.sup fun a => Real.toNNReal |y a|) : ℝ) := by
  let c : ℝ≥0 := Finset.univ.sup fun a => Real.toNNReal |y a|
  have hc (a : A) : |y a| ≤ (c : ℝ) := by
    have h : Real.toNNReal |y a| ≤ c := Finset.le_sup (f := fun a => Real.toNNReal |y a|)
      (Finset.mem_univ a)
    simpa only [Real.coe_toNNReal _ (abs_nonneg _)] using NNReal.coe_le_coe.mpr h
  apply (sq_le_sq₀ (norm_nonneg _) (mul_nonneg (norm_nonneg _) c.coe_nonneg)).mp
  rw [mul_pow, EuclideanSpace.norm_sq_eq, EuclideanSpace.norm_sq_eq, Finset.sum_mul]
  apply Finset.sum_le_sum
  intro a _
  simp only [Real.norm_eq_abs, abs_mul, mul_pow]
  exact mul_le_mul_of_nonneg_left ((sq_le_sq₀ (abs_nonneg _) c.coe_nonneg).2 (hc a))
    (sq_nonneg _)

/-- The sum in Appendix B line 643 has the asserted random-comparator rate. -/
theorem marginal_term1_term5_relativeOp
    {Ω Y : Type*} [MeasurableSpace Ω] [DecidableEq A]
    (P : Measure Ω) {E : ℕ → Set Ω} (hE : HighProbability P E)
    (data : ℕ → Ω → EstimatorV3.Observation A PUnit.{1} Y)
    (gStar : ℝ → EReal) (φ : Y → ℝ) (B : ℝ → ℝ)
    (fit : ℕ → Ω → MarginalParams A) (θ₀ : MarginalParams A) (p₀ m₀ : A → ℝ)
    {M R : ℝ} (hR : 0 ≤ R) (h₀ : BoundedMarginalFit M θ₀)
    (hFit : ∀ n w, w ∈ E n → BoundedMarginalFit M (fit n w))
    (hBase : ∀ a, |B (p₀ a) + m₀ a| ≤ R) :
    RelativeOp P (fun n w =>
      let T := marginalFiveEndpointTerms data gStar φ B (fit n w) θ₀ p₀ m₀ n w
      ‖T.first‖^2 + ‖T.fifth‖^2) (fun n w => ‖fit n w - θ₀‖^2) := by
  let L := Real.exp M
  let C := (R*L)^2 + 1
  have hC : 0 < C := by dsimp [C]; positivity
  have hRL : 0 ≤ R*L := mul_nonneg hR (Real.exp_nonneg _)
  have hSup : (↑(Finset.univ.sup fun a => Real.toNNReal |B (p₀ a) + m₀ a|) : ℝ) ≤ R := by
    have h : (Finset.univ.sup fun a => Real.toNNReal |B (p₀ a) + m₀ a|) ≤ R.toNNReal :=
      Finset.sup_le fun a _ => Real.toNNReal_mono (hBase a)
    simpa only [Real.coe_toNNReal _ hR] using NNReal.coe_le_coe.mpr h
  apply relativeOp_of_highProbability_bound hC hE
  intro n w hw
  let T := marginalFiveEndpointTerms data gStar φ B (fit n w) θ₀ p₀ m₀ n w
  let d := ‖fit n w - θ₀‖
  let dl (a : A) := EstimatorV3.lambda (marginalFit (fit n w)) a PUnit.unit -
    EstimatorV3.lambda (marginalFit θ₀) a PUnit.unit
  have hd : 0 ≤ d := norm_nonneg _
  have h := marginal_fit_euclidean_projections (hFit n w hw) h₀
  have hI : ‖T.first‖ ≤ (R*L)*d := by
    calc
      _ ≤ ‖(WithLp.toLp 2 dl : EuclideanSpace ℝ A)‖ *
          (↑(Finset.univ.sup fun a => Real.toNNReal |B (p₀ a)+m₀ a|) : ℝ) :=
        marginal_euclidean_product_le_sup dl (fun a => B (p₀ a)+m₀ a)
      _ ≤ ‖(WithLp.toLp 2 dl : EuclideanSpace ℝ A)‖ * R :=
        mul_le_mul_of_nonneg_left hSup (norm_nonneg _)
      _ ≤ (L*d)*R := mul_le_mul_of_nonneg_right
        (h.1.trans (mul_le_mul_of_nonneg_left h.2.1 (Real.exp_nonneg _))) hR
      _ = (R*L)*d := by ring
  have hV : ‖T.fifth‖ ≤ d := h.2.2
  have hI' := (sq_le_sq₀ (norm_nonneg _) (mul_nonneg hRL hd)).2 hI
  have hV' := (sq_le_sq₀ (norm_nonneg _) hd).2 hV
  change |‖T.first‖^2 + ‖T.fifth‖^2| ≤ C*|d^2|
  rw [abs_of_nonneg (add_nonneg (sq_nonneg _) (sq_nonneg _)),
    abs_of_nonneg (sq_nonneg _)]
  calc
    _ ≤ ((R*L)*d)^2 + d^2 := add_le_add hI' hV'
    _ = C*d^2 := by dsimp [C]; ring

#print axioms marginal_term1_term5_relativeOp

#print axioms marginal_coordinate_difference_norm_le
#print axioms marginal_fit_euclidean_projections
#print axioms marginal_euclidean_product_le_sup

end
end ITBoundArxivV3Terms.RatesV3


namespace ITBoundArxivV3Terms.RatesV3

open MeasureTheory Filter
open scoped Asymptotics

noncomputable section

/-- The deterministic comparison scale for the norm-rate consequence of Eqs. (54)–(55). -/
def inverseQuarterRoot (n : ℕ) : ℝ := Real.rpow (n : ℝ) (-(1 : ℝ) / 4)

private theorem inverseQuarterRoot_nonneg' (n : ℕ) : 0 ≤ inverseQuarterRoot n :=
  Real.rpow_nonneg (by positivity) _

private theorem inverseQuarterRoot_sq' (n : ℕ) :
    inverseQuarterRoot n ^ 2 = inverseSquareRoot n := by
  have h : inverseQuarterRoot n ^ 2 =
      (n : ℝ) ^ ((-(1 : ℝ) / 4) * 2) :=
    (Real.rpow_two _).symm.trans (Real.rpow_mul (by positivity) _ _).symm
  rw [show (-(1 : ℝ) / 4) * 2 = -(1 : ℝ) / 2 by norm_num] at h
  exact h

variable {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω}

private theorem Op_scale_dominate_eventually' {X : ℕ → Ω → ℝ} {a b : ℕ → ℝ}
    {K : ℝ} (hK : 0 < K) (hX : Op P X a) (hscale : ∀ᶠ n in atTop, a n ≤ K * b n) :
    Op P X b := by
  obtain ⟨M, hM⟩ := eventually_atTop.1 hscale
  intro ε hε
  obtain ⟨C, hC, N, hN⟩ := hX ε hε
  refine ⟨C*K, mul_pos hC hK, max N M, fun n hn => ?_⟩
  refine (measure_mono ?_).trans (hN n ((le_max_left _ _).trans hn))
  intro ω hω
  change C * K * b n < |X n ω| at hω
  change C * a n < |X n ω|
  rw [mul_assoc] at hω
  exact (mul_le_mul_of_nonneg_left (hM n ((le_max_right _ _).trans hn)) hC.le).trans_lt hω

/-- The norm-rate consequence of Eqs. (54)–(55) and
the deterministic big-O assumptions on the two nuisance scales. -/
theorem conditional_norm_rates_of_quarter_nuisance
    {X Y : ℕ → Ω → ℝ} {r s : ℕ → ℝ}
    (hr : r =O[atTop] inverseQuarterRoot) (hs : s =O[atTop] inverseQuarterRoot)
    (hX : ConditionalParameterRate P (fun n w => X n w ^ 2) r)
    (hY : ConditionalEndpointRate P (fun n w => Y n w ^ 2) r s) :
    Op P X inverseQuarterRoot ∧ Op P Y inverseQuarterRoot := by
  obtain ⟨R, hR⟩ := Asymptotics.isBigO_iff.mp hr
  obtain ⟨S, hS⟩ := Asymptotics.isBigO_iff.mp hs
  have hr' : ∀ᶠ n in atTop, r n ^ 2 ≤ (|R| ^ 2) * inverseQuarterRoot n ^ 2 := by
    filter_upwards [hR] with n hn
    have hn' : |r n| ≤ |R| * inverseQuarterRoot n := by
      rw [Real.norm_eq_abs, Real.norm_eq_abs, abs_of_nonneg (inverseQuarterRoot_nonneg' n)] at hn
      exact hn.trans (mul_le_mul_of_nonneg_right (le_abs_self _) (inverseQuarterRoot_nonneg' n))
    rw [← sq_abs (r n), ← mul_pow]
    exact (sq_le_sq₀ (abs_nonneg _) (mul_nonneg (abs_nonneg _) (inverseQuarterRoot_nonneg' n))).2 hn'
  have hs' : ∀ᶠ n in atTop, s n ^ 2 ≤ (|S| ^ 2) * inverseQuarterRoot n ^ 2 := by
    filter_upwards [hS] with n hn
    have hn' : |s n| ≤ |S| * inverseQuarterRoot n := by
      rw [Real.norm_eq_abs, Real.norm_eq_abs, abs_of_nonneg (inverseQuarterRoot_nonneg' n)] at hn
      exact hn.trans (mul_le_mul_of_nonneg_right (le_abs_self _) (inverseQuarterRoot_nonneg' n))
    rw [← sq_abs (s n), ← mul_pow]
    exact (sq_le_sq₀ (abs_nonneg _) (mul_nonneg (abs_nonneg _) (inverseQuarterRoot_nonneg' n))).2 hn'
  refine ⟨Op_of_square inverseQuarterRoot_nonneg' ?_, Op_of_square inverseQuarterRoot_nonneg' ?_⟩
  · refine Op_scale_dominate_eventually' (K := 1 + |R|^2) (by positivity) hX ?_
    filter_upwards [hr'] with n hn
    rw [← inverseQuarterRoot_sq']
    linarith only [hn]
  · refine Op_scale_dominate_eventually' (K := 1 + |R|^2 + |S|^2) (by positivity) hY ?_
    filter_upwards [hr', hs'] with n hnr hns
    rw [← inverseQuarterRoot_sq']
    linarith only [hnr, hns]

#print axioms conditional_norm_rates_of_quarter_nuisance

end
end ITBoundArxivV3Terms.RatesV3


namespace ITBoundArxivV3Terms.DivergenceV3

open Set Filter MeasureTheory ProbabilityTheory ConvexDualV3
open scoped ENNReal Topology
noncomputable section

private def bernHalf : Measure Bool :=
  SharpRadius.bern ⟨1 / 2, by norm_num, by norm_num⟩

private instance : IsProbabilityMeasure bernHalf := by
  unfold bernHalf
  infer_instance

private def targetTrue (b : Bool) : ℝ := if b then 1 else 0

private def binaryMoment (f : ℝ → ℝ) (q : ℝ) : ℝ :=
  q * f ((1 / 2) / q) + (1 - q) * f ((1 / 2) / (1 - q))

private theorem bernHalf_mass (b : Bool) : (bernHalf {b}).toReal = 1 / 2 := by
  cases b
  · change (SharpRadius.bern _).real {false} = _
    rw [SharpRadius.bern_false]
    norm_num
  · change (SharpRadius.bern _).real {true} = _
    rw [SharpRadius.bern_true]

private theorem bernHalf_nonzero (b : Bool) : bernHalf {b} ≠ 0 := by
  intro hz
  have h := bernHalf_mass b
  rw [hz, ENNReal.toReal_zero] at h
  norm_num at h

private theorem bool_false_real (Q : Measure Bool) [IsProbabilityMeasure Q] :
    (Q {false}).toReal = 1 - (Q {true}).toReal := by
  have heq : ({true} : Set Bool)ᶜ = {false} := by ext b; cases b <;> simp
  have h := measure_add_measure_compl (μ := Q) (measurableSet_singleton true)
  rw [heq, measure_univ] at h
  have h' := congrArg ENNReal.toReal h
  rw [ENNReal.toReal_add (measure_ne_top _ _) (measure_ne_top _ _), ENNReal.toReal_one] at h'
  linarith

private theorem binaryMoment_eq_extended (f : ℝ → ℝ) (Q : Measure Bool)
    [IsProbabilityMeasure Q] (hPQ : bernHalf ≪ Q) :
    extendedExpectation Q (fun y => (f (BoundsV3.density Q bernHalf y) : EReal)) =
      (binaryMoment f (Q {true}).toReal : EReal) := by
  have hpos (a : Bool) : Q {a} ≠ 0 := fun hz => bernHalf_nonzero a (hPQ hz)
  rw [extendedExpectation_coe_eq_integral _ _ Integrable.of_finite]
  congr 1
  rw [integral_fintype (Integrable.of_finite : Integrable _ Q), Fintype.sum_bool]
  simp only [Measure.real, smul_eq_mul]
  change (Q {true}).toReal * f (density bernHalf Q true) +
    (Q {false}).toReal * f (density bernHalf Q false) = _
  rw [BinaryCausalWitness.density_bool hPQ false (hpos false),
    BinaryCausalWitness.density_bool hPQ true (hpos true), bernHalf_mass, bernHalf_mass,
    bool_false_real]
  rfl

private theorem targetTrue_expect (Q : Measure Bool) [IsProbabilityMeasure Q] :
    BoundsV3.expect Q targetTrue = (Q {true}).toReal := by
  rw [BoundsV3.expect, integral_fintype (Integrable.of_finite : Integrable _ Q),
    Fintype.sum_bool]
  simp [targetTrue, Measure.real]

private theorem binary_le_upper (f : ℝ → ℝ) (e q : ℝ) (hq₀ : 0 < q) (hq₁ : q < 1)
    (h : binaryMoment f q ≤ radius f e) :
    (q : EReal) ≤ paperAmbiguityUpper bernHalf f targetTrue (radius f e) := by
  let qi : ↑unitInterval := ⟨q, hq₀.le, hq₁.le⟩
  let Q := SharpRadius.bern qi
  let : IsProbabilityMeasure Q := by unfold Q; infer_instance
  have hPQ : bernHalf ≪ Q :=
    BinaryCausalWitness.ac_of_positive_singletons
      (BinaryCausalWitness.mass_B_ne_zero qi hq₀ hq₁)
  have hQP : Q ≪ bernHalf := BinaryCausalWitness.ac_of_positive_singletons bernHalf_nonzero
  have hQ : (Q {true}).toReal = q := SharpRadius.bern_true qi
  have hDiv := binaryMoment_eq_extended f Q hPQ
  rw [hQ] at hDiv
  have hMem : Q ∈ paperAmbiguity bernHalf f (radius f e) :=
    ⟨inferInstance, hPQ, hQP, hDiv.trans_le (EReal.coe_le_coe_iff.mpr h)⟩
  apply le_sSup
  exact ⟨Q, hMem, by rw [targetTrue_expect, hQ]⟩

private theorem binary_chi_square_moment_le_radius_iff {q : ℝ}
    (hq₀ : 0 < q) (hq₁ : q < 1) :
    binaryMoment chiSquared q ≤ radius chiSquared (1 / 2) ↔
      (q - 1 / 2)^2 ≤ 1 / 8 := by
  have hq' : 0 < 1 - q := sub_pos.mpr hq₁
  have hden : 0 < 2 * q * (1 - q) := by positivity
  have hm : binaryMoment chiSquared q = (q - 1 / 2)^2 / (2 * q * (1 - q)) := by
    unfold binaryMoment chiSquared
    field_simp [hq₀.ne', hq'.ne']
    ring
  have hr : radius chiSquared (1 / 2) = 1 / 2 := by norm_num [radius, chiSquared]
  rw [hm, hr, div_le_iff₀ hden]
  constructor <;> intro h <;> nlinarith only [h]

/-- The exact relaxed upper endpoint for the binary chi-square example. -/
theorem binary_chi_square_ambiguity_upper_exact :
    paperAmbiguityUpper bernHalf chiSquared targetTrue (radius chiSquared (1 / 2)) =
      (((1 / 2 + Real.sqrt 2 / 4) : ℝ) : EReal) := by
  have hs : 0 ≤ Real.sqrt 2 := Real.sqrt_nonneg _
  have hs₂ : (Real.sqrt 2)^2 = 2 := Real.sq_sqrt (by norm_num)
  have hs_lt : Real.sqrt 2 < 2 := by
    by_contra! hn
    have hh := (sq_le_sq₀ (by norm_num : (0 : ℝ) ≤ 2) hs).2 hn
    norm_num [hs₂] at hh
  have hsq : (Real.sqrt 2 / 4)^2 = (1 : ℝ) / 8 := by
    nlinarith only [hs₂]
  apply le_antisymm
  · apply sSup_le
    rintro z ⟨Q, hQ, hz⟩
    let _ : IsProbabilityMeasure Q := hQ.1
    have hPQ := hQ.2.1
    let q := (Q {true}).toReal
    have hpos (b : Bool) : 0 < (Q {b}).toReal :=
      ENNReal.toReal_pos (fun h => bernHalf_nonzero b (hPQ h)) (measure_ne_top _ _)
    have hq₀ : 0 < q := hpos true
    have hq₁ : q < 1 := by
      have hh := hpos false
      rw [bool_false_real] at hh
      exact sub_pos.mp hh
    have hdiv := hQ.2.2.2
    rw [binaryMoment_eq_extended _ Q hPQ, EReal.coe_le_coe_iff] at hdiv
    have hbound := (binary_chi_square_moment_le_radius_iff hq₀ hq₁).mp hdiv
    have habs : |q - 1 / 2| ≤ Real.sqrt 2 / 4 := by
      apply (sq_le_sq₀ (abs_nonneg _) (by positivity)).mp
      rwa [sq_abs, hsq]
    rw [hz, targetTrue_expect, EReal.coe_le_coe_iff]
    change q ≤ 1 / 2 + Real.sqrt 2 / 4
    linarith only [(le_abs_self (q - 1 / 2)).trans habs]
  · apply binary_le_upper
    · linarith only [hs]
    · linarith only [hs_lt]
    · apply (binary_chi_square_moment_le_radius_iff
        (by linarith only [hs]) (by linarith only [hs_lt])).mpr
      convert hsq.le using 1
      congr 1
      ring

#print axioms binary_chi_square_ambiguity_upper_exact

/-- A strict gap between the upper endpoint of the paper's ambiguity set and
the largest compatible causal mean, at propensity one half. -/
theorem binary_chi_square_causal_outer_strict :
    (∀ (Q : Measure Bool) [IsProbabilityMeasure Q],
      StructuralMixture (1 / 2) bernHalf Q → BoundsV3.expect Q targetTrue ≤ 3 / 4) ∧
    (∃ M : CausalV3.SCM Bool Unit Bool Bool Unit Unit Bool,
      M.Positivity ∧ M.MutualAC ∧ M.P true () = bernHalf ∧
      M.propensity true () = 1 / 2 ∧ BoundsV3.expect (M.Q true ()) targetTrue = 3 / 4) ∧
    ((3 / 4 : ℝ) : EReal) <
      paperAmbiguityUpper bernHalf chiSquared targetTrue (radius chiSquared (1 / 2)) := by
  refine ⟨?_, ?_, ?_⟩
  · intro Q _ h
    have hdom := structural_event_domination h ({false} : Set Bool)
    have hreal := ENNReal.toReal_mono (measure_ne_top Q _) hdom
    rw [ENNReal.toReal_mul, bernHalf_mass, bool_false_real] at hreal
    norm_num at hreal
    rw [targetTrue_expect]
    linarith
  · let p : ↑unitInterval := ⟨1 / 2, by constructor <;> norm_num⟩
    have hp₀ : 0 < (p : ℝ) := by norm_num [p]
    have hp₁ : (p : ℝ) < 1 := by norm_num [p]
    let M := BinaryCausalWitness.model p p
    refine ⟨M, BinaryCausalWitness.model_positivity p p hp₀ hp₁,
      BinaryCausalWitness.model_mutualAC p p hp₀ hp₁ hp₀ hp₁, ?_, ?_, ?_⟩
    · exact BinaryCausalWitness.model_P p p true
        (BinaryCausalWitness.mass_B_ne_zero p hp₀ hp₁ true)
    · rw [show M = BinaryCausalWitness.model p p from rfl,
        BinaryCausalWitness.model_propensity, BinaryCausalWitness.mass_B_true]
    · rw [targetTrue_expect, show M = BinaryCausalWitness.model p p from rfl,
        BinaryCausalWitness.model_Q_true_mass_true]
      norm_num [p]
  · have h := binary_le_upper chiSquared (1 / 2) (4 / 5) (by norm_num) (by norm_num)
      (by norm_num [binaryMoment, chiSquared, radius])
    exact lt_of_lt_of_le (EReal.coe_lt_coe_iff.mpr (by norm_num)) h

#print axioms binary_chi_square_causal_outer_strict

private abbrev BinaryCausalSCM := CausalV3.SCM Bool Unit Bool Bool Unit Unit Bool

private def binaryCausalHalf : ↑unitInterval := ⟨1 / 2, by constructor <;> norm_num⟩

private def binaryCausalAnchor : BinaryCausalSCM :=
  BinaryCausalWitness.model binaryCausalHalf binaryCausalHalf

/-- The shared observed law of the strictness example has four equally likely cells. -/
theorem binary_causal_observed_cell (a y : Bool) :
    (binaryCausalAnchor.observedLaw {((), a, y)}).toReal = 1 / 4 := by
  rw [binaryCausalAnchor, CausalV3.SCM.observedLaw,
    Measure.map_apply (BinaryCausalWitness.model _ _).measurable_observedMap (measurableSet_singleton _)]
  have hpre : (BinaryCausalWitness.model binaryCausalHalf binaryCausalHalf).observedMap ⁻¹' {((), a, y)} =
      ({a} : Set Bool) ×ˢ (univ ×ˢ (univ ×ˢ ({y} : Set Bool))) := by
    ext w
    simp [CausalV3.SCM.observedMap, eq_comm]
  rw [hpre, BinaryCausalWitness.model_law_rect, ENNReal.toReal_mul]
  cases a <;> cases y <;> norm_num [BinaryCausalWitness.mass_B_true,
    BinaryCausalWitness.mass_B_false, binaryCausalHalf]

section

variable {U E₀ E₁ E₂ E₃ : Type*}
  [MeasurableSpace U] [MeasurableSpace E₀] [MeasurableSpace E₁]
  [MeasurableSpace E₂] [MeasurableSpace E₃]

private theorem binary_causal_propensityKernel_observed_congr
    (M : CausalV3.SCM U Unit Bool E₀ E₁ E₂ E₃) (N : BinaryCausalSCM)
    (h : M.observedLaw = N.observedLaw) : M.propensityKernel = N.propensityKernel := by
  let π := fun o : Unit × Bool × Bool => (o.1, o.2.1)
  have hπ : Measurable π := measurable_of_finite _
  have hmapM : M.observedLaw.map π =
      M.exogenousLaw.map (fun w => (M.covariate w, M.treatment w)) := by
    rw [CausalV3.SCM.observedLaw, Measure.map_map hπ M.measurable_observedMap]
    rfl
  have hmapN : N.observedLaw.map π =
      N.exogenousLaw.map (fun w => (N.covariate w, N.treatment w)) := by
    rw [CausalV3.SCM.observedLaw, Measure.map_map hπ N.measurable_observedMap]
    rfl
  simp only [CausalV3.SCM.propensityKernel, condDistrib, ← hmapM, ← hmapN, h]

private theorem binary_causal_observationalKernel_observed_congr
    (M : CausalV3.SCM U Unit Bool E₀ E₁ E₂ E₃) (N : BinaryCausalSCM)
    (h : M.observedLaw = N.observedLaw) : M.observationalKernel = N.observationalKernel := by
  let π := fun o : Unit × Bool × Bool => ((o.2.1, o.1), o.2.2)
  have hπ : Measurable π := measurable_of_finite _
  have hmapM : M.observedLaw.map π =
      M.exogenousLaw.map (fun w => ((M.treatment w, M.covariate w), M.outcome w)) := by
    rw [CausalV3.SCM.observedLaw, Measure.map_map hπ M.measurable_observedMap]
    rfl
  have hmapN : N.observedLaw.map π =
      N.exogenousLaw.map (fun w => ((N.treatment w, N.covariate w), N.outcome w)) := by
    rw [CausalV3.SCM.observedLaw, Measure.map_map hπ N.measurable_observedMap]
    rfl
  simp only [CausalV3.SCM.observationalKernel, condDistrib, ← hmapM, ← hmapN, h]

/-- The common observed law fixes the treated propensity and conditional outcome law. -/
theorem binary_causal_treated_observables (M : CausalV3.SCM U Unit Bool E₀ E₁ E₂ E₃)
    (h : M.observedLaw = binaryCausalAnchor.observedLaw) :
    M.propensity true () = 1 / 2 ∧ M.P true () = bernHalf := by
  have hp₀ : 0 < (binaryCausalHalf : ℝ) := by norm_num [binaryCausalHalf]
  have hp₁ : (binaryCausalHalf : ℝ) < 1 := by norm_num [binaryCausalHalf]
  constructor
  · unfold CausalV3.SCM.propensity
    rw [binary_causal_propensityKernel_observed_congr M binaryCausalAnchor h]
    change (BinaryCausalWitness.model binaryCausalHalf binaryCausalHalf).propensity true () = _
    rw [BinaryCausalWitness.model_propensity, BinaryCausalWitness.mass_B_true]
    rfl
  · unfold CausalV3.SCM.P
    rw [binary_causal_observationalKernel_observed_congr M binaryCausalAnchor h]
    exact BinaryCausalWitness.model_P binaryCausalHalf binaryCausalHalf true
      (BinaryCausalWitness.mass_B_ne_zero binaryCausalHalf hp₀ hp₁ true)

/-- The causal upper bound applies for any exogenous spaces and laws. -/
theorem binary_causal_compatible_upper (M : CausalV3.SCM U Unit Bool E₀ E₁ E₂ E₃)
    (h : M.observedLaw = binaryCausalAnchor.observedLaw) :
    BoundsV3.expect (M.Q true ()) targetTrue ≤ 3 / 4 := by
  obtain ⟨he, hP⟩ := binary_causal_treated_observables M h
  have : IsProbabilityMeasure (M.exogenousLaw.map M.covariate) :=
    (Measure.isProbabilityMeasure_map_iff M.measurable_covariate.aemeasurable).2 inferInstance
  have : IsProbabilityMeasure (M.Q true ()) := by
    unfold CausalV3.SCM.Q CausalV3.SCM.interventionalKernel
    infer_instance
  obtain ⟨⟨⟩, hmix⟩ := (ITBoundV4Conditional.scm_conditional_structuralMixture M true).exists
  have ht : ((M.propensityKernel ()) {true}).toNNReal = (1 / 2 : ℝ≥0) := by
    apply NNReal.eq
    simpa [CausalV3.SCM.propensity, ENNReal.coe_toNNReal_eq_toReal] using he
  rw [hP, ht] at hmix
  exact binary_chi_square_causal_outer_strict.1 _ hmix

end

/-- The structural endpoint is attained over SCMs with the same full observed law,
under the paper's positivity and mutual absolute-continuity assumptions. -/
theorem binary_causal_compatible_maximum :
    IsGreatest (CausalV3.identifiedSet CausalV3.SCM.observedLaw
      (fun M : BinaryCausalSCM => BoundsV3.expect (M.Q true ()) targetTrue)
      {M | M.Positivity ∧ M.MutualAC} binaryCausalAnchor.observedLaw) (3 / 4) := by
  constructor
  · have hp₀ : 0 < (binaryCausalHalf : ℝ) := by norm_num [binaryCausalHalf]
    have hp₁ : (binaryCausalHalf : ℝ) < 1 := by norm_num [binaryCausalHalf]
    refine ⟨binaryCausalAnchor, ⟨⟨BinaryCausalWitness.model_positivity _ _ hp₀ hp₁,
      BinaryCausalWitness.model_mutualAC _ _ hp₀ hp₁ hp₀ hp₁⟩, rfl⟩, ?_⟩
    change BoundsV3.expect (binaryCausalAnchor.Q true ()) targetTrue = _
    have : IsProbabilityMeasure (binaryCausalAnchor.Q true ()) := by
      unfold binaryCausalAnchor
      infer_instance
    rw [targetTrue_expect, binaryCausalAnchor, BinaryCausalWitness.model_Q_true_mass_true]
    norm_num [binaryCausalHalf]
  · rintro r ⟨M, ⟨_, hobs⟩, rfl⟩
    exact binary_causal_compatible_upper M hobs

#print axioms binary_causal_observed_cell
#print axioms binary_causal_treated_observables
#print axioms binary_causal_compatible_upper
#print axioms binary_causal_compatible_maximum


/-- Proposition 2: the exact relaxed endpoint exceeds the compatible causal maximum.
The relaxed endpoint is attained by an admissible Bernoulli outcome law. -/
theorem binary_chi_square_fixed_law_nonsharpness :
    (∃ Q ∈ paperAmbiguity bernHalf chiSquared (radius chiSquared (1 / 2)),
      BoundsV3.expect Q targetTrue = 1 / 2 + Real.sqrt 2 / 4) ∧
    paperAmbiguityUpper bernHalf chiSquared targetTrue (radius chiSquared (1 / 2)) =
      (((1 / 2 + Real.sqrt 2 / 4) : ℝ) : EReal) ∧
    IsGreatest (CausalV3.identifiedSet CausalV3.SCM.observedLaw
      (fun M : BinaryCausalSCM => BoundsV3.expect (M.Q true ()) targetTrue)
      {M | M.Positivity ∧ M.MutualAC} binaryCausalAnchor.observedLaw) (3 / 4) ∧
    ((3 / 4 : ℝ) : EReal) <
      paperAmbiguityUpper bernHalf chiSquared targetTrue (radius chiSquared (1 / 2)) := by
  refine ⟨?_, binary_chi_square_ambiguity_upper_exact,
    binary_causal_compatible_maximum, binary_chi_square_causal_outer_strict.2.2⟩
  have hs₂ : (Real.sqrt 2)^2 = 2 := Real.sq_sqrt (by norm_num)
  have hs : Real.sqrt 2 < 2 := by
    by_contra! hn
    have hh := (sq_le_sq₀ (by norm_num : (0 : ℝ) ≤ 2) (Real.sqrt_nonneg _)).2 hn
    norm_num [hs₂] at hh
  let q := (1 / 2 + Real.sqrt 2 / 4 : ℝ)
  have hq₀ : 0 < q := by dsimp [q]; positivity
  have hq₁ : q < 1 := by dsimp [q]; linarith only [hs]
  let qi : ↑unitInterval := ⟨q, hq₀.le, hq₁.le⟩
  let Q := SharpRadius.bern qi
  let : IsProbabilityMeasure Q := by unfold Q; infer_instance
  have hPQ : bernHalf ≪ Q := BinaryCausalWitness.ac_of_positive_singletons
    (BinaryCausalWitness.mass_B_ne_zero qi hq₀ hq₁)
  have hQP : Q ≪ bernHalf := BinaryCausalWitness.ac_of_positive_singletons bernHalf_nonzero
  have hQ : (Q {true}).toReal = q := SharpRadius.bern_true qi
  have hDiv := binaryMoment_eq_extended chiSquared Q hPQ
  rw [hQ] at hDiv
  have hM : binaryMoment chiSquared q ≤ radius chiSquared (1 / 2) := by
    apply (binary_chi_square_moment_le_radius_iff hq₀ hq₁).mpr
    dsimp [q]
    nlinarith only [hs₂]
  exact ⟨Q, ⟨inferInstance, hPQ, hQP, hDiv.trans_le (EReal.coe_le_coe_iff.mpr hM)⟩,
    (targetTrue_expect Q).trans hQ⟩

#print axioms binary_chi_square_fixed_law_nonsharpness

private def hingeGenerator (e x : ℝ) : ℝ := max (x - 1 / e) 0

private theorem hinge_isGenerator {e : ℝ} (he₀ : 0 < e) (he₁ : e ≤ 1) :
    IsGenerator (hingeGenerator e) := by
  have hc : Convex ℝ (Ici (0 : ℝ)) := convex_Ici _
  have h₀ : ConvexOn ℝ (Ici (0 : ℝ)) (fun x : ℝ ↦ x - 1 / e) := by
    refine ⟨hc, fun x _ y _ a b _ _ hab => ?_⟩
    simp only [smul_eq_mul]
    nlinarith [congrArg (fun t : ℝ => t * (1 / e)) hab]
  refine ⟨h₀.sup (convexOn_const (0 : ℝ) hc), ?_⟩
  have h : (1 : ℝ) ≤ 1 / e := (le_div_iff₀ he₀).2 (by simpa using he₁)
  exact max_eq_right (sub_nonpos.mpr h)

private def regularizedHinge (e ε r : ℝ) : ℝ := hingeGenerator e r + ε * tv r

private theorem regularizedHinge_isGenerator {e ε : ℝ} (he₀ : 0 < e) (he₁ : e ≤ 1)
    (hε : 0 ≤ ε) : IsGenerator (regularizedHinge e ε) := by
  have a := (hinge_isGenerator he₀ he₁).1.add
    (ITBoundV4Corollaries.tv_isGenerator.1.smul hε)
  refine ⟨a, ?_⟩
  simp [regularizedHinge, (hinge_isGenerator he₀ he₁).2, ITBoundV4Corollaries.tv_isGenerator.2]

private theorem regularizedHinge_radius {e ε : ℝ} (he₀ : 0 < e) (he₁ : e ≤ 1) :
    radius (regularizedHinge e ε) e = ε * (1 - e) := by
  have hrad := ITBoundV4Corollaries.tv_radius_exact he₀ he₁
  unfold radius at hrad ⊢
  unfold regularizedHinge hingeGenerator
  rw [sub_self, max_self, max_eq_right (by linarith [one_div_pos.mpr he₀])]
  linear_combination ε * hrad

private theorem regularizedHinge_upper_le {e ε : ℝ} (he₀ : 0 < e) (he₁ : e ≤ 1)
    (hε : 0 ≤ ε) :
    paperAmbiguityUpper bernHalf (regularizedHinge e ε) targetTrue
      (radius (regularizedHinge e ε) e) ≤ ((1 - e / 2 + e * (ε * (1 - e)) : ℝ) : EReal) := by
  apply sSup_le
  rintro _ ⟨Q, ⟨hQ, hPQ, _, hDiv⟩, rfl⟩
  let : IsProbabilityMeasure Q := hQ
  rw [binaryMoment_eq_extended _ Q hPQ, regularizedHinge_radius he₀ he₁,
    EReal.coe_le_coe_iff] at hDiv
  rw [targetTrue_expect, EReal.coe_le_coe_iff]
  let q := (Q {true}).toReal
  have hfalse : 0 < 1 - q := by
    rw [← bool_false_real]
    exact ENNReal.toReal_pos (fun hz => bernHalf_nonzero false (hPQ hz)) (measure_ne_top _ _)
  have hq : 0 ≤ q := ENNReal.toReal_nonneg
  have htv (x : ℝ) : 0 ≤ ε * tv x := mul_nonneg hε (by unfold tv; positivity)
  have hleft : 0 ≤ q * regularizedHinge e ε ((1 / 2) / q) :=
    mul_nonneg hq (add_nonneg (le_max_right _ _) (htv _))
  have hright : (1 / 2 : ℝ) / (1 - q) - 1 / e ≤ regularizedHinge e ε ((1 / 2) / (1 - q)) :=
    (le_max_left _ _).trans (le_add_of_nonneg_right (htv _))
  have hcancel : (1 - q) * ((1 / 2) / (1 - q) - 1 / e) = 1 / 2 - (1 - q) / e := by
    field_simp
  have hterm := mul_le_mul_of_nonneg_left hright hfalse.le
  rw [hcancel] at hterm
  change q * regularizedHinge e ε ((1 / 2) / q) +
    (1 - q) * regularizedHinge e ε ((1 / 2) / (1 - q)) ≤ ε * (1 - e) at hDiv
  have he := mul_le_mul_of_nonneg_left (show 1 / 2 - (1 - q) / e ≤ ε * (1 - e) by linarith) he₀.le
  have heq : e * (1 / 2 - (1 - q) / e) = e / 2 - (1 - q) := by
    field_simp
  rw [heq] at he
  exact (show q ≤ 1 - e / 2 + e * (ε * (1 - e)) by linarith)

private theorem convex_chord_cases (f : ℝ → ℝ) (hf : IsGenerator f) :
    binaryMoment f (7 / 8) < radius f (1 / 4) ∨
      binaryMoment f (7 / 8) = 0 ∧ radius f (1 / 2) = 0 := by
  have hc (a b x : ℝ) (ha : 0 ≤ a) (hb : 0 ≤ b) (hx : 0 ≤ x) (hc : a + b = 1) :
      f (b * x) ≤ a * f 0 + b * f x := by
    simpa [smul_eq_mul] using hf.1.2 (show 0 ∈ Ici (0 : ℝ) by simp) (show x ∈ Ici 0 from hx) ha hb hc
  have hch := hc (6/7) (1/7) 4 (by norm_num) (by norm_num) (by norm_num) (by norm_num)
  have hu₁ := hc (3/4) (1/4) 4 (by norm_num) (by norm_num) (by norm_num) (by norm_num)
  have hu₂ := hc (1/2) (1/2) 4 (by norm_num) (by norm_num) (by norm_num) (by norm_num)
  have hl₁ := hc (3/7) (4/7) 1 (by norm_num) (by norm_num) (by norm_num) (by norm_num)
  have hl₂ := hc (5/7) (2/7) 2 (by norm_num) (by norm_num) (by norm_num) (by norm_num)
  norm_num at hch hu₁ hu₂ hl₁ hl₂
  rcases lt_or_eq_of_le hch with hlt | heq
  · left
    norm_num [binaryMoment, radius]
    linarith
  · right
    norm_num [binaryMoment, radius]
    rw [hf.2] at hu₁ hl₁
    constructor <;> linarith

private theorem binaryMoment_continuousAt (f : ℝ → ℝ) (hf : IsGenerator f)
    {q : ℝ} (hq₀ : 0 < q) (hq₁ : q < 1) : ContinuousAt (binaryMoment f) q := by
  have hfc : ContinuousOn f (Ioi 0) := by
    simpa only [interior_Ici] using hf.1.continuousOn_interior
  have hhalf : (0 : ℝ) < 1 / 2 := by norm_num
  have h₀ : ContinuousAt f ((1 / 2) / q) :=
    (hfc _ (div_pos hhalf hq₀)).continuousAt
      (isOpen_Ioi.mem_nhds (div_pos hhalf hq₀))
  have h₁ : ContinuousAt f ((1 / 2) / (1 - q)) :=
    (hfc _ (div_pos hhalf (sub_pos.mpr hq₁))).continuousAt
      (isOpen_Ioi.mem_nhds (div_pos hhalf (sub_pos.mpr hq₁)))
  have hq : ContinuousAt (fun x : ℝ ↦ 1 - x) q := continuousAt_const.sub continuousAt_id
  have hconst : ContinuousAt (fun _ : ℝ ↦ (1 / 2 : ℝ)) q := continuousAt_const
  have hdiv₀ : ContinuousAt (fun x : ℝ ↦ (1 / 2) / x) q :=
    hconst.div continuousAt_id hq₀.ne'
  have hdiv₁ : ContinuousAt (fun x : ℝ ↦ (1 / 2) / (1 - x)) q :=
    hconst.div hq (sub_pos.mpr hq₁).ne'
  have H₀ : ContinuousAt (fun x : ℝ ↦ f ((1 / 2) / x)) q :=
    ContinuousAt.comp_of_eq h₀ hdiv₀ rfl
  have H₁ : ContinuousAt (fun x : ℝ ↦ f ((1 / 2) / (1 - x))) q :=
    ContinuousAt.comp_of_eq h₁ hdiv₁ rfl
  exact (continuousAt_id.mul H₀).add (hq.mul H₁)

private theorem binary_upper_gap (f : ℝ → ℝ) (hf : IsGenerator f) :
    ∃ e q : ℝ, 0 < e ∧ e < 1 ∧ 1 - e / 2 < q ∧
      (q : EReal) ≤ paperAmbiguityUpper bernHalf f targetTrue (radius f e) := by
  rcases convex_chord_cases f hf with hn | ⟨hd, hr⟩
  · let F := 𝓝[>] (7 / 8 : ℝ)
    have : F.NeBot := nhdsWithin_Ioi_neBot (le_refl _)
    have he₁ : ∀ᶠ q in F, binaryMoment f q < radius f (1 / 4) :=
      (binaryMoment_continuousAt f hf (by norm_num) (by norm_num) |>.eventually_lt continuousAt_const hn).filter_mono
        nhdsWithin_le_nhds
    have he₂ : ∀ᶠ q in F, q < (1 : ℝ) :=
      mem_nhdsWithin_of_mem_nhds (Iio_mem_nhds (by norm_num))
    have he₃ : ∀ᶠ q in F, (7 / 8 : ℝ) < q := self_mem_nhdsWithin
    obtain ⟨q, hqf, hq₁, hq₀⟩ := (he₁.and (he₂.and he₃)).exists
    exact ⟨1 / 4, q, by norm_num, by norm_num, by linarith,
      binary_le_upper f _ q (by linarith) hq₁ hqf.le⟩
  · exact ⟨1 / 2, 7 / 8, by norm_num, by norm_num, by norm_num,
      binary_le_upper f _ _ (by norm_num) (by norm_num) (by rw [hd, hr])⟩

/-- For every generator, another generator with strictly positive radius
gives a strictly smaller population upper endpoint in a binary observational model. -/
theorem no_generator_uniformly_tightest_population_upper (f : ℝ → ℝ)
    (hf : IsGenerator f) : ∃ (e : ℝ) (g : ℝ → ℝ),
      0 < e ∧ e < 1 ∧ IsGenerator g ∧ 0 < radius g e ∧
      paperAmbiguityUpper bernHalf g targetTrue (radius g e) <
        paperAmbiguityUpper bernHalf f targetTrue (radius f e) := by
  obtain ⟨e, q, he₀, he₁, hgap, hupper⟩ := binary_upper_gap f hf
  let ε := (q - (1 - e / 2)) / (2 * e)
  have hε : 0 < ε := div_pos (sub_pos.mpr hgap) (by positivity)
  refine ⟨e, regularizedHinge e ε, he₀, he₁,
    regularizedHinge_isGenerator he₀ he₁.le hε.le, ?_, ?_⟩
  · rw [regularizedHinge_radius he₀ he₁.le]
    exact mul_pos hε (sub_pos.mpr he₁)
  · apply (regularizedHinge_upper_le he₀ he₁.le hε.le).trans_lt
    apply lt_of_lt_of_le ?_ hupper
    apply EReal.coe_lt_coe_iff.mpr
    have heq : e * ε = (q - (1 - e / 2)) / 2 := by
      unfold ε
      field_simp
    calc 1 - e / 2 + e * (ε * (1 - e)) = 1 - e / 2 + (e * ε) * (1 - e) := by ring
      _ < 1 - e / 2 + (e * ε) := by nlinarith [mul_pos (mul_pos he₀ hε) he₀]
      _ < q := by rw [heq]; linarith

#print axioms no_generator_uniformly_tightest_population_upper
end
end ITBoundArxivV3Terms.DivergenceV3


namespace ITBoundArxivV3Terms.DivergenceV3

open MeasureTheory Set

noncomputable section

/-- A binary observational point mass forces the same interventional law under
the paper's mutual-absolute-continuity assumption. -/
theorem probability_eq_dirac_true_of_ac (Q : Measure Bool) [IsProbabilityMeasure Q]
    (h : Q ≪ Measure.dirac true) :
    Q = Measure.dirac true := by
  have hfalse : Q {false} = 0 := h (by simp)
  have heq : ({true} : Set Bool)ᶜ = {false} := by ext b; cases b <;> simp
  have htrue := measure_add_measure_compl (μ := Q) (measurableSet_singleton true)
  rw [heq, hfalse, add_zero, measure_univ] at htrue
  apply Measure.ext_of_singleton
  intro b
  cases b <;> simp [hfalse, htrue]

/-- With fixed observational law concentrated at one outcome, every mutually
absolutely continuous interventional law has zero KL divergence. For a
propensity of one half the uniform KL radius is strictly positive. -/
theorem fixed_observational_point_mass_smaller_kl_radius
    (Q : Measure Bool) [IsProbabilityMeasure Q]
    (hQP : Q ≪ Measure.dirac true) (hint : CanIntegrate (Measure.dirac true) Q kl) :
    fDivergence (Measure.dirac true) Q kl hint = 0 ∧
      0 < radius kl (1 / 2) := by
  constructor
  · have h := probability_eq_dirac_true_of_ac Q hQP
    subst Q
    unfold fDivergence
    have hae : (fun b ↦ kl (density (Measure.dirac true) (Measure.dirac true) b)) =ᵐ[Measure.dirac true]
        (fun _ ↦ (0 : ℝ)) := by
      filter_upwards [Measure.rnDeriv_self (Measure.dirac true)] with b hb
      simp [density, hb, kl]
    rw [integral_congr_ae hae]
    exact integral_zero _ _
  · unfold radius kl
    norm_num
    positivity

#print axioms fixed_observational_point_mass_smaller_kl_radius
end
end ITBoundArxivV3Terms.DivergenceV3


namespace ITBoundArxivV3Terms.CausalV3.SCM

open MeasureTheory ProbabilityTheory

noncomputable section

variable {U X Y E₀ E₁ E₂ E₃ : Type*}
  [MeasurableSpace U] [MeasurableSpace X] [MeasurableSpace Y]
  [MeasurableSpace E₀] [MeasurableSpace E₁] [MeasurableSpace E₂] [MeasurableSpace E₃]
  [StandardBorelSpace Y] [Nonempty Y]

/-- A competing finite kernel is a version of the observational outcome law
exactly when it disintegrates the observational joint law against the
treatment-covariate marginal. -/
theorem observationalKernel_identified_ae (M : SCM U X Y E₀ E₁ E₂ E₃)
    (κ : Kernel (Bool × X) Y) [IsFiniteKernel κ] :
    (M.observationalKernel =ᵐ[
      M.observedLaw.map (fun v : X × Bool × Y ↦ (v.2.1, v.1))] κ) ↔
    M.observedLaw.map (fun v : X × Bool × Y ↦ ((v.2.1, v.1), v.2.2)) =
      M.observedLaw.map (fun v : X × Bool × Y ↦ (v.2.1, v.1)) ⊗ₘ κ := by
  have hAX : Measurable (fun v : X × Bool × Y ↦ (v.2.1, v.1)) :=
    (measurable_fst.comp measurable_snd).prodMk measurable_fst
  have hAXY : Measurable (fun v : X × Bool × Y ↦ ((v.2.1, v.1), v.2.2)) :=
    hAX.prodMk (measurable_snd.comp measurable_snd)
  unfold SCM.observedLaw
  rw [Measure.map_map hAX M.measurable_observedMap, Measure.map_map hAXY M.measurable_observedMap]
  exact condDistrib_ae_eq_iff_measure_eq_compProd
    (M.measurable_treatment.prodMk M.measurable_covariate).aemeasurable
    M.measurable_outcome.aemeasurable κ

#print axioms observationalKernel_identified_ae
end
end ITBoundArxivV3Terms.CausalV3.SCM


namespace ITBoundArxivV3Terms.ExponentialV3

/-- A compact parameter restriction and a continuous finite moment imply
finite endpoints for any divergence-selected subset containing the true parameter. -/
theorem compact_restricted_moment_interval
    {Param : Type*} [TopologicalSpace Param] {K : Set Param}
    (hK : IsCompact K) (m : Param → ℝ) (hm : ContinuousOn m K)
    (d : Param → EReal) (r : ℝ) (θ : Param) (hθ : θ ∈ K) (hd : d θ ≤ (r : EReal)) :
    let S := m '' {u ∈ K | d u ≤ (r : EReal)}
    BddBelow S ∧ BddAbove S ∧ sInf S ≤ m θ ∧ m θ ≤ sSup S := by
  let S := m '' {u ∈ K | d u ≤ (r : EReal)}
  have hc := hK.image_of_continuousOn hm
  have hs : S ⊆ m '' K := Set.image_mono (fun _ hu ↦ hu.1)
  have hl : BddBelow S := BddBelow.mono hs hc.bddBelow
  have hu : BddAbove S := BddAbove.mono hs hc.bddAbove
  have hx : m θ ∈ S := ⟨θ, ⟨hθ, hd⟩, rfl⟩
  exact ⟨hl, hu, csInf_le hl hx, le_csSup hu hx⟩

end ITBoundArxivV3Terms.ExponentialV3

#print axioms ITBoundArxivV3Terms.ExponentialV3.compact_restricted_moment_interval



open MeasureTheory ProbabilityTheory
open scoped ENNReal NNReal

namespace ITBoundArxivV3Terms.ExponentialV3

private theorem poisson_moment_weight_hasSum (r : ℝ≥0) :
    HasSum (fun n : ℕ ↦ Real.exp (-(r : ℝ)) * (r : ℝ) ^ n / (n.factorial : ℝ) * (n : ℝ))
      (r : ℝ) := by
  let w : ℕ → ℝ := fun n ↦ Real.exp (-(r : ℝ)) * (r : ℝ) ^ n / (n.factorial : ℝ)
  have hshift (n : ℕ) : w (n + 1) * ((n + 1 : ℕ) : ℝ) = (r : ℝ) * w n := by
    dsimp [w]
    rw [pow_succ, Nat.factorial_succ, Nat.cast_mul, Nat.cast_add, Nat.cast_one]
    have h₁ : (n : ℝ) + 1 ≠ 0 := by positivity
    have h₂ : (n.factorial : ℝ) ≠ 0 := by positivity
    field_simp [h₁, h₂]
  have h₁ : HasSum (fun n : ℕ ↦ (r : ℝ) * w n) (r : ℝ) := by
    simpa only [mul_one] using (hasSum_one_poissonMeasure r).mul_left (r : ℝ)
  have h₂ : HasSum (fun n : ℕ ↦ w (n + 1) * ((n + 1 : ℕ) : ℝ)) (r : ℝ) := by
    simpa only [hshift] using h₁
  simpa only [Finset.range_one, Finset.sum_singleton, Nat.cast_zero, mul_zero, add_zero]
    using (hasSum_nat_add_iff (f := fun n : ℕ ↦ w n * (n : ℝ)) 1).mp h₂

/-- The first moment exists for the actual Poisson measure in the paper. -/
theorem poisson_outcome_integrable (p : Rate) :
    Integrable (fun n : ℕ ↦ (n : ℝ)) (poissonLaw p) := by
  rw [poissonLaw, integrable_poissonMeasure_iff]
  have heq (n : ℕ) : ‖(n : ℝ)‖ = (n : ℝ) := Real.norm_of_nonneg (Nat.cast_nonneg n)
  simp_rw [heq]
  exact (poisson_moment_weight_hasSum (Real.toNNReal p.val)).summable

/-- The first moment of the actual Poisson law equals its rate. -/
theorem poisson_outcome_mean (p : Rate) :
    ∫ n : ℕ, (n : ℝ) ∂poissonLaw p = p.val := by
  have h := (hasSum_integral_poissonMeasure (poisson_outcome_integrable p)).tsum_eq
  have h' := (poisson_moment_weight_hasSum (Real.toNNReal p.val)).tsum_eq
  change (∑' n : ℕ, (Real.exp (-(↑(Real.toNNReal p.val) : ℝ)) *
    (↑(Real.toNNReal p.val) : ℝ) ^ n / (n.factorial : ℝ)) • (n : ℝ)) = _ at h
  simp only [smul_eq_mul] at h
  rw [poissonLaw, ← h, h', Real.toNNReal_of_nonneg p.property.le]
  rfl

theorem poisson_zero_probability (p : Rate) :
    poissonLaw p {0} = ENNReal.ofReal (Real.exp (-p.val)) := by
  rw [poissonLaw, poissonMeasure_singleton, Real.toNNReal_of_nonneg p.property.le]
  norm_num

/-- Structural domination yields a finite upper bound without truncating a
Poisson outcome. Both laws are assumed to be in the Poisson family. -/
theorem poisson_rate_upper_of_structuralMixture (p q : Rate) {e : ℝ≥0} (he : 0 < e)
    (h : DivergenceV3.StructuralMixture e (poissonLaw p) (poissonLaw q)) :
    q.val ≤ p.val - Real.log (e : ℝ) := by
  have h₀ := DivergenceV3.structural_event_domination h {0}
  rw [poisson_zero_probability, poisson_zero_probability] at h₀
  have hr := ENNReal.toReal_mono ENNReal.ofReal_ne_top h₀
  simp only [ENNReal.toReal_mul, ENNReal.toReal_ofReal (Real.exp_pos _).le] at hr
  change (e : ℝ) * Real.exp (-p.val) ≤ Real.exp (-q.val) at hr
  have hp : 0 < (e : ℝ) := by exact_mod_cast he
  have hl := Real.log_le_log (mul_pos hp (Real.exp_pos _)) hr
  rw [Real.log_mul hp.ne' (Real.exp_ne_zero _), Real.log_exp, Real.log_exp] at hl
  linarith only [hl]

theorem poisson_interventional_mean_bounded (p q : Rate) {e : ℝ≥0} (he : 0 < e)
    (h : DivergenceV3.StructuralMixture e (poissonLaw p) (poissonLaw q)) :
    0 ≤ (∫ n : ℕ, (n : ℝ) ∂poissonLaw q) ∧
      (∫ n : ℕ, (n : ℝ) ∂poissonLaw q) ≤
        (∫ n : ℕ, (n : ℝ) ∂poissonLaw p) - Real.log (e : ℝ) := by
  simpa only [poisson_outcome_mean] using
    ⟨q.property.le, poisson_rate_upper_of_structuralMixture p q he h⟩


theorem poisson_atom_probability (p : Rate) (n : ℕ) :
    poissonLaw p {n} = ENNReal.ofReal (Real.exp (-p.val) * p.val ^ n / (n.factorial : ℝ)) := by
  rw [poissonLaw, poissonMeasure_singleton, Real.toNNReal_of_nonneg p.property.le]
  rfl

/-- Domination at every atom rules out an interventional Poisson rate below the
observational rate. -/
theorem poisson_rate_lower_of_structuralMixture (p q : Rate) {e : ℝ≥0} (he : 0 < e)
    (h : DivergenceV3.StructuralMixture e (poissonLaw p) (poissonLaw q)) :
    p.val ≤ q.val := by
  by_contra hnol
  have hpq : q.val < p.val := lt_of_not_ge hnol
  have hratio : 1 < p.val / q.val := (one_lt_div q.property).2 hpq
  have heR : 0 < (e : ℝ) := by exact_mod_cast he
  have hE : 0 < (e : ℝ) * Real.exp (-p.val) := mul_pos heR (Real.exp_pos _)
  obtain ⟨n, hn⟩ := pow_unbounded_of_one_lt
    (Real.exp (-q.val) / ((e : ℝ) * Real.exp (-p.val))) hratio
  have hstrict : Real.exp (-q.val) < (p.val / q.val) ^ n * ((e : ℝ) * Real.exp (-p.val)) :=
    (div_lt_iff₀ hE).mp hn
  have hqN : 0 < q.val ^ n := pow_pos q.property _
  have hcontra : Real.exp (-q.val) * q.val ^ n < ((e : ℝ) * Real.exp (-p.val)) * p.val ^ n :=
    calc
      _ < (p.val / q.val) ^ n * ((e : ℝ) * Real.exp (-p.val)) * q.val ^ n :=
        mul_lt_mul_of_pos_right hstrict hqN
      _ = _ := by
        rw [div_pow,
          show (p.val ^ n / q.val ^ n) * ((e : ℝ) * Real.exp (-p.val)) * q.val ^ n =
            ((e : ℝ) * Real.exp (-p.val)) * ((p.val ^ n / q.val ^ n) * q.val ^ n) by ring,
          div_mul_cancel₀ _ hqN.ne']
  have h₀ := DivergenceV3.structural_event_domination h {n}
  rw [poisson_atom_probability, poisson_atom_probability] at h₀
  have hr := ENNReal.toReal_mono ENNReal.ofReal_ne_top h₀
  have hpW : 0 ≤ Real.exp (-p.val) * p.val ^ n / (n.factorial : ℝ) := by
    have hp := p.property
    positivity
  have hqW : 0 ≤ Real.exp (-q.val) * q.val ^ n / (n.factorial : ℝ) := by
    have hq := q.property
    positivity
  rw [ENNReal.toReal_mul, ENNReal.toReal_ofReal hpW, ENNReal.toReal_ofReal hqW] at hr
  change (e : ℝ) * (Real.exp (-p.val) * p.val ^ n / (n.factorial : ℝ)) ≤
      Real.exp (-q.val) * q.val ^ n / (n.factorial : ℝ) at hr
  rw [← mul_div_assoc, ← mul_assoc (e : ℝ) (Real.exp (-p.val))] at hr
  exact hcontra.not_ge ((div_le_div_iff_of_pos_right (by positivity)).mp hr)

/-- A causal interval for the unbounded first moment under a shared Poisson
family restriction. The expression uses the observational mean and propensity. -/
theorem poisson_interventional_mean_interval (p q : Rate) {e : ℝ≥0} (he : 0 < e)
    (h : DivergenceV3.StructuralMixture e (poissonLaw p) (poissonLaw q)) :
    (∫ n : ℕ, (n : ℝ) ∂poissonLaw p) ≤ (∫ n : ℕ, (n : ℝ) ∂poissonLaw q) ∧
      (∫ n : ℕ, (n : ℝ) ∂poissonLaw q) ≤
        (∫ n : ℕ, (n : ℝ) ∂poissonLaw p) - Real.log (e : ℝ) := by
  simpa only [poisson_outcome_mean] using
    ⟨poisson_rate_lower_of_structuralMixture p q he h,
      poisson_rate_upper_of_structuralMixture p q he h⟩

end ITBoundArxivV3Terms.ExponentialV3

#print axioms ITBoundArxivV3Terms.ExponentialV3.poisson_outcome_mean
#print axioms ITBoundArxivV3Terms.ExponentialV3.poisson_interventional_mean_bounded

#print axioms ITBoundArxivV3Terms.ExponentialV3.poisson_interventional_mean_interval

open MeasureTheory ProbabilityTheory Set
open scoped ENNReal NNReal

namespace ITBoundArxivV3Terms.ExperimentsV3
noncomputable section

local instance : IsProbabilityMeasure standardNormal := by
  unfold standardNormal
  infer_instance

def treatmentUniformLaw : Measure ℝ := volume.restrict (Icc 0 1)

local instance : IsProbabilityMeasure treatmentUniformLaw := ⟨by
  rw [treatmentUniformLaw, Measure.restrict_apply_univ, Real.volume_Icc]
  norm_num⟩

/-- The vector of observed covariates in all three synthetic runs. -/
def syntheticCovariates (z : Fin 5 → ℝ) : Fin 5 → ℝ :=
  fun j => if j = 0 then primaryScale * z j else z j

/-- Treatment in the actual generator, before outcome noise is selected. -/
def syntheticTreatment (z : BaseDraw) : Bool :=
  decide (z.2.2.1 ≤ latentPropensity (syntheticCovariates z.1 0) z.2.1)

def syntheticCovariateLaw : Measure (Fin 5 → ℝ) :=
  (Measure.pi (fun _ : Fin 5 => standardNormal)).map syntheticCovariates

private theorem measurable_syntheticCovariates : Measurable syntheticCovariates := by
  apply Measurable.of_eval
  intro j
  by_cases hj : j = 0
  · simp only [syntheticCovariates, hj, ite_eq_left]
    exact (measurable_const (a := primaryScale)).mul
        (measurable_pi_apply 0 : Measurable (fun z : Fin 5 → ℝ => z 0))
  · simpa [syntheticCovariates, hj] using (measurable_pi_apply j : Measurable (fun z : Fin 5 → ℝ => z j))

def syntheticTreatmentJoint : Measure ((Fin 5 → ℝ) × Bool) :=
  baseLaw.map (fun z => (syntheticCovariates z.1, syntheticTreatment z))

private theorem measurable_latentPropensity : Measurable (fun z : ℝ × ℝ => latentPropensity z.1 z.2) := by
  unfold latentPropensity latentScore normalCDF
  have hCDF : Measurable (cdf standardNormal) := (monotone_cdf standardNormal).measurable
  exact measurable_const.add (measurable_const.mul (hCDF.comp (by fun_prop)))

private theorem measurable_marginalPropensity : Measurable marginalPropensity := by
  unfold marginalPropensity normalCDF
  have hCDF : Measurable (cdf standardNormal) := (monotone_cdf standardNormal).measurable
  exact measurable_const.add (measurable_const.mul (hCDF.comp (by fun_prop)))

theorem measurable_syntheticTreatment : Measurable syntheticTreatment := by
  have hx : Measurable (fun z : BaseDraw => syntheticCovariates z.1 0) :=
    ((measurable_pi_apply 0).comp measurable_syntheticCovariates).comp
      (measurable_fst : Measurable (Prod.fst : BaseDraw → (Fin 5 → ℝ)))
  have hu : Measurable (fun z : BaseDraw => z.2.1) :=
    (measurable_fst : Measurable (Prod.fst : ℝ × ℝ × (Fin 4 → ℝ) → ℝ)).comp measurable_snd
  have hp := measurable_latentPropensity.comp (hx.prodMk hu)
  change Measurable (fun z : BaseDraw => latentPropensity (syntheticCovariates z.1 0) z.2.1) at hp
  have hv : Measurable (fun z : BaseDraw => z.2.2.1) :=
    (measurable_fst : Measurable (Prod.fst : ℝ × (Fin 4 → ℝ) → ℝ)).comp
      ((measurable_snd : Measurable (Prod.snd : ℝ × ℝ × (Fin 4 → ℝ) → ℝ × (Fin 4 → ℝ))).comp measurable_snd)
  have h : MeasurableSet {z : BaseDraw | z.2.2.1 ≤ latentPropensity (syntheticCovariates z.1 0) z.2.1} :=
    measurableSet_le hv hp
  have hfun : syntheticTreatment = (fun z : BaseDraw =>
      if z.2.2.1 ≤ latentPropensity (syntheticCovariates z.1 0) z.2.1 then true else false) := by
    funext z
    unfold syntheticTreatment
    split <;> rename_i h
    · exact decide_eq_true h
    · exact decide_eq_false h
  rw [hfun]
  exact Measurable.ite h (measurable_const (a := true)) (measurable_const (a := false))

/-- The DGP's simulated rows have these same covariates and treatment
in every run that calls the synthetic generator. -/
theorem simulateSynthetic_covariates_treatment (run : Run) (z : BaseDraw)
    (hrun : run ≠ .ihdp) :
    (simulateSynthetic run z).map (fun row => (row.x, row.treated)) =
      some (syntheticCovariates z.1, syntheticTreatment z) := by
  rcases z with ⟨zx, u, v, zy⟩
  cases run <;> first | rfl | contradiction

/-- The positive overlap margin makes both arms possible for every input. -/
theorem latentPropensity_strict_overlap (x u : ℝ) :
    0 < latentPropensity x u ∧ latentPropensity x u < 1 := by
  have h := latentPropensity_bounds x u
  exact ⟨(by norm_num [c] : 0 < c).trans_le h.1, h.2.trans_lt (by norm_num [c])⟩

private theorem cutoff_measure (x u : ℝ) :
    treatmentUniformLaw {v : ℝ | v ≤ latentPropensity x u} =
      ENNReal.ofReal (latentPropensity x u) := by
  calc
    _ = ENNReal.ofReal (treatmentUniformLaw.real {v : ℝ | v ≤ latentPropensity x u}) :=
      (ENNReal.ofReal_toReal (measure_ne_top treatmentUniformLaw _)).symm
    _ = _ := congrArg ENNReal.ofReal (treatment_cutoff_probability x u)

private theorem synthetic_inner_success (x : ℝ) :
    (standardNormal.prod (treatmentUniformLaw.prod
      (Measure.pi fun _ : Fin 4 => standardNormal)))
      {z : ℝ × ℝ × (Fin 4 → ℝ) | z.2.1 ≤ latentPropensity x z.1} =
        ENNReal.ofReal (marginalPropensity x) := by
  let E : Set (ℝ × ℝ × (Fin 4 → ℝ)) := {z | z.2.1 ≤ latentPropensity x z.1}
  have hv : Measurable (fun z : ℝ × ℝ × (Fin 4 → ℝ) => z.2.1) :=
    (measurable_fst : Measurable (Prod.fst : ℝ × (Fin 4 → ℝ) → ℝ)).comp
      (measurable_snd : Measurable (Prod.snd : ℝ × ℝ × (Fin 4 → ℝ) → ℝ × (Fin 4 → ℝ)))
  have hu : Measurable (fun z : ℝ × ℝ × (Fin 4 → ℝ) => z.1) := measurable_fst
  have hp := measurable_latentPropensity.comp ((measurable_const (a := x)).prodMk hu)
  change Measurable (fun z : ℝ × ℝ × (Fin 4 → ℝ) => latentPropensity x z.1) at hp
  have hE : MeasurableSet E := measurableSet_le hv hp
  have hsec (u : ℝ) : Prod.mk u ⁻¹' E =
      {v : ℝ | v ≤ latentPropensity x u} ×ˢ (univ : Set (Fin 4 → ℝ)) := by
    ext z
    simp [E]
  change (standardNormal.prod (treatmentUniformLaw.prod
    (Measure.pi fun _ : Fin 4 => standardNormal))) E = _
  rw [Measure.prod_apply hE]
  have hslice (u : ℝ) :
      (treatmentUniformLaw.prod (Measure.pi fun _ : Fin 4 => standardNormal)) (Prod.mk u ⁻¹' E) =
        ENNReal.ofReal (latentPropensity x u) := by
    rw [hsec, Measure.prod_prod, measure_univ, mul_one, cutoff_measure]
  rw [lintegral_congr hslice]
  have hm := measurable_latentPropensity.comp
    ((measurable_const (a := x)).prodMk (measurable_id : Measurable (id : ℝ → ℝ)))
  change Measurable (latentPropensity x) at hm
  have hnn : ∀ᵐ u ∂standardNormal, 0 ≤ latentPropensity x u := ae_of_all _ (fun u =>
    (by norm_num [c] : 0 ≤ c).trans (latentPropensity_bounds x u).1)
  have hf : (∫⁻ u, ENNReal.ofReal (latentPropensity x u) ∂standardNormal) ≠ ∞ := by
    apply ne_top_of_le_ne_top ENNReal.one_ne_top
    calc
      _ ≤ ∫⁻ _u, (1 : ℝ≥0∞) ∂standardNormal := by
        apply lintegral_mono
        intro u
        rw [← ENNReal.ofReal_one]
        apply ENNReal.ofReal_le_ofReal
        exact (latentPropensity_bounds x u).2.trans (by norm_num [c])
      _ = 1 := by simp
  rw [← marginalPropensity_integral, integral_eq_lintegral_of_nonneg_ae hnn hm.aestronglyMeasurable,
    ENNReal.ofReal_toReal hf]

/-- The observed-covariate marginal of the actual synthetic joint law. -/
theorem syntheticTreatmentJoint_fst : syntheticTreatmentJoint.fst = syntheticCovariateLaw := by
  unfold syntheticTreatmentJoint syntheticCovariateLaw Measure.fst
  have hmap : Measurable (fun z : BaseDraw => (syntheticCovariates z.1, syntheticTreatment z)) :=
    (measurable_syntheticCovariates.comp measurable_fst).prodMk measurable_syntheticTreatment
  rw [Measure.map_map measurable_fst hmap]
  change baseLaw.map (syntheticCovariates ∘ Prod.fst) = _
  rw [← Measure.map_map measurable_syntheticCovariates measurable_fst]
  simp [baseLaw, ← show treatmentUniformLaw = volume.restrict (Icc (0 : ℝ) 1) from rfl]

/-- The propensity formula is a version of the success probability
conditional on the actual observed feature vector in the synthetic DGP. -/
theorem syntheticTreatmentJoint_success (B : Set (Fin 5 → ℝ)) (hB : MeasurableSet B) :
    syntheticTreatmentJoint (B ×ˢ ({true} : Set Bool)) =
      ∫⁻ x in B, ENNReal.ofReal (marginalPropensity (x 0)) ∂syntheticCovariateLaw := by
  have hmap : Measurable (fun z : BaseDraw => (syntheticCovariates z.1, syntheticTreatment z)) :=
    (measurable_syntheticCovariates.comp measurable_fst).prodMk measurable_syntheticTreatment
  let E := (fun z : BaseDraw => (syntheticCovariates z.1, syntheticTreatment z)) ⁻¹'
    (B ×ˢ ({true} : Set Bool))
  have hE : MeasurableSet E := (hB.prod (measurableSet_singleton true)).preimage hmap
  rw [syntheticTreatmentJoint, Measure.map_apply hmap (hB.prod (measurableSet_singleton true))]
  change (Measure.pi (fun _ : Fin 5 => standardNormal)).prod
    (standardNormal.prod (treatmentUniformLaw.prod (Measure.pi fun _ : Fin 4 => standardNormal))) E = _
  have hf : Measurable (fun x : Fin 5 → ℝ => ENNReal.ofReal (marginalPropensity (x 0))) :=
    (measurable_marginalPropensity.comp (measurable_pi_apply 0)).ennreal_ofReal
  rw [Measure.prod_apply hE, ← lintegral_indicator hB,
    syntheticCovariateLaw, lintegral_map (hf.indicator hB) measurable_syntheticCovariates]
  apply lintegral_congr
  intro z
  by_cases hz : syntheticCovariates z ∈ B
  · rw [indicator_of_mem hz]
    have hsec : Prod.mk z ⁻¹' E =
        {w : ℝ × ℝ × (Fin 4 → ℝ) | w.2.1 ≤ latentPropensity (syntheticCovariates z 0) w.1} := by
      ext w
      simp [E, syntheticTreatment, hz]
    rw [hsec, synthetic_inner_success]
  · rw [indicator_of_notMem hz]
    have hsec : Prod.mk z ⁻¹' E = ∅ := by
      ext w
      simp [E, hz]
    simp [hsec]

local instance : IsProbabilityMeasure baseLaw := by
  change IsProbabilityMeasure ((Measure.pi (fun _ : Fin 5 => standardNormal)).prod
    (standardNormal.prod (treatmentUniformLaw.prod (Measure.pi fun _ : Fin 4 => standardNormal))))
  infer_instance

local instance : IsProbabilityMeasure syntheticTreatmentJoint := by
  unfold syntheticTreatmentJoint
  have hmap : Measurable (fun z : BaseDraw => (syntheticCovariates z.1, syntheticTreatment z)) :=
    (measurable_syntheticCovariates.comp measurable_fst).prodMk measurable_syntheticTreatment
  exact (Measure.isProbabilityMeasure_map_iff hmap.aemeasurable).2 inferInstance

/-- The regular conditional law in the synthetic generator assigns treatment
probability equal to the Gaussian marginal propensity almost everywhere. -/
theorem syntheticTreatmentJoint_condKernel_success :
    ∀ᵐ x ∂syntheticTreatmentJoint.fst,
      syntheticTreatmentJoint.condKernel x {true} = ENNReal.ofReal (marginalPropensity (x 0)) := by
  apply ae_eq_of_forall_setLIntegral_eq_of_sigmaFinite
    (Kernel.measurable_coe _ (measurableSet_singleton true))
  · exact (measurable_marginalPropensity.comp (measurable_pi_apply 0)).ennreal_ofReal
  · intro B hB _
    rw [Measure.setLIntegral_condKernel_eq_measure_prod hB (measurableSet_singleton true),
      syntheticTreatmentJoint_fst]
    exact syntheticTreatmentJoint_success B hB

/-- The actual primary feature has the Gaussian law stated in Appendix A. -/
theorem syntheticCovariateLaw_primary : (syntheticCovariateLaw.map fun x => x 0) =
    gaussianReal 0 (NNReal.mk (primaryScale ^ 2) (sq_nonneg _)) := by
  unfold syntheticCovariateLaw
  rw [Measure.map_map (measurable_pi_apply 0) measurable_syntheticCovariates]
  have hfun : (fun x : Fin 5 → ℝ => x 0) ∘ syntheticCovariates =
      (fun x : ℝ => primaryScale * x) ∘ (fun x : Fin 5 → ℝ => x 0) := by
    funext x
    simp [syntheticCovariates]
  have hmul : Measurable (fun x : ℝ => primaryScale * x) := by fun_prop
  rw [hfun, ← Measure.map_map hmul (measurable_pi_apply 0),
    (measurePreserving_eval (fun _ : Fin 5 => standardNormal) (0 : Fin 5)).map_eq]
  exact primaryCovariateGaussianLaw

/-- The joint law of the primary feature and treatment in the actual DGP. -/
def syntheticPrimaryTreatmentJoint : Measure (ℝ × Bool) :=
  syntheticTreatmentJoint.map (fun z => (z.1 0, z.2))

private theorem measurable_primaryTreatmentProjection :
    Measurable (fun z : (Fin 5 → ℝ) × Bool => (z.1 0, z.2)) :=
  ((measurable_pi_apply 0).comp measurable_fst).prodMk measurable_snd

local instance : IsProbabilityMeasure syntheticPrimaryTreatmentJoint := by
  unfold syntheticPrimaryTreatmentJoint
  exact (Measure.isProbabilityMeasure_map_iff
    measurable_primaryTreatmentProjection.aemeasurable).2 inferInstance

private theorem syntheticPrimaryTreatmentJoint_fst : syntheticPrimaryTreatmentJoint.fst =
    syntheticCovariateLaw.map (fun x => x 0) := by
  rw [syntheticPrimaryTreatmentJoint, Measure.fst, Measure.map_map measurable_fst
    measurable_primaryTreatmentProjection]
  change syntheticTreatmentJoint.map ((fun x : Fin 5 → ℝ => x 0) ∘ Prod.fst) = _
  rw [← Measure.map_map (measurable_pi_apply 0) measurable_fst]
  change syntheticTreatmentJoint.fst.map (fun x => x 0) = _
  rw [syntheticTreatmentJoint_fst]

/-- The same Gaussian formula gives the success probability conditional on
only the primary feature. -/
theorem syntheticPrimaryTreatmentJoint_condKernel_success :
    ∀ᵐ x ∂syntheticPrimaryTreatmentJoint.fst,
      syntheticPrimaryTreatmentJoint.condKernel x {true} = ENNReal.ofReal (marginalPropensity x) := by
  apply ae_eq_of_forall_setLIntegral_eq_of_sigmaFinite
    (Kernel.measurable_coe _ (measurableSet_singleton true))
    measurable_marginalPropensity.ennreal_ofReal
  intro B hB _
  let eval : (Fin 5 → ℝ) → ℝ := fun x => x 0
  have hm : Measurable eval := measurable_pi_apply 0
  have hpre : (fun z : (Fin 5 → ℝ) × Bool => (z.1 0, z.2)) ⁻¹' (B ×ˢ ({true} : Set Bool)) =
      (eval ⁻¹' B) ×ˢ ({true} : Set Bool) := rfl
  rw [Measure.setLIntegral_condKernel_eq_measure_prod hB (measurableSet_singleton true),
    syntheticPrimaryTreatmentJoint_fst, syntheticPrimaryTreatmentJoint,
    Measure.map_apply measurable_primaryTreatmentProjection (hB.prod (measurableSet_singleton true)),
    hpre, syntheticTreatmentJoint_success _ (hB.preimage hm)]
  change _ = ∫⁻ x in B, ENNReal.ofReal (marginalPropensity x) ∂(syntheticCovariateLaw.map eval)
  rw [Measure.restrict_map hm hB, lintegral_map measurable_marginalPropensity.ennreal_ofReal hm]

#print axioms syntheticPrimaryTreatmentJoint_condKernel_success

#print axioms syntheticTreatmentJoint_condKernel_success
#print axioms syntheticCovariateLaw_primary

#print axioms latentPropensity_strict_overlap
#print axioms simulateSynthetic_covariates_treatment
#print axioms syntheticTreatmentJoint_fst
#print axioms syntheticTreatmentJoint_success

end
end ITBoundArxivV3Terms.ExperimentsV3


namespace ITBoundV4Intersection
open MeasureTheory Set Filter ITBoundArxivV3Terms DivergenceV3
open scoped ENNReal

variable {ι : Type*} [Fintype ι] [Nonempty ι]

noncomputable def lower {R : Type*} [LinearOrder R] (L : ι → R) : R :=
  Finset.univ.sup' Finset.univ_nonempty L

noncomputable def upper {R : Type*} [LinearOrder R] (U : ι → R) : R :=
  Finset.univ.inf' Finset.univ_nonempty U

/-- The interval obtained from the extreme endpoints is the intersection. -/
theorem intersection_eq_iInter {R : Type*} [LinearOrder R] (L U : ι → R) :
    Icc (lower L) (upper U) = ⋂ i, Icc (L i) (U i) := by
  ext x
  simp only [mem_Icc, mem_iInter, lower, upper, Finset.sup'_le_iff,
    Finset.le_inf'_iff, Finset.mem_univ, true_implies]
  exact forall_and.symm

/-- All generators give intervals for the same conditional causal target. -/
theorem scm_conditional_causal_intersection {U X Y E₀ E₁ E₂ E₃ : Type*}
    [MeasurableSpace U] [MeasurableSpace X] [MeasurableSpace Y] [StandardBorelSpace Y] [Nonempty Y]
    [MeasurableSpace E₀] [MeasurableSpace E₁] [MeasurableSpace E₂] [MeasurableSpace E₃]
    (M : CausalV3.SCM U X Y E₀ E₁ E₂ E₃) (a : Bool)
    (f : ι → ℝ → ℝ) (hf : ∀ i, DivergenceV3.IsGenerator (f i)) (φ : Y → ℝ) (hφ : Measurable φ) :
    ∀ᵐ x ∂M.exogenousLaw.map M.covariate, 0 < M.propensity a x →
      M.Q a x ≪ M.P a x → BoundsV3.EssentiallyBoundedTarget (M.P a x) φ →
      let L := fun i ↦ BoundsV3.lower
        (ConvexDualV3.paperAmbiguity (M.P a x) (f i) (radius (f i) (M.propensity a x))) φ
      let U := fun i ↦ ConvexDualV3.paperAmbiguityUpper
        (M.P a x) (f i) φ (radius (f i) (M.propensity a x))
      (BoundsV3.expect (M.Q a x) φ : EReal) ∈ Icc (lower L) (upper U) := by
  have hall := MeasureTheory.ae_all_iff.2 (fun i : ι =>
    ITBoundV4FurtherDisplayedEquations.scm_conditional_causal_interval M a (hf i) φ hφ)
  filter_upwards [hall] with x hx
  intro he hQP hb
  exact ⟨Finset.sup'_le _ _ (fun i _ => (hx i he hQP hb).2.2.1),
    Finset.le_inf' _ _ (fun i _ => (hx i he hQP hb).2.2.2)⟩

omit [Fintype ι] [Nonempty ι] in
/-- The bounded target gives real endpoint values when the ambiguity set is nonempty. -/
theorem paperAmbiguity_finite_endpoints {Y : Type*} [MeasurableSpace Y]
    {P Q₀ : Measure Y} {f : ℝ → ℝ} {η : ℝ} {φ : Y → ℝ}
    (hφ : Measurable φ) (hb : BoundsV3.EssentiallyBoundedTarget P φ)
    (h₀ : Q₀ ∈ ConvexDualV3.paperAmbiguity P f η) :
    let S := ConvexDualV3.paperAmbiguity P f η
    ∃ l u : ℝ, (l : EReal) = BoundsV3.lower S φ ∧
      (u : EReal) = ConvexDualV3.paperAmbiguityUpper P f φ η := by
  intro S
  obtain ⟨C, hC₀, hC⟩ := hb
  have hbounded (Q : Measure Y) (hQ : Q ∈ S) :
      -C ≤ BoundsV3.expect Q φ ∧ BoundsV3.expect Q φ ≤ C := by
    let _ : IsProbabilityMeasure Q := hQ.1
    have hQbound : ∀ᵐ y ∂Q, ‖φ y‖ ≤ C := by
      filter_upwards [hQ.2.2.1.ae_le hC] with y hy
      rwa [Real.norm_eq_abs]
    have h := norm_integral_le_of_norm_le_const hQbound
    simpa [BoundsV3.expect, Real.norm_eq_abs, measureReal_def, abs_le] using h
  let _ : IsProbabilityMeasure Q₀ := h₀.1
  have hi₀ := BoundsV3.essentiallyBoundedTarget_integrable_ac hφ
    ⟨C, hC₀, hC⟩ h₀.2.2.1
  let l := BoundsV3.lower S φ
  let u := ConvexDualV3.paperAmbiguityUpper P f φ η
  have hl : ((-C : ℝ) : EReal) ≤ l := by
    apply le_sInf
    rintro z ⟨Q, hQ, _, rfl⟩
    exact EReal.coe_le_coe_iff.mpr (hbounded Q hQ).1
  have hu : u ≤ (C : EReal) := by
    apply sSup_le
    rintro z ⟨Q, hQ, rfl⟩
    exact EReal.coe_le_coe_iff.mpr (hbounded Q hQ).2
  have hl₀ : l ≤ (BoundsV3.expect Q₀ φ : EReal) := (BoundsV3.mem_interval h₀ hi₀).1
  have h₀u : (BoundsV3.expect Q₀ φ : EReal) ≤ u := le_sSup ⟨Q₀, h₀, rfl⟩
  exact ⟨l.toReal, u.toReal,
    EReal.coe_toReal (ne_of_lt (hl₀.trans_lt (EReal.coe_lt_top _)))
      (ne_of_gt ((EReal.bot_lt_coe _).trans_le hl)),
    EReal.coe_toReal (ne_of_lt (hu.trans_lt (EReal.coe_lt_top _)))
      (ne_of_gt ((EReal.bot_lt_coe _).trans_le h₀u))⟩

/-- The intersection contains the causal mean in the real-valued endpoint form used for inference. -/
theorem scm_conditional_causal_intersection_real {U X Y E₀ E₁ E₂ E₃ : Type*}
    [MeasurableSpace U] [MeasurableSpace X] [MeasurableSpace Y] [StandardBorelSpace Y] [Nonempty Y]
    [MeasurableSpace E₀] [MeasurableSpace E₁] [MeasurableSpace E₂] [MeasurableSpace E₃]
    (M : CausalV3.SCM U X Y E₀ E₁ E₂ E₃) (a : Bool)
    (f : ι → ℝ → ℝ) (hf : ∀ i, DivergenceV3.IsGenerator (f i)) (φ : Y → ℝ) (hφ : Measurable φ) :
    ∀ᵐ x ∂M.exogenousLaw.map M.covariate, 0 < M.propensity a x →
      M.Q a x ≪ M.P a x → BoundsV3.EssentiallyBoundedTarget (M.P a x) φ →
      let L := fun i ↦ BoundsV3.lower
        (ConvexDualV3.paperAmbiguity (M.P a x) (f i) (radius (f i) (M.propensity a x))) φ
      let U := fun i ↦ ConvexDualV3.paperAmbiguityUpper
        (M.P a x) (f i) φ (radius (f i) (M.propensity a x))
      (∀ i, ((L i).toReal : EReal) = L i ∧ ((U i).toReal : EReal) = U i) ∧
      BoundsV3.expect (M.Q a x) φ ∈ Icc (lower (fun i => (L i).toReal)) (upper (fun i => (U i).toReal)) := by
  have hall := MeasureTheory.ae_all_iff.2 (fun i : ι =>
    ITBoundV4FurtherDisplayedEquations.scm_conditional_causal_interval M a (hf i) φ hφ)
  filter_upwards [hall] with x hx
  intro he hQP hb L U
  have hfin (i : ι) : ((L i).toReal : EReal) = L i ∧ ((U i).toReal : EReal) = U i := by
    obtain ⟨l, u, hl, hu⟩ := paperAmbiguity_finite_endpoints hφ hb (hx i he hQP hb).1
    change (l : EReal) = L i at hl
    change (u : EReal) = U i at hu
    rw [← hl, ← hu, EReal.toReal_coe, EReal.toReal_coe]
    exact ⟨rfl, rfl⟩
  refine ⟨hfin, ?_⟩
  rw [intersection_eq_iInter, mem_iInter]
  intro i
  have hLo : L i ≤ (BoundsV3.expect (M.Q a x) φ : EReal) := (hx i he hQP hb).2.2.1
  have hUp : (BoundsV3.expect (M.Q a x) φ : EReal) ≤ U i := (hx i he hQP hb).2.2.2
  exact ⟨EReal.coe_le_coe_iff.mp ((hfin i).1.le.trans hLo),
    EReal.coe_le_coe_iff.mp (hUp.trans (hfin i).2.ge)⟩

section Probability
variable {Ω : Type*} [MeasurableSpace Ω]

def simultaneousOutwardEvent (L U : ι → ℝ) (Lhat Uhat : Ω → ι → ℝ) : Set Ω :=
  {w | ∀ i, Lhat w i ≤ L i ∧ U i ≤ Uhat w i}

omit [Nonempty ι] in
theorem measurableSet_simultaneousOutwardEvent
    (L U : ι → ℝ) (Lhat Uhat : Ω → ι → ℝ)
    (hL : ∀ i, Measurable (fun w => Lhat w i)) (hU : ∀ i, Measurable (fun w => Uhat w i)) :
    MeasurableSet (simultaneousOutwardEvent L U Lhat Uhat) := by
  have heq : simultaneousOutwardEvent L U Lhat Uhat =
      ⋂ i, {w | Lhat w i ≤ L i ∧ U i ≤ Uhat w i} := by
    ext w
    simp [simultaneousOutwardEvent]
  rw [heq]
  exact MeasurableSet.iInter (fun i =>
    (measurableSet_le (hL i) measurable_const).inter (measurableSet_le measurable_const (hU i)))

theorem measurableSet_intersection_contains_population
    (L U : ι → ℝ) (Lhat Uhat : Ω → ι → ℝ) (hLU : lower L ≤ upper U)
    (hL : ∀ i, Measurable (fun w => Lhat w i)) (hU : ∀ i, Measurable (fun w => Uhat w i)) :
    MeasurableSet {w | Icc (lower L) (upper U) ⊆ Icc (lower (Lhat w)) (upper (Uhat w))} := by
  have heq : {w | Icc (lower L) (upper U) ⊆ Icc (lower (Lhat w)) (upper (Uhat w))} =
      simultaneousOutwardEvent (fun _ => lower L) (fun _ => upper U) Lhat Uhat := by
    ext w
    simp only [mem_ofPred_eq, Icc_subset_Icc_iff hLU, simultaneousOutwardEvent]
    change (Finset.univ.sup' Finset.univ_nonempty (Lhat w) ≤ lower L ∧
      upper U ≤ Finset.univ.inf' Finset.univ_nonempty (Uhat w)) ↔ _
    simp only [Finset.sup'_le_iff, Finset.le_inf'_iff, Finset.mem_univ, true_implies, forall_and]
  rw [heq]
  exact measurableSet_simultaneousOutwardEvent _ _ _ _ hL hU

theorem measurableSet_intersection_covers_target (Lhat Uhat : Ω → ι → ℝ) (θ : ℝ)
    (hL : ∀ i, Measurable (fun w => Lhat w i)) (hU : ∀ i, Measurable (fun w => Uhat w i)) :
    MeasurableSet {w | θ ∈ Icc (lower (Lhat w)) (upper (Uhat w))} := by
  have h : {w | θ ∈ Icc (lower (Lhat w)) (upper (Uhat w))} =
      simultaneousOutwardEvent (fun _ => θ) (fun _ => θ) Lhat Uhat := by
    ext w
    simp [intersection_eq_iInter, simultaneousOutwardEvent]
  rw [h]
  exact measurableSet_simultaneousOutwardEvent _ _ _ _ hL hU

/-- Every outward-adjusted family contains the population intersection on the joint event. -/
theorem intersection_confidence_contains_population (μ : Measure Ω) (p : ℝ≥0∞)
    (L U : ι → ℝ) (Lhat Uhat : Ω → ι → ℝ)
    (hcal : p ≤ μ (simultaneousOutwardEvent L U Lhat Uhat)) :
    p ≤ μ {w | Icc (lower L) (upper U) ⊆ Icc (lower (Lhat w)) (upper (Uhat w))} := by
  apply hcal.trans (measure_mono ?_)
  intro w hw x hx
  rw [intersection_eq_iInter] at hx ⊢
  simp only [mem_iInter, mem_Icc] at hx ⊢
  exact fun i => ⟨(hw i).1.trans (hx i).1, (hx i).2.trans (hw i).2⟩

/-- The same confidence statement transfers to any causal target in the population interval. -/
theorem intersection_confidence_covers_target (μ : Measure Ω) (p : ℝ≥0∞)
    (L U : ι → ℝ) (Lhat Uhat : Ω → ι → ℝ) (θ : ℝ)
    (htarget : θ ∈ Icc (lower L) (upper U))
    (hcal : p ≤ μ (simultaneousOutwardEvent L U Lhat Uhat)) :
    p ≤ μ {w | θ ∈ Icc (lower (Lhat w)) (upper (Uhat w))} :=
  (intersection_confidence_contains_population μ p L U Lhat Uhat hcal).trans
    (measure_mono (fun _ hw => hw htarget))

end Probability
end ITBoundV4Intersection

#print axioms ITBoundV4Intersection.intersection_eq_iInter
#print axioms ITBoundV4Intersection.scm_conditional_causal_intersection
#print axioms ITBoundV4Intersection.measurableSet_simultaneousOutwardEvent
#print axioms ITBoundV4Intersection.intersection_confidence_contains_population
#print axioms ITBoundV4Intersection.intersection_confidence_covers_target

#print axioms ITBoundV4Intersection.paperAmbiguity_finite_endpoints
#print axioms ITBoundV4Intersection.scm_conditional_causal_intersection_real
#print axioms ITBoundV4Intersection.measurableSet_intersection_contains_population
#print axioms ITBoundV4Intersection.measurableSet_intersection_covers_target


namespace ITBoundV4Intersection
open scoped ENNReal BigOperators
open MeasureTheory Set

variable {ι Ω : Type*} [Fintype ι] [Nonempty ι] [MeasurableSpace Ω]

/-- Definition 7: adjust the fitted endpoints outwards before intersecting. -/
noncomputable def adjustedIntersection (Lhat Uhat cL cU : ι → ℝ) : Set ℝ :=
  Icc (lower (fun i ↦ Lhat i - cL i)) (upper (fun i ↦ Uhat i + cU i))

theorem adjustedIntersection_eq_empty_of_crossed (Lhat Uhat cL cU : ι → ℝ)
    (h : upper (fun i ↦ Uhat i + cU i) < lower (fun i ↦ Lhat i - cL i)) :
    adjustedIntersection Lhat Uhat cL cU = ∅ :=
  Icc_eq_empty_of_lt h

omit [Nonempty ι] in
/-- A sum of one-sided error budgets supplies the joint outward calibration. -/
theorem simultaneousOutwardEvent_bonferroni (μ : Measure Ω) [IsProbabilityMeasure μ]
    (L U : ι → ℝ) (Ladj Uadj : Ω → ι → ℝ) (α : ℝ≥0∞)
    (εL εU : ι → ℝ≥0∞)
    (hmL : ∀ i, Measurable (fun w ↦ Ladj w i))
    (hmU : ∀ i, Measurable (fun w ↦ Uadj w i))
    (hL : ∀ i, μ {w | L i < Ladj w i} ≤ εL i)
    (hU : ∀ i, μ {w | Uadj w i < U i} ≤ εU i)
    (hbudget : (∑ i, (εL i + εU i)) ≤ α) :
    1 - α ≤ μ (simultaneousOutwardEvent L U Ladj Uadj) := by
  let E := simultaneousOutwardEvent L U Ladj Uadj
  let failed := fun i ↦ {w | L i < Ladj w i} ∪ {w | Uadj w i < U i}
  have hcomp : Eᶜ = ⋃ i, failed i := by
    ext w
    simp only [mem_compl_iff, E, simultaneousOutwardEvent, mem_ofPred_eq,
      mem_iUnion, failed, mem_union, not_forall, not_and_or, not_le]
  have hbad : μ Eᶜ ≤ α := calc
    μ Eᶜ = μ (⋃ i, failed i) := by rw [hcomp]
    _ ≤ ∑ i, μ (failed i) := measure_iUnion_fintype_le μ _
    _ ≤ ∑ i, (εL i + εU i) := Finset.sum_le_sum fun i _ ↦
      (measure_union_le _ _).trans (add_le_add (hL i) (hU i))
    _ ≤ α := hbudget
  have hmE : MeasurableSet E := measurableSet_simultaneousOutwardEvent L U Ladj Uadj hmL hmU
  apply tsub_le_iff_right.mpr
  calc
    1 = μ E + μ Eᶜ := by rw [measure_add_measure_compl hmE, measure_univ]
    _ ≤ μ E + α := add_le_add le_rfl hbad

/-- Lemma 2: the calibrated aggregator contains both the population interval and its causal target. -/
theorem adjustedIntersection_correctness (μ : Measure Ω) [IsProbabilityMeasure μ]
    (L U : ι → ℝ) (Lhat Uhat cL cU : Ω → ι → ℝ) (θ : ℝ) (α : ℝ≥0∞)
    (εL εU : ι → ℝ≥0∞)
    (hLm : ∀ i, Measurable (fun w ↦ Lhat w i)) (hUm : ∀ i, Measurable (fun w ↦ Uhat w i))
    (hcmL : ∀ i, Measurable (fun w ↦ cL w i)) (hcmU : ∀ i, Measurable (fun w ↦ cU w i))
    (hL : ∀ i, μ {w | L i < Lhat w i - cL w i} ≤ εL i)
    (hU : ∀ i, μ {w | Uhat w i + cU w i < U i} ≤ εU i)
    (hbudget : (∑ i, (εL i + εU i)) ≤ α)
    (htarget : θ ∈ Icc (lower L) (upper U)) :
    1 - α ≤ μ {w | Icc (lower L) (upper U) ⊆ adjustedIntersection (Lhat w) (Uhat w) (cL w) (cU w)} ∧
    1 - α ≤ μ {w | θ ∈ adjustedIntersection (Lhat w) (Uhat w) (cL w) (cU w)} := by
  let Ladj := fun w i ↦ Lhat w i - cL w i
  let Uadj := fun w i ↦ Uhat w i + cU w i
  have hcal := simultaneousOutwardEvent_bonferroni μ L U Ladj Uadj α εL εU
    (fun i ↦ (hLm i).sub (hcmL i)) (fun i ↦ (hUm i).add (hcmU i)) hL hU hbudget
  exact ⟨intersection_confidence_contains_population μ (1 - α) L U Ladj Uadj hcal,
    intersection_confidence_covers_target μ (1 - α) L U Ladj Uadj θ htarget hcal⟩

end ITBoundV4Intersection

#print axioms ITBoundV4Intersection.adjustedIntersection_eq_empty_of_crossed
#print axioms ITBoundV4Intersection.simultaneousOutwardEvent_bonferroni
#print axioms ITBoundV4Intersection.adjustedIntersection_correctness


namespace ITBoundV4Intersection
namespace Bootstrap

open Filter MeasureTheory Set
open scoped BigOperators Topology

section FiniteSamples

variable {κ ι : Type*} [Fintype κ] [Nonempty κ]

/-- Empirical mean of the joint refits in one coordinate. -/
noncomputable def replicateMean (refit : κ → ι → ℝ) (i : ι) : ℝ :=
  (∑ r, refit r i) / Fintype.card κ

/-- Covariance of the raw refitted coordinates, using divisor equal to sample size. -/
noncomputable def replicateCovariance (refit : κ → ι → ℝ) (i j : ι) : ℝ :=
  (∑ r, (refit r i - replicateMean refit i) * (refit r j - replicateMean refit j)) /
    Fintype.card κ

noncomputable def standardError (refit : κ → ι → ℝ) (i : ι) : ℝ :=
  Real.sqrt (replicateCovariance refit i i)

noncomputable def replicateCorrelation (refit : κ → ι → ℝ) (i j : ι) : ℝ :=
  replicateCovariance refit i j / (standardError refit i * standardError refit j)

theorem replicateCovariance_diagonal_nonnegative (refit : κ → ι → ℝ) (i : ι) :
    0 ≤ replicateCovariance refit i i := by
  unfold replicateCovariance
  exact div_nonneg (Finset.sum_nonneg (fun r _ ↦ mul_self_nonneg _)) (by positivity)

theorem replicateCorrelation_diagonal (refit : κ → ι → ℝ) (i : ι)
    (hi : 0 < standardError refit i) : replicateCorrelation refit i i = 1 := by
  have hs := Real.mul_self_sqrt (replicateCovariance_diagonal_nonnegative refit i)
  have hn : replicateCovariance refit i i ≠ 0 := by
    rw [← hs]
    exact mul_ne_zero hi.ne' hi.ne'
  unfold replicateCorrelation standardError
  rw [hs, div_self hn]

/-- The fitted correlation is a Gram matrix, even for singular bootstrap draws. -/
theorem replicateCorrelation_posSemidef (refit : κ → ι → ℝ) :
    (Matrix.of (replicateCorrelation refit)).PosSemidef := by
  let c := Real.sqrt (Fintype.card κ : ℝ)
  let A : Matrix κ ι ℝ := Matrix.of (fun r j =>
    (refit r j - replicateMean refit j) / (c * standardError refit j))
  have hc : c * c = (Fintype.card κ : ℝ) := Real.mul_self_sqrt (by positivity)
  have hGram : Matrix.of (replicateCorrelation refit) = A.conjTranspose * A := by
    ext i j
    simp only [Matrix.of_apply, replicateCorrelation, replicateCovariance, Matrix.mul_apply,
      Matrix.conjTranspose_apply, star_trivial, A, div_div, Finset.sum_div]
    apply Finset.sum_congr rfl
    intro k _
    rw [div_mul_div_comm]
    congr 1
    calc
      (Fintype.card κ : ℝ) * (standardError refit i * standardError refit j) =
          (c * c) * (standardError refit i * standardError refit j) := by rw [hc]
      _ = (c * standardError refit i) * (c * standardError refit j) := by ring
  rw [hGram]
  exact Matrix.posSemidef_conjTranspose_mul_self A

/-- Conditional law of one simulated vector for the given refits. -/
noncomputable def fittedGaussianLaw [Fintype ι] [DecidableEq ι]
    (refit : κ → ι → ℝ) : Measure (EuclideanSpace ℝ ι) :=
  ProbabilityTheory.multivariateGaussian 0 (Matrix.of (replicateCorrelation refit))

open scoped ProbabilityTheory in
theorem covariance_fittedGaussianLaw [Fintype ι] [DecidableEq ι]
    (refit : κ → ι → ℝ) (i j : ι) :
    cov[fun x ↦ x i, fun x ↦ x j; fittedGaussianLaw refit] = replicateCorrelation refit i j :=
  ProbabilityTheory.covariance_eval_multivariateGaussian (replicateCorrelation_posSemidef refit) i j

noncomputable def empiricalCDF (draw : κ → ℝ) (t : ℝ) : ℝ :=
  (Finset.univ.filter (fun r ↦ draw r ≤ t)).card / Fintype.card κ

theorem empiricalCDF_mono (draw : κ → ℝ) : Monotone (empiricalCDF draw) := by
  intro t u htu
  unfold empiricalCDF
  apply div_le_div_of_nonneg_right _ (by positivity)
  exact_mod_cast (Finset.card_le_card (fun r hr ↦
    Finset.mem_filter.mpr ⟨Finset.mem_univ _, (Finset.mem_filter.mp hr).2.trans htu⟩) :
    (Finset.univ.filter (fun r ↦ draw r ≤ t)).card ≤
      (Finset.univ.filter (fun r ↦ draw r ≤ u)).card)

private theorem empiricalCDF_eq_zero_of_lt_min (draw : κ → ℝ) {t : ℝ}
    (ht : t < upper draw) : empiricalCDF draw t = 0 := by
  have h : (Finset.univ.filter (fun r ↦ draw r ≤ t)) = ∅ := by
    apply Finset.filter_eq_empty_iff.mpr
    intro r _
    exact not_le_of_gt (ht.trans_le (Finset.inf'_le _ (Finset.mem_univ r)))
  simp [empiricalCDF, h]

private theorem empiricalCDF_eq_one_at_max (draw : κ → ℝ) :
    empiricalCDF draw (lower draw) = 1 := by
  have h : (Finset.univ.filter (fun r ↦ draw r ≤ lower draw)) = Finset.univ := by
    apply Finset.filter_eq_self.mpr
    intro r hr
    exact Finset.le_sup' draw hr
  have hk : (Fintype.card κ : ℝ) ≠ 0 := by positivity
  rw [empiricalCDF, h, Finset.card_univ, div_self hk]

noncomputable def criticalValue (draw : κ → ℝ) (p : ℝ) : ℝ :=
  max 0 (sInf {t | p ≤ empiricalCDF draw t})

omit [Nonempty κ] in
theorem criticalValue_nonnegative (draw : κ → ℝ) (p : ℝ) : 0 ≤ criticalValue draw p :=
  le_max_left _ _

private theorem empiricalCDF_superlevel_nonempty (draw : κ → ℝ) {p : ℝ} (hp : p ≤ 1) :
    {t | p ≤ empiricalCDF draw t}.Nonempty :=
  ⟨lower draw, by simpa only [mem_ofPred_eq, empiricalCDF_eq_one_at_max] using hp⟩

private theorem empiricalCDF_superlevel_bddBelow (draw : κ → ℝ) {p : ℝ} (hp : 0 < p) :
    BddBelow {t | p ≤ empiricalCDF draw t} := by
  refine ⟨upper draw, fun t ht ↦ le_of_not_gt ?_⟩
  intro hlt
  change p ≤ empiricalCDF draw t at ht
  rw [empiricalCDF_eq_zero_of_lt_min draw hlt] at ht
  exact (not_le_of_gt hp) ht

/-- A simulated CDF below the target at a threshold implies that the actual
empirical critical value is at least that threshold. -/
theorem le_criticalValue_of_empiricalCDF_lt (draw : κ → ℝ) {p t : ℝ}
    (hp : p ≤ 1) (ht : empiricalCDF draw t < p) : t ≤ criticalValue draw p := by
  have hq : t ≤ sInf {u | p ≤ empiricalCDF draw u} :=
    le_csInf (empiricalCDF_superlevel_nonempty draw hp) (fun u hu ↦
      le_of_not_gt (fun hlt ↦ not_le_of_gt ht
        (hu.trans (empiricalCDF_mono draw hlt.le))))
  exact hq.trans (le_max_right _ _)

end FiniteSamples

section Coverage

variable {ι Ω : Type*} [Fintype ι] [Nonempty ι] [MeasurableSpace Ω]

def signedEndpoints (L U : ι → ℝ) : ι ⊕ ι → ℝ :=
  Sum.elim L (fun i ↦ -U i)

noncomputable def signedErrorMaximum (L U Lhat Uhat sL sU : ι → ℝ) : ℝ :=
  lower (fun j : ι ⊕ ι ↦
    (signedEndpoints Lhat Uhat j - signedEndpoints L U j) / Sum.elim sL sU j)

theorem signedErrorMaximum_le_iff (L U Lhat Uhat sL sU : ι → ℝ) (q : ℝ)
    (hsL : ∀ i, 0 < sL i) (hsU : ∀ i, 0 < sU i) :
    signedErrorMaximum L U Lhat Uhat sL sU ≤ q ↔
      ∀ i, Lhat i - q * sL i ≤ L i ∧ U i ≤ Uhat i + q * sU i := by
  unfold signedErrorMaximum lower
  simp only [Finset.sup'_le_iff, Finset.mem_univ, true_implies, Sum.forall,
    signedEndpoints, Sum.elim_inl, Sum.elim_inr, forall_and]
  constructor
  · rintro ⟨hl, hu⟩
    constructor
    · intro i
      have h := (div_le_iff₀ (hsL i)).mp (hl i)
      linarith
    · intro i
      have h := (div_le_iff₀ (hsU i)).mp (hu i)
      linarith
  · rintro ⟨hl, hu⟩
    constructor
    · intro i
      apply (div_le_iff₀ (hsL i)).mpr
      have h := hl i
      linarith
    · intro i
      apply (div_le_iff₀ (hsU i)).mpr
      have h := hu i
      linarith

variable {b m : ℕ} (refit : Fin (b + 2) → ι ⊕ ι → ℝ)

def usable (valid : Prop) : Prop :=
  valid ∧ ∀ j, 0 < standardError refit j

noncomputable def score (valid : Prop) (L U Lhat Uhat : ι → ℝ) : ℝ := by
  classical
  exact if usable refit valid then
    signedErrorMaximum L U Lhat Uhat (standardError refit ∘ Sum.inl) (standardError refit ∘ Sum.inr)
  else 0

/-- Definition 7: bootstrap standard errors times the simulated joint critical value,
with an uninformative interval if the fits or standard errors fail. -/
noncomputable def report (valid : Prop) (Lhat Uhat : ι → ℝ)
    (gaussianDraw : Fin (m + 1) → ι ⊕ ι → ℝ) (p : ℝ) : Set ℝ := by
  classical
  exact if usable refit valid then
    let q := criticalValue (fun r ↦ lower (gaussianDraw r)) p
    adjustedIntersection Lhat Uhat
      (fun i ↦ q * standardError refit (.inl i)) (fun i ↦ q * standardError refit (.inr i))
  else univ

theorem population_subset_report_of_score_le (valid : Prop) (L U Lhat Uhat : ι → ℝ)
    (gaussianDraw : Fin (m + 1) → ι ⊕ ι → ℝ) (p : ℝ)
    (h : score refit valid L U Lhat Uhat ≤ criticalValue (fun r ↦ lower (gaussianDraw r)) p) :
    Icc (lower L) (upper U) ⊆ report refit valid Lhat Uhat gaussianDraw p := by
  classical
  by_cases hgood : usable refit valid
  · simp only [score, hgood, ite_true] at h
    have hout := (signedErrorMaximum_le_iff L U Lhat Uhat _ _ _
      (fun i ↦ hgood.2 (.inl i)) (fun i ↦ hgood.2 (.inr i))).mp h
    simp only [report, hgood, ite_true, adjustedIntersection]
    intro x hx
    rw [intersection_eq_iInter] at hx ⊢
    simp only [mem_iInter, mem_Icc] at hx ⊢
    exact fun i ↦ ⟨(hout i).1.trans (hx i).1, (hx i).2.trans (hout i).2⟩
  · simp [report, hgood]

theorem population_subset_report_of_threshold (valid : Prop) (L U Lhat Uhat : ι → ℝ)
    (gaussianDraw : Fin (m + 1) → ι ⊕ ι → ℝ) {p t : ℝ} (hp : p ≤ 1)
    (hs : score refit valid L U Lhat Uhat ≤ t)
    (hG : empiricalCDF (fun r ↦ lower (gaussianDraw r)) t < p) :
    Icc (lower L) (upper U) ⊆ report refit valid Lhat Uhat gaussianDraw p :=
  population_subset_report_of_score_le refit valid L U Lhat Uhat gaussianDraw p
    (hs.trans (le_criticalValue_of_empiricalCDF_lt _ hp hG))

omit [Nonempty ι] in
private theorem eventually_lower_probability {μ : ℕ → Measure Ω}
    [∀ n, IsProbabilityMeasure (μ n)]
    {Z : ℕ → Ω → ℝ} {G : ℕ → Ω → ℝ → ℝ} {E : ℕ → Set Ω} {F : ℝ → ℝ} {p : ℝ}
    (hnear : ∀ ε > 0, ∃ t, p - ε < F t ∧ F t < p)
    (hscore : ∀ t, Tendsto (fun n ↦ (μ n).real {w | Z n w ≤ t}) atTop (𝓝 (F t)))
    (hsim : ∀ t, F t < p →
      Tendsto (fun n ↦ (μ n).real {w | p ≤ G n w t}) atTop (𝓝 0))
    (hcontain : ∀ n w t, Z n w ≤ t → G n w t < p → w ∈ E n) :
    ∀ ε > 0, ∀ᶠ n in atTop, p - ε ≤ (μ n).real (E n) := by
  intro ε hε
  obtain ⟨t, ht, htp⟩ := hnear (ε / 2) (by positivity)
  have ha := (hscore t).eventually (Ioi_mem_nhds ht)
  have hb := (hsim t htp).eventually (Iio_mem_nhds (show 0 < ε / 2 by positivity))
  filter_upwards [ha, hb] with n hn hbn
  have hsub : {w | Z n w ≤ t} ⊆ E n ∪ {w | p ≤ G n w t} := by
    intro w hw
    by_cases hbad : p ≤ G n w t
    · exact Or.inr hbad
    · exact Or.inl (hcontain n w t hw (lt_of_not_ge hbad))
  have hbound := (measureReal_mono (μ := μ n) hsub).trans (measureReal_union_le _ _)
  linarith

/-- Lemma 2: the empirical critical value gives asymptotic lower coverage of both
the exact population intersection and any causal target it contains. The two
probability limits concern studentized errors and conditional Monte Carlo CDFs. -/
theorem calibrated_intersection_asymptotic_coverage
    (μ : ℕ → Measure Ω) [∀ n, IsProbabilityMeasure (μ n)]
    (B M : ℕ → ℕ) (valid : ℕ → Ω → Prop)
    (L U : ι → ℝ) (Lhat Uhat : ℕ → Ω → ι → ℝ)
    (R : (n : ℕ) → Ω → Fin (B n + 2) → ι ⊕ ι → ℝ)
    (G : (n : ℕ) → Ω → Fin (M n + 1) → ι ⊕ ι → ℝ)
    (F : ℝ → ℝ) (p θ : ℝ) (hp : p ≤ 1)
    (htarget : θ ∈ Icc (lower L) (upper U))
    (hnear : ∀ ε > 0, ∃ t, p - ε < F t ∧ F t < p)
    (hscore : ∀ t, Tendsto (fun n ↦ (μ n).real
      {w | score (R n w) (valid n w) L U (Lhat n w) (Uhat n w) ≤ t}) atTop (𝓝 (F t)))
    (hsim : ∀ t, F t < p → Tendsto (fun n ↦ (μ n).real
      {w | p ≤ empiricalCDF (fun r ↦ lower (G n w r)) t}) atTop (𝓝 0)) :
    ∀ ε > 0, ∀ᶠ n in atTop,
      p - ε ≤ (μ n).real {w | Icc (lower L) (upper U) ⊆
        report (R n w) (valid n w) (Lhat n w) (Uhat n w) (G n w) p} ∧
      p - ε ≤ (μ n).real {w | θ ∈ report (R n w) (valid n w) (Lhat n w) (Uhat n w) (G n w) p} := by
  intro ε hε
  have h := eventually_lower_probability hnear hscore hsim
    (E := fun n ↦ {w | Icc (lower L) (upper U) ⊆
      report (R n w) (valid n w) (Lhat n w) (Uhat n w) (G n w) p})
    (fun n w _ hs hg ↦ population_subset_report_of_threshold
      (R n w) (valid n w) L U (Lhat n w) (Uhat n w) (G n w) hp hs hg) ε hε
  filter_upwards [h] with n hn
  exact ⟨hn, hn.trans (measureReal_mono (fun _ hw ↦ hw htarget))⟩


private theorem near_level_of_continuous_cdf {F : ℝ → ℝ} {p : ℝ}
    (hp : 0 < p) (hp' : p < 1) (hc : Continuous F)
    (h₀ : Tendsto F atBot (𝓝 0)) (h₁ : Tendsto F atTop (𝓝 1)) :
    ∀ ε > 0, ∃ t, p - ε < F t ∧ F t < p := by
  intro ε hε
  let q := max 0 (p - ε)
  have hqp : q < p := max_lt hp (sub_lt_self p hε)
  let r := (q + p) / 2
  have hqr : q < r := by dsimp [r]; linarith
  have hrp : r < p := by dsimp [r]; linarith
  have hr : 0 < r := (le_max_left 0 (p - ε)).trans_lt hqr
  obtain ⟨t₀, ht₀⟩ := (h₀.eventually (Iio_mem_nhds hr)).exists
  obtain ⟨t₁, ht₁⟩ := (h₁.eventually (Ioi_mem_nhds (hrp.trans hp'))).exists
  obtain ⟨t, ht⟩ := intermediate_value_univ t₀ t₁ hc ⟨ht₀.le, ht₁.le⟩
  exact ⟨t, (le_max_right 0 (p - ε)).trans_lt (ht ▸ hqr), ht ▸ hrp⟩

private theorem liminf_probability_ge_of_eventually {μ : ℕ → Measure Ω}
    [∀ n, IsProbabilityMeasure (μ n)] (E : ℕ → Set Ω) {p : ℝ}
    (h : ∀ ε > 0, ∀ᶠ n in atTop, p - ε ≤ (μ n).real (E n)) :
    p ≤ liminf (fun n ↦ (μ n).real (E n)) atTop := by
  apply (le_liminf_iff'
    (isCoboundedUnder_ge_of_le atTop (x := 1) (fun n ↦ by
      calc
        (μ n).real (E n) ≤ (μ n).real univ := measureReal_mono (subset_univ _)
        _ = 1 := by simp [Measure.real]))
    (isBoundedUnder_of ⟨0, fun n ↦ ENNReal.toReal_nonneg (a := μ n (E n))⟩)).2
  intro y hy
  change ∀ᶠ n in atTop, y ≤ (μ n).real (E n)
  simpa using h (p - y) (sub_pos.mpr hy)

/-- Coverage statement with the manuscript's continuous-CDF and
pointwise-in-probability hypotheses, concluding the exact liminf inequalities. -/
theorem calibrated_intersection_coverage_liminf
    (μ : ℕ → Measure Ω) [∀ n, IsProbabilityMeasure (μ n)]
    (B M : ℕ → ℕ) (valid : ℕ → Ω → Prop)
    (L U : ι → ℝ) (Lhat Uhat : ℕ → Ω → ι → ℝ)
    (R : (n : ℕ) → Ω → Fin (B n + 2) → ι ⊕ ι → ℝ)
    (G : (n : ℕ) → Ω → Fin (M n + 1) → ι ⊕ ι → ℝ)
    (F : ℝ → ℝ) (p θ : ℝ) (hp : 0 < p) (hp' : p < 1)
    (htarget : θ ∈ Icc (lower L) (upper U))
    (hFc : Continuous F) (hF₀ : Tendsto F atBot (𝓝 0)) (hF₁ : Tendsto F atTop (𝓝 1))
    (hscore : ∀ t, Tendsto (fun n ↦ (μ n).real
      {w | score (R n w) (valid n w) L U (Lhat n w) (Uhat n w) ≤ t}) atTop (𝓝 (F t)))
    (hsim : ∀ t δ, 0 < δ → Tendsto (fun n ↦ (μ n).real
      {w | δ ≤ |empiricalCDF (fun r ↦ lower (G n w r)) t - F t|}) atTop (𝓝 0)) :
    p ≤ liminf (fun n ↦ (μ n).real {w | Icc (lower L) (upper U) ⊆
      report (R n w) (valid n w) (Lhat n w) (Uhat n w) (G n w) p}) atTop ∧
    p ≤ liminf (fun n ↦ (μ n).real {w | θ ∈
      report (R n w) (valid n w) (Lhat n w) (Uhat n w) (G n w) p}) atTop := by
  have hc : ∀ t, F t < p → Tendsto (fun n ↦ (μ n).real
      {w | p ≤ empiricalCDF (fun r ↦ lower (G n w r)) t}) atTop (𝓝 0) := by
    intro t ht
    refine squeeze_zero (fun _ ↦ ENNReal.toReal_nonneg) (fun n ↦ measureReal_mono ?_)
      (hsim t (p - F t) (sub_pos.mpr ht))
    intro w hw
    change p ≤ empiricalCDF (fun r ↦ lower (G n w r)) t at hw
    exact (sub_le_sub_right hw _).trans (le_abs_self _)
  have h := calibrated_intersection_asymptotic_coverage μ B M valid L U Lhat Uhat R G F p θ
    hp'.le htarget (near_level_of_continuous_cdf hp hp' hFc hF₀ hF₁) hscore hc
  exact ⟨liminf_probability_ge_of_eventually _ (fun ε hε ↦ (h ε hε).mono fun _ hn ↦ hn.1),
    liminf_probability_ge_of_eventually _ (fun ε hε ↦ (h ε hε).mono fun _ hn ↦ hn.2)⟩

end Coverage
end Bootstrap
end ITBoundV4Intersection

#print axioms ITBoundV4Intersection.Bootstrap.replicateCorrelation_diagonal
#print axioms ITBoundV4Intersection.Bootstrap.le_criticalValue_of_empiricalCDF_lt
#print axioms ITBoundV4Intersection.Bootstrap.signedErrorMaximum_le_iff
#print axioms ITBoundV4Intersection.Bootstrap.calibrated_intersection_asymptotic_coverage
#print axioms ITBoundV4Intersection.Bootstrap.calibrated_intersection_coverage_liminf
#print axioms ITBoundV4Intersection.Bootstrap.replicateCorrelation_posSemidef
#print axioms ITBoundV4Intersection.Bootstrap.covariance_fittedGaussianLaw



namespace ITBoundV4Def6

open ITBoundArxivV3Terms.EstimatorV3
open scoped BigOperators

section FoldAlgebra
variable {n K : ℕ}

noncomputable def indexMean (indices : Finset (Fin n)) (score : Fin n → ℝ) : ℝ :=
  (∑ i ∈ indices, score i) / (indices.card : ℝ)

theorem sum_testIndices (fold : Partition n K) (score : Fin n → ℝ) :
    (∑ k : Fin K, ∑ i ∈ testIndices fold k, score i) = ∑ i, score i :=
  Finset.sum_fiberwise Finset.univ fold score

theorem sum_trainIndices (fold : Partition n K) (score : Fin n → ℝ) :
    (∑ k : Fin K, ∑ i ∈ trainIndices fold k, score i) = ((K : ℝ) - 1) * ∑ i, score i := by
  have h (k : Fin K) : (∑ i ∈ trainIndices fold k, score i) = (∑ i, score i) -
      (∑ i ∈ testIndices fold k, score i) :=
    eq_sub_of_add_eq (Finset.sum_sdiff (Finset.subset_univ (testIndices fold k)))
  simp_rw [h]
  rw [Finset.sum_sub_distrib, sum_testIndices]
  simp [sub_mul]

theorem mean_of_balanced_fold_means (fold : Partition n K) (m : ℕ)
    (hK : 1 < K) (hm : 0 < m) (hn : n = K * m)
    (hbal : ∀ k, (testIndices fold k).card = m)
    (trainScore testScore : Fin n → ℝ) :
    (∑ k : Fin K, (indexMean (trainIndices fold k) trainScore +
      indexMean (testIndices fold k) testScore)) / (K : ℝ) =
      indexMean Finset.univ (fun i ↦ trainScore i + testScore i) := by
  have htrain (k : Fin K) : (trainIndices fold k).card = n - m := by
    rw [trainIndices, Finset.card_sdiff_of_subset (Finset.subset_univ _), hbal k]
    simp
  have hmk : m ≤ n := by rw [hn]; exact Nat.le_mul_of_pos_left _ (by omega)
  simp only [indexMean, htrain, hbal, Finset.card_univ, Fintype.card_fin, Finset.sum_add_distrib]
  rw [← Finset.sum_div, ← Finset.sum_div, sum_trainIndices fold, sum_testIndices fold]
  rw [Nat.cast_sub hmk]
  have hnr : (n : ℝ) = (K : ℝ) * (m : ℝ) := by exact_mod_cast hn
  rw [hnr, ← sub_one_mul]
  have hKr : 1 < (K : ℝ) := by exact_mod_cast hK
  have hmr : 0 < (m : ℝ) := by exact_mod_cast hm
  field_simp

end FoldAlgebra

section Estimator
variable {n K : ℕ} {A X Y : Type*}

/-- A small learner bias is compatible with Def. 6. It enters the final plug-in endpoint
linearly, since only the pseudo-outcome regression is shifted. -/
noncomputable def shiftRegression (learn : Learners n A X Y) (bias : A → X → ℝ) :
    Learners n A X Y :=
  { learn with regression := fun s data a x ↦ learn.regression s data a x + bias a x }

theorem foldEndpoint_shiftRegression
    (learn : Learners n A X Y) (bias : A → X → ℝ) (sample : Sample n A X Y)
    (fold : Partition n K) (k : Fin K) (gStar : ℝ → EReal) (phi : Y → ℝ)
    (radius : ℝ → ℝ) (a : A) (x : X)
    (defined : foldPseudoOutcomesFinite learn sample fold k gStar phi) :
    foldEndpoint (shiftRegression learn bias) sample fold k gStar phi radius a x defined -
      foldEndpoint learn sample fold k gStar phi radius a x defined =
        lambda (fittedDual learn sample fold k) a x * bias a x := by
  simp only [foldEndpoint, pluginEndpoint, shiftRegression, fittedDual, fittedPropensity]
  ring

/-- For balanced folds the two first-order scores combine into one full-sample mean in
the actual Def. 6 estimator. The statement also applies to each refitted resample. -/
theorem crossFit_balanced_linearization
    (learn : Learners n A X Y) (sample : Sample n A X Y)
    (fold : Partition n K) (m : ℕ) (hK : 1 < K) (hm : 0 < m) (hn : n = K * m)
    (hbal : ∀ k, (testIndices fold k).card = m)
    (gStar : ℝ → EReal) (phi : Y → ℝ) (radius : ℝ → ℝ) (a : A) (x : X)
    (defined : ∀ k, foldPseudoOutcomesFinite learn sample fold k gStar phi)
    (target : ℝ) (trainScore testScore : Observation A X Y → ℝ) (rem : Fin K → ℝ)
    (hfold : ∀ k, foldEndpoint learn sample fold k gStar phi radius a x (defined k) =
      target + (indexMean (trainIndices fold k) (trainScore ∘ sample) +
        indexMean (testIndices fold k) (testScore ∘ sample)) + rem k) :
    crossFit learn sample fold (by omega) gStar phi radius a x defined - target =
      indexMean Finset.univ (fun i ↦ trainScore (sample i) + testScore (sample i)) +
        (∑ k, rem k) / (K : ℝ) := by
  unfold crossFit
  simp_rw [hfold]
  rw [Finset.sum_add_distrib, Finset.sum_add_distrib, add_div, add_div,
    mean_of_balanced_fold_means fold m hK hm hn hbal]
  have hKn : (K : ℝ) ≠ 0 := by exact_mod_cast (show K ≠ 0 by omega)
  simp [Finset.sum_const, nsmul_eq_mul, hKn]
  ring

end Estimator
end ITBoundV4Def6

#print axioms ITBoundV4Def6.foldEndpoint_shiftRegression
#print axioms ITBoundV4Def6.crossFit_balanced_linearization


namespace ITBoundV4Def6

open Set
open scoped BigOperators NNReal Topology

section Taylor
variable {E F : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
  [NormedAddCommGroup F] [NormedSpace ℝ F]

/-- A Lipschitz derivative on a convex neighborhood supplies the uniform quadratic
Taylor remainder needed for the original and centered bootstrap endpoint expansions. -/
theorem local_quadratic_remainder (H : E → F) (D : E → E →L[ℝ] F)
    (S : Set E) (hS : Convex ℝ S) (L : ℝ≥0)
    (hD : ∀ y ∈ S, HasFDerivAt H (D y) y) (hLip : LipschitzOnWith L D S)
    {x z : E} (hx : x ∈ S) (hz : z ∈ S) :
    ‖H z - H x - D x (z - x)‖ ≤ (L : ℝ) * ‖z - x‖ ^ 2 := by
  let rem := fun y ↦ H y - (D x) y
  have hseg := hS.segment_subset hx hz
  have hc (y) (hy : y ∈ segment ℝ x z) :
      HasFDerivWithinAt rem (D y - D x) (segment ℝ x z) y :=
    ((hD y (hseg hy)).sub (D x).hasFDerivAt).hasFDerivWithinAt
  have hb (y) (hy : y ∈ segment ℝ x z) : ‖D y - D x‖ ≤ (L : ℝ) * ‖z - x‖ := by
    have hy' : dist (D y) (D x) ≤ (L : ℝ) * dist y x :=
      hLip.dist_le_mul y (hseg hy) x hx
    rw [dist_eq_norm, dist_eq_norm] at hy'
    apply hy'.trans (mul_le_mul_of_nonneg_left _ L.coe_nonneg)
    obtain ⟨a, b, ha, hb, hab, rfl⟩ := hy
    have he : a • x + b • z - x = b • (z - x) := by
      have ha' : a • x + b • x = x := by rw [← add_smul, hab, one_smul]
      calc
        a • x + b • z - x = a • x + b • z - (a • x + b • x) := by rw [ha']
        _ = b • (z - x) := by rw [smul_sub]; abel
    rw [he, norm_smul, Real.norm_eq_abs, abs_of_nonneg hb]
    exact mul_le_of_le_one_left (norm_nonneg _) (by linarith)
  have hs : Convex ℝ (segment ℝ x z) := convex_segment x z
  have h := hs.norm_image_sub_le_of_norm_hasFDerivWithin_le hc hb
    (left_mem_segment ℝ x z) (right_mem_segment ℝ x z)
  convert h using 1
  · congr 1
    simp only [rem, map_sub]
    abel
  · ring

end Taylor
end ITBoundV4Def6

#print axioms ITBoundV4Def6.local_quadratic_remainder


namespace ITBoundV4Def6

open ITBoundArxivV3Terms.EstimatorV3
open scoped BigOperators

section FiniteSupport

variable {Z A X Y : Type*} [Fintype Z] [DecidableEq A] [DecidableEq X]

/-- The saturated cell propensity in the training histogram. -/
noncomputable def histogramPropensity (atom : Z → Observation A X Y)
    (p : Z → ℝ) (a : A) (x : X) : ℝ :=
  (∑ z, if (atom z).treatment = a ∧ (atom z).covariate = x then p z else 0) /
    (∑ z, if (atom z).covariate = x then p z else 0)

/-- The saturated held-out regression of a pseudo-outcome in the target cell. -/
noncomputable def histogramRegression (atom : Z → Observation A X Y)
    (q : Z → ℝ) (value : Z → ℝ) (a : A) (x : X) : ℝ :=
  (∑ z, if (atom z).treatment = a ∧ (atom z).covariate = x then q z * value z else 0) /
    (∑ z, if (atom z).treatment = a ∧ (atom z).covariate = x then q z else 0)

/-- The endpoint map obtained by evaluating the smooth selected dual fit and the
two saturated estimators at the training and test empirical histograms. -/
noncomputable def histogramEndpoint (atom : Z → Observation A X Y)
    (dual : (Z → ℝ) → (Z → ℝ) → DualFit A X) (gStar : ℝ → EReal) (phi : Y → ℝ)
    (radius : ℝ → ℝ) (a : A) (x : X) (p q : Z → ℝ) : ℝ :=
  let d := dual p q
  pluginEndpoint radius d (histogramPropensity atom p)
    (histogramRegression atom q (fun z ↦ (pseudoOutcome gStar phi d (atom z)).toReal)) a x

theorem foldEndpoint_eq_histogramEndpoint {n K : ℕ}
    (learn : Learners n A X Y) (sample : Sample n A X Y)
    (fold : Partition n K) (k : Fin K) (atom : Z → Observation A X Y)
    (dual : (Z → ℝ) → (Z → ℝ) → DualFit A X)
    (gStar : ℝ → EReal) (phi : Y → ℝ) (radius : ℝ → ℝ) (a : A) (x : X) (p q : Z → ℝ)
    (defined : foldPseudoOutcomesFinite learn sample fold k gStar phi)
    (hprop : fittedPropensity learn sample fold k a x = histogramPropensity atom p a x)
    (hdual : fittedDual learn sample fold k = dual p q)
    (hreg : learn.regression (testIndices fold k) (fun i ↦
      let v := sample i.val
      (v.treatment, v.covariate, (pseudoOutcome gStar phi (fittedDual learn sample fold k) v).toReal))
      a x = histogramRegression atom q
        (fun z ↦ (pseudoOutcome gStar phi (dual p q) (atom z)).toReal) a x) :
    foldEndpoint learn sample fold k gStar phi radius a x defined =
      histogramEndpoint atom dual gStar phi radius a x p q := by
  simp only [foldEndpoint, histogramEndpoint, pluginEndpoint]
  rw [hreg, hprop, hdual]

end FiniteSupport
end ITBoundV4Def6

#print axioms ITBoundV4Def6.foldEndpoint_eq_histogramEndpoint


namespace ITBoundV4Def6

open ITBoundArxivV3Terms.EstimatorV3
open Set
open scoped BigOperators NNReal

section Estimator

variable {E A X Y : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] {n K : ℕ}

noncomputable def vectorIndexMean (s : Finset (Fin n)) (z : Fin n → E) : E :=
  ((s.card : ℝ)⁻¹) • ∑ i ∈ s, z i

theorem apply_vectorIndexMean_sub (s : Finset (Fin n)) (hs : s.Nonempty)
    (D : E →L[ℝ] ℝ) (z : Fin n → E) (p : E) :
    D (vectorIndexMean s z - p) = indexMean s (fun i ↦ D (z i - p)) := by
  have hn : (s.card : ℝ) ≠ 0 := by exact_mod_cast hs.card_ne_zero
  simp only [vectorIndexMean, indexMean, map_sub, map_smul, map_sum, smul_eq_mul,
    Finset.sum_sub_distrib, Finset.sum_const, nsmul_eq_mul]
  field_simp

/-- The local smooth endpoint map gives the literal Def. 6 estimate plus a
quadratic error bound in its actual train/test histogram deviations. -/
theorem crossFit_smooth_histogram_expansion
    (learn : Learners n A X Y) (sample : Sample n A X Y) (fold : Partition n K)
    (m : ℕ) (hK : 1 < K) (hm : 0 < m) (hn : n = K * m)
    (hbal : ∀ k, (testIndices fold k).card = m)
    (gStar : ℝ → EReal) (phi : Y → ℝ) (radius : ℝ → ℝ) (a : A) (x : X)
    (defined : ∀ k, foldPseudoOutcomesFinite learn sample fold k gStar phi)
    (atom : Observation A X Y → E) (p : E) (H : E × E → ℝ)
    (D : (E × E) → (E × E) →L[ℝ] ℝ) (S : Set (E × E)) (hS : Convex ℝ S)
    (L : ℝ≥0) (hD : ∀ y ∈ S, HasFDerivAt H (D y) y) (hLip : LipschitzOnWith L D S)
    (hp : (p, p) ∈ S)
    (hlocal : ∀ k, (vectorIndexMean (trainIndices fold k) (atom ∘ sample),
      vectorIndexMean (testIndices fold k) (atom ∘ sample)) ∈ S)
    (hfit : ∀ k, foldEndpoint learn sample fold k gStar phi radius a x (defined k) =
      H (vectorIndexMean (trainIndices fold k) (atom ∘ sample),
        vectorIndexMean (testIndices fold k) (atom ∘ sample))) :
    ∃ rem : Fin K → ℝ,
      crossFit learn sample fold (by omega) gStar phi radius a x defined - H (p, p) =
        indexMean Finset.univ (fun i ↦ D (p, p) (atom (sample i) - p, atom (sample i) - p)) +
          (∑ k, rem k) / (K : ℝ) ∧
      ∀ k, ‖rem k‖ ≤ (L : ℝ) *
        ‖(vectorIndexMean (trainIndices fold k) (atom ∘ sample) - p,
          vectorIndexMean (testIndices fold k) (atom ∘ sample) - p)‖ ^ 2 := by
  let P₁ := (D (p, p)).comp (ContinuousLinearMap.inl ℝ E E)
  let P₂ := (D (p, p)).comp (ContinuousLinearMap.inr ℝ E E)
  have hdecompose (v w : E) : D (p, p) (v, w) = P₁ v + P₂ w := by
    change D (p, p) (v, w) = D (p, p) (v, 0) + D (p, p) (0, w)
    rw [← map_add]
    simp
  let hist := fun k ↦ (vectorIndexMean (trainIndices fold k) (atom ∘ sample),
    vectorIndexMean (testIndices fold k) (atom ∘ sample))
  let rem := fun k ↦ H (hist k) - H (p, p) - D (p, p) (hist k - (p,p))
  have hmTest (k : Fin K) : (testIndices fold k).Nonempty := by
    apply Finset.card_pos.mp
    rw [hbal]
    exact hm
  have hmTrain (k : Fin K) : (trainIndices fold k).Nonempty := by
    apply Finset.card_pos.mp
    rw [trainIndices, Finset.card_sdiff_of_subset (Finset.subset_univ _), hbal]
    simp only [Finset.card_univ, Fintype.card_fin, hn]
    have hc : m < K * m := by nlinarith
    omega
  have heq (k : Fin K) : foldEndpoint learn sample fold k gStar phi radius a x (defined k) =
      H (p,p) + (indexMean (trainIndices fold k) ((fun v ↦ P₁ (atom v - p)) ∘ sample) +
        indexMean (testIndices fold k) ((fun v ↦ P₂ (atom v - p)) ∘ sample)) + rem k := by
    rw [hfit]
    change H (hist k) = _
    unfold rem
    have hD' : D (p,p) (hist k - (p,p)) =
        indexMean (trainIndices fold k) ((fun v ↦ P₁ (atom v - p)) ∘ sample) +
        indexMean (testIndices fold k) ((fun v ↦ P₂ (atom v - p)) ∘ sample) := by
      change D (p,p) (vectorIndexMean _ _ - p, vectorIndexMean _ _ - p) = _
      rw [hdecompose, apply_vectorIndexMean_sub _ (hmTrain k), apply_vectorIndexMean_sub _ (hmTest k)]
      rfl
    rw [hD']
    ring
  refine ⟨rem, ?_, ?_⟩
  · simpa only [hdecompose] using crossFit_balanced_linearization learn sample fold m hK hm hn
      hbal gStar phi radius a x defined (H (p,p)) (fun v ↦ P₁ (atom v - p))
      (fun v ↦ P₂ (atom v - p)) rem heq
  · intro k
    exact local_quadratic_remainder H D S hS L hD hLip hp (hlocal k)

end Estimator
end ITBoundV4Def6

#print axioms ITBoundV4Def6.crossFit_smooth_histogram_expansion



namespace ITBoundV4Def6

open MeasureTheory ProbabilityTheory Filter Set
open scoped Topology

noncomputable def gaussianMax {J : Type*} [Fintype J] [Nonempty J]
    (x : EuclideanSpace ℝ J) : ℝ := ITBoundV4Intersection.lower (fun j ↦ x j)

theorem continuous_gaussianMax {J : Type*} [Fintype J] [Nonempty J] :
    Continuous (gaussianMax (J := J)) := by
  unfold gaussianMax ITBoundV4Intersection.lower
  exact Continuous.finset_sup'_apply Finset.univ_nonempty (fun j _ ↦ by fun_prop)

section Gaussian
variable {J : Type*} [Fintype J] [Nonempty J] [DecidableEq J]

theorem gaussianMax_atomless (S : Matrix J J ℝ) (hS : S.PosSemidef)
    (hd : ∀ j, 0 < S j j) (t : ℝ) : (multivariateGaussian 0 S).map gaussianMax {t} = 0 := by
  rw [Measure.map_apply continuous_gaussianMax.measurable (measurableSet_singleton _)]
  apply measure_mono_null (t := ⋃ j : J, (fun x : EuclideanSpace ℝ J ↦ x j) ⁻¹' {t})
  · intro w hw
    obtain ⟨j, _, he⟩ := Finset.exists_mem_eq_sup' Finset.univ_nonempty (fun j : J ↦ w j)
    exact mem_iUnion.mpr ⟨j, he.symm.trans hw⟩
  · rw [measure_iUnion_null_iff]
    intro j
    have hmp := measurePreserving_eval_multivariateGaussian (μ := (0 : EuclideanSpace ℝ J)) hS (i := j)
    rw [hmp.measure_preimage (measurableSet_singleton _).nullMeasurableSet]
    have hv : (S j j).toNNReal ≠ 0 := (Real.toNNReal_pos.mpr (hd j)).ne'
    let _ := nullSingletonClass_gaussianReal (μ := (0 : EuclideanSpace ℝ J) j) hv
    exact measure_singleton _

theorem gaussianMaxCDF_tendsto {Ω : Type*} [MeasurableSpace Ω] {μ : ℕ → Measure Ω}
    [∀ n, IsProbabilityMeasure (μ n)] (X : ℕ → Ω → EuclideanSpace ℝ J)
    (S : Matrix J J ℝ) (hS : S.PosSemidef) (hd : ∀ j, 0 < S j j)
    (h : TendstoInDistribution X atTop id μ (multivariateGaussian 0 S)) (t : ℝ) :
    Tendsto (fun n ↦ (μ n).real {w | gaussianMax (X n w) ≤ t}) atTop
      (𝓝 ((multivariateGaussian 0 S).real {x | gaussianMax x ≤ t})) := by
  have hm := h.continuous_comp continuous_gaussianMax
  have hn : ((multivariateGaussian 0 S).map (gaussianMax ∘ id)) (frontier (Iic t)) = 0 := by
    rw [frontier_Iic]
    exact gaussianMax_atomless S hS hd t
  have hprob := ProbabilityMeasure.tendsto_measure_of_null_frontier_of_tendsto' hm.tendsto hn
  have hfin : ((multivariateGaussian 0 S).map (gaussianMax ∘ id)) (Iic t) ≠ ⊤ := by
    rw [Measure.map_apply_of_aemeasurable hm.aemeasurable_limit measurableSet_Iic]
    exact measure_ne_top _ _
  have hr := (ENNReal.tendsto_toReal hfin).comp hprob
  change Tendsto (fun n ↦ (((μ n).map (gaussianMax ∘ X n)) (Iic t)).toReal) atTop
    (𝓝 ((((multivariateGaussian 0 S).map (gaussianMax ∘ id)) (Iic t)).toReal)) at hr
  have ha (n : ℕ) :=
    Measure.map_apply_of_aemeasurable (hm.forall_aemeasurable n) (s := Iic t) measurableSet_Iic
  have hz := Measure.map_apply_of_aemeasurable hm.aemeasurable_limit (s := Iic t) measurableSet_Iic
  simpa only [ha, hz, Measure.real, preimage, mem_Iic, Function.comp_apply, id_eq] using hr

omit [Nonempty J] in
theorem gaussian_laws_weak (S : ℕ → Matrix J J ℝ) (R : Matrix J J ℝ)
    (hSn : ∀ n, (S n).PosSemidef) (hR : R.PosSemidef) (hSR : Tendsto S atTop (𝓝 R)) :
    TendstoInDistribution (fun _ ↦ id) atTop id (fun n ↦ multivariateGaussian 0 (S n))
      (multivariateGaussian 0 R) := by
  refine ⟨fun _ ↦ measurable_id.aemeasurable, measurable_id.aemeasurable, ?_⟩
  simp only [Measure.map_id]
  apply ProbabilityMeasure.tendsto_of_tendsto_charFun
  intro x
  let q : Matrix J J ℝ → ℂ := fun A ↦ Complex.exp (-((∑ i, x i * ∑ j, A i j * x j : ℝ) : ℂ) / 2)
  have hc : Continuous q := by unfold q; fun_prop
  have h1 (n : ℕ) : charFun (multivariateGaussian 0 (S n)) x = q (S n) := by
    simpa [q, dotProduct, Matrix.mulVec, neg_div] using charFun_multivariateGaussian (μ := 0) (hSn n) x
  have h2 : charFun (multivariateGaussian 0 R) x = q R := by
    simpa [q, dotProduct, Matrix.mulVec, neg_div] using charFun_multivariateGaussian (μ := 0) hR x
  change Tendsto (fun n ↦ charFun (multivariateGaussian 0 (S n)) x) atTop
    (𝓝 (charFun (multivariateGaussian 0 R) x))
  rw [show (fun n ↦ charFun (multivariateGaussian 0 (S n)) x) = q ∘ S from funext h1, h2]
  exact hc.continuousAt.tendsto.comp hSR

theorem gaussianMaxCDF_covariance_tendsto (S : ℕ → Matrix J J ℝ) (R : Matrix J J ℝ)
    (hSn : ∀ n, (S n).PosSemidef) (hR : R.PosSemidef) (hd : ∀ j, 0 < R j j)
    (hSR : Tendsto S atTop (𝓝 R)) (t : ℝ) :
    Tendsto (fun n ↦ (multivariateGaussian 0 (S n)).real {x | gaussianMax x ≤ t}) atTop
      (𝓝 ((multivariateGaussian 0 R).real {x | gaussianMax x ≤ t})) :=
  gaussianMaxCDF_tendsto _ R hR hd (gaussian_laws_weak S R hSn hR hSR) t

noncomputable def gaussianMaximumCDF (S : Matrix J J ℝ) (t : ℝ) : ℝ :=
  (multivariateGaussian 0 S).real {x | gaussianMax x ≤ t}

theorem gaussianMaximumCDF_continuousAt (R : {S : Matrix J J ℝ // S.PosSemidef})
    (hd : ∀ j, 0 < R.val j j) (t : ℝ) :
    ContinuousAt (fun S : {S : Matrix J J ℝ // S.PosSemidef} ↦ gaussianMaximumCDF S.val t) R := by
  let _ : FirstCountableTopology (Matrix J J ℝ) :=
    inferInstanceAs (FirstCountableTopology (J → J → ℝ))
  apply tendsto_nhds_iff_seq_tendsto.mpr
  intro S hS
  have hs : Tendsto (fun n ↦ (S n).val) atTop (𝓝 R.val) :=
    continuous_subtype_val.continuousAt.tendsto.comp hS
  exact gaussianMaxCDF_tendsto (fun _ ↦ id) R.val R.property hd
    (gaussian_laws_weak (fun n ↦ (S n).val) R.val (fun n ↦ (S n).property) R.property hs) t

open scoped Matrix.Norms.Elementwise in
theorem gaussianMaximumCDF_convergesInProbability {Ω : Type*} [MeasurableSpace Ω]
    (μ : ℕ → Measure Ω) [∀ n, IsProbabilityMeasure (μ n)]
    (S : ℕ → Ω → {S : Matrix J J ℝ // S.PosSemidef})
    (R : {S : Matrix J J ℝ // S.PosSemidef}) (hd : ∀ j, 0 < R.val j j)
    (hS : ∀ δ, 0 < δ → Tendsto (fun n ↦ (μ n).real {w | δ ≤ dist (S n w) R}) atTop (𝓝 0))
    (t ε : ℝ) (hε : 0 < ε) :
    Tendsto (fun n ↦ (μ n).real
      {w | ε ≤ |gaussianMaximumCDF (S n w).val t - gaussianMaximumCDF R.val t|}) atTop (𝓝 0) := by
  obtain ⟨δ, hδ, hh⟩ := Metric.continuousAt_iff.mp (gaussianMaximumCDF_continuousAt R hd t) ε hε
  refine squeeze_zero (fun n ↦ ENNReal.toReal_nonneg) (fun n ↦ measureReal_mono ?_) (hS δ hδ)
  intro x hx
  change ε ≤ |gaussianMaximumCDF (S n x).val t - gaussianMaximumCDF R.val t| at hx
  exact le_of_not_gt (fun hn ↦ (not_le_of_gt (by simpa only [Real.dist_eq] using hh hn)) hx)

open scoped ENNReal in
omit [Fintype J] [Nonempty J] [DecidableEq J] in
theorem continuous_cdf_of_atomless (ν : Measure ℝ) [IsProbabilityMeasure ν]
    (h : ∀ t : ℝ, ν {t} = 0) : Continuous (cdf ν : ℝ → ℝ) := by
  refine continuous_iff_continuousAt.mpr fun t ↦ ?_
  have hz : (cdf ν).measure {t} = 0 := by rw [measure_cdf, h]
  rw [StieltjesFunction.measure_singleton, ENNReal.ofReal_eq_zero] at hz
  have he : Function.leftLim (cdf ν : ℝ → ℝ) t = cdf ν t :=
    le_antisymm ((monotone_cdf ν).leftLim_le le_rfl) (le_of_sub_nonpos hz)
  have hl : ContinuousWithinAt (cdf ν : ℝ → ℝ) (Iic t) t :=
    continuousWithinAt_Iio_iff_Iic.mp ((monotone_cdf ν).continuousWithinAt_Iio_iff_leftLim_eq.mpr he)
  have hj := hl.union ((cdf ν).right_continuous t)
  rwa [Iic_union_Ici, continuousWithinAt_univ] at hj

theorem gaussianMaximumCDF_continuous_proper (R : Matrix J J ℝ) (hR : R.PosSemidef)
    (hd : ∀ j, 0 < R j j) :
    Continuous (gaussianMaximumCDF R) ∧
      Tendsto (gaussianMaximumCDF R) atBot (𝓝 0) ∧
      Tendsto (gaussianMaximumCDF R) atTop (𝓝 1) := by
  let ν := (multivariateGaussian 0 R).map gaussianMax
  let _ : IsProbabilityMeasure ν :=
    (Measure.isProbabilityMeasure_map_iff continuous_gaussianMax.measurable.aemeasurable).2 inferInstance
  have he : (cdf ν : ℝ → ℝ) = gaussianMaximumCDF R := by
    funext t
    rw [cdf_eq_real, gaussianMaximumCDF, Measure.real, Measure.real]
    change (((multivariateGaussian 0 R).map gaussianMax) (Iic t)).toReal = _
    rw [Measure.map_apply continuous_gaussianMax.measurable measurableSet_Iic]
    rfl
  rw [← he]
  exact ⟨continuous_cdf_of_atomless ν (gaussianMax_atomless R hR hd),
    tendsto_cdf_atBot ν, tendsto_cdf_atTop ν⟩

end Gaussian
end ITBoundV4Def6

#print axioms ITBoundV4Def6.gaussianMax_atomless
#print axioms ITBoundV4Def6.gaussianMaxCDF_tendsto
#print axioms ITBoundV4Def6.gaussian_laws_weak
#print axioms ITBoundV4Def6.gaussianMaxCDF_covariance_tendsto
#print axioms ITBoundV4Def6.gaussianMaximumCDF_convergesInProbability
#print axioms ITBoundV4Def6.gaussianMaximumCDF_continuous_proper


namespace ITBoundV4Def6

open Filter MeasureTheory Set ProbabilityTheory
open scoped Topology BigOperators

theorem independent_unit_interval_average_error_sq
    {Ω κ : Type*} [MeasurableSpace Ω] [Fintype κ] [Nonempty κ]
    (μ : Measure Ω) [IsProbabilityMeasure μ] (X : κ → Ω → ℝ) (c : ℝ)
    (hmeas : ∀ j, Measurable (X j)) (hunit : ∀ j w, X j w ∈ Icc (0 : ℝ) 1)
    (hmean : ∀ j, (∫ w, X j w ∂μ) = c) (hind : iIndepFun X μ) :
    (∫ w, ((∑ j, X j w) / (Fintype.card κ : ℝ) - c)^2 ∂μ) ≤ 1 / (4 * (Fintype.card κ : ℝ)) := by
  let k : ℝ := Fintype.card κ
  have hk : 0 < k := by dsimp [k]; positivity
  have hmem (j : κ) : MemLp (X j) 2 μ :=
    memLp_of_bounded (ae_of_all μ (hunit j)) (hmeas j).aestronglyMeasurable 2
  let S := fun w ↦ ∑ j, X j w
  have hS : Measurable S := by
    apply Finset.measurable_sum
    exact fun j _ ↦ hmeas j
  have hSeq : S = ∑ j, X j := by
    funext w
    simp [S, Finset.sum_apply]
  have hSi : (∫ w, S w ∂μ) = k * c := by
    unfold S
    rw [integral_finsetSum _ (fun j _ ↦ (hmem j).integrable (by norm_num))]
    simp [hmean, k]
  have hV : variance S μ ≤ k / 4 := by
    have hvs : variance S μ = ∑ j, variance (X j) μ := by
      simpa only [hSeq] using (IndepFun.variance_sum (s := Finset.univ)
        (fun j _ ↦ hmem j) (fun i _ j _ hne ↦ hind.indepFun hne))
    rw [hvs]
    calc
      _ ≤ ∑ _j : κ, (1 / 4 : ℝ) := Finset.sum_le_sum (fun j _ ↦ by
        have hb := variance_le_sq_of_bounded (ae_of_all μ (hunit j)) (hmeas j).aemeasurable
        norm_num at hb
        exact hb)
      _ = k / 4 := by simp [k]; ring
  let avg := fun w ↦ k⁻¹ * S w
  have hmavg : Measurable avg := (measurable_const.mul hS)
  have havi : (∫ w, avg w ∂μ) = c := by
    simp only [avg, integral_const_mul, hSi]
    field_simp
  change (∫ w, (S w / k - c)^2 ∂μ) ≤ 1 / (4 * k)
  simp_rw [div_eq_mul_inv, mul_comm (S _) k⁻¹]
  change (∫ w, (avg w - c)^2 ∂μ) ≤ 1 / (4 * k)
  rw [← havi, ← variance_eq_integral hmavg.aemeasurable, variance_const_mul]
  calc
    _ ≤ k⁻¹ ^ 2 * (k / 4) := mul_le_mul_of_nonneg_left hV (sq_nonneg _)
    _ = _ := by field_simp

theorem simulated_empiricalCDF_error_sq
    {Ω κ : Type*} [MeasurableSpace Ω] [Fintype κ] [Nonempty κ]
    (μ : Measure Ω) [IsProbabilityMeasure μ] (X : κ → Ω → ℝ) (t c : ℝ)
    (hmeas : ∀ j, Measurable (X j)) (hprob : ∀ j, μ.real {w | X j w ≤ t} = c)
    (hind : iIndepFun X μ) :
    (∫ w, (ITBoundV4Intersection.Bootstrap.empiricalCDF (fun j ↦ X j w) t - c)^2 ∂μ) ≤
      1 / (4 * (Fintype.card κ : ℝ)) := by
  classical
  let g := fun z : ℝ ↦ if z ≤ t then (1 : ℝ) else 0
  let I := fun j w ↦ g (X j w)
  have hgm : Measurable g := by
    apply Measurable.ite (measurableSet_le measurable_id measurable_const)
    all_goals exact measurable_const
  have hm (j : κ) : Measurable (I j) := hgm.comp (hmeas j)
  have hu (j : κ) (w : Ω) : I j w ∈ Icc (0 : ℝ) 1 := by
    simp only [I, g]
    split <;> norm_num
  have hmean (j : κ) : (∫ w, I j w ∂μ) = c := by
    have hE : MeasurableSet {w | X j w ≤ t} := measurableSet_le (hmeas j) measurable_const
    have hindc : I j = ({w | X j w ≤ t} : Set Ω).indicator (fun _ ↦ (1 : ℝ)) := by
      funext w
      simp [I, g, Set.indicator]
    rw [hindc, integral_indicator hE, integral_const, smul_eq_mul, mul_one]
    simpa using hprob j
  have hI : iIndepFun I μ := hind.comp (fun _ ↦ g) (fun _ ↦ hgm)
  have h := independent_unit_interval_average_error_sq μ I c hm hu hmean hI
  convert h using 5
  unfold ITBoundV4Intersection.Bootstrap.empiricalCDF
  congr 1
  rw [Finset.card_eq_sum_ones, Nat.cast_sum, Finset.sum_filter]
  simp [I, g]

open scoped ProbabilityTheory in
theorem simulated_empiricalCDF_compProd_error_sq
    {A Ω J : Type*} [MeasurableSpace A] [MeasurableSpace Ω] [Fintype J] [Nonempty J]
    (μ : Measure A) [IsProbabilityMeasure μ] (κ : Kernel A Ω) [IsMarkovKernel κ]
    (X : J → A × Ω → ℝ) (t : ℝ) (plugin : A → ℝ)
    (hmeas : ∀ j, Measurable (X j))
    (hprob : ∀ a j, (κ a).real {w | X j (a,w) ≤ t} = plugin a)
    (hind : ∀ a, iIndepFun (fun j w ↦ X j (a,w)) (κ a))
    (hint : Integrable
      (fun aw ↦ (ITBoundV4Intersection.Bootstrap.empiricalCDF (fun j ↦ X j aw) t - plugin aw.1)^2)
      (μ ⊗ₘ κ)) :
    (∫ aw, (ITBoundV4Intersection.Bootstrap.empiricalCDF (fun j ↦ X j aw) t - plugin aw.1)^2
      ∂(μ ⊗ₘ κ)) ≤ 1 / (4 * (Fintype.card J : ℝ)) := by
  rw [Measure.integral_compProd hint]
  have hb (a : A) := simulated_empiricalCDF_error_sq (κ a)
    (fun j w ↦ X j (a,w)) t (plugin a) (fun j ↦ (hmeas j).comp (by fun_prop)) (hprob a) (hind a)
  have h := integral_mono_of_nonneg (μ := μ)
    (ae_of_all μ (fun a ↦ integral_nonneg (fun w ↦
      sq_nonneg (ITBoundV4Intersection.Bootstrap.empiricalCDF (fun j ↦ X j (a,w)) t - plugin a))))
    (integrable_const (1 / (4 * (Fintype.card J : ℝ)))) (ae_of_all μ hb)
  simpa using h

theorem monteCarlo_probability
    {Ω : Type*} [MeasurableSpace Ω] (μ : ℕ → Measure Ω)
    [∀ n, IsProbabilityMeasure (μ n)] (sim plugin : ℕ → Ω → ℝ)
    (c : ℝ) (bound : ℕ → ℝ)
    (hint : ∀ n, Integrable (fun w ↦ (sim n w - plugin n w)^2) (μ n))
    (hL2 : ∀ n, (∫ w, (sim n w - plugin n w)^2 ∂(μ n)) ≤ bound n)
    (hb : Tendsto bound atTop (𝓝 0))
    (hplug : ∀ δ > 0, Tendsto (fun n ↦ (μ n).real {w | δ ≤ |plugin n w - c|}) atTop (𝓝 0)) :
    ∀ δ > 0, Tendsto (fun n ↦ (μ n).real {w | δ ≤ |sim n w - c|}) atTop (𝓝 0) := by
  intro δ hδ
  have hδ₂ : 0 < δ / 2 := by positivity
  let d := (δ / 2)^2
  have hd : 0 < d := by dsimp [d]; positivity
  have hmarkov (n : ℕ) : (μ n).real {w | δ / 2 ≤ |sim n w - plugin n w|} ≤ bound n / d := by
    have hset : {w | δ / 2 ≤ |sim n w - plugin n w|} =
        {w | d ≤ (sim n w - plugin n w)^2} := by
      ext w
      change (δ / 2 ≤ |sim n w - plugin n w|) ↔ d ≤ (sim n w - plugin n w)^2
      rw [← sq_abs (sim n w - plugin n w)]
      exact (sq_le_sq₀ hδ₂.le (abs_nonneg _)).symm
    rw [hset, le_div_iff₀ hd, mul_comm]
    exact (mul_meas_ge_le_integral_of_nonneg
      (ae_of_all (μ n) (fun w ↦ sq_nonneg (sim n w - plugin n w))) (hint n) d).trans (hL2 n)
  have hsim : Tendsto (fun n ↦ (μ n).real {w | δ / 2 ≤ |sim n w - plugin n w|}) atTop (𝓝 0) := by
    refine squeeze_zero (fun _ ↦ ENNReal.toReal_nonneg) hmarkov ?_
    simpa using hb.div_const d
  have hs (n : ℕ) : {w | δ ≤ |sim n w - c|} ⊆
       {w | δ / 2 ≤ |sim n w - plugin n w|} ∪ {w | δ / 2 ≤ |plugin n w - c|} := by
    intro w hw
    by_contra h
    change ¬ (_ ∨ _) at h
    simp only [not_or, mem_ofPred_eq, not_le] at h
    change δ ≤ |sim n w - c| at hw
    rw [show sim n w - c = (sim n w - plugin n w) + (plugin n w - c) by ring] at hw
    have h' := abs_add_le (sim n w - plugin n w) (plugin n w - c)
    linarith [h.1, h.2]
  refine squeeze_zero (fun _ ↦ ENNReal.toReal_nonneg)
    (fun n ↦ (measureReal_mono (μ := μ n) (hs n)).trans (measureReal_union_le _ _)) ?_
  simpa using hsim.add (hplug (δ / 2) hδ₂)

end ITBoundV4Def6

#print axioms ITBoundV4Def6.independent_unit_interval_average_error_sq
#print axioms ITBoundV4Def6.simulated_empiricalCDF_error_sq
#print axioms ITBoundV4Def6.simulated_empiricalCDF_compProd_error_sq
#print axioms ITBoundV4Def6.monteCarlo_probability


namespace ITBoundV4Def6

open ITBoundV4Intersection.Bootstrap
open MeasureTheory ProbabilityTheory Filter Set
open scoped Topology Matrix.Norms.Elementwise

section TwoCDF
variable {ι Ω : Type*} [Fintype ι] [Nonempty ι] [DecidableEq ι] [MeasurableSpace Ω]
variable {b : ℕ}

noncomputable def studentizedScoreVector (refit : Fin (b + 2) → ι ⊕ ι → ℝ) (valid : Prop)
    (L U Lhat Uhat : ι → ℝ) : EuclideanSpace ℝ (ι ⊕ ι) := by
  classical
  exact if usable refit valid then
    WithLp.toLp 2 (fun j ↦ (signedEndpoints Lhat Uhat j - signedEndpoints L U j) / standardError refit j)
  else 0

omit [Nonempty ι] [DecidableEq ι] in
noncomputable def fittedCorrelationOnUsable
    (refit : Fin (b + 2) → ι ⊕ ι → ℝ) (valid : Prop) :
    {S : Matrix (ι ⊕ ι) (ι ⊕ ι) ℝ // S.PosSemidef} := by
  classical
  exact if usable refit valid then
    ⟨Matrix.of (replicateCorrelation refit), replicateCorrelation_posSemidef refit⟩
  else ⟨0, Matrix.PosSemidef.zero⟩

omit [DecidableEq ι] in
theorem gaussianMax_studentizedScoreVector
    (refit : Fin (b + 2) → ι ⊕ ι → ℝ) (valid : Prop) (L U Lhat Uhat : ι → ℝ) :
    gaussianMax (studentizedScoreVector refit valid L U Lhat Uhat) =
      score refit valid L U Lhat Uhat := by
  classical
  by_cases hg : usable refit valid
  · simp only [studentizedScoreVector, score, hg, ite_true, gaussianMax, signedErrorMaximum]
    congr 1
    funext j
    cases j <;> rfl
  · simp only [studentizedScoreVector, score, hg, ite_false, gaussianMax, PiLp.zero_apply,
      ITBoundV4Intersection.lower, Finset.sup'_const]

/-- For the actual simulated CDF and signed studentized score, distributional
inputs imply both CDF assumptions of Lemma 2. The simulation moment bound
is provided by the conditional independent-draw result. -/
theorem def6_conditional_CDF_limits
    (μ : ℕ → Measure Ω) [∀ n, IsProbabilityMeasure (μ n)]
    (B M : ℕ → ℕ) (valid : ℕ → Ω → Prop) (L U : ι → ℝ)
    (Lhat Uhat : ℕ → Ω → ι → ℝ)
    (refit : (n : ℕ) → Ω → Fin (B n + 2) → ι ⊕ ι → ℝ)
    (G : (n : ℕ) → Ω → Fin (M n + 1) → ι ⊕ ι → ℝ)
    (R : {S : Matrix (ι ⊕ ι) (ι ⊕ ι) ℝ // S.PosSemidef})
    (hd : ∀ j, 0 < R.val j j)
    (herror : TendstoInDistribution (fun n w ↦ studentizedScoreVector
      (refit n w) (valid n w) L U (Lhat n w) (Uhat n w)) atTop id μ
      (multivariateGaussian 0 R.val))
    (hcorr : ∀ δ > 0, Tendsto (fun n ↦ (μ n).real
      {w | δ ≤ dist (fittedCorrelationOnUsable (refit n w) (valid n w)) R}) atTop (𝓝 0))
    (hM : Tendsto M atTop atTop)
    (t : ℝ)
    (hint : ∀ n, Integrable (fun w ↦ (empiricalCDF
      (fun r ↦ ITBoundV4Intersection.lower (G n w r)) t -
        gaussianMaximumCDF (fittedCorrelationOnUsable (refit n w) (valid n w)).val t)^2) (μ n))
    (hmc : ∀ n, (∫ w, (empiricalCDF (fun r ↦ ITBoundV4Intersection.lower (G n w r)) t -
        gaussianMaximumCDF (fittedCorrelationOnUsable (refit n w) (valid n w)).val t)^2 ∂(μ n))
      ≤ 1 / (4 * (M n + 1 : ℝ))) :
    Tendsto (fun n ↦ (μ n).real {w | score (refit n w) (valid n w) L U
      (Lhat n w) (Uhat n w) ≤ t}) atTop (𝓝 (gaussianMaximumCDF R.val t)) ∧
    ∀ δ > 0, Tendsto (fun n ↦ (μ n).real {w | δ ≤ |empiricalCDF
      (fun r ↦ ITBoundV4Intersection.lower (G n w r)) t - gaussianMaximumCDF R.val t|})
      atTop (𝓝 0) := by
  constructor
  · simpa only [gaussianMax_studentizedScoreVector, gaussianMaximumCDF] using
      gaussianMaxCDF_tendsto _ R.val R.property hd herror t
  · have hb : Tendsto (fun n ↦ 1 / (4 * (M n + 1 : ℝ))) atTop (𝓝 0) := by
      have hm₀ : Tendsto (fun n ↦ (M n : ℝ)) atTop atTop :=
        tendsto_natCast_atTop_atTop.comp hM
      have hm : Tendsto (fun n ↦ (M n : ℝ) + 1) atTop atTop := by
        apply tendsto_atTop.2
        intro x
        filter_upwards [tendsto_atTop.1 hm₀ x] with n hn
        linarith
      have hfour : Tendsto (fun n ↦ (4 : ℝ) * ((M n : ℝ) + 1)) atTop atTop :=
        hm.const_mul_atTop (by norm_num)
      refine (tendsto_inv_atTop_zero.comp hfour).congr ?_
      intro n
      simp only [Function.comp_apply, one_div]
    exact monteCarlo_probability μ _ _ _ _ hint hmc hb
      (gaussianMaximumCDF_convergesInProbability μ _ R hd hcorr t)

end TwoCDF
end ITBoundV4Def6

#print axioms ITBoundV4Def6.gaussianMax_studentizedScoreVector
#print axioms ITBoundV4Def6.def6_conditional_CDF_limits
