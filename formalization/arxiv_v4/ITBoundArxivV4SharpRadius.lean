import ITBoundArxivV3Terms
import Mathlib.Probability.Distributions.Bernoulli

/-!
# Sharpness of the v4 propensity-only f-divergence radius

This module checks the explicit binary SCM in Theorem 2 and its Appendix B
proof. It builds independent Bernoulli exogenous variables, verifies the
conditional laws, overlap and mutual absolute continuity, and proves the
divergence limit at a fixed propensity. See `DivergenceV3.radius_bound` for
the upper inequality given a structural mixture.
-/

noncomputable section
open MeasureTheory ProbabilityTheory Set ITBoundArxivV3Terms.CausalV3
open scoped ENNReal
namespace BinaryCausalWitness
local notation "Ω" => Bool × Unit × Unit × Bool
local notation "μB" => bernoulliMeasure true false

def model (e δ : ↑unitInterval) : SCM Bool Unit Bool Bool Unit Unit Bool where
  noiseU := ⟨μB e, inferInstance⟩
  noiseX := ⟨Measure.dirac (), inferInstance⟩
  noiseA := ⟨Measure.dirac (), inferInstance⟩
  noiseY := ⟨μB δ, inferInstance⟩
  fU := id
  fX := fun _ => ()
  fA := fun p => p.2.1
  fY := fun p => if p.2.1 && !p.2.2.1 then true else p.2.2.2
  measurable_fU := measurable_id
  measurable_fX := measurable_const
  measurable_fA := measurable_of_finite _
  measurable_fY := measurable_of_finite _

variable (e δ : ↑unitInterval)

@[simp] theorem model_treatment (ω : Ω) : (model e δ).treatment ω = ω.1 := rfl
@[simp] theorem model_covariate (ω : Ω) : (model e δ).covariate ω = () := rfl
@[simp] theorem model_potential_false (ω : Ω) : (model e δ).potentialOutcome false ω = ω.2.2.2 := rfl
@[simp] theorem model_outcome (ω : Ω) : (model e δ).outcome ω = ω.2.2.2 := by
  simp only [SCM.outcome, model_treatment]
  cases h : ω.1 <;> simp [SCM.potentialOutcome, SCM.latent, model, h]

@[simp] theorem model_potential_true_false (ω : Ω) :
    (model e δ).potentialOutcome true ω = false ↔ ω.1 = true ∧ ω.2.2.2 = false := by
  cases h : ω.1 <;> simp [SCM.potentialOutcome, SCM.latent, model, h]

theorem model_law_rect (S T : Set Bool) :
    (model e δ).exogenousLaw (S ×ˢ (univ ×ˢ (univ ×ˢ T))) = μB e S * μB δ T := by
  rw [SCM.exogenousLaw_rectangle]
  simp [model]


theorem model_covariate_mass :
    (model e δ).exogenousLaw.map (model e δ).covariate {()} = 1 := by
  rw [Measure.map_apply (model e δ).measurable_covariate (measurableSet_singleton _)]
  have h : (model e δ).covariate ⁻¹' {()} = (univ : Set Ω) := by ext ω; simp
  simp [h]

theorem model_observed_mass (a : Bool) :
    (model e δ).exogenousLaw.map (fun ω => ((model e δ).treatment ω, (model e δ).covariate ω))
      {(a, ())} = μB e {a} := by
  rw [Measure.map_apply ((model e δ).measurable_treatment.prodMk
    (model e δ).measurable_covariate) (measurableSet_singleton _)]
  have h : (fun ω => ((model e δ).treatment ω, (model e δ).covariate ω)) ⁻¹' {(a, ())} =
      {a} ×ˢ (univ ×ˢ (univ ×ˢ (univ : Set Bool))) := by ext ω; simp
  rw [h, model_law_rect]; simp

theorem model_observed_joint (a : Bool) (S : Set Bool) :
    (model e δ).exogenousLaw.map
      (fun ω => (((model e δ).treatment ω, (model e δ).covariate ω), (model e δ).outcome ω))
      ({(a, ())} ×ˢ S) = μB e {a} * μB δ S := by
  rw [Measure.map_apply (((model e δ).measurable_treatment.prodMk
      (model e δ).measurable_covariate).prodMk (model e δ).measurable_outcome)
    ((measurableSet_singleton _).prod MeasurableSet.of_discrete)]
  have h : (fun ω => (((model e δ).treatment ω, (model e δ).covariate ω), (model e δ).outcome ω))
      ⁻¹' ({(a, ())} ×ˢ S) = {a} ×ˢ (univ ×ˢ (univ ×ˢ S)) := by ext ω; simp
  rw [h, model_law_rect]

theorem model_P (a : Bool) (ha : μB e {a} ≠ 0) : (model e δ).P a () = μB δ := by
  ext S _
  rw [SCM.P, SCM.observationalKernel, condDistrib_apply_of_ne_zero
    ((model e δ).measurable_treatment.prodMk (model e δ).measurable_covariate)
    (model e δ).measurable_outcome (a, ()) (by rwa [model_observed_mass]),
    model_observed_mass, model_observed_joint, ← mul_assoc,
    ENNReal.inv_mul_cancel ha (measure_ne_top _ _), one_mul]

theorem model_Q_false : (model e δ).Q false () = μB δ := by
  ext S _
  rw [SCM.Q, SCM.interventionalKernel, condDistrib_apply_of_ne_zero
    (model e δ).measurable_covariate ((model e δ).measurable_potentialOutcome false) ()
    (by rw [model_covariate_mass]; exact one_ne_zero),
    model_covariate_mass, inv_one, one_mul,
    Measure.map_apply ((model e δ).measurable_covariate.prodMk
      ((model e δ).measurable_potentialOutcome false))
      ((measurableSet_singleton _).prod MeasurableSet.of_discrete)]
  have h : (fun ω => ((model e δ).covariate ω, (model e δ).potentialOutcome false ω))
      ⁻¹' ({()} ×ˢ S) = (univ : Set Bool) ×ˢ (univ ×ˢ (univ ×ˢ S)) := by ext ω; simp
  rw [h, model_law_rect]
  simp

theorem model_Q_true_false : (model e δ).Q true () {false} = μB e {true} * μB δ {false} := by
  rw [SCM.Q, SCM.interventionalKernel, condDistrib_apply_of_ne_zero
    (model e δ).measurable_covariate ((model e δ).measurable_potentialOutcome true) ()
    (by rw [model_covariate_mass]; exact one_ne_zero),
    model_covariate_mass, inv_one, one_mul,
    Measure.map_apply ((model e δ).measurable_covariate.prodMk
      ((model e δ).measurable_potentialOutcome true))
      ((measurableSet_singleton _).prod (measurableSet_singleton _))]
  have h : (fun ω => ((model e δ).covariate ω, (model e δ).potentialOutcome true ω))
      ⁻¹' ({()} ×ˢ {false}) = {true} ×ˢ (univ ×ˢ (univ ×ˢ {false})) := by ext ω; simp
  rw [h, model_law_rect]

theorem model_propensity (a : Bool) : (model e δ).propensity a () = (μB e {a}).toReal := by
  rw [SCM.propensity, SCM.propensityKernel, condDistrib_apply_of_ne_zero
    (model e δ).measurable_covariate (model e δ).measurable_treatment ()
    (by rw [model_covariate_mass]; exact one_ne_zero),
    model_covariate_mass, inv_one, one_mul,
    Measure.map_apply ((model e δ).measurable_covariate.prodMk (model e δ).measurable_treatment)
      ((measurableSet_singleton _).prod (measurableSet_singleton _))]
  have h : (fun ω => ((model e δ).covariate ω, (model e δ).treatment ω))
      ⁻¹' ({()} ×ˢ {a}) = {a} ×ˢ (univ ×ˢ (univ ×ˢ (univ : Set Bool))) := by ext ω; simp
  rw [h, model_law_rect]; simp

theorem mass_B_true (t : ↑unitInterval) : (μB t {true}).toReal = (t : ℝ) := by
  rw [bernoulliMeasure_apply t (measurableSet_singleton _)]
  simp [ENNReal.coe_toReal, unitInterval.coe_toNNReal]

theorem mass_B_false (t : ↑unitInterval) : (μB t {false}).toReal = 1 - (t : ℝ) := by
  rw [bernoulliMeasure_apply t (measurableSet_singleton _)]
  simp [ENNReal.coe_toReal, unitInterval.coe_toNNReal]

theorem mass_B_ne_zero (t : ↑unitInterval) (ht₀ : 0 < (t : ℝ)) (ht₁ : (t : ℝ) < 1)
    (a : Bool) : μB t {a} ≠ 0 := by
  intro h
  have hz := congrArg ENNReal.toReal h
  cases a
  · rw [mass_B_false, ENNReal.toReal_zero] at hz
    linarith
  · rw [mass_B_true, ENNReal.toReal_zero] at hz
    linarith

theorem model_positivity (he₀ : 0 < (e : ℝ)) (he₁ : (e : ℝ) < 1) :
    (model e δ).Positivity := by
  let c : ℝ := min (e : ℝ) (1 - (e : ℝ)) / 2
  have h₀ : 0 < min (e : ℝ) (1 - (e : ℝ)) := lt_min he₀ (sub_pos.mpr he₁)
  have h₁ : min (e : ℝ) (1 - (e : ℝ)) ≤ (e : ℝ) := min_le_left _ _
  have h₂ : min (e : ℝ) (1 - (e : ℝ)) ≤ 1 - (e : ℝ) := min_le_right _ _
  refine ⟨c, by dsimp [c]; linarith, by dsimp [c]; linarith, ?_⟩
  intro a x
  cases x
  rw [model_propensity]
  cases a
  · rw [mass_B_false]
    dsimp [c]
    constructor <;> linarith
  · rw [mass_B_true]
    dsimp [c]
    constructor <;> linarith

theorem model_Q_true_mass_false :
    ((model e δ).Q true () {false}).toReal = (e : ℝ) * (1 - (δ : ℝ)) := by
  rw [model_Q_true_false, ENNReal.toReal_mul, mass_B_true, mass_B_false]

instance model_Q_probability (a : Bool) : IsProbabilityMeasure ((model e δ).Q a ()) := by
  unfold SCM.Q SCM.interventionalKernel
  infer_instance

instance model_P_probability (a : Bool) : IsProbabilityMeasure ((model e δ).P a ()) := by
  unfold SCM.P SCM.observationalKernel
  infer_instance

theorem mass_true_eq_one_sub_false (μ : Measure Bool) [IsProbabilityMeasure μ] :
    μ {true} = 1 - μ {false} := by
  have h : ({false} : Set Bool)ᶜ = {true} := by ext a; cases a <;> simp
  rw [← h]; exact prob_compl_eq_one_sub (measurableSet_singleton false)

theorem model_Q_true_mass_true :
    ((model e δ).Q true () {true}).toReal = 1 - (e : ℝ) + (e : ℝ) * (δ : ℝ) := by
  rw [mass_true_eq_one_sub_false,
    ENNReal.toReal_sub_of_le (prob_le_one) ENNReal.one_ne_top, ENNReal.toReal_one,
    model_Q_true_mass_false]
  ring

theorem ac_of_positive_singletons {μ ν : Measure Bool} (hν : ∀ b : Bool, ν {b} ≠ 0) : μ ≪ ν := by
  intro s hs
  have h : s = ∅ := by
    apply Set.eq_empty_iff_forall_notMem.mpr
    intro b hb
    apply hν b
    exact measure_mono_null (Set.singleton_subset_iff.mpr hb) hs
  simp [h]

theorem model_Q_ne_zero (he₀ : 0 < (e : ℝ)) (he₁ : (e : ℝ) < 1)
    (hδ₀ : 0 < (δ : ℝ)) (hδ₁ : (δ : ℝ) < 1) (a b : Bool) :
    (model e δ).Q a () {b} ≠ 0 := by
  cases a
  · rw [model_Q_false]
    exact mass_B_ne_zero δ hδ₀ hδ₁ b
  · intro hz
    have h := congrArg ENNReal.toReal hz
    cases b
    · rw [model_Q_true_mass_false, ENNReal.toReal_zero] at h
      exact (ne_of_gt (mul_pos he₀ (sub_pos.mpr hδ₁))) h
    · rw [model_Q_true_mass_true, ENNReal.toReal_zero] at h
      have hp := mul_pos he₀ hδ₀
      linarith

theorem model_mutualAC (he₀ : 0 < (e : ℝ)) (he₁ : (e : ℝ) < 1)
    (hδ₀ : 0 < (δ : ℝ)) (hδ₁ : (δ : ℝ) < 1) :
    (model e δ).MutualAC := by
  intro a x
  cases x
  constructor
  · exact ac_of_positive_singletons (model_Q_ne_zero e δ he₀ he₁ hδ₀ hδ₁ a)
  · rw [model_P e δ a (mass_B_ne_zero e he₀ he₁ a)]
    exact ac_of_positive_singletons (mass_B_ne_zero δ hδ₀ hδ₁)

open ITBoundArxivV3Terms.DivergenceV3

theorem density_bool {P Q : Measure Bool} [IsProbabilityMeasure P] [IsProbabilityMeasure Q]
    (h : P ≪ Q) (b : Bool) (hb : Q {b} ≠ 0) :
    density P Q b = (P {b}).toReal / (Q {b}).toReal := by
  have hmass := congrArg (fun ν : Measure Bool => ν {b}) (Measure.withDensity_rnDeriv_eq P Q h)
  rw [withDensity_apply _ (measurableSet_singleton _), lintegral_singleton] at hmass
  have hr := congrArg ENNReal.toReal hmass
  rw [ENNReal.toReal_mul] at hr
  exact (eq_div_iff (fun he => (ENNReal.toReal_eq_zero_iff _).mp he |>.elim hb
    (measure_ne_top _ _))).2 hr

theorem model_canIntegrate (he₀ : 0 < (e : ℝ)) (he₁ : (e : ℝ) < 1)
    (hδ₀ : 0 < (δ : ℝ)) (hδ₁ : (δ : ℝ) < 1) (f : ℝ → ℝ) :
    CanIntegrate ((model e δ).P true ()) ((model e δ).Q true ()) f :=
  ⟨(model_mutualAC e δ he₀ he₁ hδ₀ hδ₁ true ()).1, Integrable.of_finite⟩

theorem model_fDivergence (he₀ : 0 < (e : ℝ)) (he₁ : (e : ℝ) < 1)
    (hδ₀ : 0 < (δ : ℝ)) (hδ₁ : (δ : ℝ) < 1) (f : ℝ → ℝ) :
    fDivergence ((model e δ).P true ()) ((model e δ).Q true ()) f
      (model_canIntegrate e δ he₀ he₁ hδ₀ hδ₁ f) =
      (e : ℝ) * (1 - (δ : ℝ)) * f (1 / (e : ℝ)) +
      (1 - (e : ℝ) + (e : ℝ) * (δ : ℝ)) *
        f ((δ : ℝ) / (1 - (e : ℝ) + (e : ℝ) * (δ : ℝ))) := by
  let P := (model e δ).P true ()
  let Q := (model e δ).Q true ()
  have h := model_canIntegrate e δ he₀ he₁ hδ₀ hδ₁ f
  have hQ (b : Bool) : Q {b} ≠ 0 := model_Q_ne_zero e δ he₀ he₁ hδ₀ hδ₁ true b
  change (∫ y, f (density P Q y) ∂Q) = _
  rw [integral_fintype h.2, Fintype.sum_bool]
  simp only [Measure.real, smul_eq_mul, density_bool h.1 _ (hQ _)]
  rw [model_P e δ true (mass_B_ne_zero e he₀ he₁ true), mass_B_true, mass_B_false,
    model_Q_true_mass_true, model_Q_true_mass_false,
    show (1 - (δ : ℝ)) / ((e : ℝ) * (1 - (δ : ℝ))) = 1 / (e : ℝ) by
      field_simp [ne_of_gt he₀, ne_of_gt (sub_pos.mpr hδ₁)],
    add_comm]


end BinaryCausalWitness

#print axioms BinaryCausalWitness.model_P
#print axioms BinaryCausalWitness.model_Q_false
#print axioms BinaryCausalWitness.model_Q_true_mass_false
#print axioms BinaryCausalWitness.model_Q_true_mass_true
#print axioms BinaryCausalWitness.model_propensity
#print axioms BinaryCausalWitness.model_positivity
#print axioms BinaryCausalWitness.model_mutualAC
#print axioms BinaryCausalWitness.model_canIntegrate
#print axioms BinaryCausalWitness.model_fDivergence



namespace ITBoundArxivV3Terms.SharpRadius
open Filter DivergenceV3 BinaryCausalWitness
open scoped Topology NNReal

def q (e δ : ℝ) : ℝ := 1 - e + e * δ

theorem q_pos {e δ : ℝ} (he : 0 < e) (he1 : e < 1) (hδ : 0 < δ) :
    0 < q e δ := by unfold q; nlinarith [mul_pos he hδ]

theorem formula_tendsto_radius (f : ℝ → ℝ) (e : ℝ) (he : 0 < e) (he1 : e < 1)
    (hf0 : ContinuousWithinAt f (Set.Ioi 0) 0) :
    Tendsto (fun δ ↦ e * (1 - δ) * f (1 / e) + q e δ * f (δ / q e δ))
      (𝓝[>] (0 : ℝ)) (𝓝 (radius f e)) := by
  have hd : Tendsto (fun δ : ℝ ↦ δ) (𝓝[>] (0 : ℝ)) (𝓝 0) :=
    tendsto_id.mono_right inf_le_left
  have hq : Tendsto (q e) (𝓝[>] (0 : ℝ)) (𝓝 (1 - e)) := by
    have hl := (tendsto_const_nhds (x := 1 - e)).add (hd.const_mul e)
    rw [mul_zero, add_zero] at hl
    exact hl
  have hratio : Tendsto (fun δ ↦ δ / q e δ) (𝓝[>] (0 : ℝ)) (𝓝[>] (0 : ℝ)) := by
    apply tendsto_nhdsWithin_iff.mpr
    refine ⟨?_, ?_⟩
    · have hl := hd.div hq (sub_ne_zero.mpr (ne_of_gt he1))
      rw [zero_div] at hl
      exact hl
    · filter_upwards [self_mem_nhdsWithin (a := (0 : ℝ)) (s := Set.Ioi 0)] with δ hδ
      exact div_pos hδ (q_pos he he1 hδ)
  have ht := ((tendsto_const_nhds (x := e)).mul
    ((tendsto_const_nhds (x := (1 : ℝ))).sub hd)).mul
    (tendsto_const_nhds (x := f (1 / e)))
  simpa [radius] using ht.add (hq.mul (hf0.tendsto.comp hratio))

/-- Any radius uniform at a fixed propensity over admissible SCMs must be
at least the radius in Theorem 1. It suffices to test constant-covariate binary
SCMs. The upper inequality is provided separately by Theorem 1. -/
theorem scm_uniform_radius_sharp (f : ℝ → ℝ) (e r : ℝ) (he : 0 < e) (he1 : e < 1)
    (hf0 : ContinuousWithinAt f (Set.Ioi 0) 0)
    (hUniform : ∀ (M : CausalV3.SCM Bool Unit Bool Bool Unit Unit Bool),
      M.Positivity → M.MutualAC → M.propensity true () = e →
      ∀ h : CanIntegrate (M.P true ()) (M.Q true ()) f,
        fDivergence (M.P true ()) (M.Q true ()) f h ≤ r) :
    radius f e ≤ r := by
  apply le_of_tendsto (formula_tendsto_radius f e he he1 hf0)
  filter_upwards [Ioo_mem_nhdsGT (show (0 : ℝ) < 1 by norm_num)] with δ hδ
  let eI : ↑unitInterval := ⟨e, ⟨he.le, he1.le⟩⟩
  let δI : ↑unitInterval := ⟨δ, ⟨hδ.1.le, hδ.2.le⟩⟩
  let M := model eI δI
  have hp : M.propensity true () = e := by
    exact (model_propensity eI δI true).trans (mass_B_true eI)
  have hb := hUniform M (model_positivity eI δI he he1)
    (model_mutualAC eI δI he he1 hδ.1 hδ.2) hp
    (model_canIntegrate eI δI he he1 hδ.1 hδ.2 f)
  have hs := model_fDivergence eI δI he he1 hδ.1 hδ.2 f
  change fDivergence (M.P true ()) (M.Q true ()) f _ ≤ r at hb
  change fDivergence (M.P true ()) (M.Q true ()) f _ = _ at hs
  rw [hs] at hb
  exact hb

def bern (p : ↑unitInterval) : Measure Bool := bernoulliMeasure true false p
instance (p : ↑unitInterval) : IsProbabilityMeasure (bern p) := inferInstanceAs
  (IsProbabilityMeasure (bernoulliMeasure true false p))

theorem bern_true (p : ↑unitInterval) : (bern p).real {true} = (p : ℝ) := by
  simp [bern, Measure.real]

theorem bern_false (p : ↑unitInterval) : (bern p).real {false} = 1 - (p : ℝ) := by
  simp [bern, Measure.real]

def bernP (δ : ℝ) (hδ : 0 < δ) (hδ1 : δ < 1) : ↑unitInterval :=
  ⟨δ, hδ.le, hδ1.le⟩

theorem q_lt_one {e δ : ℝ} (he : 0 < e) (hδ1 : δ < 1) :
    q e δ < 1 := by unfold q; nlinarith [mul_pos he (sub_pos.mpr hδ1)]

def bernQ (e δ : ℝ) (he : 0 < e) (he1 : e < 1) (hδ : 0 < δ) (hδ1 : δ < 1) :
    ↑unitInterval := ⟨q e δ, (q_pos he he1 hδ).le, (q_lt_one he hδ1).le⟩

theorem bern_mix (e δ : ℝ) (he : 0 < e) (he1 : e < 1) (hδ : 0 < δ) (hδ1 : δ < 1) :
    bern (bernQ e δ he he1 hδ hδ1) =
      mixture (⟨e, he.le⟩ : ℝ≥0) (bern (bernP δ hδ hδ1)) (Measure.dirac true) := by
  let p := bernP δ hδ hδ1
  let r := bernQ e δ he he1 hδ hδ1
  let eN : ℝ≥0 := ⟨e, he.le⟩
  have heN : eN ≤ 1 := he1.le
  have hcoeff : (((1 - eN : ℝ≥0) : ℝ≥0∞).toReal) = 1 - e := by
    rw [ENNReal.coe_toReal, NNReal.coe_sub heN, NNReal.coe_one]
    rfl
  apply Measure.ext_of_singleton
  intro b
  change bern r {b} = (mixture eN (bern p) (Measure.dirac true)) {b}
  have hfin : (mixture eN (bern p) (Measure.dirac true)) {b} ≠ ∞ := by
    rw [mixture, add_apply, smul_apply, smul_apply, smul_eq_mul, smul_eq_mul]
    exact ENNReal.add_ne_top.mpr ⟨ENNReal.mul_ne_top ENNReal.coe_ne_top (measure_ne_top _ _),
      ENNReal.mul_ne_top ENNReal.coe_ne_top (measure_ne_top _ _)⟩
  have heq : (bern r).real {b} = ((mixture eN (bern p) (Measure.dirac true)) {b}).toReal := by
    rw [mixture, add_apply, smul_apply, smul_apply, smul_eq_mul, smul_eq_mul,
      ENNReal.toReal_add (ENNReal.mul_ne_top ENNReal.coe_ne_top (measure_ne_top _ _))
        (ENNReal.mul_ne_top ENNReal.coe_ne_top (measure_ne_top _ _)),
      ENNReal.toReal_mul, ENNReal.toReal_mul, ENNReal.coe_toReal, hcoeff]
    change (bern r).real {b} = e * (bern p).real {b} + (1 - e) * (Measure.dirac true {b}).toReal
    cases b
    · rw [bern_false, bern_false]
      simp [r, p, bernP, bernQ, q]
      ring
    · rw [bern_true, bern_true]
      simp [r, p, bernP, bernQ, q]
      ring
  exact (ENNReal.toReal_eq_toReal_iff' (measure_ne_top _ _) hfin).mp heq

theorem actual_P_eq (e δ : ℝ) (he : 0 < e) (he1 : e < 1)
    (hδ : 0 < δ) (hδ1 : δ < 1) :
    (model (bernP e he he1) (bernP δ hδ hδ1)).P true () = bern (bernP δ hδ hδ1) := by
  exact model_P _ _ true (mass_B_ne_zero _ he he1 true)

theorem actual_Q_eq (e δ : ℝ) (he : 0 < e) (he1 : e < 1)
    (hδ : 0 < δ) (hδ1 : δ < 1) :
    (model (bernP e he he1) (bernP δ hδ hδ1)).Q true () = bern (bernQ e δ he he1 hδ hδ1) := by
  apply Measure.ext_of_singleton
  intro b
  apply (ENNReal.toReal_eq_toReal_iff' (measure_ne_top _ _) (measure_ne_top _ _)).mp
  cases b
  · rw [model_Q_true_mass_false]
    change e * (1 - δ) = (bern (bernQ e δ he he1 hδ hδ1)).real {false}
    rw [bern_false]
    change e * (1 - δ) = 1 - q e δ
    unfold q
    ring
  · rw [model_Q_true_mass_true]
    change q e δ = (bern (bernQ e δ he he1 hδ hδ1)).real {true}
    rw [bern_true]
    rfl

/-- For every positive error tolerance, an admissible SCM at the given propensity
has divergence within that tolerance of the radius, and at most the radius. -/
theorem scm_approaches_radius (f : ℝ → ℝ) (hf : IsGenerator f)
    (hf0 : ContinuousWithinAt f (Set.Ioi 0) 0) (e : ℝ) (he : 0 < e) (he1 : e < 1)
    (ε : ℝ) (hε : 0 < ε) :
    ∃ M : CausalV3.SCM Bool Unit Bool Bool Unit Unit Bool,
      M.Positivity ∧ M.MutualAC ∧ M.propensity true () = e ∧
      ∃ h : CanIntegrate (M.P true ()) (M.Q true ()) f,
        radius f e - ε < fDivergence (M.P true ()) (M.Q true ()) f h ∧
        fDivergence (M.P true ()) (M.Q true ()) f h ≤ radius f e := by
  have hclose := (formula_tendsto_radius f e he he1 hf0).eventually
    (Ioi_mem_nhds (sub_lt_self (radius f e) hε))
  have h := hclose.and (Ioo_mem_nhdsGT (show (0 : ℝ) < 1 by norm_num))
  obtain ⟨δ, hδclose, hδ⟩ := h.exists
  let eI := bernP e he he1
  let δI := bernP δ hδ.1 hδ.2
  let M := model eI δI
  have hp : M.propensity true () = e := (model_propensity eI δI true).trans (mass_B_true eI)
  have hi := model_canIntegrate eI δI he he1 hδ.1 hδ.2 f
  refine ⟨M, model_positivity eI δI he he1, model_mutualAC eI δI he he1 hδ.1 hδ.2, hp, hi, ?_, ?_⟩
  · have hvalue := model_fDivergence eI δI he he1 hδ.1 hδ.2 f
    change fDivergence (M.P true ()) (M.Q true ()) f hi = _ at hvalue
    rw [hvalue]
    exact hδclose
  · have hm : StructuralMixture ⟨e, he.le⟩ (M.P true ()) (M.Q true ()) := by
      dsimp [M, eI, δI]
      rw [actual_P_eq e δ he he1 hδ.1 hδ.2, actual_Q_eq e δ he he1 hδ.1 hδ.2]
      exact ⟨he1.le, Measure.dirac true, inferInstance, bern_mix e δ he he1 hδ.1 hδ.2⟩
    exact radius_bound f hf he hm hi

end ITBoundArxivV3Terms.SharpRadius

#print axioms ITBoundArxivV3Terms.SharpRadius.formula_tendsto_radius
#print axioms ITBoundArxivV3Terms.SharpRadius.scm_uniform_radius_sharp
#print axioms ITBoundArxivV3Terms.SharpRadius.scm_approaches_radius

namespace BinaryCausalWitness

local notation "Ω" => Bool × Unit × Unit × Bool
local notation "μB" => bernoulliMeasure true false

/-- Vary only the outcome for a treated intervention in the never-observed
stratum with natural treatment zero. -/
def modelLow (e δ : ↑unitInterval) : SCM Bool Unit Bool Bool Unit Unit Bool :=
  { model e δ with
    fY := fun p => if p.2.1 && !p.2.2.1 then false else p.2.2.2
    measurable_fY := measurable_of_finite _ }

variable (e δ : ↑unitInterval)

private theorem modelLow_outcome (ω : Ω) : (modelLow e δ).outcome ω = ω.2.2.2 := by
  cases h : ω.1 <;> simp [SCM.outcome, SCM.potentialOutcome, SCM.treatment, SCM.latent,
    modelLow, model, h]

theorem modelLow_observedLaw :
    (modelLow e δ).observedLaw = (model e δ).observedLaw := by
  have h : (modelLow e δ).observedMap = (model e δ).observedMap := by
    funext ω
    simp only [SCM.observedMap, modelLow_outcome, model_outcome]
    rfl
  unfold SCM.observedLaw
  rw [h]
  rfl

private theorem modelLow_P (a : Bool) :
    (modelLow e δ).P a () = (model e δ).P a () := by
  have h : (modelLow e δ).outcome = (model e δ).outcome :=
    funext fun ω => (modelLow_outcome e δ ω).trans (model_outcome e δ ω).symm
  unfold SCM.P SCM.observationalKernel
  rw [h]
  rfl

private theorem modelLow_Q_false :
    (modelLow e δ).Q false () = μB δ := by
  exact model_Q_false e δ

private theorem modelLow_Q_true_true :
    (modelLow e δ).Q true () {true} = μB e {true} * μB δ {true} := by
  have hcov := model_covariate_mass e δ
  change (modelLow e δ).exogenousLaw.map (modelLow e δ).covariate {()} = 1 at hcov
  rw [SCM.Q, SCM.interventionalKernel, condDistrib_apply_of_ne_zero
    (modelLow e δ).measurable_covariate ((modelLow e δ).measurable_potentialOutcome true) ()
    (by rw [hcov]; exact one_ne_zero), hcov, inv_one, one_mul,
    Measure.map_apply ((modelLow e δ).measurable_covariate.prodMk
      ((modelLow e δ).measurable_potentialOutcome true))
      ((measurableSet_singleton _).prod (measurableSet_singleton _))]
  have h : (fun ω => ((modelLow e δ).covariate ω, (modelLow e δ).potentialOutcome true ω))
      ⁻¹' ({()} ×ˢ {true}) = {true} ×ˢ (univ ×ˢ (univ ×ˢ {true})) := by
    ext ω
    cases hu : ω.1 <;> simp [SCM.covariate, SCM.potentialOutcome, SCM.latent, modelLow,
      model, hu]
  rw [h]
  exact model_law_rect e δ {true} {true}

private theorem modelLow_Q_true_mass_true :
    ((modelLow e δ).Q true () {true}).toReal = (e : ℝ) * (δ : ℝ) := by
  rw [modelLow_Q_true_true, ENNReal.toReal_mul, mass_B_true, mass_B_true]

private theorem modelLow_Q_ne_zero (he₀ : 0 < (e : ℝ)) (he₁ : (e : ℝ) < 1)
    (hδ₀ : 0 < (δ : ℝ)) (hδ₁ : (δ : ℝ) < 1) (a b : Bool) :
    (modelLow e δ).Q a () {b} ≠ 0 := by
  cases a
  · rw [modelLow_Q_false]
    exact mass_B_ne_zero δ hδ₀ hδ₁ b
  · intro hz
    let μ := (modelLow e δ).Q true ()
    let : IsProbabilityMeasure μ := by
      dsimp [μ, SCM.Q, SCM.interventionalKernel]
      infer_instance
    have h := modelLow_Q_true_mass_true e δ
    cases b
    · change μ {false} = 0 at hz
      have hone := mass_true_eq_one_sub_false μ
      rw [hz, tsub_zero] at hone
      change (μ {true}).toReal = _ at h
      rw [hone, ENNReal.toReal_one] at h
      nlinarith [mul_pos (sub_pos.mpr he₁) hδ₀]
    · rw [hz, ENNReal.toReal_zero] at h
      exact (mul_pos he₀ hδ₀).ne' h.symm

private theorem modelLow_mutualAC (he₀ : 0 < (e : ℝ)) (he₁ : (e : ℝ) < 1)
    (hδ₀ : 0 < (δ : ℝ)) (hδ₁ : (δ : ℝ) < 1) :
    (modelLow e δ).MutualAC := by
  intro a x
  cases x
  rw [modelLow_P, model_P e δ a (mass_B_ne_zero e he₀ he₁ a)]
  exact ⟨ac_of_positive_singletons (modelLow_Q_ne_zero e δ he₀ he₁ hδ₀ hδ₁ a),
    ac_of_positive_singletons (mass_B_ne_zero δ hδ₀ hδ₁)⟩

private def binaryScore (y : Bool) : ℝ := if y then 1 else 0

private theorem integral_binaryScore (μ : Measure Bool) :
    (∫ y, binaryScore y ∂μ) = (μ {true}).toReal := by
  have h : binaryScore = ({true} : Set Bool).indicator (1 : Bool → ℝ) := by
    funext y
    cases y <;> simp [binaryScore]
  rw [h, integral_indicator_one (measurableSet_singleton true)]
  rfl

/-- Nonidentifiability of the interventional law and mean in Sec. 2. Two
SCMs obey overlap and mutual absolute continuity in both arms and induce the
same full observational joint law, but disagree under treatment. -/
theorem causal_nonidentification_witness :
    ∃ M N : SCM Bool Unit Bool Bool Unit Unit Bool,
      M.Positivity ∧ N.Positivity ∧ M.MutualAC ∧ N.MutualAC ∧
      M.observedLaw = N.observedLaw ∧ M.Q true () ≠ N.Q true () ∧
      (∫ y, (if y then (1 : ℝ) else 0) ∂M.Q true ()) = 3 / 4 ∧
      (∫ y, (if y then (1 : ℝ) else 0) ∂N.Q true ()) = 1 / 4 := by
  let half : ↑unitInterval := ⟨1 / 2, by constructor <;> norm_num⟩
  have h₀ : 0 < (half : ℝ) := by norm_num [half]
  have h₁ : (half : ℝ) < 1 := by norm_num [half]
  have hHigh : ((model half half).Q true () {true}).toReal = 3 / 4 := by
    rw [model_Q_true_mass_true]
    norm_num [half]
  have hLow : ((modelLow half half).Q true () {true}).toReal = 1 / 4 := by
    rw [modelLow_Q_true_mass_true]
    norm_num [half]
  have hPos : (model half half).Positivity := model_positivity half half h₀ h₁
  refine ⟨model half half, modelLow half half, hPos, hPos,
    model_mutualAC half half h₀ h₁ h₀ h₁, modelLow_mutualAC half half h₀ h₁ h₀ h₁,
    (modelLow_observedLaw half half).symm, ?_, ?_, ?_⟩
  · intro heq
    rw [heq, hLow] at hHigh
    norm_num at hHigh
  · exact (integral_binaryScore _).trans hHigh
  · exact (integral_binaryScore _).trans hLow

private theorem partiallyIdentified_of_two_models {Model Obs Target : Type*}
    (obs : Model → Obs) (target : Model → Target) (admissible : Set Model)
    {M N : Model} (hM : M ∈ admissible) (hN : N ∈ admissible)
    (hobs : obs M = obs N) (htarget : target M ≠ target N) :
    PartiallyIdentified (identifiedSet obs target admissible (obs M)) := by
  have hm : target M ∈ identifiedSet obs target admissible (obs M) :=
    ⟨M, ⟨hM, rfl⟩, rfl⟩
  have hn : target N ∈ identifiedSet obs target admissible (obs M) :=
    ⟨N, ⟨hN, hobs.symm⟩, rfl⟩
  refine ⟨⟨target M, hm⟩, ?_⟩
  rintro ⟨v, hv⟩
  rw [hv, Set.mem_singleton_iff] at hm hn
  exact htarget (hm.trans hn.symm)

/-- Both treated targets are non-point-identified from the same observed joint law
within the overlap and mutual-absolute-continuity model class. -/
theorem causal_targets_partially_identified :
    ∃ p : Measure (Unit × Bool × Bool),
      let admissible : Set (SCM Bool Unit Bool Bool Unit Unit Bool) :=
        {M | M.Positivity ∧ M.MutualAC}
      PartiallyIdentified (identifiedSet SCM.observedLaw (fun M => M.Q true ()) admissible p) ∧
      PartiallyIdentified (identifiedSet SCM.observedLaw
        (fun M => ∫ y, (if y then (1 : ℝ) else 0) ∂M.Q true ()) admissible p) := by
  obtain ⟨M, N, hM, hN, hMAC, hNAC, hobs, hQ, hMeanM, hMeanN⟩ :=
    causal_nonidentification_witness
  let admissible : Set (SCM Bool Unit Bool Bool Unit Unit Bool) :=
    {M | M.Positivity ∧ M.MutualAC}
  have hm : M ∈ admissible := ⟨hM, hMAC⟩
  have hn : N ∈ admissible := ⟨hN, hNAC⟩
  refine ⟨M.observedLaw, partiallyIdentified_of_two_models SCM.observedLaw
    (fun M => M.Q true ()) admissible hm hn hobs hQ, ?_⟩
  apply partiallyIdentified_of_two_models SCM.observedLaw
    (fun M => ∫ y, (if y then (1 : ℝ) else 0) ∂M.Q true ()) admissible hm hn hobs
  rw [hMeanM, hMeanN]
  norm_num

#print axioms causal_nonidentification_witness
#print axioms causal_targets_partially_identified

end BinaryCausalWitness
