import Mathlib

/-!
# Technical terms of ITBound, public arXiv v3

Source: *Information-Theoretic Causal Bounds under Unmeasured Confounding*,
Yonghan Jung and Bogyeong Kang, arXiv:2601.17160v3.
Submitted TeX archive: https://arxiv.org/src/2601.17160v3
Archive SHA-256: 57b0a9ea70ef744aa91396f22355124bd08b027d87a7e21df0baa64ba08973d7

The source locations below refer to files and line numbers inside that exact
archive. The namespaces follow the paper's order. Definitions model the
specified objects and interfaces. Checked theorems prove their own statements
under the listed hypotheses. In particular, the derivation of the structural
mixture from the SCM, the full analytic duality and convergence results, and
the empirical reproduction of the figures remain separate obligations.

Published formulas and proposed corrections have separate declarations where
both appear. The SCM's conditional kernels use regular conditional laws.
Finite-real integrals use explicit integrability conditions where the domain
matters. The expected extended-real conjugate in the dual is interpreted when
the negative part is finite. Asymptotic predicates use deterministic scales.

The estimator takes nuisance learners and fit results as inputs. The simulation
module records published formulas and run settings, with IHDP rows and
selection/evaluation indices supplied externally. XGBoost, the neural-network
architecture, Adam, and the cited LP, instrument, proxy, sensitivity,
and conditional common entropy procedures are external references. The related
work namespace supplies only standard mathematical definitions for selected
concepts.

Checked with Lean 4.36.0 and Mathlib fc4f59e577feb1a4956671bc04ac18aaaf8cd842.
The existing ITBound toolchain is pinned to 4.30.0. The checked environment
uses the existing shared cache for 4.36.0.
-/

namespace ITBoundArxivV3Terms

/-! ## Causal model and identification
Source: main/1.tex:4–16, 42–51; main/2.tex:2–13, 73–81; appendix/proof.tex:60–77.

Point and partial identification, ATE, CATE, and sharpness use standard definitions to make the terminology in the narrative explicit.
-/
section

open MeasureTheory ProbabilityTheory
open scoped ENNReal

namespace CausalV3

inductive Node where
  | latent | covariate | treatment | outcome
  deriving DecidableEq

def parent : Node → Node → Prop
  | .latent, .covariate | .latent, .treatment | .latent, .outcome
  | .covariate, .treatment | .covariate, .outcome | .treatment, .outcome => True
  | _, _ => False

def rank : Node → ℕ
  | .latent => 0
  | .covariate => 1
  | .treatment => 2
  | .outcome => 3

theorem parent_rank_lt {u v : Node} (h : parent u v) : rank u < rank v := by
  cases u <;> cases v <;> simp_all [parent, rank]

def observed : Node → Prop := (· ≠ .latent)

def UnmeasuredConfounder (u : Node) : Prop :=
  ¬ observed u ∧ parent u .treatment ∧ parent u .outcome

def interventionParent (u v : Node) : Prop :=
  parent u v ∧ v ≠ .treatment

variable {U X Y E₀ E₁ E₂ E₃ : Type*}
  [MeasurableSpace U] [MeasurableSpace X] [MeasurableSpace Y]
  [MeasurableSpace E₀] [MeasurableSpace E₁] [MeasurableSpace E₂] [MeasurableSpace E₃]

structure SCM (U X Y E₀ E₁ E₂ E₃ : Type*)
    [MeasurableSpace U] [MeasurableSpace X] [MeasurableSpace Y]
    [MeasurableSpace E₀] [MeasurableSpace E₁] [MeasurableSpace E₂] [MeasurableSpace E₃] where
  noiseU : ProbabilityMeasure E₀
  noiseX : ProbabilityMeasure E₁
  noiseA : ProbabilityMeasure E₂
  noiseY : ProbabilityMeasure E₃
  fU : E₀ → U
  fX : U × E₁ → X
  fA : X × U × E₂ → Bool
  fY : X × Bool × U × E₃ → Y
  measurable_fU : Measurable fU
  measurable_fX : Measurable fX
  measurable_fA : Measurable fA
  measurable_fY : Measurable fY

namespace SCM

variable (M : SCM U X Y E₀ E₁ E₂ E₃)
local notation "Ω" => E₀ × E₁ × E₂ × E₃

noncomputable def exogenousLaw : Measure Ω :=
  M.noiseU.toMeasure.prod
    (M.noiseX.toMeasure.prod (M.noiseA.toMeasure.prod M.noiseY.toMeasure))

instance : IsProbabilityMeasure M.exogenousLaw := by
  unfold exogenousLaw
  infer_instance

theorem exogenousLaw_rectangle
    (s₀ : Set E₀) (s₁ : Set E₁) (s₂ : Set E₂) (s₃ : Set E₃) :
    M.exogenousLaw (s₀ ×ˢ (s₁ ×ˢ (s₂ ×ˢ s₃))) =
      M.noiseU.toMeasure s₀ *
        (M.noiseX.toMeasure s₁ * (M.noiseA.toMeasure s₂ * M.noiseY.toMeasure s₃)) := by
  simp only [exogenousLaw, Measure.prod_prod]

def latent (ω : Ω) : U := M.fU ω.1
def covariate (ω : Ω) : X := M.fX (M.latent ω, ω.2.1)
def treatment (ω : Ω) : Bool := M.fA (M.covariate ω, M.latent ω, ω.2.2.1)
def potentialOutcome (a : Bool) (ω : Ω) : Y :=
  M.fY (M.covariate ω, a, M.latent ω, ω.2.2.2)
def outcome (ω : Ω) : Y := M.potentialOutcome (M.treatment ω) ω

def intervene (a : Bool) : SCM U X Y E₀ E₁ E₂ E₃ :=
  { M with fA := fun _ => a, measurable_fA := measurable_const }

theorem intervene_outcome (a : Bool) (ω : Ω) :
    (M.intervene a).outcome ω = M.potentialOutcome a ω := rfl

theorem intervene_covariate (a : Bool) (ω : Ω) :
    (M.intervene a).covariate ω = M.covariate ω := rfl

def observedMap (ω : Ω) : X × Bool × Y := (M.covariate ω, M.treatment ω, M.outcome ω)
def interventionalMap (a : Bool) (ω : Ω) : X × Bool × Y :=
  (M.covariate ω, a, M.potentialOutcome a ω)

theorem measurable_latent : Measurable M.latent :=
  M.measurable_fU.comp measurable_fst
theorem measurable_covariate : Measurable M.covariate :=
  M.measurable_fX.comp (M.measurable_latent.prodMk (measurable_fst.comp measurable_snd))
theorem measurable_treatment : Measurable M.treatment := by
  exact M.measurable_fA.comp
    (M.measurable_covariate.prodMk (M.measurable_latent.prodMk (by fun_prop)))
theorem measurable_potentialOutcome (a : Bool) : Measurable (M.potentialOutcome a) := by
  exact M.measurable_fY.comp
    (M.measurable_covariate.prodMk
      (measurable_const.prodMk (M.measurable_latent.prodMk (by fun_prop))))

theorem measurable_outcome : Measurable M.outcome := by
  exact M.measurable_fY.comp
    (M.measurable_covariate.prodMk
      (M.measurable_treatment.prodMk (M.measurable_latent.prodMk (by fun_prop))))

theorem measurable_observedMap : Measurable M.observedMap :=
  M.measurable_covariate.prodMk (M.measurable_treatment.prodMk M.measurable_outcome)

theorem measurable_interventionalMap (a : Bool) : Measurable (M.interventionalMap a) :=
  M.measurable_covariate.prodMk (measurable_const.prodMk (M.measurable_potentialOutcome a))

noncomputable def observedLaw : Measure (X × Bool × Y) := M.exogenousLaw.map M.observedMap
noncomputable def interventionalLaw (a : Bool) : Measure (X × Bool × Y) :=
  M.exogenousLaw.map (M.interventionalMap a)

noncomputable def propensityKernel : Kernel X Bool :=
  condDistrib M.treatment M.covariate M.exogenousLaw
noncomputable def propensity (a : Bool) (x : X) : ℝ :=
  (M.propensityKernel x {a}).toReal

def Positivity : Prop :=
  ∃ c : ℝ, 0 < c ∧ c < 1 / 2 ∧ ∀ a x, c ≤ M.propensity a x ∧ M.propensity a x ≤ 1 - c

/-- Structural version of the outcome kernel in Appendix B, Eq. (76). -/
noncomputable def structuralOutcomeLaw (x : X) (a : Bool) (u : U) : Measure Y :=
  M.noiseY.toMeasure.map (fun noise => M.fY (x, a, u, noise))

variable [StandardBorelSpace Y] [Nonempty Y]

noncomputable def observationalKernel : Kernel (Bool × X) Y :=
  condDistrib M.outcome (fun ω => (M.treatment ω, M.covariate ω)) M.exogenousLaw
noncomputable def interventionalKernel (a : Bool) : Kernel X Y :=
  condDistrib (M.potentialOutcome a) M.covariate M.exogenousLaw
noncomputable def P (a : Bool) (x : X) : Measure Y := M.observationalKernel (a, x)
noncomputable def Q (a : Bool) (x : X) : Measure Y := M.interventionalKernel a x

def MutualAC : Prop := ∀ a x, M.P a x ≪ M.Q a x ∧ M.Q a x ≪ M.P a x

noncomputable def conditionalTarget (φ : Y → ℝ) (a : Bool) (x : X)
    (_hφ : Integrable φ (M.Q a x)) : ℝ := ∫ y, φ y ∂(M.Q a x)

noncomputable def marginalPotentialLaw (a : Bool) : Measure Y :=
  M.exogenousLaw.map (M.potentialOutcome a)

end SCM

noncomputable def conditionalAverageTreatmentEffect
    (M : SCM U X ℝ E₀ E₁ E₂ E₃) (x : X)
    (h₁ : Integrable id (M.Q true x)) (h₀ : Integrable id (M.Q false x)) : ℝ :=
  M.conditionalTarget id true x h₁ - M.conditionalTarget id false x h₀

noncomputable def averageTreatmentEffect
    (M : SCM U X ℝ E₀ E₁ E₂ E₃)
    (_h₁ : Integrable id (M.marginalPotentialLaw true))
    (_h₀ : Integrable id (M.marginalPotentialLaw false)) : ℝ :=
  (∫ y, y ∂(M.marginalPotentialLaw true)) - ∫ y, y ∂(M.marginalPotentialLaw false)

def compatibleModels {Model Obs : Type*} (obs : Model → Obs)
    (admissible : Set Model) (p : Obs) : Set Model :=
  {m ∈ admissible | obs m = p}

def identifiedSet {Model Obs Target : Type*} (obs : Model → Obs)
    (target : Model → Target) (admissible : Set Model) (p : Obs) : Set Target :=
  target '' compatibleModels obs admissible p

def PointIdentified {Target : Type*} (values : Set Target) : Prop :=
  ∃ v, values = {v}

def PartiallyIdentified {Target : Type*} (values : Set Target) : Prop :=
  values.Nonempty ∧ ¬ PointIdentified values

def ValidInterval (values : Set ℝ) (lo hi : ℝ) : Prop :=
  values ⊆ Set.Icc lo hi

def SharpInterval (values : Set ℝ) (lo hi : ℝ) : Prop :=
  values = Set.Icc lo hi

def SharpEndpoints (values : Set ℝ) (lo hi : ℝ) : Prop :=
  Set.Nonempty values ∧ BddBelow values ∧ BddAbove values ∧ lo = sInf values ∧ hi = sSup values

end CausalV3

end

/-! ## Divergences and propensity radius
Source: main/2.tex:17–45, 75–81; main/3.tex:4–46; appendix/proof.tex:46–84.

The radius theorem uses the structural mixture as an explicit hypothesis and requires a finite divergence integral.
-/
section

open MeasureTheory
open scoped ENNReal NNReal

namespace DivergenceV3
noncomputable section

variable {Y : Type*} [MeasurableSpace Y]

abbrev AC (P Q : Measure Y) : Prop := P ≪ Q

def MutualAC (P Q : Measure Y) : Prop := AC P Q ∧ AC Q P

def density (P Q : Measure Y) (y : Y) : ℝ := (P.rnDeriv Q y).toReal

theorem density_representation (P Q : Measure Y) [IsProbabilityMeasure P]
    [IsProbabilityMeasure Q] (h : AC P Q) : Q.withDensity (P.rnDeriv Q) = P :=
  Measure.withDensity_rnDeriv_eq P Q h

theorem density_ae_finite (P Q : Measure Y) [IsProbabilityMeasure P] :
    ∀ᵐ y ∂Q, P.rnDeriv Q y < ∞ :=
  Measure.rnDeriv_lt_top P Q

theorem density_ae_pos (P Q : Measure Y) [IsProbabilityMeasure P]
    [IsProbabilityMeasure Q] (h : MutualAC P Q) : ∀ᵐ y ∂Q, 0 < density P Q y := by
  filter_upwards [Measure.rnDeriv_pos' h.2, Measure.rnDeriv_ne_top P Q] with y hp ht
  exact ENNReal.toReal_pos hp.ne' ht

def IsGenerator (f : ℝ → ℝ) : Prop := ConvexOn ℝ (Set.Ici 0) f ∧ f 1 = 0

def CanIntegrate (P Q : Measure Y) (f : ℝ → ℝ) : Prop :=
  AC P Q ∧ Integrable (fun y => f (density P Q y)) Q

def fDivergence (P Q : Measure Y) (f : ℝ → ℝ) (_h : CanIntegrate P Q f) : ℝ :=
  ∫ y, f (density P Q y) ∂Q

def kl (t : ℝ) : ℝ := t * Real.log t

def hellinger (t : ℝ) : ℝ := (Real.sqrt t - 1)^2 / 2

def chiSquared (t : ℝ) : ℝ := (t - 1)^2 / 2

def tv (t : ℝ) : ℝ := |t - 1| / 2

def js (t : ℝ) : ℝ := (t * Real.log t - (t + 1) * Real.log ((t + 1) / 2)) / 2

abbrev klD (P Q : Measure Y) (h : CanIntegrate P Q kl) := fDivergence P Q kl h
abbrev hellingerD (P Q : Measure Y) (h : CanIntegrate P Q hellinger) :=
  fDivergence P Q hellinger h
abbrev chiSquaredD (P Q : Measure Y) (h : CanIntegrate P Q chiSquared) :=
  fDivergence P Q chiSquared h
abbrev tvD (P Q : Measure Y) (h : CanIntegrate P Q tv) := fDivergence P Q tv h
abbrev jsD (P Q : Measure Y) (h : CanIntegrate P Q js) := fDivergence P Q js h

theorem kl_isGenerator : IsGenerator kl :=
  ⟨Real.convexOn_mul_log, by simp [kl]⟩

theorem normalizations :
    kl 1 = 0 ∧ hellinger 1 = 0 ∧ chiSquared 1 = 0 ∧ tv 1 = 0 ∧ js 1 = 0 := by
  norm_num [kl, hellinger, chiSquared, tv, js]

theorem zero_values : kl 0 = 0 ∧ hellinger 0 = 1/2 ∧ chiSquared 0 = 1/2 ∧
    tv 0 = 1/2 ∧ js 0 = Real.log 2 / 2 := by
  norm_num [kl, hellinger, chiSquared, tv, js]
  rw [show (1 / 2 : ℝ) = (2 : ℝ)⁻¹ by norm_num, Real.log_inv, neg_neg]

def radius (f : ℝ → ℝ) (e : ℝ) : ℝ := e * f (1 / e) + (1 - e) * f 0

theorem radius_one {f : ℝ → ℝ} (hf : IsGenerator f) : radius f 1 = 0 := by
  simp [radius, hf.2]

def mixture (e : ℝ≥0) (P R : Measure Y) : Measure Y :=
  (e : ℝ≥0∞) • P + ((1 - e : ℝ≥0) : ℝ≥0∞) • R

def StructuralMixture (e : ℝ≥0) (P Q : Measure Y) : Prop :=
  e ≤ 1 ∧ ∃ R : Measure Y, IsProbabilityMeasure R ∧ Q = mixture e P R

theorem mixture_domination (e : ℝ≥0) (P R : Measure Y) :
    (e : ℝ≥0∞) • P ≤ mixture e P R := by
  apply Measure.le_iff'.2
  intro B
  rw [mixture, add_apply]
  exact le_add_right le_rfl

theorem structural_domination {e : ℝ≥0} {P Q : Measure Y}
    (h : StructuralMixture e P Q) : (e : ℝ≥0∞) • P ≤ Q := by
  obtain ⟨_, R, _, rfl⟩ := h
  exact mixture_domination e P R

theorem structural_event_domination {e : ℝ≥0} {P Q : Measure Y}
    (h : StructuralMixture e P Q) (B : Set Y) : (e : ℝ≥0∞) * P B ≤ Q B := by
  simpa only [smul_apply, smul_eq_mul] using
    Measure.le_iff'.mp (structural_domination h) B

theorem structural_ac {e : ℝ≥0} {P Q : Measure Y}
    (he : e ≠ 0) (h : StructuralMixture e P Q) : AC P Q :=
  (Measure.absolutelyContinuous_smul (by exact_mod_cast he)).trans
    (Measure.absolutelyContinuous_of_le (structural_domination h))

theorem structural_density_le {e : ℝ≥0} {P Q : Measure Y} [IsProbabilityMeasure P]
    [IsProbabilityMeasure Q] (he : 0 < e) (h : StructuralMixture e P Q) :
    ∀ᵐ y ∂Q, density P Q y ≤ 1 / (e : ℝ) := by
  filter_upwards [Measure.rnDeriv_le_one_of_le (structural_domination h),
    Measure.rnDeriv_smul_left_of_ne_top P Q (r := (e : ℝ≥0∞)) ENNReal.coe_ne_top]
    with y hle hsmul
  have hmul : (e : ℝ) * density P Q y ≤ 1 := by
    have hb : (e : ℝ≥0∞) * P.rnDeriv Q y ≤ 1 := by
      simpa only [hsmul, Pi.smul_apply, Pi.one_apply, smul_eq_mul] using hle
    simpa [density, ENNReal.toReal_mul] using ENNReal.toReal_mono ENNReal.one_ne_top hb
  exact (le_div_iff₀ (show 0 < (e : ℝ) by exact_mod_cast he)).2 (by simpa [mul_comm] using hmul)

theorem density_mean_one (P Q : Measure Y) [IsProbabilityMeasure P]
    [IsProbabilityMeasure Q] (h : AC P Q) : ∫ y, density P Q y ∂Q = 1 := by
  simpa [density, measureReal_def] using Measure.integral_toReal_rnDeriv h

theorem radius_bound {e : ℝ≥0} {P Q : Measure Y} [IsProbabilityMeasure P]
    [IsProbabilityMeasure Q] (f : ℝ → ℝ) (hf : IsGenerator f)
    (he : 0 < e) (hm : StructuralMixture e P Q) (h : CanIntegrate P Q f) :
    fDivergence P Q f h ≤ radius f (e : ℝ) := by
  have heR : 0 < (e : ℝ) := by exact_mod_cast he
  let c : ℝ := (e : ℝ) * (f (1 / (e : ℝ)) - f 0)
  have h_density_i : Integrable (density P Q) Q := Measure.integrable_toReal_rnDeriv
  have h_affine_i : Integrable (fun y => density P Q y * c + f 0) Q :=
    (h_density_i.mul_const c).add (integrable_const _)
  have h_chord : ∀ᵐ y ∂Q, f (density P Q y) ≤ density P Q y * c + f 0 := by
    filter_upwards [structural_density_le he hm] with y hr
    let r := density P Q y
    have hr0 : 0 ≤ r := ENNReal.toReal_nonneg
    have hA : 0 ≤ (e : ℝ) * r := mul_nonneg heR.le hr0
    have hB : 0 ≤ 1 - (e : ℝ) * r := by
      have hmR : r * (e : ℝ) ≤ 1 := (le_div_iff₀ heR).1 hr
      linarith [mul_comm r (e : ℝ)]
    have hx : ((e : ℝ) * r) * (1 / (e : ℝ)) + (1 - (e : ℝ) * r) * 0 = r := by
      field_simp; ring
    have hh := hf.1.2 (show 1 / (e : ℝ) ∈ Set.Ici 0 by exact one_div_nonneg.mpr heR.le)
      (show (0 : ℝ) ∈ Set.Ici 0 by exact Set.mem_Ici.mpr le_rfl) hA hB
      (show (e : ℝ) * r + (1 - (e : ℝ) * r) = 1 by ring)
    rw [smul_eq_mul, smul_eq_mul, smul_eq_mul, smul_eq_mul, hx] at hh
    change f r ≤ r * c + f 0
    calc
      f r ≤ (e : ℝ) * r * f (1 / (e : ℝ)) + (1 - (e : ℝ) * r) * f 0 := hh
      _ = r * c + f 0 := by dsimp [c]; ring
  calc
    fDivergence P Q f h ≤ ∫ y, density P Q y * c + f 0 ∂Q :=
      integral_mono_ae h.2 h_affine_i h_chord
    _ = radius f (e : ℝ) := by
      rw [integral_add (h_density_i.mul_const c) (integrable_const _), integral_mul_const,
        density_mean_one P Q h.1]
      simp [radius, c]
      ring

end
end DivergenceV3

end

/-! ## Policies, kernels, IPM and MMD
Source: main/2.tex:17–22, 51–65; main/3.tex:49–72; appendix/proof.tex:37–42, 60–77, 195–219.

The kernel data-processing claim is recorded as a proposition. Policy joints encode the distinction between the outcome laws and their common policy and covariate marginal.
-/
section

open MeasureTheory ProbabilityTheory
open scoped ENNReal

namespace PolicyMetricsV3

variable {X A Y H : Type*}
  [MeasurableSpace X] [MeasurableSpace A] [MeasurableSpace Y]

noncomputable def policyJoint (pX : Measure X) [IsProbabilityMeasure pX]
    (pi : Kernel X A) [IsMarkovKernel pi]
    (outcome : Kernel (X × A) Y) [IsMarkovKernel outcome] : Measure ((X × A) × Y) :=
  (pX.compProd pi).compProd outcome

noncomputable def policyJoints (pX : Measure X) [IsProbabilityMeasure pX]
    (pi : Kernel X A) [IsMarkovKernel pi]
    (observed interventional : Kernel (X × A) Y)
    [IsMarkovKernel observed] [IsMarkovKernel interventional] :
    Measure ((X × A) × Y) × Measure ((X × A) × Y) :=
  (policyJoint pX pi observed, policyJoint pX pi interventional)

noncomputable def pushforward (p : Measure X) (T : X → Y) (_hT : Measurable T) :
    Measure Y :=
  p.map T

noncomputable def kernelPush (p : Measure X) [IsProbabilityMeasure p]
    (k : Kernel X Y) [IsMarkovKernel k] : Measure Y :=
  (p.compProd k).map Prod.snd

/-- The policy-weighted conditional integral in Corollary T1.2, when finite. -/
noncomputable def policyWeightedDivergence [Fintype A]
    (pX : Measure X) (weight cellDivergence : A → X → ℝ)
    (_integrable : Integrable (fun x => ∑ a, weight a x * cellDivergence a x) pX) : ℝ :=
  ∫ x, (∑ a, weight a x * cellDivergence a x) ∂pX

def BoundedTests (C : ℝ) : Set (Y → ℝ) :=
  {g | Measurable g ∧ ∃ c : ℝ, 0 ≤ c ∧ c < C ∧ ∀ y, |g y| ≤ c}

noncomputable def ipm (P Q : Measure Y) [IsProbabilityMeasure P] [IsProbabilityMeasure Q]
    (F : Set (Y → ℝ)) (_hF : ∀ g ∈ F, Measurable g ∧ Integrable g P ∧ Integrable g Q) :
    ℝ≥0∞ :=
  ⨆ g : F, ENNReal.ofReal |(∫ y, g.val y ∂P) - ∫ y, g.val y ∂Q|

section RKHS

variable [NormedAddCommGroup H] [InnerProductSpace ℝ H] [RKHS ℝ H Y ℝ]

noncomputable def scalarKernel (H : Type*) [NormedAddCommGroup H] [InnerProductSpace ℝ H]
    [RKHS ℝ H Y ℝ] [CompleteSpace H] (y z : Y) : ℝ :=
  (RKHS.kernel H y z) 1

def DiagonalBound (k : Y → Y → ℝ) (K : ℝ) : Prop :=
  ∀ y, k y y ≤ K

noncomputable def mmd [CompleteSpace H]
    (P Q : Measure Y) [IsProbabilityMeasure P] [IsProbabilityMeasure Q]
    (_hBall : ∀ h : H, ‖h‖ ≤ 1 → Integrable (fun y : Y => RKHS.eval H y h) P ∧
        Integrable (fun y : Y => RKHS.eval H y h) Q) : ℝ≥0∞ :=
  ⨆ h : {h : H // ‖h‖ ≤ 1},
    ENNReal.ofReal |(∫ y, RKHS.eval H y h.val ∂P) - ∫ y, RKHS.eval H y h.val ∂Q|

end RKHS

def IsGenerator (f : ℝ → ℝ) : Prop :=
  Measurable f ∧ ConvexOn ℝ (Set.Ici 0) f ∧ f 1 = 0

noncomputable def fdiv (f : ℝ → ℝ) (P Q : Measure Y) : EReal :=
  ((∫⁻ y, ENNReal.ofReal (f (P.rnDeriv Q y).toReal) ∂Q) : EReal) -
    ((∫⁻ y, ENNReal.ofReal (-f (P.rnDeriv Q y).toReal) ∂Q) : EReal)

def DataProcessingStatement (f : ℝ → ℝ) (P Q : Measure X)
    [IsProbabilityMeasure P] [IsProbabilityMeasure Q]
    (k : Kernel X Y) [IsMarkovKernel k] : Prop :=
  IsGenerator f → P ≪ Q →
    fdiv f (kernelPush P k) (kernelPush Q k) ≤ fdiv f P Q

end PolicyMetricsV3

end

/-! ## Exponential families
Source: main/3.tex:78–159.

The family record represents the density formula and parameter domains. The individual formula-to-family equalities and normalization of each law are outside the checked density-ratio algebra.
-/
section

namespace ExponentialV3

open scoped BigOperators
open MeasureTheory

noncomputable section

structure Family (Y Param Stat : Type*) [MeasurableSpace Y] where
  dominating : Measure Y
  carrier : Y → ℝ
  statistic : Y → Stat
  pairing : Param → Stat → ℝ
  logPartition : Param → ℝ

namespace Family

variable {Y Param Stat : Type*} [MeasurableSpace Y] (F : Family Y Param Stat)

def density (θ : Param) (y : Y) : ℝ :=
  Real.exp (F.pairing θ (F.statistic y) - F.logPartition θ) * F.carrier y

def base : Measure Y := F.dominating.withDensity (fun y => ENNReal.ofReal (F.carrier y))

def partition (θ : Param) : ℝ :=
  ∫ y, Real.exp (F.pairing θ (F.statistic y)) ∂F.base

def law (θ : Param) : Measure Y :=
  F.dominating.withDensity (fun y => ENNReal.ofReal (F.density θ y))

def densityRatio (p q : Param) (y : Y) : ℝ :=
  Real.exp (F.pairing p (F.statistic y) - F.pairing q (F.statistic y) -
    (F.logPartition p - F.logPartition q))

def divergenceFormula (f : ℝ → ℝ) (p q : Param) : ℝ :=
  ∫ y, f (F.densityRatio p q y) ∂(F.law q)

theorem density_div (p q : Param) (y : Y) (hh : 0 < F.carrier y) :
    F.density p y / F.density q y = F.densityRatio p q y := by
  unfold density densityRatio
  rw [mul_div_mul_right _ _ (ne_of_gt hh), ← Real.exp_sub]
  congr 1
  ring

end Family

abbrev Probability := {p : ℝ // 0 < p ∧ p < 1}
abbrev Rate := {r : ℝ // 0 < r}

def binaryValue (y : Bool) : ℝ := if y then 1 else 0

def bernoulliNatural (p : Probability) : ℝ := Real.log (p.val / (1 - p.val))

def bernoulliFamily : Family Bool Probability ℝ where
  dominating := Measure.count
  carrier := fun _ => 1
  statistic := binaryValue
  pairing := fun p t => bernoulliNatural p * t
  logPartition := fun p => Real.log (1 + Real.exp (bernoulliNatural p))

def bernoulliRatio (p q : Probability) (y : Bool) : ℝ :=
  Real.exp (binaryValue y * Real.log (p.val * (1 - q.val) / (q.val * (1 - p.val))) +
    Real.log ((1 - p.val) / (1 - q.val)))

abbrev Vector (d : ℕ) := Fin d → ℝ
abbrev Square (d : ℕ) := Matrix (Fin d) (Fin d) ℝ

structure GaussianParam (d : ℕ) where
  mean : Vector d
  covariance : Square d
  positiveDefinite : covariance.PosDef

def quadratic {d : ℕ} (M : Square d) (v : Vector d) : ℝ :=
  ∑ i, ∑ j, v i * M i j * v j

def gaussianStatistic {d : ℕ} (y : Vector d) : Vector d × Square d :=
  (y, fun i j => y i * y j)

def gaussianNatural {d : ℕ} (p : GaussianParam d) : Vector d × Square d :=
  (Matrix.mulVec p.covariance⁻¹ p.mean, fun i j => -(p.covariance⁻¹ i j) / 2)

def gaussianFamily (d : ℕ) : Family (Vector d) (GaussianParam d) (Vector d × Square d) where
  dominating := volume
  carrier := fun _ => 1
  statistic := gaussianStatistic
  pairing := fun p t =>
    (∑ i, (gaussianNatural p).1 i * t.1 i) +
      (∑ i, ∑ j, (gaussianNatural p).2 i j * t.2 i j)
  logPartition := fun p =>
    ((d : ℝ) * Real.log (2 * Real.pi) + Real.log p.covariance.det +
      quadratic p.covariance⁻¹ p.mean) / 2

def gaussianRatio {d : ℕ} (p q : GaussianParam d) (y : Vector d) : ℝ :=
  Real.sqrt q.covariance.det / Real.sqrt p.covariance.det *
    Real.exp (-(quadratic p.covariance⁻¹ (y - p.mean)) / 2 +
      quadratic q.covariance⁻¹ (y - q.mean) / 2)

def poissonNatural (r : Rate) : ℝ := Real.log r.val

def poissonFamily : Family ℕ Rate ℝ where
  dominating := Measure.count
  carrier := fun y => 1 / (y.factorial : ℝ)
  statistic := fun y => y
  pairing := fun r t => poissonNatural r * t
  logPartition := fun r => r.val

def poissonRatio (p q : Rate) (y : ℕ) : ℝ :=
  Real.exp ((y : ℝ) * Real.log (p.val / q.val) - (p.val - q.val))

def exponentialNatural (r : Rate) : ℝ := -r.val

def exponentialFamily : Family ℝ Rate ℝ where
  dominating := volume.restrict (Set.Ici 0)
  carrier := fun _ => 1
  statistic := id
  pairing := fun r t => exponentialNatural r * t
  logPartition := fun r => -Real.log r.val

def exponentialRatio (p q : Rate) (y : Set.Ici (0 : ℝ)) : ℝ :=
  (p.val / q.val) * Real.exp (-(p.val - q.val) * y.val)

end
end ExponentialV3

end

/-! ## Ambiguity set and causal bounds
Source: main/4.tex:2–43.

The published ambiguity set keeps the one-way support condition of Eq. (28). The proposed version adds reverse absolute continuity. A finite-real divergence and well-defined expectations are represented with integrability guards.
-/
section

open MeasureTheory
open scoped MeasureTheory

namespace BoundsV3

variable {Y : Type*} [MeasurableSpace Y]

noncomputable def density (P Q : Measure Y) (y : Y) : ℝ :=
  (Q.rnDeriv P y).toReal

noncomputable def expect (Q : Measure Y) (φ : Y → ℝ) : ℝ :=
  ∫ y, φ y ∂Q

noncomputable def divergence (f : ℝ → ℝ) (P Q : Measure Y) : ℝ :=
  expect Q (fun y => f (density Q P y))

-- Official arXiv v3, main/4.tex:6–17, Eq. (28).
def publishedAmbiguity (ambient : Set (Measure Y)) (P : Measure Y)
    (f : ℝ → ℝ) (η : ℝ) : Set (Measure Y) :=
  {Q | Q ∈ ambient ∧ IsProbabilityMeasure Q ∧ P ≪ Q ∧
    Integrable (fun y => f (density Q P y)) Q ∧ divergence f P Q ≤ η}

-- Add the reverse absolute continuity used by the density-ratio primal.
def correctedAmbiguity (ambient : Set (Measure Y)) (P : Measure Y)
    (f : ℝ → ℝ) (η : ℝ) : Set (Measure Y) :=
  {Q ∈ publishedAmbiguity ambient P f η | Q ≪ P}

/-- A sufficient condition proposed for finite endpoints in the corrected set. -/
def EssentiallyBoundedTarget (P : Measure Y) (φ : Y → ℝ) : Prop :=
  ∃ M : ℝ, 0 ≤ M ∧ ∀ᵐ y ∂P, |φ y| ≤ M

-- Official arXiv v3, main/4.tex:19–21, Eq. (29).
def outcomeValues (S : Set (Measure Y)) (φ : Y → ℝ) : Set EReal :=
  {z | ∃ Q ∈ S, Integrable φ Q ∧ z = (expect Q φ : EReal)}

noncomputable def lower (S : Set (Measure Y)) (φ : Y → ℝ) : EReal :=
  sInf (outcomeValues S φ)

noncomputable def upper (S : Set (Measure Y)) (φ : Y → ℝ) : EReal :=
  sSup (outcomeValues S φ)

-- Official arXiv v3, main/4.tex:36–43, Thm. 2 primal value.
noncomputable def perspective (f : ℝ → ℝ) (s : ℝ) : ℝ := s * f (1 / s)

def feasibleRatio (ambient : Set (Measure Y)) (P : Measure Y)
    (f : ℝ → ℝ) (η : ℝ) : Set (Y → ℝ) :=
  {s | Measurable s ∧ (∀ᵐ y ∂P, 0 < s y) ∧ Integrable s P ∧
    expect P s = 1 ∧ P.withDensity (fun y => ENNReal.ofReal (s y)) ∈ ambient ∧
    Integrable (fun y => perspective f (s y)) P ∧
    expect P (fun y => perspective f (s y)) ≤ η}

noncomputable def primal (ambient : Set (Measure Y)) (P : Measure Y)
    (f : ℝ → ℝ) (η : ℝ) (φ : Y → ℝ) : EReal :=
  sSup {z | ∃ s ∈ feasibleRatio ambient P f η,
    Integrable (fun y => s y * φ y) P ∧ z = (expect P (fun y => s y * φ y) : EReal)}

lemma outcomeValues_neg (S : Set (Measure Y)) (φ : Y → ℝ) :
    outcomeValues S (fun y => -φ y) =
      (fun z : EReal => -z) '' outcomeValues S φ := by
  ext z
  constructor
  · rintro ⟨Q, hQ, hI, hz⟩
    refine ⟨(expect Q φ : EReal), ⟨Q, hQ, ?_, rfl⟩, ?_⟩
    · simpa only [Pi.neg_def, neg_neg] using hI.neg
    · simpa only [expect, integral_neg, EReal.coe_neg] using hz.symm
  · rintro ⟨z', ⟨Q, hQ, hI, hz'⟩, hz⟩
    refine ⟨Q, hQ, hI.neg, ?_⟩
    change -z' = z at hz
    simpa only [expect, integral_neg, EReal.coe_neg, hz'] using hz.symm

-- Official arXiv v3, main/4.tex:23–33, lower via upper for the negated target.
theorem lower_eq_neg_upper_neg (S : Set (Measure Y)) (φ : Y → ℝ) :
    lower S φ = -upper S (fun y => -φ y) := by
  rw [lower, upper, outcomeValues_neg]
  apply le_antisymm
  · apply EReal.le_neg.mpr
    apply sSup_le
    rintro _ ⟨x, hx, rfl⟩
    exact EReal.neg_le_neg_iff.mpr (sInf_le hx)
  · apply le_sInf
    intro x hx
    apply EReal.neg_le.mpr
    exact le_sSup ⟨x, hx, rfl⟩

theorem mem_interval {S : Set (Measure Y)} {Q : Measure Y} {φ : Y → ℝ}
    (hQ : Q ∈ S) (hφ : Integrable φ Q) :
    lower S φ ≤ (expect Q φ : EReal) ∧ (expect Q φ : EReal) ≤ upper S φ := by
  have h : (expect Q φ : EReal) ∈ outcomeValues S φ := ⟨Q, hQ, hφ, rfl⟩
  exact ⟨sInf_le h, le_sSup h⟩

end BoundsV3

end

/-! ## Convex conjugate and duality
Source: main/4.tex:36–119; appendix/proof.tex:269–321, 325–457.

Strong duality, the integral interchange, the zero-multiplier boundary, and the five closed-form equalities are proposition-valued obligations.
-/
section

namespace ConvexDualV3

open MeasureTheory Set
open scoped ENNReal
noncomputable section

abbrev PosReal := {r : ℝ // 0 < r}

/-- Definition 1: the finite convex generator is normalized at 1. -/
def IsGenerator (f : ℝ → ℝ) : Prop :=
  ConvexOn ℝ (Ici 0) f ∧ f 1 = 0

/-- Proposition 2 permits a proper lower-semicontinuous extended-real generator. -/
def IsExtendedGenerator (f : ℝ → EReal) : Prop :=
  (∀ r : PosReal, f r.val ≠ ⊥) ∧ (∃ r : PosReal, f r.val < ⊤) ∧
  Convex ℝ {p : ℝ × ℝ | 0 < p.1 ∧ f p.1 ≤ (p.2 : EReal)} ∧
  LowerSemicontinuousOn f (Ioi 0)

def perspective (f : ℝ → ℝ) (s : ℝ) : ℝ := s * f (1 / s)

def extendedPerspective (f : ℝ → EReal) (s : PosReal) : EReal :=
  (s.val : EReal) * f (1 / s.val)

def fenchelConjugate (g : PosReal → EReal) (t : ℝ) : EReal :=
  ⨆ s : PosReal, ((s.val * t : ℝ) : EReal) - g s

def conjugate (f : ℝ → ℝ) (t : ℝ) : EReal :=
  fenchelConjugate (fun s => (perspective f s.val : EReal)) t

theorem le_conjugate_of_normalized (f : ℝ → ℝ) (hf : f 1 = 0) (t : ℝ) :
    (t : EReal) ≤ conjugate f t := by
  change (t : EReal) ≤ ⨆ s : PosReal, ((s.val * t : ℝ) : EReal) -
    (perspective f s.val : EReal)
  refine le_iSup_of_le ⟨1, zero_lt_one⟩ ?_
  simp [perspective, hf]

theorem conjugate_le_of_supportingSlope (f : ℝ → ℝ) (b t : ℝ)
    (hb : ∀ r : ℝ, 0 < r → b * (r - 1) ≤ f r) (ht : t ≤ -b) :
    conjugate f t ≤ ((-b : ℝ) : EReal) := by
  refine iSup_le (fun s => ?_)
  rw [← EReal.coe_sub]
  apply EReal.coe_le_coe
  have hs := s.property
  have hsub := mul_le_mul_of_nonneg_left (hb (1 / s.val) (one_div_pos.mpr hs)) hs.le
  have hmul := mul_le_mul_of_nonneg_left ht hs.le
  have hc : s.val * (b * (1 / s.val - 1)) = b - s.val * b := by
    field_simp
  rw [hc] at hsub
  unfold perspective
  linarith

variable {α : Type*} [MeasurableSpace α]

/-- Positive likelihood ratios on the domain of the three finite integrals. -/
def DensityDomain (μ : Measure α) (f φ s : α → ℝ) : Prop :=
  (∀ᵐ y ∂μ, 0 < s y) ∧ Integrable s μ ∧ Integrable f μ ∧
  Integrable (fun y => s y * φ y) μ

def Admissible (μ : Measure α) (f : ℝ → ℝ) (φ s : α → ℝ) : Prop :=
  DensityDomain μ (fun y => perspective f (s y)) φ s

def mass (μ : Measure α) (s : α → ℝ) : ℝ := ∫ y, s y ∂μ

def moment (μ : Measure α) (f : ℝ → ℝ) (s : α → ℝ) : ℝ :=
  ∫ y, perspective f (s y) ∂μ

def reward (μ : Measure α) (φ s : α → ℝ) : ℝ := ∫ y, s y * φ y ∂μ

def PrimalFeasible (μ : Measure α) (f : ℝ → ℝ)
    (φ : α → ℝ) (η : ℝ) (s : α → ℝ) : Prop :=
  Admissible μ f φ s ∧ mass μ s = 1 ∧ moment μ f s ≤ η

def primalValue (μ : Measure α) (f : ℝ → ℝ) (φ : α → ℝ) (η : ℝ) : EReal :=
  ⨆ s : {s : α → ℝ // PrimalFeasible μ f φ η s}, (reward μ φ s.val : EReal)

def HasSlaterPoint (μ : Measure α) (f : ℝ → ℝ) (φ : α → ℝ) (η : ℝ) : Prop :=
  ∃ s : α → ℝ, Admissible μ f φ s ∧ mass μ s = 1 ∧ moment μ f s < η

theorem hasSlaterPoint_const_one (μ : Measure α) [IsProbabilityMeasure μ]
    (f : ℝ → ℝ) (φ : α → ℝ) {η : ℝ}
    (hf : f 1 = 0) (hφ : Integrable φ μ) (hη : 0 < η) :
    HasSlaterPoint μ f φ η := by
  refine ⟨fun _ => 1, ?_, ?_, ?_⟩
  · exact ⟨Filter.Eventually.of_forall (fun _ => zero_lt_one),
      integrable_const 1, by simp [perspective, hf], by simpa using hφ⟩
  · simp [mass]
  · simpa [moment, perspective, hf] using hη

def lagrangian (μ : Measure α) (f : ℝ → ℝ) (φ s : α → ℝ) (η lam u : ℝ) : ℝ :=
  reward μ φ s + u * (1 - mass μ s) + lam * (η - moment μ f s)

def lagrangianEnvelope (μ : Measure α) (f : ℝ → ℝ)
    (φ : α → ℝ) (η lam u : ℝ) : EReal :=
  ⨆ s : {s : α → ℝ // Admissible μ f φ s}, (lagrangian μ f φ s.val η lam u : EReal)

def lagrangianDualValue (μ : Measure α) (f : ℝ → ℝ)
    (φ : α → ℝ) (η : ℝ) : EReal :=
  ⨅ lam : {r : ℝ // 0 ≤ r}, ⨅ u : ℝ, lagrangianEnvelope μ f φ η lam.val u

/-- Use for a signed extended-real integrand with finite negative part. -/
def extendedExpectation (μ : Measure α) (h : α → EReal) : EReal :=
  ((∫⁻ y, (h y).toENNReal ∂μ : ℝ≥0∞) : EReal) -
    ((∫⁻ y, (-h y).toENNReal ∂μ : ℝ≥0∞) : EReal)

def dualObjective (μ : Measure α) (f : ℝ → ℝ) (φ : α → ℝ)
    (η : ℝ) (lam : PosReal) (u : ℝ) : EReal :=
  ((u + lam.val * η : ℝ) : EReal) + (lam.val : EReal) *
    extendedExpectation μ (fun y => conjugate f ((φ y - u) / lam.val))

def dualValue (μ : Measure α) (f : ℝ → ℝ) (φ : α → ℝ) (η : ℝ) : EReal :=
  ⨅ lam : PosReal, ⨅ u : ℝ, dualObjective μ f φ η lam u

def HasLagrangeStrongDuality (μ : Measure α) (f : ℝ → ℝ)
    (φ : α → ℝ) (η : ℝ) : Prop :=
  primalValue μ f φ η = lagrangianDualValue μ f φ η

def HasConjugateInterchange (μ : Measure α) (f : ℝ → ℝ)
    (φ : α → ℝ) (η : ℝ) : Prop :=
  ∀ (lam : PosReal) (u : ℝ), lagrangianEnvelope μ f φ η lam.val u = dualObjective μ f φ η lam u

def HasZeroMultiplierClosure (μ : Measure α) (f : ℝ → ℝ)
    (φ : α → ℝ) (η : ℝ) : Prop :=
  dualValue μ f φ η ≤ ⨅ u : ℝ, lagrangianEnvelope μ f φ η 0 u

/-- Corollary P1, displayed right-hand sides; compare them with the supremum
definition to state the corresponding analytic claims. -/
inductive Divergence where
  | kl | hellinger | chiSquare | tv | js

def namedGenerator : Divergence → ℝ → ℝ
  | .kl => DivergenceV3.kl
  | .hellinger => DivergenceV3.hellinger
  | .chiSquare => DivergenceV3.chiSquared
  | .tv => DivergenceV3.tv
  | .js => DivergenceV3.js

def namedConjugateRhs : Divergence → ℝ → EReal
  | .kl, t => if t < 0 then ((-1 - Real.log (-t) : ℝ) : EReal) else ⊤
  | .hellinger, t => if t < 1 / 2 then ((t / (1 - 2 * t) : ℝ) : EReal) else ⊤
  | .chiSquare, t => if t ≤ 1 / 2 then ((1 - Real.sqrt (1 - 2 * t) : ℝ) : EReal) else ⊤
  | .tv, t => if t ≤ 1 / 2 then ((max (-1 / 2) t : ℝ) : EReal) else ⊤
  | .js, t =>
      if t < Real.log 2 / 2 then ((-Real.log (2 - Real.exp (2 * t)) / 2 : ℝ) : EReal)
      else ⊤

def HasConjugateFormula (d : Divergence) : Prop :=
  ∀ t : ℝ, conjugate (namedGenerator d) t = namedConjugateRhs d t

theorem weakDuality (μ : Measure α) (f : ℝ → ℝ)
    (φ : α → ℝ) (η : ℝ) : primalValue μ f φ η ≤ lagrangianDualValue μ f φ η := by
  refine le_iInf (fun lam => le_iInf (fun u => iSup_le (fun s => ?_)))
  have hgap : 0 ≤ lam.val * (η - moment μ f s.val) :=
    mul_nonneg lam.property (sub_nonneg.mpr s.property.2.2)
  have h : reward μ φ s.val ≤ lagrangian μ f φ s.val η lam.val u := by
    unfold lagrangian
    rw [s.property.2.1, sub_self, mul_zero, add_zero]
    exact le_add_of_nonneg_right hgap
  exact le_iSup_of_le ⟨s.val, s.property.1⟩ (EReal.coe_le_coe h)

theorem dualValue_eq_lagrangianDualValue (μ : Measure α) (f : ℝ → ℝ)
    (φ : α → ℝ) (η : ℝ)
    (hInterchange : HasConjugateInterchange μ f φ η)
    (hZero : HasZeroMultiplierClosure μ f φ η) :
    dualValue μ f φ η = lagrangianDualValue μ f φ η := by
  apply le_antisymm
  · refine le_iInf (fun lam => le_iInf (fun u => ?_))
    by_cases hp : 0 < lam.val
    · have he := hInterchange ⟨lam.val, hp⟩ u
      change lagrangianEnvelope μ f φ η lam.val u =
        dualObjective μ f φ η ⟨lam.val, hp⟩ u at he
      rw [he]
      exact (iInf_le (fun p : PosReal => ⨅ v : ℝ, dualObjective μ f φ η p v)
        ⟨lam.val, hp⟩).trans (iInf_le (dualObjective μ f φ η ⟨lam.val, hp⟩) u)
    · have hz : lam.val = 0 := le_antisymm (le_of_not_gt hp) lam.property
      rw [hz]
      exact hZero.trans (iInf_le (lagrangianEnvelope μ f φ η 0) u)
  · refine le_iInf (fun lam => le_iInf (fun u => ?_))
    rw [← hInterchange lam u]
    exact (iInf_le
      (fun p : {r : ℝ // 0 ≤ r} => ⨅ v : ℝ, lagrangianEnvelope μ f φ η p.val v)
      ⟨lam.val, le_of_lt lam.property⟩).trans
        (iInf_le (lagrangianEnvelope μ f φ η lam.val) u)

theorem primalValue_eq_dualValue_of_obligations (μ : Measure α) (f : ℝ → ℝ)
    (φ : α → ℝ) (η : ℝ)
    (hLagrange : HasLagrangeStrongDuality μ f φ η)
    (hInterchange : HasConjugateInterchange μ f φ η)
    (hZero : HasZeroMultiplierClosure μ f φ η) :
    primalValue μ f φ η = dualValue μ f φ η :=
  hLagrange.trans (dualValue_eq_lagrangianDualValue μ f φ η hInterchange hZero).symm

end
end ConvexDualV3

end

/-! ## Losses, dual risk, and orthogonality
Source: main/5.tex:3–55, 67–74; appendix/proof.tex:486–539.

The derivative results use a finite-real conjugate and explicit integration hypotheses. The endpoint derivative holds with the other fitted components fixed.
-/
section

open MeasureTheory Filter
open scoped BigOperators Topology

namespace RiskV3
noncomputable section
set_option maxHeartbeats 1200000

variable {A X Y I : Type*}
abbrev Nuisance (A X : Type*) := A → X → ℝ

structure Obs (A X Y : Type*) where
  a : A
  x : X
  y : Y

def scale (h : Nuisance A X) (a : A) (x : X) : ℝ := Real.exp (h a x)
theorem scale_pos (h : Nuisance A X) (a : A) (x : X) : 0 < scale h a x :=
  Real.exp_pos _

def outcomeLoss (gStar : ℝ → ℝ) (φ : Y → ℝ) (h u : Nuisance A X) (v : Obs A X Y) : ℝ :=
  scale h v.a v.x * gStar ((φ v.y - u v.a v.x) / scale h v.a v.x) + u v.a v.x

def dualLoss (B gStar : ℝ → ℝ) (φ : Y → ℝ)
    (h u e : Nuisance A X) (v : Obs A X Y) : ℝ :=
  outcomeLoss gStar φ h u v + scale h v.a v.x * B (e v.a v.x)

def conditionalRisk [MeasurableSpace Y] (P : A → X → Measure Y)
    (loss : Obs A X Y → ℝ) (a : A) (x : X) : ℝ :=
  ∫ y, loss ⟨a, x, y⟩ ∂P a x

def populationRisk [MeasurableSpace (Obs A X Y)] (P : Measure (Obs A X Y))
    (loss : Obs A X Y → ℝ) : ℝ :=
  ∫ v, loss v ∂P

def empiricalRisk (data : I → Obs A X Y) (fold : Finset I)
    (loss : Obs A X Y → ℝ) : ℝ :=
  ((fold.card : ℝ)⁻¹) * ∑ i ∈ fold, loss (data i)

def biasCorrection [Fintype A] [DecidableEq A] (B' : ℝ → ℝ)
    (h e : Nuisance A X) (obs : A) (x : X) : ℝ :=
  ∑ a, e a x * scale h a x * B' (e a x) * ((if obs = a then 1 else 0) - e a x)

def debiasedLoss [Fintype A] [DecidableEq A] (B B' gStar : ℝ → ℝ)
    (φ : Y → ℝ) (h u e : Nuisance A X) (v : Obs A X Y) : ℝ :=
  dualLoss B gStar φ h u e v + biasCorrection B' h e v.a v.x

def overlap (c : ℝ) (e : Nuisance A X) : Prop :=
  0 < c ∧ c < 1 / 2 ∧ ∀ a x, e a x ∈ Set.Icc c (1 - c)

def perturb (e d : Nuisance A X) (t : ℝ) : Nuisance A X :=
  fun a x ↦ e a x + t * d a x

def radiusPart (B B' : ℝ → ℝ) (p q : ℝ) : ℝ :=
  p * B q + q * B' q * (p - q)

theorem radiusPart_remainder (B B' : ℝ → ℝ) (p q : ℝ) :
    radiusPart B B' p q - radiusPart B B' p p =
      p * (B q - B p - B' q * (q - p)) - (q - p)^2 * B' q := by
  unfold radiusPart
  ring

theorem radiusPart_orthogonal (B B' : ℝ → ℝ) (p d b₂ : ℝ)
    (hB : HasDerivAt B (B' p) p) (hB' : HasDerivAt B' b₂ p) :
    HasDerivAt (fun t ↦ radiusPart B B' p (p + t * d)) 0 0 := by
  have hq : HasDerivAt (fun t : ℝ ↦ p + t * d) d 0 := by
    simpa using ((hasDerivAt_id (0 : ℝ)).mul_const d).const_add p
  have hB₀ : HasDerivAt B (B' p) (p + 0 * d) := by simpa using hB
  have hB'₀ : HasDerivAt B' b₂ (p + 0 * d) := by simpa using hB'
  have hb : HasDerivAt (fun t : ℝ ↦ B (p + t * d)) (B' p * d) 0 :=
    hB₀.comp (0 : ℝ) hq
  have hb' : HasDerivAt (fun t : ℝ ↦ B' (p + t * d)) (b₂ * d) 0 :=
    hB'₀.comp (0 : ℝ) hq
  have hdiff := (hasDerivAt_const (0 : ℝ) p).sub hq
  have hx := (hb.const_mul p).add ((hq.mul hb').mul hdiff)
  convert hx using 1
  · rfl
  · simp only [Pi.sub_apply, Pi.mul_apply, zero_mul, add_zero, sub_self, zero_sub, mul_zero, zero_add]
    ring

theorem avg_biasCorrection [Fintype A] [DecidableEq A] (p q w : A → ℝ)
    (hp : (∑ a, p a) = 1) :
    (∑ obs, p obs * (∑ a, w a * ((if obs = a then 1 else 0) - q a))) =
      ∑ a, w a * (p a - q a) := by
  simp_rw [Finset.mul_sum]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl ?_
  intro a _
  simp_rw [mul_left_comm (p _), ← Finset.mul_sum, mul_sub, Finset.sum_sub_distrib,
    ← Finset.sum_mul, hp, one_mul, mul_ite, mul_one, mul_zero]
  simp [mul_sub]

def reducedRisk [Fintype A] (B B' : ℝ → ℝ) (base : Nuisance A X)
    (h p q : Nuisance A X) (x : X) : ℝ :=
  ∑ a, (p a x * base a x + scale h a x * radiusPart B B' (p a x) (q a x))

theorem reducedRisk_eq_armAverage [Fintype A] [DecidableEq A] (B B' : ℝ → ℝ)
    (base h p q : Nuisance A X) (x : X) (hp : (∑ a, p a x) = 1) :
    (∑ a, p a x * (base a x + scale h a x * B (q a x) +
      biasCorrection B' h q a x)) = reducedRisk B B' base h p q x := by
  calc
    _ = (∑ a, p a x * (base a x + scale h a x * B (q a x))) +
          ∑ a, (q a x * scale h a x * B' (q a x)) * (p a x - q a x) := by
        rw [← avg_biasCorrection (fun a ↦ p a x) (fun a ↦ q a x)
          (fun a ↦ q a x * scale h a x * B' (q a x)) hp]
        simp_rw [biasCorrection, mul_add, Finset.sum_add_distrib]
    _ = _ := by
        rw [← Finset.sum_add_distrib]
        apply Finset.sum_congr rfl
        intro a _
        unfold radiusPart
        ring

theorem reducedRisk_orthogonal [Fintype A] (B B' : ℝ → ℝ) (base h p d b₂ : Nuisance A X)
    (x : X) (hB : ∀ a, HasDerivAt B (B' (p a x)) (p a x))
    (hB' : ∀ a, HasDerivAt B' (b₂ a x) (p a x)) :
    HasDerivAt (fun t ↦ reducedRisk B B' base h p (perturb p d t) x) 0 0 := by
  have hs (a : A) := ((radiusPart_orthogonal B B' (p a x) (d a x) (b₂ a x)
    (hB a) (hB' a)).const_mul (scale h a x)).const_add (p a x * base a x)
  simpa [reducedRisk, perturb, Finset.sum_apply] using
    (HasDerivAt.fun_sum (u := Finset.univ) (fun a _ ↦ hs a))

theorem conditionalRisk_debiased [Fintype A] [DecidableEq A] [MeasurableSpace Y]
    (P : A → X → Measure Y) (B B' gStar : ℝ → ℝ) (φ : Y → ℝ)
    (h u q : Nuisance A X) (a : A) (x : X) [IsProbabilityMeasure (P a x)]
    (hi : Integrable (fun y ↦ outcomeLoss gStar φ h u ⟨a, x, y⟩) (P a x)) :
    conditionalRisk P (debiasedLoss B B' gStar φ h u q) a x =
      conditionalRisk P (outcomeLoss gStar φ h u) a x +
        scale h a x * B (q a x) + biasCorrection B' h q a x := by
  unfold conditionalRisk debiasedLoss dualLoss
  dsimp only
  have hb : Integrable (fun _ : Y ↦ scale h a x * B (q a x)) (P a x) := integrable_const _
  have hc : Integrable (fun _ : Y ↦ biasCorrection B' h q a x) (P a x) := integrable_const _
  have hi' : Integrable (fun y ↦ outcomeLoss gStar φ h u ⟨a, x, y⟩ +
      scale h a x * B (q a x)) (P a x) := hi.add hb
  rw [integral_add hi' hc, integral_add hi hb]
  simp

def populationCurve [Fintype A] [MeasurableSpace X] (μ : Measure X)
    (B B' : ℝ → ℝ) (base h p d : Nuisance A X) (t : ℝ) : ℝ :=
  ∫ x, reducedRisk B B' base h p (perturb p d t) x ∂μ

theorem populationRisk_eq_curve [Fintype A] [DecidableEq A] [MeasurableSpace X]
    [MeasurableSpace Y] [MeasurableSpace (Obs A X Y)]
    (P : Measure (Obs A X Y)) (μ : Measure X) (ν : A → X → Measure Y)
    [∀ a x, IsProbabilityMeasure (ν a x)]
    (B B' gStar : ℝ → ℝ) (φ : Y → ℝ) (h u p d : Nuisance A X)
    (hi : ∀ a x, Integrable (fun y ↦ outcomeLoss gStar φ h u ⟨a, x, y⟩) (ν a x))
    (hp : ∀ x, (∑ a, p a x) = 1)
    (tower : ∀ q, populationRisk P (debiasedLoss B B' gStar φ h u q) =
      ∫ x, (∑ a, p a x * conditionalRisk ν (debiasedLoss B B' gStar φ h u q) a x) ∂μ) :
    (fun t ↦ populationRisk P (debiasedLoss B B' gStar φ h u (perturb p d t))) =
      populationCurve μ B B' (conditionalRisk ν (outcomeLoss gStar φ h u)) h p d := by
  funext t
  rw [tower]
  unfold populationCurve
  apply integral_congr_ae
  apply Eventually.of_forall
  intro x
  rw [← reducedRisk_eq_armAverage _ _ _ _ _ _ _ (hp x)]
  apply Finset.sum_congr rfl
  intro a _
  rw [conditionalRisk_debiased ν B B' gStar φ h u (perturb p d t) a x (hi a x)]

theorem populationCurve_orthogonal [Fintype A] [MeasurableSpace X] (μ : Measure X)
    (B B' : ℝ → ℝ) (base h p d b₂ : Nuisance A X)
    (hB : ∀ a x, HasDerivAt B (B' (p a x)) (p a x))
    (hB' : ∀ a x, HasDerivAt B' (b₂ a x) (p a x))
    {S : Set ℝ} {bound : X → ℝ} (hS : S ∈ 𝓝 (0 : ℝ))
    (h_meas : ∀ᶠ t : ℝ in 𝓝 0,
      AEStronglyMeasurable (reducedRisk B B' base h p (perturb p d t)) μ)
    (h_int : Integrable (reducedRisk B B' base h p (perturb p d 0)) μ)
    (h_lip : ∀ᵐ x ∂μ, LipschitzOnWith (Real.nnabs (bound x))
      (fun t ↦ reducedRisk B B' base h p (perturb p d t) x) S)
    (h_bound : Integrable bound μ) :
    HasDerivAt (populationCurve μ B B' base h p d) 0 0 := by
  have hD : ∀ᵐ x ∂μ, HasDerivAt
      (fun t ↦ reducedRisk B B' base h p (perturb p d t) x) 0 0 :=
    Eventually.of_forall (fun x ↦ reducedRisk_orthogonal B B' base h p d b₂ x
      (fun a ↦ hB a x) (fun a ↦ hB' a x))
  have h0 : AEStronglyMeasurable (fun _ : X ↦ (0 : ℝ)) μ :=
    aestronglyMeasurable_const
  unfold populationCurve
  have h := (hasDerivAt_integral_of_dominated_loc_of_lip (𝕜 := ℝ) (E := ℝ)
    hS h_meas h_int h0 h_lip h_bound hD).2
  rw [integral_zero] at h
  exact h

def endpoint (B : ℝ → ℝ) (h u q m : Nuisance A X) (a : A) (x : X) : ℝ :=
  scale h a x * (B (q a x) + m a x) + u a x

theorem endpoint_propensity_derivative (B : ℝ → ℝ) (B' : ℝ) (h u p d m : Nuisance A X)
    (a : A) (x : X) (hB : HasDerivAt B B' (p a x)) :
    HasDerivAt (fun t ↦ endpoint B h u (perturb p d t) m a x)
      (scale h a x * (B' * d a x)) 0 := by
  have hq : HasDerivAt (fun t : ℝ ↦ p a x + t * d a x) (d a x) 0 := by
    simpa using ((hasDerivAt_id (0 : ℝ)).mul_const (d a x)).const_add (p a x)
  have hB₀ : HasDerivAt B B' (p a x + 0 * d a x) := by simpa using hB
  have hb : HasDerivAt (fun t : ℝ ↦ B (p a x + t * d a x)) (B' * d a x) 0 :=
    hB₀.comp (0 : ℝ) hq
  exact ((hb.add_const (m a x)).const_mul (scale h a x)).add_const (u a x)

end
end RiskV3

end

/-! ## Folds, marginal estimates, and aggregation
Source: main/5.tex:58–74, 127–176; appendix/proof.tex:685–689.

The fold sample, learner choices and fit outputs are inputs. The rank index is zero-based and the checked inclusion result is a statement about endpoint counts.
-/
section

open MeasureTheory

namespace EstimatorV3

structure Observation (A X Y : Type*) where
  treatment : A
  covariate : X
  outcome : Y

abbrev Sample (n : ℕ) (A X Y : Type*) := Fin n → Observation A X Y
abbrev Partition (n K : ℕ) := Fin n → Fin K

def testIndices {n K : ℕ} (fold : Partition n K) (k : Fin K) : Finset (Fin n) :=
  Finset.univ.filter (fun i => fold i = k)

def trainIndices {n K : ℕ} (fold : Partition n K) (k : Fin K) : Finset (Fin n) :=
  Finset.univ \ testIndices fold k

theorem train_test_disjoint {n K : ℕ} (fold : Partition n K) (k : Fin K) :
    Disjoint (trainIndices fold k) (testIndices fold k) := by
  rw [Finset.disjoint_left]
  intro i hTrain hTest
  exact (Finset.mem_sdiff.mp hTrain).2 hTest

structure DualFit (A X : Type*) where
  h : A → X → ℝ
  u : A → X → ℝ

noncomputable def lambda {A X : Type*} (d : DualFit A X) (a : A) (x : X) : ℝ :=
  Real.exp (d.h a x)

noncomputable def pseudoOutcome {A X Y : Type*}
    (gStar : ℝ → EReal) (phi : Y → ℝ) (d : DualFit A X)
    (v : Observation A X Y) : EReal :=
  gStar ((phi v.outcome - d.u v.treatment v.covariate) /
    lambda d v.treatment v.covariate)

def finiteValue (z : EReal) : Prop := z ≠ ⊤ ∧ z ≠ ⊥

def regressionDefined {A X Y : Type*} [MeasurableSpace Y]
    (law : A → X → Measure Y) (gStar : ℝ → EReal) (phi : Y → ℝ)
    (d : DualFit A X) (a : A) (x : X) : Prop :=
  (∀ᵐ y ∂ law a x, finiteValue (pseudoOutcome gStar phi d ⟨a, x, y⟩)) ∧
    Integrable (fun y => (pseudoOutcome gStar phi d ⟨a, x, y⟩).toReal) (law a x)

noncomputable def regressionTarget {A X Y : Type*} [MeasurableSpace Y]
    (law : A → X → Measure Y) (gStar : ℝ → EReal) (phi : Y → ℝ)
    (d : DualFit A X) (a : A) (x : X)
    (_defined : regressionDefined law gStar phi d a x) : ℝ :=
  ∫ y, (pseudoOutcome gStar phi d ⟨a, x, y⟩).toReal ∂ law a x

noncomputable def pluginEndpoint {A X : Type*}
    (radius : ℝ → ℝ) (d : DualFit A X) (e m : A → X → ℝ)
    (a : A) (x : X) : ℝ :=
  lambda d a x * (radius (e a x) + m a x) + d.u a x

structure Learners (n : ℕ) (A X Y : Type*) where
  propensity : (s : Finset (Fin n)) → (↥s → Observation A X Y) → A → X → ℝ
  dual : (s : Finset (Fin n)) → (↥s → Observation A X Y) →
    (A → X → ℝ) → DualFit A X
  regression : (s : Finset (Fin n)) → (↥s → A × X × ℝ) → A → X → ℝ

noncomputable def fittedPropensity {n K : ℕ} {A X Y : Type*}
    (learn : Learners n A X Y) (sample : Sample n A X Y)
    (fold : Partition n K) (k : Fin K) : A → X → ℝ :=
  learn.propensity (trainIndices fold k) (fun i => sample i.val)

noncomputable def fittedDual {n K : ℕ} {A X Y : Type*}
    (learn : Learners n A X Y) (sample : Sample n A X Y)
    (fold : Partition n K) (k : Fin K) : DualFit A X :=
  learn.dual (testIndices fold k) (fun i => sample i.val)
    (fittedPropensity learn sample fold k)

def foldPseudoOutcomesFinite {n K : ℕ} {A X Y : Type*}
    (learn : Learners n A X Y) (sample : Sample n A X Y)
    (fold : Partition n K) (k : Fin K) (gStar : ℝ → EReal) (phi : Y → ℝ) : Prop :=
  ∀ i ∈ testIndices fold k,
    finiteValue (pseudoOutcome gStar phi (fittedDual learn sample fold k) (sample i))

noncomputable def foldEndpoint {n K : ℕ} {A X Y : Type*}
    (learn : Learners n A X Y) (sample : Sample n A X Y)
    (fold : Partition n K) (k : Fin K) (gStar : ℝ → EReal)
    (phi : Y → ℝ) (radius : ℝ → ℝ) (a : A) (x : X)
    (_defined : foldPseudoOutcomesFinite learn sample fold k gStar phi) : ℝ :=
  let d := fittedDual learn sample fold k
  let fit := learn.regression (testIndices fold k) (fun i =>
    let v := sample i.val
    (v.treatment, v.covariate, (pseudoOutcome gStar phi d v).toReal))
  pluginEndpoint radius d (fittedPropensity learn sample fold k) fit a x

noncomputable def crossFit {n K : ℕ} {A X Y : Type*}
    (learn : Learners n A X Y) (sample : Sample n A X Y)
    (fold : Partition n K) (_nonempty : 0 < K) (gStar : ℝ → EReal)
    (phi : Y → ℝ) (radius : ℝ → ℝ) (a : A) (x : X)
    (defined : ∀ k, foldPseudoOutcomesFinite learn sample fold k gStar phi) : ℝ :=
  (∑ k : Fin K, foldEndpoint learn sample fold k gStar phi radius a x (defined k)) / K

noncomputable def empiricalRisk {n : ℕ} {A X Y Θ : Type*}
    (loss : Observation A X Y → Θ → (A → X → ℝ) → ℝ)
    (sample : Sample n A X Y) (s : Finset (Fin n))
    (theta : Θ) (e : A → X → ℝ) : ℝ :=
  ∑ i ∈ s, loss (sample i) theta e

def minimizesFoldRisk {n : ℕ} {A X Y Θ : Type*}
    (loss : Observation A X Y → Θ → (A → X → ℝ) → ℝ)
    (sample : Sample n A X Y) (s : Finset (Fin n))
    (theta : Θ) (e : A → X → ℝ) : Prop :=
  ∀ theta', empiricalRisk loss sample s theta e ≤ empiricalRisk loss sample s theta' e

def armIndices {n : ℕ} {A Y : Type*} [DecidableEq A]
    (sample : Sample n A PUnit Y) (a : A) : Finset (Fin n) :=
  Finset.univ.filter (fun i => (sample i).treatment = a)

noncomputable def marginalPropensity {n : ℕ} {A Y : Type*} [DecidableEq A]
    (sample : Sample n A PUnit Y) (_nonempty : 0 < n) (a : A) : ℝ :=
  ((armIndices sample a).card : ℝ) / n

noncomputable def marginalMean {n : ℕ} {A Y : Type*} [DecidableEq A]
    (sample : Sample n A PUnit Y) (a : A) (z : Fin n → ℝ)
    (_observed : 0 < (armIndices sample a).card) : ℝ :=
  (∑ i ∈ armIndices sample a, z i) / (armIndices sample a).card

/-- The published marginal risk uses ℝ⁺. This predicate uses the nonnegative
convention. Its strictly positive interior is another convention for ℝ⁺. -/
def publishedMarginalDomain {A : Type*} (fit : DualFit A PUnit) : Prop :=
  ∀ a, 0 ≤ fit.h a PUnit.unit ∧ 0 ≤ fit.u a PUnit.unit

noncomputable def marginalEndpoint {n : ℕ} {A Y : Type*} [DecidableEq A]
    (sample : Sample n A PUnit Y) (nonempty : 0 < n) (a : A)
    (observed : 0 < (armIndices sample a).card) (gStar : ℝ → EReal)
    (phi : Y → ℝ) (radius : ℝ → ℝ) (fit : DualFit A PUnit)
    (_defined : ∀ i ∈ armIndices sample a,
      finiteValue (pseudoOutcome gStar phi fit (sample i))) : ℝ :=
  pluginEndpoint radius fit (fun a' _ => marginalPropensity sample nonempty a')
    (fun _ _ => marginalMean sample a
      (fun i => (pseudoOutcome gStar phi fit (sample i)).toReal) observed)
    a PUnit.unit

-- The zero-based index k corresponds to the paper's one-based rank k + 1.
def sorted {α : Type*} [LinearOrder α] (xs : List α) : List α :=
  xs.mergeSort (fun x y => decide (x ≤ y))

def kthSmallest {α : Type*} [LinearOrder α] (xs : List α) (k : Fin xs.length) : α := by
  exact (sorted xs)[k.val]'(by simp [sorted])

def kthLargest {α : Type*} [LinearOrder α] (xs : List α) (k : Fin xs.length) : α :=
  @kthSmallest (OrderDual α) _ xs k

def aggregate {α : Type*} [LinearOrder α] (lo hi : List α) (k : ℕ)
    (kl : k < lo.length) (kh : k < hi.length) : α × α :=
  (kthLargest lo ⟨k, kl⟩, kthSmallest hi ⟨k, kh⟩)

def countGE {α : Type*} [LinearOrder α] (xs : List α) (target : α) : ℕ :=
  xs.countP (fun x => decide (target ≤ x))

def countLE {α : Type*} [LinearOrder α] (xs : List α) (target : α) : ℕ :=
  xs.countP (fun x => decide (x ≤ target))

theorem countGE_sorted_iff {α : Type*} [LinearOrder α] (xs : List α)
    (hs : xs.Pairwise (· ≤ ·)) (k : Fin xs.length) (target : α) :
    target ≤ xs[k.val] ↔ xs.length - k.val ≤ countGE xs target := by
  let p : α → Bool := fun x => decide (target ≤ x)
  have hsplit (m : ℕ) : xs.countP p = (xs.take m).countP p + (xs.drop m).countP p := by
    rw [← List.countP_append, List.take_append_drop]
  have hmono {i j : ℕ} (hi : i < xs.length) (hj : j < xs.length) (hij : i ≤ j) :
      xs[i] ≤ xs[j] := by
    obtain h | h := lt_or_eq_of_le hij
    · exact (List.pairwise_iff_getElem.mp hs) i j hi hj h
    · subst j
      exact le_rfl
  change target ≤ xs[k.val] ↔ xs.length - k.val ≤ xs.countP p
  constructor
  · intro ht
    have halldrop : (xs.drop k.val).countP p = (xs.drop k.val).length := by
      apply List.countP_eq_length.mpr
      intro a ha
      obtain ⟨j, hj, hj'⟩ := List.mem_iff_getElem.mp ha
      rw [List.getElem_drop] at hj'
      subst a
      have hkj : k.val + j < xs.length := by
        rw [List.length_drop] at hj
        omega
      exact decide_eq_true (ht.trans (hmono k.isLt hkj (Nat.le_add_right _ _)))
    rw [hsplit k.val, halldrop, List.length_drop]
    omega
  · intro hc
    by_contra! ht
    have halltake : (xs.take (k.val + 1)).countP p = 0 := by
      apply List.countP_eq_zero.mpr
      intro a ha
      obtain ⟨j, hj, hj'⟩ := List.mem_iff_getElem.mp ha
      have hjx : j < xs.length := by
        rw [List.length_take] at hj
        omega
      have hjk : j ≤ k.val := by
        rw [List.length_take] at hj
        omega
      rw [List.getElem_take] at hj'
      subst a
      simpa [p] using (not_le.mpr ((hmono hjx k.isLt hjk).trans_lt ht))
    rw [hsplit (k.val + 1), halltake] at hc
    have hle : (xs.drop (k.val + 1)).countP p ≤ xs.length - (k.val + 1) := by
      simpa using List.countP_le_length (p := p) (l := xs.drop (k.val + 1))
    have hk := k.isLt
    omega

theorem kthSmallest_count_iff {α : Type*} [LinearOrder α]
    (xs : List α) (k : Fin xs.length) (target : α) :
    target ≤ kthSmallest xs k ↔ xs.length - k.val ≤ countGE xs target := by
  have hs : (sorted xs).Pairwise (· ≤ ·) := by
    unfold sorted
    have ht : ∀ a b c : α, decide (a ≤ b) = true → decide (b ≤ c) = true →
          decide (a ≤ c) = true := by
      intro a b c hab hbc
      exact decide_eq_true ((of_decide_eq_true hab).trans (of_decide_eq_true hbc))
    have htotal : ∀ a b : α, (decide (a ≤ b) || decide (b ≤ a)) = true := by
      intro a b
      rcases le_total a b with h | h <;> simp [h]
    simpa using List.pairwise_mergeSort ht htotal xs
  let k' : Fin (sorted xs).length := ⟨k.val, by simp [sorted, k.isLt]⟩
  have h := countGE_sorted_iff (sorted xs) hs k' target
  have hc : countGE (sorted xs) target = countGE xs target :=
    List.Perm.countP_eq _ (List.mergeSort_perm xs _)
  rw [hc] at h
  simpa [kthSmallest, k', sorted] using h

theorem kthLargest_count_iff {α : Type*} [LinearOrder α]
    (xs : List α) (k : Fin xs.length) (target : α) :
    kthLargest xs k ≤ target ↔ xs.length - k.val ≤ countLE xs target :=
  @kthSmallest_count_iff (OrderDual α) _ xs k target

theorem aggregate_includes_iff {α : Type*} [LinearOrder α]
    (lo hi : List α) (k : ℕ) (kl : k < lo.length) (kh : k < hi.length) (target : α) :
    ((aggregate lo hi k kl kh).1 ≤ target ∧ target ≤ (aggregate lo hi k kl kh).2) ↔
      (lo.length - k ≤ countLE lo target ∧ hi.length - k ≤ countGE hi target) :=
  and_congr (kthLargest_count_iff lo ⟨k, kl⟩ target)
    (kthSmallest_count_iff hi ⟨k, kh⟩ target)

def smallestNoncrossing {α : Type*} [LinearOrder α] (lo hi : List α)
    (sameSize : lo.length = hi.length) : Option (Fin lo.length) :=
  (List.finRange lo.length).find? (fun k =>
    let bounds := aggregate lo hi k.val k.isLt (sameSize ▸ k.isLt)
    decide (bounds.1 ≤ bounds.2))

example : ¬((aggregate ([3, 1, 0] : List ℕ) [4, 5, 6] 0 (by decide) (by decide)).1 ≤ 2) := by
  intro h
  have hc := (kthLargest_count_iff ([3, 1, 0] : List ℕ) ⟨0, by decide⟩ 2).mp h
  have hcount : countLE ([3, 1, 0] : List ℕ) 2 = 2 := by decide
  simp [hcount] at hc

end EstimatorV3

end

/-! ## Regularity and squared error rates
Source: main/5.tex:77–125, 179–219; appendix/proof.tex:541–680, 692–775.

The full asymptotic results appear as predicates. The checked lemmas handle the displayed intermediate inequalities. Fitted overlap and risk separation are explicit proposed conditions.
-/
section

namespace RatesV3
noncomputable section
open MeasureTheory
open scoped ENNReal

variable {Ω : Type*} [MeasurableSpace Ω]

/-- Bounded in probability at a strictly positive deterministic scale. -/
def Op (P : Measure Ω) (X : ℕ → Ω → ℝ) (a : ℕ → ℝ) : Prop :=
  ∀ ε : ℝ, 0 < ε → ∃ C : ℝ, 0 < C ∧ ∃ N : ℕ, ∀ n ≥ N,
    P {w | C * a n < |X n w|} ≤ ENNReal.ofReal ε

/-- Convergence in probability to zero after division by the scale. -/
def op (P : Measure Ω) (X : ℕ → Ω → ℝ) (a : ℕ → ℝ) : Prop :=
  ∀ δ ε : ℝ, 0 < δ → 0 < ε → ∃ N : ℕ, ∀ n ≥ N,
    P {w | δ * a n < |X n w|} ≤ ENNReal.ofReal ε

theorem op_implies_Op {P : Measure Ω} {X : ℕ → Ω → ℝ} {a : ℕ → ℝ}
    (h : op P X a) : Op P X a := by
  intro ε hε
  exact ⟨1, zero_lt_one, h 1 ε zero_lt_one hε⟩

theorem Op_of_square {P : Measure Ω} {X : ℕ → Ω → ℝ} {a : ℕ → ℝ}
    (ha : ∀ n, 0 ≤ a n)
    (h : Op P (fun n w => X n w ^ 2) (fun n => a n ^ 2)) : Op P X a := by
  intro ε hε
  obtain ⟨C, hC, N, hN⟩ := h ε hε
  refine ⟨Real.sqrt C, Real.sqrt_pos.2 hC, N, ?_⟩
  intro n hn
  refine (measure_mono ?_).trans (hN n hn)
  intro w hw
  change Real.sqrt C * a n < |X n w| at hw
  change C * a n ^ 2 < |X n w ^ 2|
  rw [abs_of_nonneg (sq_nonneg _)]
  calc
    C * a n ^ 2 = (Real.sqrt C * a n) ^ 2 := by rw [mul_pow, Real.sq_sqrt hC.le]
    _ < |X n w| ^ 2 := (sq_lt_sq₀ (mul_nonneg (Real.sqrt_nonneg _) (ha n)) (abs_nonneg _)).2 hw
    _ = X n w ^ 2 := sq_abs _

def inverseSquareRoot (n : ℕ) : ℝ :=
  Real.rpow (n : ℝ) (-(1 : ℝ) / 2)

/-- Eq. (54) is a claim about a squared norm. This is its conclusion as a predicate. -/
def ConditionalParameterRate (P : Measure Ω) (squaredError : ℕ → Ω → ℝ)
    (propensityRate : ℕ → ℝ) : Prop :=
  Op P squaredError (fun n => inverseSquareRoot n + (propensityRate n)^2)

/-- Eq. (55), with the propensity and regression rates supplied as deterministic scales. -/
def ConditionalEndpointRate (P : Measure Ω) (squaredError : ℕ → Ω → ℝ)
    (propensityRate regressionRate : ℕ → ℝ) : Prop :=
  Op P squaredError (fun n => inverseSquareRoot n + (propensityRate n)^2 +
    (regressionRate n)^2)

/-- The two squared-error statements in Thm. 4. -/
def MarginalSquaredErrorRates (P : Measure Ω)
    (squaredParameterError squaredEndpointError : ℕ → Ω → ℝ) : Prop :=
  Op P squaredParameterError inverseSquareRoot ∧
    Op P squaredEndpointError inverseSquareRoot

def HighProbability (P : Measure Ω) (E : ℕ → Set Ω) : Prop :=
  ∀ ε : ℝ, 0 < ε → ∃ N : ℕ, ∀ n ≥ N, P (E n)ᶜ ≤ ENNReal.ofReal ε

variable {D : Type*} [MeasurableSpace D]

def squaredL2 (Q : Measure D) (g : Lp ℝ 2 Q) : ℝ := ‖g‖ ^ 2

def RegressionAccuracy (P : Measure Ω) (Q : Measure D)
    (fitted target : ℕ → Ω → Lp ℝ 2 Q) (rate : ℕ → ℝ) : Prop :=
  Op P (fun n w => ‖fitted n w - target n w‖) rate

def Overlap {A X : Type*} (c : ℝ) (e : A → X → ℝ) : Prop :=
  0 < c ∧ c < 1 / 2 ∧ ∀ a x, e a x ∈ Set.Icc c (1 - c)

def FittedOverlap {A X : Type*} (P : Measure Ω) (c : ℝ)
    (eHat : ℕ → Ω → A → X → ℝ) : Prop :=
  HighProbability P fun n => {w | Overlap c (eHat n w)}

variable {Θ : Type*}

def IsRiskMin (domain : Set Θ) (risk : Θ → ℝ) (best : Θ) : Prop :=
  best ∈ domain ∧ ∀ θ ∈ domain, risk best ≤ risk θ

def EmpiricalFoldRisk {I V E : Type*} (fold : Finset I) (data : I → V)
    (loss : V → Θ → E → ℝ) (fit : E) (θ : Θ) : ℝ :=
  (∑ i ∈ fold, loss (data i) θ fit) / (fold.card : ℝ)

def UniformDeviation (P : Measure Ω) (domain : Set Θ)
    (empirical fittedPopulation : ℕ → Ω → Θ → ℝ) (a : ℕ → ℝ) : Prop :=
  ∀ ε : ℝ, 0 < ε → ∃ C : ℝ, 0 < C ∧ ∃ N : ℕ, ∀ n ≥ N,
    P {w | ∃ θ ∈ domain,
      C * a n < |empirical n w θ - fittedPopulation n w θ|} ≤ ENNReal.ofReal ε

def RiskSeparation (domain near : Set Θ) (risk : Θ → ℝ)
    (θ₀ : Θ) (gap : ℝ) : Prop :=
  0 < gap ∧ ∀ θ ∈ domain \ near, gap ≤ risk θ - risk θ₀

section Geometry

variable [NormedAddCommGroup Θ] [NormedSpace ℝ Θ]

def LocalQuadraticGrowth (near : Set Θ) (risk : Θ → ℝ)
    (θ₀ : Θ) (κ : ℝ) : Prop :=
  0 < κ ∧ ∀ θ ∈ near, κ / 2 * ‖θ - θ₀‖ ^ 2 ≤ risk θ - risk θ₀

def BoundedL2 {V F : Type*} [MeasurableSpace V] [NormedAddCommGroup F]
    (Q : Measure V) (g : V → F) (M : ℝ≥0∞) : Prop :=
  MemLp g 2 Q ∧ eLpNorm g 2 Q ≤ M

def LossRegularity {V E : Type*} [MeasurableSpace V]
    (Q : Measure V) (fits : Set E) (loss : V → Θ → E → ℝ) : Prop :=
  (∀ e ∈ fits, ∀ v, ContDiff ℝ 2 (fun θ => loss v θ e)) ∧
  ∃ M : ℝ≥0∞, M < ⊤ ∧ ∀ θ e, e ∈ fits →
    BoundedL2 Q (fun v => loss v θ e) M ∧
    BoundedL2 Q (fun v => fderiv ℝ (fun t => loss v t e) θ) M ∧
    BoundedL2 Q (fun v => fderiv ℝ (fderiv ℝ (fun t => loss v t e)) θ) M

def HessianRegularity (near : Set Θ) (risk : Θ → ℝ) (κ₁ κ₂ : ℝ) : Prop :=
  IsOpen near ∧ Convex ℝ near ∧ ContDiffOn ℝ 2 risk near ∧ 0 < κ₁ ∧ κ₁ ≤ κ₂ ∧
  ∀ θ ∈ near, ∀ v : Θ,
    κ₁ * ‖v‖ ^ 2 ≤ fderiv ℝ (fderiv ℝ risk) θ v v ∧
    fderiv ℝ (fderiv ℝ risk) θ v v ≤ κ₂ * ‖v‖ ^ 2

omit [NormedSpace ℝ Θ] in
theorem square_le_of_growth {near : Set Θ} {R : Θ → ℝ} {θ₀ θ : Θ} {κ δ : ℝ}
    (growth : LocalQuadraticGrowth near R θ₀ κ) (hθ : θ ∈ near)
    (hδ : R θ - R θ₀ ≤ δ) : ‖θ - θ₀‖ ^ 2 ≤ 2 * δ / κ := by
  apply (le_div_iff₀ growth.1).2
  have h := (growth.2 θ hθ).trans hδ
  linarith only [h]

end Geometry

def RadiusRegularity (c : ℝ) (B : ℝ → ℝ) : Prop :=
  (∃ s : Set ℝ, IsOpen s ∧ Set.Icc c (1 - c) ⊆ s ∧ ContDiffOn ℝ 2 B s) ∧
  ∃ M : ℝ, ∀ x ∈ Set.Icc c (1 - c),
    |B x| + |deriv B x| + |deriv (deriv B) x| ≤ M

theorem empirical_excess_le {domain : Set Θ} {R Rhat Rfit : Θ → ℝ}
    {θ₀ θhat : Θ} {a b : ℝ} (h₀ : θ₀ ∈ domain)
    (hhat : IsRiskMin domain Rhat θhat)
    (sampling : ∀ θ ∈ domain, |Rhat θ - Rfit θ| ≤ a)
    (nuisance : ∀ θ ∈ domain, |Rfit θ - R θ| ≤ b) :
    R θhat - R θ₀ ≤ 2 * a + 2 * b := by
  have s₁ := (abs_le.mp (sampling θhat hhat.1)).1
  have s₂ := (abs_le.mp (sampling θ₀ h₀)).2
  have n₁ := (abs_le.mp (nuisance θhat hhat.1)).1
  have n₂ := (abs_le.mp (nuisance θ₀ h₀)).2
  have m := hhat.2 θ₀ h₀
  linarith only [s₁, s₂, n₁, n₂, m]

theorem near_of_separation {domain near : Set Θ} {R : Θ → ℝ} {θ₀ θ : Θ} {gap : ℝ}
    (sep : RiskSeparation domain near R θ₀ gap)
    (hθ : θ ∈ domain) (hexcess : R θ - R θ₀ < gap) : θ ∈ near := by
  by_contra h
  exact (not_lt_of_ge (sep.2 θ ⟨hθ, h⟩)) hexcess

theorem conditional_shift_identity (B B' : ℝ → ℝ) (p q weight : ℝ) :
    weight * (p * (B q - B p) + q * B' q * (p - q)) =
      weight * (p * (B q - B p - B' q * (q - p)) - B' q * (q - p) ^ 2) := by
  ring

theorem conditional_shift_le (B B' : ℝ → ℝ) (p q w L M : ℝ)
    (hp : 0 ≤ p) (hw : 0 ≤ w)
    (ht : |B q - B p - B' q * (q - p)| ≤ L * (q - p)^2)
    (hb : |B' q| ≤ M) :
    |w * (p * (B q - B p) + q * B' q * (p - q))| ≤ w * (p * L + M) * (q - p)^2 := by
  rw [conditional_shift_identity, abs_mul, abs_of_nonneg hw, mul_assoc]
  apply mul_le_mul_of_nonneg_left _ hw
  calc
    _ ≤ |p * (B q - B p - B' q * (q - p))| + |B' q * (q - p)^2| := abs_sub _ _
    _ = p * |B q - B p - B' q * (q - p)| + |B' q| * (q - p)^2 := by
      rw [abs_mul p, abs_of_nonneg hp, abs_mul (B' q), abs_of_nonneg (sq_nonneg (q - p))]
    _ ≤ p * (L * (q - p)^2) + M * (q - p)^2 := by gcongr
    _ = _ := by ring

end
end RatesV3

end

/-! ## Synthetic and semi-synthetic experiments
Source: main/6.tex:2–51; appendix/simulations.tex:6–62.

The v3 penalty and the 95% target variant are distinct. The configuration for the Fig. 2(b) correction is in artifacts/context/plot_n_debiased_summary_20260120_022747.json:47. The Student-t sampling transform is defined without identifying its law in Lean. The perturbation formula explicitly offers the variance and standard-deviation conventions.
-/
section

open Classical MeasureTheory ProbabilityTheory
open scoped BigOperators NNReal

namespace ExperimentsV3

noncomputable section

inductive Run where
  | ribbon | sampleSize | perturbation | ihdp

structure Interval where
  lo : ℝ
  hi : ℝ

def Interval.contains (I : Interval) (y : ℝ) : Prop := I.lo ≤ y ∧ y ≤ I.hi

def coverage {n : ℕ} (truth : Fin n → ℝ) (bounds : Fin n → Interval) : ℝ :=
  (∑ i, if (bounds i).contains (truth i) then (1 : ℝ) else 0) / n

theorem coverage_bounds {n : ℕ} (hn : 0 < n)
    (truth : Fin n → ℝ) (bounds : Fin n → Interval) :
    0 ≤ coverage truth bounds ∧ coverage truth bounds ≤ 1 := by
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  constructor
  · apply div_nonneg _ hn'.le
    apply Finset.sum_nonneg
    intro i _
    split_ifs <;> norm_num
  · apply (div_le_one hn').2
    calc
      (∑ i : Fin n, if (bounds i).contains (truth i) then (1 : ℝ) else 0)
          ≤ ∑ _i : Fin n, (1 : ℝ) := by
        apply Finset.sum_le_sum
        intro i _
        split_ifs <;> norm_num
      _ = (n : ℝ) := by simp

def width (I : Interval) : ℝ := I.hi - I.lo

/-- The literal v3 expression uses α = 0.95 and a cutoff of 1 − α. -/
def penalizedWidth (widthVal covered : ℝ) : ℝ :=
  widthVal * (1 + 10 * max 0 ((1 - 95 / 100 : ℝ) - covered))

/-- The cutoff when α = 0.05, as in the recorded run for Fig. 2(b). -/
def penalizedWidthTarget95 (widthVal covered : ℝ) : ℝ :=
  widthVal * (1 + 10 * max 0 ((1 - 5 / 100 : ℝ) - covered))

theorem penaltyTarget95Inactive (w c : ℝ) (h : (95 / 100 : ℝ) ≤ c) :
    penalizedWidthTarget95 w c = w := by
  unfold penalizedWidthTarget95
  rw [max_eq_left (by linarith : (1 - 5 / 100 : ℝ) - c ≤ 0)]
  ring

def rmse {n : ℕ} (pred oracle : Fin n → ℝ) : ℝ :=
  Real.sqrt ((∑ i, (pred i - oracle i)^2) / n)

def clip (lo hi x : ℝ) : ℝ := min hi (max lo x)
def clipH (h : ℝ) : ℝ := clip (-20) 20 h

theorem clip_bounds {lo hi : ℝ} (h : lo ≤ hi) (x : ℝ) :
    lo ≤ clip lo hi x ∧ clip lo hi x ≤ hi := by
  exact ⟨le_min h (le_max_left _ _), min_le_left _ _⟩

theorem clipH_bounds (h : ℝ) : -20 ≤ clipH h ∧ clipH h ≤ 20 :=
  clip_bounds (by norm_num) h

theorem penaltyInactive (w c : ℝ) (h : (5 / 100 : ℝ) ≤ c) : penalizedWidth w c = w := by
  unfold penalizedWidth
  rw [max_eq_left (by linarith : (1 - 95 / 100 : ℝ) - c ≤ 0)]
  ring

def convergenceNoiseScale (n : ℕ) : ℝ :=
  Real.rpow (n : ℝ) (-(1 : ℝ) / 4)

/-- The manuscript gives the same value for the mean and second normal parameter.
The Boolean specifies whether that second parameter means standard deviation. -/
def perturbationNoiseLaw (n : ℕ) (secondIsStdDev : Bool) : Measure ℝ :=
  let s := convergenceNoiseScale n
  gaussianReal s (Real.toNNReal (if secondIsStdDev then s^2 else s))

def perturb (propensity noise : ℝ) : ℝ := propensity + noise

/-- Optional implementation clipping, with the tolerance supplied by the run. -/
def perturbClipped (eps propensity noise : ℝ) : ℝ :=
  clip eps (1 - eps) (perturb propensity noise)

def c : ℝ := 1 / 20
def alpha : ℝ := 2
def beta : ℝ := 1
def gamma : ℝ := 1

def standardNormal : Measure ℝ := gaussianReal 0 1
def normalCDF (x : ℝ) : ℝ := cdf standardNormal x
def primaryScale : ℝ := Real.sqrt (1 + beta^2) / alpha

def latentScore (x₀ u : ℝ) : ℝ := alpha * x₀ + beta * u

def latentPropensity (x₀ u : ℝ) : ℝ :=
  c + (1 - 2*c) * normalCDF (latentScore x₀ u)

theorem latentPropensity_bounds (x₀ u : ℝ) :
    c ≤ latentPropensity x₀ u ∧ latentPropensity x₀ u ≤ 1-c := by
  have h₀ := cdf_nonneg standardNormal (latentScore x₀ u)
  have h₁ := cdf_le_one standardNormal (latentScore x₀ u)
  unfold latentPropensity normalCDF c
  constructor <;> linarith

def marginalPropensity (x₀ : ℝ) : ℝ :=
  c + (1 - 2*c) * normalCDF (alpha * x₀ / Real.sqrt (1 + beta^2))

def cate (x₀ : ℝ) : ℝ :=
  5 * Real.sin (2 * Real.pi * (marginalPropensity x₀ - c) / (1 - 2*c))

def potentialOutcome (x₀ u noise : ℝ) (a : Bool) : ℝ :=
  cate x₀ * (if a then 1 else 0) + gamma*u + noise

theorem individualEffect (x₀ u noise : ℝ) :
    potentialOutcome x₀ u noise true - potentialOutcome x₀ u noise false = cate x₀ := by
  simp [potentialOutcome]

/-- The input components are standardized independent draws,
with one uniform draw for treatment. -/
abbrev BaseDraw := (Fin 5 → ℝ) × ℝ × ℝ × (Fin 4 → ℝ)

def baseLaw : Measure BaseDraw :=
  (Measure.pi fun _ : Fin 5 => standardNormal).prod
    (standardNormal.prod ((volume.restrict (Set.Icc (0 : ℝ) 1)).prod
      (Measure.pi fun _ : Fin 4 => standardNormal)))

def studentT3FromNormals (z : Fin 4 → ℝ) : ℝ :=
  z 0 / Real.sqrt ((∑ j : Fin 3, (z j.succ)^2) / 3)

structure SimRow where
  x : Fin 5 → ℝ
  latent : ℝ
  treated : Bool
  outcome : ℝ
  truthTreated : ℝ
  oraclePropensity : ℝ

def simulateSynthetic (run : Run) (draw : BaseDraw) : Option SimRow := do
  let (zX, u, uniform, zY) := draw
  let x : Fin 5 → ℝ := fun j => if j = 0 then primaryScale * zX j else zX j
  let treated := decide (uniform ≤ latentPropensity (x 0) u)
  let noise ← match run with
    | .ribbon => some (studentT3FromNormals zY)
    | .sampleSize | .perturbation => some (zY 0)
    | .ihdp => none
  return ⟨x, u, treated, potentialOutcome (x 0) u noise treated, cate (x 0),
    marginalPropensity (x 0)⟩

structure IHDPRow where
  x : Fin 25 → ℝ
  treated : Bool
  outcome : ℝ
  truthTreated : ℝ

structure IHDPData (n : ℕ) where
  unit : Fin n → IHDPRow
  observedIndices : Fin 5 ↪ Fin 25
  retained : Finset (Fin n)
  evaluation : Finset (Fin n)

def ihdpObserved {n : ℕ} (data : IHDPData n) (unit : Fin n) : Fin 5 → ℝ :=
  fun j => (data.unit unit).x (data.observedIndices j)

structure TrainingSpec where
  hiddenWidths : List ℕ
  dropout : ℝ
  maxEpochs : ℕ
  folds : ℕ
  patience : ℕ
  validationFraction : ℝ
  adamLearningRate : ℝ
  weightDecay : ℝ
  propensityTrees : ℕ
  outcomeTrees : ℕ
  treeDepth : ℕ
  treeLearningRate : ℝ
  subsample : ℝ
  colsample : ℝ

def trainingSpec (run : Run) : TrainingSpec where
  hiddenWidths := [64, 64]
  dropout := match run with | .ribbon => 1/10 | _ => 0
  maxEpochs := match run with | .sampleSize | .perturbation => 2000 | _ => 1000
  folds := 2
  patience := 10
  validationFraction := 1/5
  adamLearningRate := 5/10000
  weightDecay := 1/10000
  propensityTrees := 300
  outcomeTrees := 400
  treeDepth := 10
  treeLearningRate := 5/1000
  subsample := 4/5
  colsample := 4/5

/-- Outputs supplied by the external two-fold XGBoost, MLP, and Adam experiment. -/
structure FittedCurves (n : ℕ) where
  propensity : Fin n → ℝ
  debiased : Fin n → Interval
  comparison : Fin n → Interval
  oracleUpper : Fin n → ℝ

def upperRmse {n : ℕ} (curves : FittedCurves n) (debiased : Bool) : ℝ :=
  rmse (fun i => (if debiased then curves.debiased i else curves.comparison i).hi)
    curves.oracleUpper

end

end ExperimentsV3

end

/-! ## Selected terms from related work
Source: main/1.tex:23–29.

The namespace supplies general definitions of a linear program, entropy, mutual information and a divergence sensitivity set.
-/
section

namespace RelatedWorkV3

open MeasureTheory BigOperators

/-- The usual finite linear-programming feasible set. -/
def linearFeasible {n m : ℕ} (coefficients : Fin m → Fin n → ℝ)
    (limits : Fin m → ℝ) : Set (Fin n → ℝ) :=
  {x | ∀ row, ∑ col, coefficients row col * x col ≤ limits row}

noncomputable def linearUpperValue {n m : ℕ} (coefficients : Fin m → Fin n → ℝ)
    (limits : Fin m → ℝ) (objective : Fin n → ℝ) : EReal :=
  sSup ((fun x => ((∑ col, objective col * x col : ℝ) : EReal)) ''
    linearFeasible coefficients limits)

/-- Shannon entropy of a normalized, nonnegative mass function, using 0 log 0 = 0. -/
noncomputable def finiteEntropy {ι : Type*} [Fintype ι] (p : ι → ℝ) : ℝ :=
  -∑ i, p i * Real.log (p i)

/-- Mutual information of a normalized, nonnegative joint mass function. -/
noncomputable def finiteMutualInformation {ι κ : Type*}
    [Fintype ι] [Fintype κ] (joint : ι → κ → ℝ) : ℝ :=
  finiteEntropy (fun i => ∑ j, joint i j) +
    finiteEntropy (fun j => ∑ i, joint i j) -
    finiteEntropy (fun pair : ι × κ => joint pair.1 pair.2)

def sensitivitySet {Ω : Type*} [MeasurableSpace Ω]
    (divergence : Measure Ω → Measure Ω → EReal) (reference : Measure Ω)
    (radius : EReal) : Set (Measure Ω) :=
  {candidate | IsProbabilityMeasure candidate ∧ divergence reference candidate ≤ radius}

end RelatedWorkV3

end

end ITBoundArxivV3Terms
