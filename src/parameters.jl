# =============================================================================
#  parameters.jl
#  Parameters of the methods compared in the numerical experiments.
#
#  One struct per method:
#    ATMPI_Params    proposed method (Algorithm 1 of the paper)
#    MFRBSM_Params   Hieu, Anh, Muu (2021), Algorithm 3.1
#    aGRAAL_Params   Malitsky (2020), adaptive golden ratio algorithm
#    GFRB_Params     Nguyen (2026), Corollary 3.1
#    FBF_Params      Tseng (2000)
#    aGFRB_Params    Soe, Vetrivel, Yao (2026), Algorithm 1 (adaptive GFRB)
#    FBM_Params      forward-backward method (logistic regression only)
#
#  The default values are the values of Section 5 of the paper. They are the
#  same for all test problems. All adaptive methods start from the same
#  initial stepsize 0.1; logistic regression also uses 10.
#
#  Rules used in this file
#    - Field names follow the symbols of the source paper (θ, μ, λ, ...).
#    - A parameter that depends on the iteration n is a function of n,
#      for example α = n -> 1/(n+1)^1.001; an algorithm reads it as para.α(n).
#    - GFRB, FBF and FBM use a fixed stepsize that depends on the Lipschitz
#      constant L of B. It has no default value and must be given in
#      benchmark.jl, for example  FBF_Params(λ = 0.5/L).
#
#  Usage
#    para = ATMPI_Params()               # values of the paper
#    para = ATMPI_Params(θ = -0.3)       # change one value; μ is recomputed from θ
#    para.α(5)                           # value of the sequence α_n at n = 5
# =============================================================================


# ---- ATMPI: proposed method (Algorithm 1 of the paper) ----------------------
#  Conditions:  −1 < θ ≤ 0,   0 < μ < √((1+θ)/(2(2+θ))),   λ₁ > 0,
#               α_n ≥ 0, β_n ≥ 0 with Σ α_n < ∞ and Σ β_n < ∞.
#  μ is set to 90% of its upper bound, so it changes when θ changes.

Base.@kwdef struct ATMPI_Params
    θ  :: Float64  = -0.1                                 # averaging parameter
    μ  :: Float64  = 0.9 * sqrt((1 + θ) / (2 * (2 + θ)))  # stepsize factor (= 0.438 for θ = −0.1)
    λ1 :: Float64  = 0.1                                  # initial stepsize λ₁
    α  :: Function = n -> 1 / (n + 1)^1.001               # α_n, factor of the stepsize increase
    β  :: Function = n -> 1 / (n + 1)^1.001               # β_n, additive stepsize increase
end


# ---- MFRBSM: Hieu, Anh, Muu (2021), Algorithm 3.1 ---------------------------
#  Condition:  0 < μ < 1/2.

#  Initial stepsizes 0.1, as in the experiments of Hieu, Anh and Muu.
Base.@kwdef struct MFRBSM_Params
    μ   :: Float64 = 0.49     # stepsize factor
    λ0  :: Float64 = 0.1      # initial stepsize λ₀
    λm1 :: Float64 = 0.1      # initial stepsize λ₋₁
end


# ---- aGRAAL: Malitsky (2020), adaptive golden ratio algorithm ---------------
#  Condition:  1 < φ ≤ (1 + √5)/2.   The value φ = 1.5 is the one recommended
#  by Malitsky. The factor ρ = 1/φ + 1/φ² is computed inside the algorithm.

Base.@kwdef struct aGRAAL_Params
    φ     :: Float64 = 1.5     # golden ratio parameter
    λ0    :: Float64 = 0.1     # initial stepsize λ₀
    λ_max :: Float64 = 1e6     # upper bound of the stepsize
end


# ---- GFRB: Nguyen (2026), Corollary 3.1 -------------------------------------
#  Conditions:  0 ≤ a < 1,   0 < γ < (1 − a)/(2L(1 + |b|)).
#  Values a = 0, b = 1/2, γ = 1/(4L) as in Example 3.2 of Nguyen (with L = 1).

Base.@kwdef struct GFRB_Params
    a :: Float64 = 0.0        # parameter a
    b :: Float64 = 0.5        # parameter b
    γ :: Float64              # fixed stepsize; set in benchmark.jl as γ = 0.25/L
end


# ---- FBF: Tseng (2000) ------------------------------------------------------
#  Condition:  0 < λ < 1/L.

Base.@kwdef struct FBF_Params
    λ :: Float64              # fixed stepsize; set in benchmark.jl as λ = 0.5/L
end


# ---- FBM: forward-backward method --------------------------------------------
#  Condition:  0 < λ < 2/L, with B cocoercive with constant 1/L.

Base.@kwdef struct FBM_Params
    λ :: Float64              # fixed stepsize; set in benchmark.jl as λ = 1/L
end


# ---- aGFRB: Soe, Vetrivel, Yao (2026), Algorithm 1 --------------------------
#  Conditions:  0 ≤ α < 1,  ε > 0,  0 < c₁ < c₂ < (1 − ε − α)/(2|δ| + 2),
#               λ₀, λ₋₁ > 0,  γ_k ≥ 0 with Σ γ_k < ∞.
#  Values of Example 6.2 (affine problem, Table 5) of Soe et al.: α = δ = 0.01,
#  ε = 1e-12, c₂ = 0.9(1 − ε − α)/(2|δ| + 2), c₁ = 0.9 c₂, γ_k = 0.1/k^1.001.
#  Initial stepsizes 0.1, the same as for the other adaptive methods.
#  γ_0 (k = 0) is taken as 0.1.
Base.@kwdef struct aGFRB_Params
    α   :: Float64  = 0.01                                # averaging parameter α
    δ   :: Float64  = 0.01                                # parameter δ
    ε   :: Float64  = 1e-12                               # small constant ε
    c2  :: Float64  = 0.9 * (1 - ε - α) / (2abs(δ) + 2)   # threshold factor c₂
    c1  :: Float64  = 0.9 * c2                            # stepsize factor c₁
    γ   :: Function = k -> 0.1 / max(k, 1)^1.001          # γ_k
    λ0  :: Float64  = 0.1                                 # initial stepsize λ₀
    λm1 :: Float64  = 0.1                                 # initial stepsize λ₋₁
end
