#=----------------------------------------------------------------------------
  PROBLEM  L1-regularized logistic regression (Example 2 of the paper).

      minimize   (1/m) Σᵢ log(1 + exp(−bᵢ ⟨dᵢ, x⟩))  +  ν ‖x‖₁

  As a variational inclusion 0 ∈ A(x) + B(x):
      B(x) = gradient of the mean logistic loss
           = −(1/m) Dᵀ (b ⊙ q),   qᵢ = 1 / (1 + exp(bᵢ ⟨dᵢ, x⟩))
      A    = subdifferential of ν‖·‖₁
      J(v, λ) = resolvent of A = soft-thresholding with level λν
  The rows dᵢ of D are the samples and bᵢ ∈ {−1, +1} their labels.
  Features are used as they are; no normalization and no intercept.

  Lipschitz constant of B:  L = ‖D‖₂² / (4m).
  ‖D‖₂ (largest singular value) is computed by power iteration
  (largest_singular_value below), without forming DᵀD.

  Functions:
    make_problem(D, b, ν)                    (prob, data)
    objective(D, b, ν, x)                    value h(x) of the objective
    largest_singular_value(D; seed, tol)     ‖D‖₂
----------------------------------------------------------------------------=#


"""
    make_problem(D, b, ν) -> (prob, data)

Logistic regression problem with samples `D` (one per row), labels `b`
in {−1, +1} and regularization parameter `ν > 0`.
"""
function make_problem(D, b, ν::Float64)
    m, n = size(D)

    # Gradient of the mean logistic loss, computed without overflow:
    # q = 1/(1 + exp(t)) with t = b ⊙ (Dx), written with exp(−|t|) ≤ 1.
    function B(x)
        t = b .* (D * x)
        e = exp.(-abs.(t))
        q = [t[i] >= 0 ? e[i] / (1 + e[i]) : 1 / (1 + e[i]) for i in 1:m]
        return -(D' * (b .* q)) / m
    end

    # Resolvent of A = ∂(ν‖·‖₁): soft-thresholding with level λν.
    J(v, λ) = sign.(v) .* max.(abs.(v) .- λ * ν, 0.0)

    prob = Problem(name = "Logistic regression (m=$m, n=$n)", B = B, J = J)
    data = (m = m, n = n, ν = ν)
    return prob, data
end


"""
    objective(D, b, ν, x)

Value of h(x) = (1/m) Σᵢ log(1 + exp(−bᵢ⟨dᵢ, x⟩)) + ν‖x‖₁, computed without
overflow: log(1 + exp(s)) = max(s, 0) + log(1 + exp(−|s|)).
"""
function objective(D, b, ν, x)
    s = -b .* (D * x)
    loss = sum(max.(s, 0) .+ log1p.(exp.(-abs.(s)))) / length(b)
    return loss + ν * sum(abs, x)
end


"""
    largest_singular_value(D; seed = 0, tol = 1e-10, maxiter = 10_000)

Largest singular value ‖D‖₂ by the power iteration on DᵀD:
    v ← DᵀD v / ‖DᵀD v‖,   σ² ≈ ‖D v‖²,
stopped when σ² changes by less than `tol` (relative). The start vector
is random with its own generator (`seed`), so the result is reproducible.
"""
function largest_singular_value(D; seed::Int = 0, tol::Float64 = 1e-10,
                                maxiter::Int = 10_000)
    v = randn(MersenneTwister(seed), size(D, 2))
    v = v / norm(v)
    σ2 = 0.0
    for k in 1:maxiter
        w  = D' * (D * v)                     # DᵀD v without forming DᵀD
        σ2_new = dot(v, w)                    # = ‖D v‖²
        v  = w / norm(w)
        if abs(σ2_new - σ2) <= tol * σ2_new
            return sqrt(σ2_new)
        end
        σ2 = σ2_new
    end
    @warn "power iteration did not reach the tolerance"
    return sqrt(σ2)
end
