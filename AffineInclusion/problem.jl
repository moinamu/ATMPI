#=----------------------------------------------------------------------------
  Example 1  |  Affine variational inclusion problem
             |  Y. Yao, A. Adamu, Y. Shehu (2024), Example 4.1;
             |  S. Soe, V. Vetrivel, J.-C. Yao (2026), Example 6.2.

  prob, data = make_problem(m, seed)

  Input     m      dimension of the space R^m
            seed   seed of the random numbers of this case
  Output    prob   Problem with fields B and J
            data   named tuple with the matrices, the constants, L and the
                   starting point x0 (used by benchmark, tables, figures)

  Problem   find x with  0 ∈ A(x) + B(x)  in R^m
  A         A(x) = (E + σI) x            J_{λA}(v) = P ((Pᵀv) ./ (1 + λ(e + σ)))
  B         B(x) = M x + b               monotone, Lipschitz with L = ‖M‖₂
  Data      R, G, T (m × m) and b with standard normal entries;
            E = (R + Rᵀ)/2 = P diag(e) Pᵀ,   S = (T − Tᵀ)/2,   Q = (G + Gᵀ)/2;
            σ = max_i |e_i|,   d = λ_min(Q),   ε_D = max{0, d} + 10⁻³,
            τ = ε_D − d,   M = Gᵀ + S + τI.
            Then E + σI ⪰ 0, so A is maximally monotone, and
            (M + Mᵀ)/2 = Q + τI ⪰ ε_D I, so B is monotone.
  Start     x0 with standard normal entries, drawn after the data.

  This file only builds the problem. Cases, stopping rule and runs are set
  in benchmark.jl.
----------------------------------------------------------------------------=#


# ---- Problem ----------------------------------------------------------------

function make_problem(m::Int, seed::Int)

    # Random numbers with a fixed seed
    rng = MersenneTwister(seed)

    # Random data with standard normal entries
    R = randn(rng, m, m)
    G = randn(rng, m, m)
    T = randn(rng, m, m)
    b = randn(rng, m)

    # Symmetric and skew-symmetric parts
    E = (R + R') / 2
    S = (T - T') / 2
    Q = (G + G') / 2

    # Eigendecomposition E = P diag(e) Pᵀ and the shift σ (E + σI ⪰ 0)
    eig_E = eigen(Symmetric(E))
    e = eig_E.values
    P = eig_E.vectors
    σ = maximum(abs.(e))

    # Shift τ, so that the symmetric part of M is ⪰ ε_D I
    d   = eigmin(Symmetric(Q))           # smallest eigenvalue of Q
    ε_D = max(0, d) + 1e-3
    τ   = ε_D - d

    # Matrix of the forward operator and its Lipschitz constant
    M = G' + S + τ * I
    L = opnorm(M)                        # ‖M‖₂

    # Forward operator B(x) = M x + b
    B(x) = M * x + b

    # Resolvent of A(x) = (E + σI) x:  (I + λ(E + σI))⁻¹ v = P ((Pᵀv) ./ (1 + λ(e + σ)))
    J(v, λ) = P * ((P' * v) ./ (1 .+ λ .* (e .+ σ)))

    # Starting point, shared by all methods
    x0 = randn(rng, m)

    prob = Problem(name = "Affine inclusion (m=$m)", B = B, J = J)
    data = (m = m, M = M, b = b, P = P, e = e, σ = σ, d = d, ε_D = ε_D, τ = τ,
            L = L, x0 = x0)
    return prob, data
end
