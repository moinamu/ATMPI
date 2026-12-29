#=----------------------------------------------------------------------------
  PROBLEM  Sparse signal recovery (compressed sensing, Example 3).

      minimize   ½ ‖C x − b‖²  +  ω ‖x‖₁,      x ∈ R^N,
      with ω = c ‖Cᵀb‖∞ (c is given; ‖Cᵀb‖∞ is the smallest ω for which
      x = 0 is a solution, so c sets ω relative to the data)

  As a variational inclusion 0 ∈ A(x) + B(x):
      B(x) = Cᵀ(C x − b)                       gradient of the least-squares term
      A    = subdifferential of ω‖·‖₁
      J(v, λ) = soft-thresholding with level λω

  Data (random, fixed by the seed):
      x_true : K entries equal to ±1 at random positions, the others 0
      C      : M × N matrix with standard normal entries (not normalized)
      b      = C x_true + noise, noise with standard deviation 0.01
  The true signal x_true is stored as prob.x_star, so the solvers also
  record ‖x_n − x_true‖ (history[:error]); the mean squared error is
  ‖x_n − x_true‖² / N.

  Lipschitz constant of B:  L = ‖C‖₂².

  Function:
    make_problem(K, M, N, c, seed)           (prob, data)
----------------------------------------------------------------------------=#


"""
    make_problem(K, M, N, c, seed) -> (prob, data)

Sparse recovery problem with K spikes, M measurements, N unknowns and
regularization parameter ω = c‖Cᵀb‖∞. All random numbers come from `seed`.
"""
function make_problem(K::Int, M::Int, N::Int, c::Float64, seed::Int)
    rng = MersenneTwister(seed)

    # True signal: K entries ±1 at distinct random positions.
    x_true    = zeros(N)
    positions = randperm(rng, N)[1:K]
    x_true[positions] = rand(rng, [-1.0, 1.0], K)

    # Measurement matrix and noisy observations.
    C     = randn(rng, M, N)
    noise = 0.01 .* randn(rng, M)
    b     = C * x_true + noise

    # Regularization parameter relative to the data.
    ω = c * norm(C' * b, Inf)

    # Operators of the inclusion.
    B(x)    = C' * (C * x - b)
    J(v, λ) = sign.(v) .* max.(abs.(v) .- λ * ω, 0.0)

    prob = Problem(name = "Compressed sensing (K=$K, M=$M, N=$N)",
                   B = B, J = J, x_star = x_true)
    data = (K = K, M = M, N = N, c = c, ω = ω, x_true = x_true, positions = positions,
            L = opnorm(C)^2)
    return prob, data
end
