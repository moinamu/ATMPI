#=----------------------------------------------------------------------------
  PROBLEM  Matrix game on two unit simplices (Example for the gap rate).

      min_{u ∈ Δ_p}  max_{v ∈ Δ_q}  uᵀ P v,
      Δ_p = {u ∈ R^p : u ≥ 0, Σ u_i = 1}.

  As a variational inclusion 0 ∈ A(x) + B(x) with x = (u, v):
      C = Δ_p × Δ_q,   A = N_C (normal cone of C),
      B(u, v) = (P v, −Pᵀ u)     monotone (skew) and ‖P‖₂-Lipschitz, but not
                                 strongly monotone,
      J(z, λ) = projection of z onto C (for every λ > 0).

  With D = C, the graph gap of the paper is the duality gap
      G_D(u, v) = max_j (Pᵀ u)_j − min_i (P v)_i,     (u, v) ∈ C.

  Data: P with entries uniform in [−1, 1]; starting point x0 = (u0, v0) with
  u0, v0 random points of the simplices. All random numbers come from `seed`.

  Functions:
    make_problem(p, q, seed)     (prob, data)
    project_simplex(z)           projection of z onto the unit simplex
----------------------------------------------------------------------------=#


"""
    project_simplex(z)

Projection of the vector z onto the unit simplex {u ≥ 0, Σ u_i = 1}
(sort-based method): u_i = max(z_i − τ, 0) with the threshold τ chosen so
that the entries sum to one.
"""
function project_simplex(z)
    s = sort(z; rev = true)
    total = 0.0
    τ = 0.0
    for k in 1:length(s)
        total = total + s[k]
        t = (total - 1) / k
        if s[k] - t > 0
            τ = t                      # the last k with s_k > (s_1 + … + s_k − 1)/k
        end
    end
    return max.(z .- τ, 0.0)
end


"""
    make_problem(p, q, seed) -> (prob, data)

Matrix game with a p × q payoff matrix P. `data` contains P, the Lipschitz
constant L = ‖P‖₂, the starting point x0 and R2 = max_{z ∈ C} ‖x0 − z‖²
(used in the bound of the constant-stepsize corollary).
"""
function make_problem(p::Int, q::Int, seed::Int)
    rng = MersenneTwister(seed)
    P = 2 .* rand(rng, p, q) .- 1

    u_part(x) = view(x, 1:p)
    v_part(x) = view(x, p+1:p+q)

    B(x)    = vcat(P * v_part(x), -(P' * u_part(x)))
    J(z, λ) = vcat(project_simplex(u_part(z)), project_simplex(v_part(z)))
    gap(x)  = maximum(P' * u_part(x)) - minimum(P * v_part(x))

    # Starting point: random points of the two simplices.
    u0 = rand(rng, p);  u0 = u0 / sum(u0)
    v0 = rand(rng, q);  v0 = v0 / sum(v0)
    x0 = vcat(u0, v0)

    # max over C of ‖x0 − z‖²: attained at a vertex (e_i, e_j) of C.
    R2 = (sum(abs2, u0) + 1 - 2minimum(u0)) + (sum(abs2, v0) + 1 - 2minimum(v0))

    prob = Problem(name = "Matrix game (p=$p, q=$q)", B = B, J = J, gap = gap)
    data = (p = p, q = q, P = P, L = opnorm(P), x0 = x0, R2 = R2)
    return prob, data
end
