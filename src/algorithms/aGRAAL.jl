#=----------------------------------------------------------------------------
  aGRAAL  |  Adaptive golden ratio algorithm
          |  Y. Malitsky. Golden ratio algorithms for variational
          |  inequalities. Mathematical Programming 184 (2020), 383–410.
          |  Adaptive version (aGRAAL).
          |  DOI: 10.1007/s10107-019-01416-w

  sol = solve_aGRAAL(prob, x0, para, opt)
        starting point x_0

  Initialization   z_0 = x_0,   z_1 = J_{λ_0 A}(z_0 − λ_0 B(z_0)),
                   z̄_0 = z_1,   θ_0 = 1,   ρ = 1/φ + 1/φ²
  Step 1           λ_n     = min{ ρ λ_{n−1},
                                  φ θ_{n−1} ‖z_n − z_{n−1}‖² / (4 λ_{n−1} ‖B(z_n) − B(z_{n−1})‖²),
                                  λ_max }
  Step 2           z̄_n     = ((φ − 1) z_n + z̄_{n−1}) / φ
                   z_{n+1} = J_{λ_n A}(z̄_n − λ_n B(z_n))
  Step 3           θ_n     = φ λ_n / λ_{n−1}

  The middle term of Step 1 is left out when B(z_n) = B(z_{n−1}).
  Each iteration uses one resolvent and one new evaluation of B.
  The stopping test and the returned point use the iterates z_n.
----------------------------------------------------------------------------=#

function solve_aGRAAL(prob::Problem, x0, para::aGRAAL_Params, opt::Options)::Solution

    # ---- Parameters ---------------------------------------------------------
    φ     = para.φ           # golden ratio parameter
    λ0    = para.λ0          # initial stepsize
    λ_max = para.λ_max       # upper bound of the stepsize
    ρ     = 1/φ + 1/φ^2      # factor of the stepsize increase

    # Conditions of aGRAAL
    @assert 1 < φ <= (1 + sqrt(5)) / 2   "φ must lie in (1, (1+√5)/2]"
    @assert λ0 > 0                       "λ₀ must be positive"
    @assert λ_max > 0                    "λ_max must be positive"

    # ---- History at the starting point (n = 0), before the timer -------------
    hist_stop  = Float64[]
    hist_error = Float64[]
    hist_step  = Float64[]                 # stepsize used at iteration n = 1, 2, ...
    if opt.history
        push!(hist_stop, initial_stopping_value(opt, prob, x0))
        if prob.x_star !== nothing
            push!(hist_error, prob.norm(x0 - prob.x_star))
        end
    end

    # Timer: only the work of the method is timed. The clock is paused while
    # the stopping value is computed and the history is recorded.
    elapsed = 0                            # timed nanoseconds so far
    clock   = time_ns()                    # start of the run (monotonic, high-resolution clock)

    # ---- Initialization -------------------------------------------------------
    z_prev  = copy(x0)                     # z_{n−1}  (z_0)
    Bz_prev = prob.B(z_prev)               # B(z_{n−1})
    z       = prob.J(z_prev - λ0 * Bz_prev, λ0)   # z_n  (z_1)
    Bz      = prob.B(z)                    # B(z_n)
    z_bar   = copy(z)                      # z̄_{n−1}  (z̄_0 = z_1)
    λ_prev  = λ0                           # λ_{n−1}
    θ       = 1.0                          # θ_{n−1}  (θ_0 = 1)

    nB = 2                                 # evaluations of B (B(z_0) and B(z_1) counted)
    nJ = 1                                 # evaluations of the resolvent (z_1 counted)
    iter = 0                               # iterations done
    hits = 0                               # iterations in a row with stopping value ≤ tol
    stop_reason = :maxiter

    # ---- Iterations -----------------------------------------------------------
    for n in 1:opt.maxiter

        # Step 1: stepsize
        dB2 = prob.norm(Bz - Bz_prev)^2                # ‖B(z_n) − B(z_{n−1})‖²
        if dB2 > 0
            candidate = φ * θ / (4 * λ_prev) * prob.norm(z - z_prev)^2 / dB2
        else
            candidate = Inf
        end
        λ = min(ρ * λ_prev, candidate, λ_max)          # λ_n

        # Step 2: golden ratio average and resolvent step
        z_bar  = ((φ - 1) * z + z_bar) / φ             # z̄_n
        z_new  = prob.J(z_bar - λ * Bz, λ)             # z_{n+1}
        nJ = nJ + 1
        Bz_new = prob.B(z_new)                         # B(z_{n+1})
        nB = nB + 1

        # Step 3
        θ = φ * λ / λ_prev                             # θ_n

        elapsed = elapsed + (time_ns() - clock)        # pause the clock

        # Stopping value and history (not timed)
        stop_value = stopping_value(opt, prob, z_new, z)
        iter = n
        if opt.history
            push!(hist_stop, stop_value)
            push!(hist_step, λ)
            if prob.x_star !== nothing
                push!(hist_error, prob.norm(z_new - prob.x_star))
            end
        end

        # Values for the next iteration
        λ_prev  = λ
        z_prev  = z
        Bz_prev = Bz
        z       = z_new
        Bz      = Bz_new

        # Stopping test
        if stop_value <= opt.tol
            hits = hits + 1
        else
            hits = 0
        end
        if hits >= opt.consecutive
            stop_reason = :tolerance
            break
        end

        clock = time_ns()                              # resume the clock
    end

    run_time = elapsed / 1e9               # timed work of the method, in seconds

    # ---- Output ---------------------------------------------------------------
    return Solution(
        solver      = "aGRAAL",
        problem     = prob.name,
        x           = z,
        iter        = iter,
        time        = run_time,
        converged   = (stop_reason == :tolerance),
        stop_reason = stop_reason,
        evals_B     = nB,
        evals_J     = nJ,
        params      = Dict(:φ => φ, :λ0 => λ0, :λ_max => λ_max, :ρ => ρ,
                           :rule => opt.rule, :tol => opt.tol),
        history     = Dict(:stop => hist_stop, :error => hist_error, :step => hist_step),
    )
end
