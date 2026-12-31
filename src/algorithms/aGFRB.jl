#=----------------------------------------------------------------------------
  aGFRB |  Generalized forward-reflected-backward method with an
        |  adaptive stepsize (growth and resets)
        |  S. Soe, V. Vetrivel, J.-C. Yao. On generalized
        |  forward-reflected-backward method for monotone inclusion problems.
        |  arXiv:2509.02005v2 (2026), Algorithm 1.

  sol = solve_aGFRB(prob, x_m1, x0, x1, para, opt)
        starting points x_{−1}, x_0, x_1  (in the experiments all equal)

  Initialization   compute B(x_{−1}), B(x_0) and B(x_1)
  Step 1 (8)       λ_k = c₁‖x_{k−1} − x_k‖ / ‖B x_{k−1} − B x_k‖
                         if ‖B x_{k−1} − B x_k‖ > (c₂/λ_{k−1}) ‖x_{k−1} − x_k‖,
                   λ_k = (1 + γ_{k−1}) λ_{k−1}   otherwise
  Step 2 (9)       x_{k+1} = J_{λ_k A}( (1 − α) x_k + α x_{k−1} − λ_k B x_k
                                        − λ_{k−1}(1 + δ)(B x_k − B x_{k−1})
                                        + λ_{k−2} δ (B x_{k−1} − B x_{k−2}) )

  Conditions: 0 ≤ α < 1, ε > 0, 0 < c₁ < c₂ < (1 − ε − α)/(2|δ| + 2),
  λ_{−1}, λ_0 > 0, γ_k ≥ 0 with Σ γ_k < ∞. No Lipschitz constant is needed.
  Each iteration uses one resolvent and one new evaluation of B.
  The iteration counter is n = k, and x_new = x_{k+1}.
----------------------------------------------------------------------------=#

function solve_aGFRB(prob::Problem, x_m1, x0, x1, para::aGFRB_Params, opt::Options)::Solution

    # ---- Parameters ---------------------------------------------------------
    α  = para.α          # averaging parameter α
    δ  = para.δ          # parameter δ
    ε  = para.ε          # small constant in the bound on c₂
    c1 = para.c1         # stepsize factor c₁
    c2 = para.c2         # threshold factor c₂
    γ  = para.γ          # sequence γ_k
    λ0  = para.λ0        # initial stepsize λ_0
    λm1 = para.λm1       # initial stepsize λ_{−1}

    # Conditions of Algorithm 1
    @assert 0 <= α < 1                                  "α must lie in [0, 1)"
    @assert ε > 0                                       "ε must be positive"
    @assert 0 < c1 < c2 < (1 - ε - α) / (2abs(δ) + 2)  "need 0 < c₁ < c₂ < (1 − ε − α)/(2|δ| + 2)"
    @assert λ0 > 0 && λm1 > 0                           "λ_0 and λ_{−1} must be positive"
    @assert all(γ(k) >= 0 for k in 0:opt.maxiter)       "γ_k must be nonnegative"

    # ---- History at the starting point (n = 0), before the timer -------------
    hist_stop  = Float64[]
    hist_error = Float64[]
    hist_step  = Float64[]                 # stepsize used at iteration n = 1, 2, ...
    if opt.history
        push!(hist_stop, initial_stopping_value(opt, prob, x1))
        if prob.x_star !== nothing
            push!(hist_error, prob.norm(x1 - prob.x_star))
        end
    end

    # Timer: only the work of the method is timed. The clock is paused while
    # the stopping value is computed and the history is recorded.
    elapsed = 0                            # timed nanoseconds so far
    clock   = time_ns()                    # start of the run (monotonic, high-resolution clock)

    # ---- Initialization -------------------------------------------------------
    x_prev   = copy(x0)                    # x_{k−1}
    x        = copy(x1)                    # x_k
    Bx_older = prob.B(x_m1)                # B(x_{k−2})
    Bx_prev  = prob.B(x_prev)              # B(x_{k−1})
    Bx       = prob.B(x)                   # B(x_k)
    λ_older  = λm1                         # λ_{k−2}
    λ_prev   = λ0                          # λ_{k−1}

    nB = 3                                 # evaluations of B (three starting points counted)
    nJ = 0                                 # evaluations of the resolvent
    iter = 0                               # iterations done
    hits = 0                               # iterations in a row with stopping value ≤ tol
    stop_reason = :maxiter

    # ---- Iterations -----------------------------------------------------------
    for n in 1:opt.maxiter

        # Step 1: stepsize λ_k by rule (8)
        dx = prob.norm(x_prev - x)                     # ‖x_{k−1} − x_k‖
        dB = prob.norm(Bx_prev - Bx)                   # ‖B x_{k−1} − B x_k‖
        if dB > (c2 / λ_prev) * dx
            λ = c1 * dx / dB
        else
            λ = (1 + γ(n - 1)) * λ_prev
        end

        # Step 2: iteration (9)
        v = (1 - α) * x + α * x_prev - λ * Bx -
            λ_prev * (1 + δ) * (Bx - Bx_prev) +
            λ_older * δ * (Bx_prev - Bx_older)
        x_new = prob.J(v, λ)                           # x_{k+1}
        nJ = nJ + 1
        Bx_new = prob.B(x_new)                         # B(x_{k+1})
        nB = nB + 1

        elapsed = elapsed + (time_ns() - clock)        # pause the clock

        # Stopping value and history (not timed)
        stop_value = stopping_value(opt, prob, x_new, x)
        iter = n
        if opt.history
            push!(hist_stop, stop_value)
            push!(hist_step, λ)
            if prob.x_star !== nothing
                push!(hist_error, prob.norm(x_new - prob.x_star))
            end
        end

        # Values for the next iteration
        x_prev   = x
        x        = x_new
        Bx_older = Bx_prev
        Bx_prev  = Bx
        Bx       = Bx_new
        λ_older  = λ_prev
        λ_prev   = λ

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
        solver      = "aGFRB",
        problem     = prob.name,
        x           = x,
        iter        = iter,
        time        = run_time,
        converged   = (stop_reason == :tolerance),
        stop_reason = stop_reason,
        evals_B     = nB,
        evals_J     = nJ,
        params      = Dict(:α => α, :δ => δ, :ε => ε, :c1 => c1, :c2 => c2,
                           :γ => γ.(0:2), :λ0 => λ0, :λm1 => λm1,
                           :rule => opt.rule, :tol => opt.tol),
        history     = Dict(:stop => hist_stop, :error => hist_error, :step => hist_step),
    )
end
