#=----------------------------------------------------------------------------
  GFRB  |  Generalized forward-reflected-backward method
        |  V. D. Nguyen. A generalization of the forward-reflected-backward
        |  splitting method for monotone inclusions. Optimization 75 (2026),
        |  983–1005. Corollary 3.1.
        |  DOI: 10.1080/02331934.2024.2444628

  sol = solve_GFRB(prob, x_m2, x_m1, x0, para, opt)
        starting points x_{−2}, x_{−1}, x_0  (in the experiments all equal)

  Initialization   compute B(x_{−2}), B(x_{−1}) and B(x_0)
  Step 1           x_{n+1} = J_{γA}( (1 − a) x_n + a x_{n−1}
                                     − γ ( (b + 2) B(x_n) − (2b + 1) B(x_{n−1}) + b B(x_{n−2}) ) )

  Fixed stepsize γ with 0 < γ < (1 − a)/(2L(1 + |b|)); this bound is checked
  in benchmark.jl, where L is known.
  Each iteration uses one resolvent and one new evaluation of B.
----------------------------------------------------------------------------=#

function solve_GFRB(prob::Problem, x_m2, x_m1, x0, para::GFRB_Params, opt::Options)::Solution

    # ---- Parameters ---------------------------------------------------------
    a = para.a           # parameter a
    b = para.b           # parameter b
    γ = para.γ           # fixed stepsize

    # Conditions of Corollary 3.1 that do not need L
    @assert 0 <= a < 1   "a must lie in [0, 1)"
    @assert γ > 0        "γ must be positive"

    # ---- History at the starting point (n = 0), before the timer -------------
    hist_stop  = Float64[]
    hist_error = Float64[]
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
    x_prev   = copy(x_m1)                  # x_{n−1}
    x        = copy(x0)                    # x_n
    Bx_older = prob.B(x_m2)                # B(x_{n−2})
    Bx_prev  = prob.B(x_prev)              # B(x_{n−1})
    Bx       = prob.B(x)                   # B(x_n)

    nB = 3                                 # evaluations of B (three starting points counted)
    nJ = 0                                 # evaluations of the resolvent
    iter = 0                               # iterations done
    hits = 0                               # iterations in a row with stopping value ≤ tol
    stop_reason = :maxiter

    # ---- Iterations -----------------------------------------------------------
    for n in 1:opt.maxiter

        # Step 1: generalized forward-reflected-backward step
        v = (1 - a) * x + a * x_prev -
            γ * ((b + 2) * Bx - (2b + 1) * Bx_prev + b * Bx_older)
        x_new = prob.J(v, γ)                           # x_{n+1}
        nJ = nJ + 1
        Bx_new = prob.B(x_new)                         # B(x_{n+1})
        nB = nB + 1

        elapsed = elapsed + (time_ns() - clock)        # pause the clock

        # Stopping value and history (not timed)
        stop_value = stopping_value(opt, prob, x_new, x)
        iter = n
        if opt.history
            push!(hist_stop, stop_value)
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
        solver      = "GFRB",
        problem     = prob.name,
        x           = x,
        iter        = iter,
        time        = run_time,
        converged   = (stop_reason == :tolerance),
        stop_reason = stop_reason,
        evals_B     = nB,
        evals_J     = nJ,
        params      = Dict(:a => a, :b => b, :γ => γ,
                           :rule => opt.rule, :tol => opt.tol),
        history     = Dict(:stop => hist_stop, :error => hist_error),
    )
end
