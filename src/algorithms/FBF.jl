#=----------------------------------------------------------------------------
  FBF  |  Forward-backward-forward method (Tseng's method)
       |  P. Tseng. A modified forward-backward splitting method for maximal
       |  monotone mappings. SIAM Journal on Control and Optimization 38
       |  (2000), 431–446.
       |  DOI: 10.1137/S0363012998338806

  sol = solve_FBF(prob, x0, para, opt)
        starting point x_0

  Step 1           y_n     = J_{λA}(x_n − λ B(x_n))
  Step 2           x_{n+1} = y_n + λ (B(x_n) − B(y_n))

  Fixed stepsize λ with 0 < λ < 1/L; this bound is checked in benchmark.jl,
  where L is known.
  Each iteration uses one resolvent and two evaluations of B.
----------------------------------------------------------------------------=#

function solve_FBF(prob::Problem, x0, para::FBF_Params, opt::Options)::Solution

    # ---- Parameters ---------------------------------------------------------
    λ = para.λ           # fixed stepsize

    # Condition that does not need L
    @assert λ > 0        "λ must be positive"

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
    x = copy(x0)                           # x_n

    nB = 0                                 # evaluations of B
    nJ = 0                                 # evaluations of the resolvent
    iter = 0                               # iterations done
    hits = 0                               # iterations in a row with stopping value ≤ tol
    stop_reason = :maxiter

    # ---- Iterations -----------------------------------------------------------
    for n in 1:opt.maxiter

        # Step 1: forward-backward step
        Bx = prob.B(x)                                 # B(x_n)
        nB = nB + 1
        y = prob.J(x - λ * Bx, λ)                      # y_n
        nJ = nJ + 1

        # Step 2: forward correction
        By = prob.B(y)                                 # B(y_n)
        nB = nB + 1
        x_new = y + λ * (Bx - By)                      # x_{n+1}

        elapsed = elapsed + (time_ns() - clock)        # pause the clock

        # Stopping value and history (not timed)
        stop_value = stopping_value(opt, prob, opt.rule == :gap ? y : x_new, x)
        iter = n
        if opt.history
            push!(hist_stop, stop_value)
            if prob.x_star !== nothing
                push!(hist_error, prob.norm(x_new - prob.x_star))
            end
        end

        # Values for the next iteration
        x = x_new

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
        solver      = "FBF",
        problem     = prob.name,
        x           = x,
        iter        = iter,
        time        = run_time,
        converged   = (stop_reason == :tolerance),
        stop_reason = stop_reason,
        evals_B     = nB,
        evals_J     = nJ,
        params      = Dict(:λ => λ, :rule => opt.rule, :tol => opt.tol),
        history     = Dict(:stop => hist_stop, :error => hist_error),
    )
end
