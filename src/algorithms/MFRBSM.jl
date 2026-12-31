#=----------------------------------------------------------------------------
  MFRBSM  |  Modified forward-reflected-backward splitting method
          |  D. Van Hieu, P. K. Anh, L. D. Muu. Modified forward-backward
          |  splitting method for variational inclusions. 4OR 19 (2021),
          |  127–151. Algorithm 3.1.
          |  DOI: 10.1007/s10288-020-00440-3

  sol = solve_MFRBSM(prob, x_m1, x0, para, opt)
        starting points x_{−1}, x_0  (in the experiments x_{−1} = x_0)

  Initialization   compute B(x_{−1}) and B(x_0)
  Step 1           x_{n+1} = J_{λ_n A}(x_n − λ_n B(x_n) − λ_{n−1}(B(x_n) − B(x_{n−1})))
  Step 2           λ_{n+1} = min{ λ_n, μ‖x_{n+1} − x_n‖ / ‖B(x_{n+1}) − B(x_n)‖ }
                   λ_{n+1} = λ_n   if B(x_{n+1}) = B(x_n)

  Each iteration uses one resolvent and one new evaluation of B.
  The stepsizes are nonincreasing.
----------------------------------------------------------------------------=#

function solve_MFRBSM(prob::Problem, x_m1, x0, para::MFRBSM_Params, opt::Options)::Solution

    # ---- Parameters ---------------------------------------------------------
    μ   = para.μ         # stepsize factor
    λ0  = para.λ0        # initial stepsize λ₀
    λm1 = para.λm1       # initial stepsize λ₋₁

    # Conditions of Algorithm 3.1
    @assert 0 < μ < 0.5      "μ must lie in (0, 1/2)"
    @assert λ0 > 0           "λ₀ must be positive"
    @assert λm1 > 0          "λ₋₁ must be positive"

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
    x       = copy(x0)                     # x_n
    Bx_prev = prob.B(x_m1)                 # B(x_{n−1})
    Bx      = prob.B(x)                    # B(x_n)
    λ_prev  = λm1                          # λ_{n−1}
    λ       = λ0                           # λ_n

    nB = 2                                 # evaluations of B (B(x_{−1}) and B(x_0) counted)
    nJ = 0                                 # evaluations of the resolvent
    iter = 0                               # iterations done
    hits = 0                               # iterations in a row with stopping value ≤ tol
    stop_reason = :maxiter

    # ---- Iterations -----------------------------------------------------------
    for n in 1:opt.maxiter

        # Step 1: forward-reflected-backward step
        v = x - λ * Bx - λ_prev * (Bx - Bx_prev)
        x_new = prob.J(v, λ)                           # x_{n+1}
        nJ = nJ + 1
        Bx_new = prob.B(x_new)                         # B(x_{n+1})
        nB = nB + 1

        # Step 2: stepsize for the next iteration
        dB = prob.norm(Bx_new - Bx)                    # ‖B(x_{n+1}) − B(x_n)‖
        if dB > 0
            λ_next = min(λ, μ * prob.norm(x_new - x) / dB)
        else
            λ_next = λ
        end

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
        x       = x_new
        Bx_prev = Bx
        Bx      = Bx_new
        λ_prev  = λ
        λ       = λ_next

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
        solver      = "MFRBSM",
        problem     = prob.name,
        x           = x,
        iter        = iter,
        time        = run_time,
        converged   = (stop_reason == :tolerance),
        stop_reason = stop_reason,
        evals_B     = nB,
        evals_J     = nJ,
        params      = Dict(:μ => μ, :λ0 => λ0, :λm1 => λm1,
                           :rule => opt.rule, :tol => opt.tol),
        history     = Dict(:stop => hist_stop, :error => hist_error, :step => hist_step),
    )
end
