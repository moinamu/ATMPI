#=----------------------------------------------------------------------------
  ATMPI  |  Adaptive Tseng-type method with averaging and extrapolation
         |  from the past.
         |  Proposed method, Algorithm 1 of the paper.

  sol = solve_ATMPI(prob, x0, x1, y0, para, opt)
        starting points x_0, x_1, y_0  (in the experiments x_0 = x_1 = y_0)

  Initialization   compute and store B(y_0)
  Step 1           w_n     = x_n + θ (x_n − x_{n−1})
                   y_n     = J_{λ_n A}(w_n − λ_n B(y_{n−1}))
  Step 2           x_{n+1} = y_n + λ_n (B(y_{n−1}) − B(y_n))
  Step 3           λ_{n+1} = min{ μ‖y_n − y_{n−1}‖ / ‖B(y_n) − B(y_{n−1})‖,
                                  (1 + α_n) λ_n + β_n }
                   λ_{n+1} = (1 + α_n) λ_n + β_n   if B(y_n) = B(y_{n−1})

  Each iteration uses one resolvent and one new evaluation of B; the value
  B(y_{n−1}) is stored from the previous iteration.
  The returned point is the main iterate x_{n+1}, and the stopping test uses it
  too, except for the rule :gap, which is evaluated at y_n.
  If prob.gap is given, the gap at y_n and at the weighted average
  ȳ_{1,n} = Σ λ_k y_k / Σ λ_k is recorded (not timed).
----------------------------------------------------------------------------=#

function solve_ATMPI(prob::Problem, x0, x1, y0, para::ATMPI_Params, opt::Options)::Solution

    # ---- Parameters ---------------------------------------------------------
    θ  = para.θ          # averaging parameter
    μ  = para.μ          # stepsize factor
    λ1 = para.λ1         # initial stepsize
    α  = para.α          # sequence α_n
    β  = para.β          # sequence β_n

    # Conditions of Algorithm 1
    @assert -1 < θ <= 0                           "θ must lie in (−1, 0]"
    @assert 0 < μ < sqrt((1 + θ) / (2 * (2 + θ))) "μ must lie in (0, √((1+θ)/(2(2+θ))))"
    @assert λ1 > 0                                "λ₁ must be positive"
    @assert all(α(n) >= 0 for n in 1:opt.maxiter) "α_n must be nonnegative"
    @assert all(β(n) >= 0 for n in 1:opt.maxiter) "β_n must be nonnegative"

    # ---- History at the starting point (n = 0), before the timer -------------
    hist_stop  = Float64[]
    hist_error = Float64[]
    hist_step  = Float64[]                 # stepsize used at iteration n = 1, 2, ...
    hist_gap_last = Float64[]              # gap at y_n          (if prob.gap is given)
    hist_gap_avg  = Float64[]              # gap at ȳ_{1,n}      (if prob.gap is given)
    y_sum = zero(y0)                       # Σ λ_k y_k, for the weighted average
    λ_sum = 0.0                            # Σ λ_k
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
    x_prev = copy(x0)                      # x_{n−1}
    x      = copy(x1)                      # x_n
    y_prev = copy(y0)                      # y_{n−1}
    By_prev = prob.B(y_prev)               # B(y_{n−1}), stored
    λ      = λ1                            # λ_n

    nB = 1                                 # evaluations of B (B(y_0) counted)
    nJ = 0                                 # evaluations of the resolvent
    iter = 0                               # iterations done
    hits = 0                               # iterations in a row with stopping value ≤ tol
    stop_reason = :maxiter

    # ---- Iterations -----------------------------------------------------------
    for n in 1:opt.maxiter

        # Step 1: averaging and resolvent step
        w = x + θ * (x - x_prev)                       # w_n
        y = prob.J(w - λ * By_prev, λ)                 # y_n
        nJ = nJ + 1

        # Step 2: one new evaluation of B and forward correction
        By = prob.B(y)                                 # B(y_n)
        nB = nB + 1
        x_new = y + λ * (By_prev - By)                 # x_{n+1}

        # Step 3: stepsize for the next iteration
        increase = (1 + α(n)) * λ + β(n)               # (1 + α_n) λ_n + β_n
        dB = prob.norm(By - By_prev)                   # ‖B(y_n) − B(y_{n−1})‖
        if dB > 0
            λ_next = min(μ * prob.norm(y - y_prev) / dB, increase)
        else
            λ_next = increase
        end

        elapsed = elapsed + (time_ns() - clock)        # pause the clock

        # Stopping value and history (not timed)
        stop_value = stopping_value(opt, prob, opt.rule == :gap ? y : x_new, x)
        iter = n
        if opt.history
            push!(hist_stop, stop_value)
            push!(hist_step, λ)
            if prob.x_star !== nothing
                push!(hist_error, prob.norm(x_new - prob.x_star))
            end
            if prob.gap !== nothing && opt.rule != :gap
                y_sum = y_sum + λ * y                  # λ is still λ_n here
                λ_sum = λ_sum + λ
                push!(hist_gap_last, prob.gap(y))
                push!(hist_gap_avg,  prob.gap(y_sum / λ_sum))
            end
        end

        # Values for the next iteration
        x_prev  = x
        x       = x_new
        y_prev  = y
        By_prev = By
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
        solver      = "ATMPI",
        problem     = prob.name,
        x           = x,
        iter        = iter,
        time        = run_time,
        converged   = (stop_reason == :tolerance),
        stop_reason = stop_reason,
        evals_B     = nB,
        evals_J     = nJ,
        params      = Dict(:θ => θ, :μ => μ, :λ1 => λ1,
                           :α => α.(1:3), :β => β.(1:3),          # first three values
                           :rule => opt.rule, :tol => opt.tol),
        history     = Dict(:stop => hist_stop, :error => hist_error, :step => hist_step,
                           :gap_last => hist_gap_last, :gap_avg => hist_gap_avg),
    )
end
