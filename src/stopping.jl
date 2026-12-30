# =============================================================================
#  stopping.jl
#  When should an algorithm stop?
#
#  After each iteration, the algorithm computes one number, the stopping
#  value, at the new point x_{n+1}. The run stops when
#    - the stopping value is ≤ tol, or
#    - the number of iterations reaches maxiter.
#
#  Contents
#    Options                  the settings of the stopping test
#    stopping_value           the stopping value at x_{n+1}
#    initial_stopping_value   the stopping value at the starting point x_0
# =============================================================================


# ---- Options ----------------------------------------------------------------
#  Default values are the ones used in the paper.
#  Example:  opt = Options()                  # residual ≤ 1e-6, at most 20000 iterations
#            opt = Options(tol = 1e-8)        # change only the tolerance

Base.@kwdef struct Options
    rule        :: Symbol = :residual   # which stopping value to use (see below)
    tol         :: Float64 = 1e-6       # stop when the stopping value is ≤ tol
    maxiter     :: Int = 20_000         # stop after this many iterations
    history     :: Bool = true          # save the stopping value of every iteration
    consecutive :: Int = 1              # how many iterations in a row must have value ≤ tol
                                        # (1: stop at the first one; 2: two in a row)
    custom      :: Union{Function, Nothing} = nothing   # own function x -> value, for rule = :custom
end


# ---- Stopping value at x_{n+1} ----------------------------------------------
#  rule = :residual     ‖x_{n+1} − J_A(x_{n+1} − B(x_{n+1}))‖   (resolvent with λ = 1)
#  rule = :difference   ‖x_{n+1} − x_n‖
#  rule = :error        ‖x_{n+1} − x_star‖                     (x_star must be known)
#  rule = :gap          prob.gap at the output of the resolvent: y_n for ATMPI and
#                       FBF (x_{n+1} may leave the domain of A), the new
#                       iterate for the other methods
#  rule = :custom       opt.custom(x_{n+1})
#
#  The norm is prob.norm. This test is not timed: the solvers pause the clock.
#  Its evaluations of B and J are not counted in evals_B and evals_J.

function stopping_value(opt::Options, prob::Problem, x_new, x_old)::Float64

    if opt.rule == :residual
        return prob.norm(x_new - prob.J(x_new - prob.B(x_new), 1.0))
    end

    if opt.rule == :difference
        return prob.norm(x_new - x_old)
    end

    if opt.rule == :error
        if prob.x_star === nothing
            error("rule :error needs prob.x_star")
        end
        return prob.norm(x_new - prob.x_star)
    end

    if opt.rule == :gap
        if prob.gap === nothing
            error("rule :gap needs prob.gap")
        end
        return prob.gap(x_new)
    end

    if opt.rule == :custom
        if opt.custom === nothing
            error("rule :custom needs opt.custom")
        end
        return opt.custom(x_new)
    end

    error("unknown stopping rule: $(opt.rule)")
end


# ---- Stopping value at the starting point x_0 -------------------------------
#  This is the first point (n = 0) of every convergence curve.
#  It is computed before the timer of the run starts.
#  The rule :difference needs two points, so at x_0 it has no value (NaN).

function initial_stopping_value(opt::Options, prob::Problem, x0)::Float64

    if opt.rule == :difference
        return NaN
    end

    return stopping_value(opt, prob, x0, x0)
end
