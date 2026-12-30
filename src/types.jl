# =============================================================================
#  types.jl
#  Data types shared by all algorithms.
#    Problem   input of an algorithm: one instance of 0 ∈ A(x) + B(x)
#    Solution  output of an algorithm: the result of one run
# =============================================================================


# ---- Problem ----------------------------------------------------------------
#  Fields with a default value are optional.

Base.@kwdef struct Problem
    name   :: String                          # problem name, used in tables and logs
    B      :: Function                        # forward operator, x -> B(x)
    J      :: Function                        # resolvent of A, (v, λ) -> J_{λA}(v)
    inner  :: Function = LinearAlgebra.dot    # inner product ⟨x, y⟩
    norm   :: Function = LinearAlgebra.norm   # norm ‖x‖
    x_star :: Any      = nothing              # reference solution; nothing if unknown
    gap    :: Any      = nothing              # gap function y -> G(y); nothing if not used
end


# ---- Solution ---------------------------------------------------------------

Base.@kwdef struct Solution
    solver      :: String                          # method name, e.g. "ATMPI"
    problem     :: String                          # problem name
    x           :: Any                             # last iterate
    iter        :: Int                             # number of iterations
    time        :: Float64                         # wall-clock time of the method (s), stopping test not included
    converged   :: Bool                            # true if the stopping rule was met
    stop_reason :: Symbol                          # :tolerance or :maxiter
    evals_B     :: Int                             # evaluations of B by the method
    evals_J     :: Int                             # evaluations of the resolvent by the method
    params      :: Dict{Symbol, Any}               # parameters of the run
    history     :: Dict{Symbol, Vector{Float64}}   # per-iteration values (see below)
end

#  history[:stop]   stopping value at n = 0, 1, ..., iter (entry 1: starting point)
#  history[:error]  ‖x_n − x_star‖ at n = 0, 1, ..., iter (only if x_star is given)
#  history[:gap_last], history[:gap_avg]
#                   ATMPI only, if prob.gap is given and the rule is not :gap: the gap at y_n and at the
#                   weighted average ȳ_{1,n} = Σ λ_k y_k / Σ λ_k, for n = 1, ..., iter
#  history[:step]   stepsize used at n = 1, ..., iter (adaptive methods only)
#
#  Evaluations made by the stopping test are not counted in evals_B and evals_J.


"""
    with_time(sol, t)

Copy of the solution `sol` with the run time replaced by `t`. Used to report
the median time of repeated runs (the iterates are the same in every run).
"""
with_time(sol::Solution, t) = Solution(
    solver = sol.solver, problem = sol.problem, x = sol.x, iter = sol.iter,
    time = t, converged = sol.converged, stop_reason = sol.stop_reason,
    evals_B = sol.evals_B, evals_J = sol.evals_J,
    params = sol.params, history = sol.history)
