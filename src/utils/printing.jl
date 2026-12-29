# =============================================================================
#  printing.jl
#  Screen output of the benchmark runs.
#    print_run_header   title before the runs on one problem
#    print_run          one line with the result of one run
#    print_summary      table with the results of all methods on one problem
#
#  These functions are called by benchmark.jl after a run, never inside an
#  algorithm, so they do not change the measured run time.
# =============================================================================


# ---- Last stopping value of a run -------------------------------------------
#  NaN if the history was not saved.

function last_stop_value(sol::Solution)::Float64
    if isempty(sol.history[:stop])
        return NaN
    end
    return sol.history[:stop][end]
end


# ---- Title before the runs on one problem -----------------------------------

function print_run_header(prob::Problem, opt::Options)
    println()
    println("="^78)
    @printf("  Problem : %s\n", prob.name)
    @printf("  Stopping: rule = %s, tol = %.1e, maxiter = %d, consecutive = %d\n",
            opt.rule, opt.tol, opt.maxiter, opt.consecutive)
    println("="^78)
end


# ---- One line per run ---------------------------------------------------------

function print_run(sol::Solution)
    @printf("  %-8s  iter = %6d   time = %8.3f s   stop = %.2e   %s\n",
            sol.solver, sol.iter, sol.time, last_stop_value(sol), sol.stop_reason)
end


# ---- Table of all runs on one problem -----------------------------------------

function print_summary(sols::Vector{Solution})
    println("-"^78)
    @printf("  %-8s %8s %10s %8s %8s %12s  %s\n",
            "Method", "Iter", "Time (s)", "#B", "#J", "Stop value", "Reason")
    println("-"^78)
    for sol in sols
        @printf("  %-8s %8d %10.3f %8d %8d %12.2e  %s\n",
                sol.solver, sol.iter, sol.time, sol.evals_B, sol.evals_J,
                last_stop_value(sol), sol.stop_reason)
    end
    println("-"^78)
end
