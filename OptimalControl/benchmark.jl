#=----------------------------------------------------------------------------
  BENCHMARK  Compare the methods on the optimal control problem (Example 4).
  Run:   julia OptimalControl/benchmark.jl

  Setup:
    - Problem: minimize −x₁(2) + x₂(2)² with x₁' = x₂, x₂' = u, x(0) = 0,
      −1 ≤ u ≤ 1, discretized with N intervals (problem.jl).
    - Cases N = 100, 200, 500, 1000; norm ‖u‖_h = √h ‖u‖₂, h = 2/N.
    - Starting point u0 with entries uniform in [−1, 1], one per case with
      its own fixed seed, shared by all methods; every starting point of a
      method equals u0.
    - Stopping rule: ‖u − J_1(u − B(u))‖_h ≤ 1e-6, at most 20 000 iterations;
      the test is evaluated at every iteration, but its cost is not timed.
    - Timing: one BLAS thread; every run is repeated 5 times and the median
      time is reported.
    - Parameters: Section 5 of the paper (parameters.jl); GFRB γ = 0.25/L and
      FBF λ = 0.5/L with L = 2T = 4.
    - Reported: iterations, run time, objective value, residual history and
      the computed control (tables.jl, figures.jl).

  Execution:
    Step 1. Load the common code and the problem.
    Step 2. Set the cases, the stopping rule, the methods and the output folder.
    Step 3. Record the setup and print it.
    Step 4. Warm-up (compilation time is not measured).
    Step 5. For every case:
              5a. build the problem and the starting point u0;
              5b. check the stepsizes of GFRB and FBF;
              5c. save the case information;
              5d. run every method once from u0;
              5e. determine the status and the objective value of every run;
              5f. print the result and save the results file.
    Step 6. Write the log and report where the results are saved.
----------------------------------------------------------------------------=#


# ---- Step 1: load the code --------------------------------------------------
include("../src/include.jl")
include("problem.jl")


# ---- Step 2: cases, stopping rule, methods, output folder -------------------

# Cases (number of control intervals). Each case has its own seed for u0.
cases = [
    (name = "N = 100",  N = 100,  seed = 1),
    (name = "N = 200",  N = 200,  seed = 2),
    (name = "N = 500",  N = 500,  seed = 3),
    (name = "N = 1000", N = 1000, seed = 4),
]

# Stopping rule: residual ≤ 1e-6 or at most 20 000 iterations (values of Options()).
opt = Options()

# Timing: one BLAS thread for every method, and each run is repeated
# `repeats` times; the reported time is the median of the run times.
BLAS.set_num_threads(1)
repeats = 5

# Fixed stepsizes of GFRB and FBF, computed from the Lipschitz constant L.
gfrb_params(L) = GFRB_Params(γ = 0.25 / L)
fbf_params(L)  = FBF_Params(λ = 0.5 / L)

# Methods of the comparison: name => how to run it from u0.
# The order is the order of the tables and figures. To add a method, add one line.
runs = [
    "ATMPI"  => (prob, x0, L, opt) -> solve_ATMPI( prob, x0, x0, x0, ATMPI_Params(),  opt),  # x₀, x₁, y₀
    "MFRBSM" => (prob, x0, L, opt) -> solve_MFRBSM(prob, x0, x0,     MFRBSM_Params(), opt),  # x₋₁, x₀
    "aGRAAL" => (prob, x0, L, opt) -> solve_aGRAAL(prob, x0,         aGRAAL_Params(), opt),  # x₀
    "GFRB"   => (prob, x0, L, opt) -> solve_GFRB(  prob, x0, x0, x0, gfrb_params(L),  opt),  # x₋₂, x₋₁, x₀
    "FBF"    => (prob, x0, L, opt) -> solve_FBF(   prob, x0,         fbf_params(L),   opt),  # x₀
    "aGFRB"  => (prob, x0, L, opt) -> solve_aGFRB( prob, x0, x0, x0, aGFRB_Params(),  opt),  # x₋₁, x₀, x₁
]
methods = [name for (name, run) in runs]

# One output folder per benchmark execution, named by date and time.
run_id        = Dates.format(now(), "yyyymmdd_HHMMSS")
output_folder = joinpath(@__DIR__, "results", run_id)
output_file   = joinpath(output_folder, "benchmark.jld2")
log_file      = joinpath(output_folder, "log.txt")


# ---- Step 3: record and print the setup -------------------------------------

# Parameters as text (functions such as α_n cannot be stored in the results file).
p = ATMPI_Params()
atmpi_text  = @sprintf("θ = %g, μ = %.4f, λ1 = %g, α_n = β_n = 1/(n+1)^1.001", p.θ, p.μ, p.λ1)
q = MFRBSM_Params()
mfrbsm_text = @sprintf("μ = %g, λ0 = λ-1 = %g", q.μ, q.λ0)
r = aGRAAL_Params()
agraal_text = @sprintf("φ = %g, λ0 = %g, λ_max = %g", r.φ, r.λ0, r.λ_max)
g = aGFRB_Params()
agfrb_text  = @sprintf("α = %g, δ = %g, ε = %g, c₁ = %.4f, c₂ = %.4f, γ_k = 0.1/k^1.001, λ0 = λ-1 = %g",
                       g.α, g.δ, g.ε, g.c1, g.c2, g.λ0)

setup = Dict(
    "problem"        => "optimal_control (quadratic terminal cost)",
    "cases"          => cases,
    "methods"        => methods,
    "norm"           => "‖u‖_h = √h ‖u‖₂, h = T/N, T = 2",
    "initial_point"  => "u0 uniform in [−1, 1], seed of the case, shared by all methods",
    "stopping"       => "‖u − J_A(u − B(u))‖_h ≤ tol (stopping test not timed)",
    "tolerance"      => opt.tol,
    "max_iterations" => opt.maxiter,
    "consecutive"    => opt.consecutive,
    "timing"         => "median of $(repeats) runs; one BLAS thread; stopping test not timed",
    "ATMPI"          => atmpi_text,
    "MFRBSM"         => mfrbsm_text,
    "aGRAAL"         => agraal_text,
    "aGFRB"          => agfrb_text,
    "GFRB"           => "a = 0, b = 0.5, γ = 0.25/L, L = 4",
    "FBF"            => "λ = 0.5/L, L = 4",
    "julia_version"  => string(VERSION),
    "date"           => run_id,
)

println("Problem: optimal control, T = 2")
println("Cases: N = ", [c.N for c in cases])
@printf("Stopping: residual ≤ %.1e | Max iterations: %d\n", opt.tol, opt.maxiter)
println("ATMPI : ", atmpi_text)
println("MFRBSM: ", mfrbsm_text)
println("aGRAAL: ", agraal_text)
println("aGFRB : ", agfrb_text)
println("GFRB  : a = 0, b = 0.5, γ = 0.25/L")
println("FBF   : λ = 0.5/L")
println("\nResults folder: ", output_folder)


# ---- Step 4: warm-up --------------------------------------------------------
let
    prob, data = make_problem(10)
    u0 = 2 .* rand(MersenneTwister(0), 10) .- 1
    for (name, run) in runs
        run(prob, u0, data.L, Options(maxiter = 5))
    end
end


# ---- Step 5: run every method on every case ---------------------------------
results = Dict{String, Any}[]                 # one entry per case

for c in 1:length(cases)

    case = cases[c]

    # 5a. Build the problem and the starting point (fixed seed of this case).
    prob, data = make_problem(case.N)
    u0 = 2 .* rand(MersenneTwister(case.seed), case.N) .- 1
    L  = data.L

    # 5b. Conditions on the fixed stepsizes of GFRB and FBF.
    gfrb = gfrb_params(L)
    fbf  = fbf_params(L)
    @assert gfrb.γ < (1 - gfrb.a) / (2 * L * (1 + abs(gfrb.b)))   "GFRB: γ violates Corollary 3.1"
    @assert fbf.λ < 1 / L                                         "FBF: λ must be smaller than 1/L"

    # 5c. Save the case information.
    push!(results, Dict{String, Any}(
        "case" => case.name,
        "N"    => case.N,
        "h"    => data.h,
        "seed" => case.seed,
        "L"    => L,
        "x0"   => u0,
    ))

    print_run_header(prob, opt)
    @printf("  h = %.4g | L = %g | GFRB γ = %.4g | FBF λ = %.4g\n", data.h, L, gfrb.γ, fbf.λ)

    sols = Solution[]
    for (method, run) in runs

        # 5d. Run the method `repeats` times from u0. The iterates are the
        #     same in every run; the reported time is the median.
        times = Float64[]
        sol = nothing
        for k in 1:repeats
            GC.gc()                                  # no garbage collection from earlier runs
            sol = run(prob, u0, L, opt)
            push!(times, sol.time)
        end
        sol = with_time(sol, median(times))
        results[c][method * "_times"] = times        # all run times, for the log

        # 5e. Status of the run and objective value (not timed).
        if any(isnan, sol.x) || any(isinf, sol.x)
            status = "nonfinite"
        elseif sol.converged
            status = "converged"
        else
            status = "maxiter"
        end

        # 5f. Store, print and save.
        results[c][method]                = sol
        results[c][method * "_status"]    = status
        results[c][method * "_objective"] = control_objective(sol.x, data.h)
        push!(sols, sol)
        print_run(sol)

        save_results(output_file, setup, results)    # file updated after each run
    end

    print_summary(sols)
end


# ---- Step 6: log and report -------------------------------------------------
write_log(log_file, setup, results)
println("\nSaved: ", output_file)
println("Log  : ", log_file)
