#=----------------------------------------------------------------------------
  BENCHMARK  Compare the six methods on the affine variational inclusion
             problem (Example 1).
  Run:   julia AffineInclusion/benchmark.jl

  Setup:
    - Problem: 0 ∈ (E + σI)x + Mx + b in R^m, built in problem.jl.
    - Dimensions m = 200, 500, 1000, 2000; ten random problems for every m
      (seeds 1–10). Tables report averages over the ten problems; the
      figure shows the problem with seed 1.
    - Starting point x0 with standard normal entries (from problem.jl),
      shared by all methods; every starting point of every method equals x0.
    - Stopping rule: ‖x_{n+1} − J_A(x_{n+1} − B(x_{n+1}))‖ ≤ 1e-6, at most
      20 000 iterations. The test is evaluated at every iteration, but its
      cost is not included in the run time.
    - Timing: one BLAS thread; every run is repeated 5 times and the median
      time is reported.
    - Parameters: the values of Section 5 of the paper (parameters.jl);
      GFRB γ = 0.25/L and FBF λ = 0.5/L with L = ‖M‖₂.
    - Reported: iterations, run time, residual history (Table 1, Figure 1).

  Execution:
    Step 1. Load the common code (src/) and the problem (problem.jl).
    Step 2. Set the cases, the stopping rule, the methods and the output folder.
    Step 3. Record the setup and print it on the screen.
    Step 4. Warm-up: run every method once on a small problem, so that the
            compilation time of Julia is not part of the measured run times.
    Step 5. For every case:
              5a. build the problem and the starting point x0;
              5b. check the stepsizes of GFRB and FBF;
              5c. save the case information;
              5d. run every method once from x0;
              5e. determine the status of every run;
              5f. print the result and save the results file.
    Step 6. Write the log and report where the results are saved.
----------------------------------------------------------------------------=#


# ---- Step 1: load the code --------------------------------------------------
include("../src/include.jl")      # common code: types, stopping rules, parameters, methods
include("problem.jl")             # this example: data and problem


# ---- Step 2: cases, stopping rule, methods, output folder -------------------

# Cases: every dimension m with every seed. The seed fixes the problem and x0.
dims  = [200, 500, 1000, 2000]            # dimensions m
seeds = 1:10                              # ten random problems for every m
cases = [(name = "m = $m, seed $s", m = m, seed = s) for m in dims for s in seeds]

# Stopping rule: residual ≤ 1e-6 or at most 20 000 iterations (values of Options()).
opt = Options()

# Timing: one BLAS thread for every method, and each run is repeated
# `repeats` times; the reported time is the median of the run times.
BLAS.set_num_threads(1)
repeats = 5

# Fixed stepsizes of GFRB and FBF, computed from the Lipschitz constant L.
gfrb_params(L) = GFRB_Params(γ = 0.25 / L)
fbf_params(L)  = FBF_Params(λ = 0.5 / L)

# Methods of the comparison: name => how to run it from x0.
# Every starting point of a method equals x0. The order is the order of the
# tables and figures. To add a method, add one line here.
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
agfrb_text  = @sprintf("α = %g, δ = %g, ε = %g, c₁ = %.4f, c₂ = %.4f, γ_0 = 0.1, γ_k = 0.1/k^1.001 (k ≥ 1), λ0 = λ-1 = %g",
                       g.α, g.δ, g.ε, g.c1, g.c2, g.λ0)

setup = Dict(
    "problem"        => "affine_inclusion",
    "cases"          => cases,
    "methods"        => methods,
    "initial_point"  => "x0 with N(0,1) entries (problem.jl), shared by all methods",
    "stopping"       => "‖x − J_A(x − B(x))‖ ≤ tol (stopping test not timed)",
    "tolerance"      => opt.tol,
    "max_iterations" => opt.maxiter,
    "consecutive"    => opt.consecutive,
    "timing"         => "median of $(repeats) runs; one BLAS thread; stopping test not timed",
    "ATMPI"          => atmpi_text,
    "MFRBSM"         => mfrbsm_text,
    "aGRAAL"         => agraal_text,
    "aGFRB"          => agfrb_text,
    "GFRB"           => "a = 0, b = 0.5, γ = 0.25/L",
    "FBF"            => "λ = 0.5/L",
    "julia_version"  => string(VERSION),
    "date"           => run_id,
)

println("Problem: affine variational inclusion")
println("Cases: m = ", dims, ", seeds ", first(seeds), "–", last(seeds))
@printf("Stopping: residual ≤ %.1e | Max iterations: %d\n", opt.tol, opt.maxiter)
println("ATMPI : ", atmpi_text)
println("MFRBSM: ", mfrbsm_text)
println("aGRAAL: ", agraal_text)
println("aGFRB : ", agfrb_text)
println("GFRB  : a = 0, b = 0.5, γ = 0.25/L")
println("FBF   : λ = 0.5/L")
println("\nResults folder: ", output_folder)


# ---- Step 4: warm-up --------------------------------------------------------
# The first call of a Julia function includes its compilation. Each method is
# run once on a small problem, and these runs are not saved.
let
    prob, data = make_problem(20, 0)
    warm = Options(maxiter = 5)
    for (name, run) in runs
        run(prob, data.x0, data.L, warm)
    end
end


# ---- Step 5: run every method on every case ---------------------------------
results = Dict{String, Any}[]                 # one entry per case

for c in 1:length(cases)

    case = cases[c]

    # 5a. Build the problem and the starting point (fixed seed of this case).
    prob, data = make_problem(case.m, case.seed)
    x0 = data.x0
    L  = data.L

    # 5b. Check the conditions on the fixed stepsizes of GFRB and FBF.
    gfrb = gfrb_params(L)
    fbf  = fbf_params(L)
    @assert gfrb.γ < (1 - gfrb.a) / (2 * L * (1 + abs(gfrb.b)))   "GFRB: γ violates Corollary 3.1"
    @assert fbf.λ < 1 / L                                         "FBF: λ must be smaller than 1/L"

    # 5c. Save the case information.
    push!(results, Dict{String, Any}(
        "case" => case.name,
        "m"    => case.m,
        "seed" => case.seed,
        "L"    => L,
        "x0"   => x0,
    ))

    print_run_header(prob, opt)
    @printf("  L = %.4g | GFRB γ = %.4g | FBF λ = %.4g\n", L, gfrb.γ, fbf.λ)

    sols = Solution[]
    for (method, run) in runs

        # 5d. Run the method `repeats` times from x0. The iterates are the
        #     same in every run; the reported time is the median.
        times = Float64[]
        sol = nothing
        for k in 1:repeats
            GC.gc()                                  # no garbage collection from earlier runs
            sol = run(prob, x0, L, opt)
            push!(times, sol.time)
        end
        sol = with_time(sol, median(times))
        results[c][method * "_times"] = times        # all run times, for the log

        # 5e. Status of the run.
        if any(isnan, sol.x) || any(isinf, sol.x)
            status = "nonfinite"                  # the iterate contains NaN or Inf
        elseif sol.converged
            status = "converged"                  # the stopping rule was met
        else
            status = "maxiter"                    # the iteration limit was reached
        end

        # 5f. Store, print and save.
        results[c][method]             = sol
        results[c][method * "_status"] = status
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
