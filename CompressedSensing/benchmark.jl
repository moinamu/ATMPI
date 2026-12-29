#=----------------------------------------------------------------------------
  BENCHMARK  Compare the methods on sparse signal recovery (Example 3).
  Run:   julia CompressedSensing/benchmark.jl

  Setup:
    - Problem: ½‖Cx − b‖² + ω‖x‖₁ with ω = 0.005‖Cᵀb‖∞ (as ν in the
      logistic example), built in problem.jl.
    - Cases (K, M, N) = (20, 128, 512), (40, 256, 1024), (60, 512, 2048);
      one problem per case, each with its own fixed seed.
    - Starting point x0 = 0, shared by all methods; every starting point
      of a method equals x0.
    - Stopping rule: ‖x − J_1(x − B(x))‖ ≤ 1e-6, at most 20 000 iterations;
      the test is evaluated at every iteration, but its cost is not timed.
    - Timing: one BLAS thread; every run is repeated 5 times and the median
      time is reported.
    - Parameters: Section 5 of the paper (parameters.jl), except MFRBSM
      λ0 = λ-1 = 0.1 (with λ0 = 10 the first step is far larger than 1/L
      and MFRBSM does not reach the tolerance); GFRB γ = 0.25/L and
      FBF λ = 0.5/L with L = ‖C‖₂².
    - Reported: iterations, run time, residual and recovery error histories
      (tables.jl, figures.jl).

  Execution:
    Step 1. Load the common code and the problem.
    Step 2. Set the cases, the stopping rule, the methods and the output folder.
    Step 3. Record the setup and print it.
    Step 4. Warm-up (compilation time is not measured).
    Step 5. For every case:
              5a. build the problem;
              5b. check the stepsizes of GFRB and FBF;
              5c. save the case information;
              5d. run every method once from x0 = 0;
              5e. determine the status of every run;
              5f. print the result and save the results file.
    Step 6. Write the log and report where the results are saved.
----------------------------------------------------------------------------=#


# ---- Step 1: load the code --------------------------------------------------
include("../src/include.jl")
include("problem.jl")


# ---- Step 2: cases, stopping rule, methods, output folder -------------------

# Regularization: ω = c‖Cᵀb‖∞.
c_omega = 0.005

# Cases (K spikes, M measurements, N unknowns). Each case has its own seed.
cases = [
    (name = "N = 512",  K = 20, M = 128, N = 512,  seed = 1),
    (name = "N = 1024", K = 40, M = 256, N = 1024, seed = 2),
    (name = "N = 2048", K = 60, M = 512, N = 2048, seed = 3),
]

# Stopping rule: residual ≤ 1e-6 or at most 20 000 iterations (values of Options()).
opt = Options()

# Timing: one BLAS thread for every method, and each run is repeated
# `repeats` times; the reported time is the median of the run times.
BLAS.set_num_threads(1)
repeats = 5

# MFRBSM: initial stepsizes 0.1 in this example (see the header).
mfrbsm_params = MFRBSM_Params(λ0 = 0.1, λm1 = 0.1)

# Fixed stepsizes of GFRB and FBF, computed from the Lipschitz constant L.
gfrb_params(L) = GFRB_Params(γ = 0.25 / L)
fbf_params(L)  = FBF_Params(λ = 0.5 / L)

# Methods of the comparison: name => how to run it from x0.
# The order is the order of the tables and figures. To add a method, add one line.
runs = [
    "ATMPI"  => (prob, x0, L, opt) -> solve_ATMPI( prob, x0, x0, x0, ATMPI_Params(),  opt),  # x₀, x₁, y₀
    "MFRBSM" => (prob, x0, L, opt) -> solve_MFRBSM(prob, x0, x0,     mfrbsm_params,   opt),  # x₋₁, x₀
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
q = mfrbsm_params
mfrbsm_text = @sprintf("μ = %g, λ0 = λ-1 = %g", q.μ, q.λ0)
r = aGRAAL_Params()
agraal_text = @sprintf("φ = %g, λ0 = %g, λ_max = %g", r.φ, r.λ0, r.λ_max)
g = aGFRB_Params()
agfrb_text  = @sprintf("α = %g, δ = %g, ε = %g, c₁ = %.4f, c₂ = %.4f, γ_k = 0.1/k^1.001, λ0 = λ-1 = %g",
                       g.α, g.δ, g.ε, g.c1, g.c2, g.λ0)

setup = Dict(
    "problem"        => "compressed_sensing",
    "cases"          => cases,
    "methods"        => methods,
    "omega_rule"     => "ω = $(c_omega)‖Cᵀb‖∞",
    "data"           => "x_true: K entries ±1; C: N(0,1) entries; noise: std 0.01",
    "initial_point"  => "x0 = 0, shared by all methods",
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

println("Problem: compressed sensing, ω = ", c_omega, "‖Cᵀb‖∞")
println("Cases (K, M, N): ", [(c.K, c.M, c.N) for c in cases])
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
    prob, data = make_problem(2, 10, 20, c_omega, 0)
    for (name, run) in runs
        run(prob, zeros(data.N), data.L, Options(maxiter = 5))
    end
end


# ---- Step 5: run every method on every case ---------------------------------
results = Dict{String, Any}[]                 # one entry per case

for c in 1:length(cases)

    case = cases[c]

    # 5a. Build the problem (fixed seed of this case); starting point x0 = 0.
    prob, data = make_problem(case.K, case.M, case.N, c_omega, case.seed)
    x0 = zeros(case.N)
    L  = data.L

    # 5b. Conditions on the fixed stepsizes of GFRB and FBF.
    gfrb = gfrb_params(L)
    fbf  = fbf_params(L)
    @assert gfrb.γ < (1 - gfrb.a) / (2 * L * (1 + abs(gfrb.b)))   "GFRB: γ violates Corollary 3.1"
    @assert fbf.λ < 1 / L                                         "FBF: λ must be smaller than 1/L"

    # 5c. Save the case information (x_true is needed for the figures).
    push!(results, Dict{String, Any}(
        "case"   => case.name,
        "K"      => case.K,
        "M"      => case.M,
        "N"      => case.N,
        "seed"   => case.seed,
        "L"      => L,
        "omega"  => data.ω,
        "x_true" => data.x_true,
    ))

    print_run_header(prob, opt)
    @printf("  ω = %.4g | L = %.4g | GFRB γ = %.4g | FBF λ = %.4g\n", data.ω, L, gfrb.γ, fbf.λ)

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
            status = "nonfinite"
        elseif sol.converged
            status = "converged"
        else
            status = "maxiter"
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
