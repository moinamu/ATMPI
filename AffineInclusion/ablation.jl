#=----------------------------------------------------------------------------
  ABLATION  Does the averaging step help, and does the stepsize growth help?
            ATMPI with θ = 0 and θ = −0.1, each with and without stepsize
            growth, all with the same μ and the same initial stepsize, on the
            affine variational inclusion problem.
  Run:   julia AffineInclusion/ablation.jl
         (then julia AffineInclusion/ablation_table.jl for the table)

  Setup:
    - Same dimensions, seeds, starting points and stopping rule as
      benchmark.jl (m = 200, 500, 1000, 2000; seeds 1–10).
    - Every variant uses μ = 0.4 and λ₁ = 0.1. The value μ = 0.4 is admissible
      for both θ = 0 (bound 0.5) and θ = −0.1 (bound 0.487).
    - "growth":    α_n = β_n = 1/(n+1)^1.001 (as in Table 1);
      "no growth": α_n = β_n = 0, so the stepsizes never increase.
    - With θ = 0 and no growth, the sequence {y_n} of ATMPI is the sequence
      of MFRBSM with the same μ and initial stepsize. MFRBSM with μ = 0.4 and
      λ₀ = λ₋₁ = 0.1 is run as a check of this relation.
    - Results are saved in results_ablation/<date_time>/.

  How to extend:
    - Other variants: add a line to the list `variants`.

  Execution:
    Step 1. Load the common code and the problem.
    Step 2. Set the cases, the variants, the stopping rule and the output folder.
    Step 3. Record the setup and print it.
    Step 4. Warm-up (compilation time is not measured).
    Step 5. For every case and every variant: run once from x0 and save.
    Step 6. Write the log and report where the results are saved.
----------------------------------------------------------------------------=#


# ---- Step 1: load the code --------------------------------------------------
include("../src/include.jl")
include("problem.jl")


# ---- Step 2: cases, variants, stopping rule, output folder ------------------

# Cases: the same as in benchmark.jl.
dims  = [200, 500, 1000, 2000]
seeds = 1:10
cases = [(name = "m = $m, seed $s", m = m, seed = s) for m in dims for s in seeds]

# Common parameters of the variants.
μ_common  = 0.4
λ_common  = 0.1
growth    = n -> 1 / (n + 1)^1.001
no_growth = n -> 0.0

# Variants: name => how to run it from x0.
variants = [
    "θ = 0, growth"         => (prob, x0, opt) -> solve_ATMPI(prob, x0, x0, x0,
                                   ATMPI_Params(θ = 0.0,  μ = μ_common, λ1 = λ_common, α = growth,    β = growth),    opt),
    "θ = 0, no growth"      => (prob, x0, opt) -> solve_ATMPI(prob, x0, x0, x0,
                                   ATMPI_Params(θ = 0.0,  μ = μ_common, λ1 = λ_common, α = no_growth, β = no_growth), opt),
    "θ = -0.1, growth"      => (prob, x0, opt) -> solve_ATMPI(prob, x0, x0, x0,
                                   ATMPI_Params(θ = -0.1, μ = μ_common, λ1 = λ_common, α = growth,    β = growth),    opt),
    "θ = -0.1, no growth"   => (prob, x0, opt) -> solve_ATMPI(prob, x0, x0, x0,
                                   ATMPI_Params(θ = -0.1, μ = μ_common, λ1 = λ_common, α = no_growth, β = no_growth), opt),
    "MFRBSM (μ = 0.4)"      => (prob, x0, opt) -> solve_MFRBSM(prob, x0, x0,
                                   MFRBSM_Params(μ = μ_common, λ0 = λ_common, λm1 = λ_common), opt),
]
names = [name for (name, run) in variants]

# Same stopping rule as benchmark.jl. Only iterations are reported.
opt = Options()

# Output folder, separate from the benchmark results.
run_id        = Dates.format(now(), "yyyymmdd_HHMMSS")
output_folder = joinpath(@__DIR__, "results_ablation", run_id)
output_file   = joinpath(output_folder, "ablation.jld2")
log_file      = joinpath(output_folder, "log.txt")


# ---- Step 3: record and print the setup -------------------------------------
setup = Dict(
    "problem"        => "affine_inclusion (ablation of ATMPI)",
    "cases"          => cases,
    "methods"        => names,
    "mu"             => μ_common,
    "lambda1"        => λ_common,
    "growth"         => "α_n = β_n = 1/(n+1)^1.001",
    "no_growth"      => "α_n = β_n = 0",
    "initial_point"  => "x0 of problem.jl, same as benchmark.jl",
    "tolerance"      => opt.tol,
    "max_iterations" => opt.maxiter,
    "consecutive"    => opt.consecutive,
    "julia_version"  => string(VERSION),
    "date"           => run_id,
)

println("Ablation of ATMPI: affine variational inclusion")
println("Cases: m = ", dims, ", seeds ", first(seeds), "–", last(seeds))
println("μ = ", μ_common, ", λ₁ = ", λ_common)
println("Variants: ", join(names, " | "))
println("\nResults folder: ", output_folder)


# ---- Step 4: warm-up --------------------------------------------------------
let
    prob, data = make_problem(20, 0)
    for (name, run) in variants
        run(prob, data.x0, Options(maxiter = 5))
    end
end


# ---- Step 5: run every variant on every case --------------------------------
results = Dict{String, Any}[]                 # one entry per case

for c in 1:length(cases)

    case = cases[c]
    prob, data = make_problem(case.m, case.seed)
    x0 = data.x0

    push!(results, Dict{String, Any}(
        "case" => case.name,
        "m"    => case.m,
        "seed" => case.seed,
        "L"    => data.L,
    ))

    print_run_header(prob, opt)

    for (name, run) in variants
        sol = run(prob, x0, opt)

        if any(isnan, sol.x) || any(isinf, sol.x)
            status = "nonfinite"
        elseif sol.converged
            status = "converged"
        else
            status = "maxiter"
        end

        results[c][name]             = sol
        results[c][name * "_status"] = status
        @printf("  %-22s iter = %6d   %s\n", name, sol.iter, status)

        save_results(output_file, setup, results)
    end
end


# ---- Step 6: log and report -------------------------------------------------
write_log(log_file, setup, results)
println("\nSaved: ", output_file)
println("Log  : ", log_file)
