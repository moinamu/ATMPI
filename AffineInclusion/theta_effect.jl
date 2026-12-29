#=----------------------------------------------------------------------------
  THETA EFFECT  Effect of the averaging parameter θ on ATMPI for the affine
                variational inclusion problem (data of Table 2).
  Run:   julia AffineInclusion/theta_effect.jl
         (then julia AffineInclusion/theta_table.jl for the table)

  Setup:
    - Same cases, seeds, starting points and stopping rule as benchmark.jl,
      so the row θ = −0.1 repeats the ATMPI runs of Table 1.
    - θ ∈ {0, −0.1, −0.3, −0.5, −0.7, −0.9}. For every θ the stepsize factor
      is μ = 0.9·√((1+θ)/(2(2+θ))), i.e. 90% of its upper bound; the other
      ATMPI parameters keep their default values (parameters.jl).
    - Every θ is stored like a method of benchmark.jl, under the name
      "θ = <value>", so the common saving, log and table functions are used.
    - Results are saved in results_theta/<date_time>/, apart from the
      benchmark results.

  How to extend:
    - Other θ values: change the list `thetas`.
    - Study of another parameter: change `make_params` (for example a list
      of λ1 values with θ fixed).

  Execution:
    Step 1. Load the common code and the problem.
    Step 2. Set the cases, the θ values, the stopping rule and the output folder.
    Step 3. Record the setup and print it.
    Step 4. Warm-up (compilation time is not measured).
    Step 5. For every case and every θ: run ATMPI from x0 and save.
    Step 6. Write the log and report where the results are saved.
----------------------------------------------------------------------------=#


# ---- Step 1: load the code --------------------------------------------------
include("../src/include.jl")
include("problem.jl")


# ---- Step 2: cases, θ values, stopping rule, output folder ------------------

# Cases: the same as in benchmark.jl (every m with seeds 1–10).
dims  = [200, 500, 1000, 2000]            # dimensions m
seeds = 1:10                              # ten random problems for every m
cases = [(name = "m = $m, seed $s", m = m, seed = s) for m in dims for s in seeds]

# Values of θ to compare (θ = −0.1 is the value used in Table 1).
thetas = [0.0, -0.1, -0.3, -0.5, -0.7, -0.9]

# ATMPI parameters for one θ: μ is 90% of its upper bound, the rest default.
mu_of(θ)       = 0.9 * sqrt((1 + θ) / (2 * (2 + θ)))
make_params(θ) = ATMPI_Params(θ = θ, μ = mu_of(θ))

# Name under which each θ is stored (plays the role of a method name).
run_name(θ) = @sprintf("θ = %g", θ)
names       = [run_name(θ) for θ in thetas]

# Same stopping rule as benchmark.jl.
opt = Options()

# Output folder, separate from the benchmark results.
run_id        = Dates.format(now(), "yyyymmdd_HHMMSS")
output_folder = joinpath(@__DIR__, "results_theta", run_id)
output_file   = joinpath(output_folder, "theta_effect.jld2")
log_file      = joinpath(output_folder, "log.txt")


# ---- Step 3: record and print the setup -------------------------------------
setup = Dict(
    "problem"        => "affine_inclusion (θ study of ATMPI)",
    "cases"          => cases,
    "methods"        => names,                       # one entry per θ
    "thetas"         => thetas,
    "mus"            => [mu_of(θ) for θ in thetas],
    "theta_used"     => -0.1,                        # value of Table 1
    "rule_mu"        => "μ = 0.9·√((1+θ)/(2(2+θ)))",
    "other_params"   => "λ1 = 0.1, α_n = β_n = 1/(n+1)^1.001 (defaults)",
    "initial_point"  => "x0 of problem.jl, same as benchmark.jl",
    "tolerance"      => opt.tol,
    "max_iterations" => opt.maxiter,
    "consecutive"    => opt.consecutive,
    "julia_version"  => string(VERSION),
    "date"           => run_id,
)

println("θ study of ATMPI: affine variational inclusion")
println("Cases: m = ", dims, ", seeds ", first(seeds), "–", last(seeds))
for θ in thetas
    @printf("  θ = %5.2f   μ = %.4f\n", θ, mu_of(θ))
end
@printf("Stopping: residual ≤ %.1e | Max iterations: %d\n", opt.tol, opt.maxiter)
println("\nResults folder: ", output_folder)


# ---- Step 4: warm-up --------------------------------------------------------
let
    prob, data = make_problem(20, 0)
    x0 = data.x0
    solve_ATMPI(prob, x0, x0, x0, make_params(-0.1), Options(maxiter = 5))
end


# ---- Step 5: run ATMPI for every case and every θ ---------------------------
results = Dict{String, Any}[]                 # one entry per case

for c in 1:length(cases)

    case = cases[c]

    # Problem and starting point: the same as in benchmark.jl.
    prob, data = make_problem(case.m, case.seed)
    x0 = data.x0

    push!(results, Dict{String, Any}(
        "case" => case.name,
        "m"    => case.m,
        "seed" => case.seed,
        "L"    => data.L,
    ))

    print_run_header(prob, opt)

    for (k, θ) in enumerate(thetas)

        sol = solve_ATMPI(prob, x0, x0, x0, make_params(θ), opt)

        if any(isnan, sol.x) || any(isinf, sol.x)
            status = "nonfinite"
        elseif sol.converged
            status = "converged"
        else
            status = "maxiter"
        end

        results[c][names[k]]             = sol
        results[c][names[k] * "_status"] = status
        @printf("  %-10s μ = %.4f   iter = %6d   time = %8.3f s   %s\n",
                names[k], mu_of(θ), sol.iter, sol.time, status)

        save_results(output_file, setup, results)
    end
end


# ---- Step 6: log and report -------------------------------------------------
write_log(log_file, setup, results)
println("\nSaved: ", output_file)
println("Log  : ", log_file)
