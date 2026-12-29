#=----------------------------------------------------------------------------
  BENCHMARK  Graph gap of ATMPI on a matrix game (illustration of the
             ergodic O(1/N) rate).
  Run:   julia MatrixGame/benchmark.jl     (then MatrixGame/figures.jl)

  Setup:
    - Matrix game on Δ_p × Δ_q with p = q = 100 (problem.jl, seed 1); here
      B is monotone but not strongly monotone, and D = C.
    - θ ∈ {0, −0.1, −0.5}; starting points x0 = x1 = y0.
    - Adaptive stepsize: the parameters of Table 1 (μ = 0.9·bound, λ₁ = 0.1,
      α_n = β_n = 1/(n+1)^1.001).
    - Constant stepsize: λ = 0.9·√((1+θ)/(2(2+θ)))/L, obtained from the
      adaptive rule with α_n = β_n = 0, λ₁ = λ and μ = λL (then the local
      estimate in the rule is never smaller than λ).
    - N = 20 000 iterations for every run (no stopping test).
    - Recorded: the gap at y_n and at the weighted average
      ȳ_{1,n} = Σ λ_k y_k / Σ λ_k (history[:gap_last], history[:gap_avg]),
      and, for the constant stepsize, the bound (1 − θ) R² / (2λn) of the
      constant-stepsize corollary, R² = max_{z ∈ C} ‖x1 − z‖².
    - Results are saved in results/<date_time>/.

  Execution:
    Step 1. Load the code and build the problem.
    Step 2. Set the runs and the output folder.
    Step 3. Run every θ with both stepsize rules and save.
----------------------------------------------------------------------------=#


# ---- Step 1: code and problem -----------------------------------------------
include("../src/include.jl")
include("problem.jl")

p, q, seed = 100, 100, 1
prob, data = make_problem(p, q, seed)
x0, L, R2  = data.x0, data.L, data.R2


# ---- Step 2: runs and output folder -----------------------------------------
thetas = [0.0, -0.1, -0.5]
N      = 20_000
opt    = Options(tol = -1.0, maxiter = N)        # tol < 0: always N iterations

bound(θ)    = sqrt((1 + θ) / (2 * (2 + θ)))
λ_const(θ)  = 0.9 * bound(θ) / L
adaptive(θ) = ATMPI_Params(θ = θ)                                   # Table 1 values
constant(θ) = ATMPI_Params(θ = θ, μ = λ_const(θ) * L, λ1 = λ_const(θ),
                           α = n -> 0.0, β = n -> 0.0)

run_id        = Dates.format(now(), "yyyymmdd_HHMMSS")
output_folder = joinpath(@__DIR__, "results", run_id)
output_file   = joinpath(output_folder, "benchmark.jld2")

setup = Dict(
    "problem"   => "matrix_game",
    "p" => p, "q" => q, "seed" => seed, "L" => L, "R2" => R2,
    "thetas"    => thetas,
    "N"         => N,
    "adaptive"  => "μ = 0.9·√((1+θ)/(2(2+θ))), λ1 = 0.1, α_n = β_n = 1/(n+1)^1.001",
    "constant"  => "λ = 0.9·√((1+θ)/(2(2+θ)))/L",
    "julia_version" => string(VERSION),
    "date"      => run_id,
)
println("Matrix game: p = $p, q = $q, L = ", round(L, sigdigits = 4), ", N = $N")
println("Results folder: ", output_folder)

solve_ATMPI(prob, x0, x0, x0, adaptive(-0.1), Options(tol = -1.0, maxiter = 5))   # warm-up


# ---- Step 3: run and save ---------------------------------------------------
results = Dict{String, Any}()
for θ in thetas
    for (mode, para) in (("adaptive", adaptive(θ)), ("constant", constant(θ)))
        sol = solve_ATMPI(prob, x0, x0, x0, para, opt)
        key = @sprintf("θ = %g, %s", θ, mode)
        results[key] = Dict(
            "theta"    => θ,
            "mode"     => mode,
            "gap_last" => sol.history[:gap_last],
            "gap_avg"  => sol.history[:gap_avg],
            "lambda"   => mode == "constant" ? λ_const(θ) : NaN,
        )
        if mode == "constant"
            n = 1:N
            results[key]["bound"] = (1 - θ) * R2 ./ (2 * λ_const(θ) .* n)
        end
        @printf("  %-22s gap(y_N) = %.3e   gap(average) = %.3e\n",
                key, sol.history[:gap_last][end], sol.history[:gap_avg][end])
    end
end

mkpath(output_folder)
jldsave(output_file; setup = setup, results = results)
println("\nSaved: ", output_file)
