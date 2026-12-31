#=----------------------------------------------------------------------------
  BENCHMARK  Matrix game: (I) graph gap of ATMPI (illustration of the ergodic
             O(1/N) rate); (II) comparison of the six methods.
  Run:   julia MatrixGame/benchmark.jl     (then MatrixGame/figures.jl)

  Setup, part I:
    - Matrix game on Δ_p × Δ_q with p = q = 100 (problem.jl, seed 1); here
      B is monotone but not strongly monotone, and D = C.
    - θ ∈ {0, −0.1, −0.5}; starting points x0 = x1 = y0.
    - Adaptive stepsize: the parameters of Table 1 (μ = 0.9·bound, λ₁ = 0.1,
      α_n = β_n = 1/(n+1)^1.001).
    - Constant stepsize: λ = 0.9·√((1+θ)/(2(2+θ)))/L, obtained from the
      adaptive rule with α_n = β_n = 0, λ₁ = λ and μ = λL (then the local
      estimate in the rule is never smaller than λ).
    - N = 20 000 iterations for every run (no early stop; the residual is still computed).
    - Recorded: the gap at y_n and at the weighted average
      ȳ_{1,n} = Σ λ_k y_k / Σ λ_k (history[:gap_last], history[:gap_avg]),
      and, for the constant stepsize, the bound (1 − θ) R² / (2λn) of the
      constant-stepsize corollary, R² = max_{z ∈ C} ‖x1 − z‖².

  Setup, part II:
    - p = q = 50, 100, 200 with ten random games each. The seeds are different
      for every size, and all methods get the same game and starting point.
    - Parameters: Section 5 of the paper (parameters.jl), GFRB γ = 0.25/L and
      FBF λ = 0.5/L.
    - Measure: duality gap at the output of the resolvent (y_n for ATMPI and
      FBF, the new iterate for the others). This point is in C for every method.
    - A run stops when the gap is ≤ 1e-4, or after at most 20 000 evaluations
      of B by the method, the initial ones included (FBF: 10 000 iterations).
      Evaluations made to compute the gap are not counted.
    - Reported: evaluations of B needed to reach the gaps 1e-3 and 1e-4.

    - Results are saved in results/<date_time>/.

  Execution:
    Step 1. Load the code and build the problem.
    Step 2. Set the runs and the output folder.
    Step 3. Run every θ with both stepsize rules and save.
    Step 4. Part II: run the six methods on all games.
    Step 5. Save, and write the table and the log of part II.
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


# ---- Step 4: comparison of the six methods ----------------------------------
games = [(p = 50,  seeds = 101:110),
         (p = 100, seeds = 1:10),
         (p = 200, seeds = 201:210)]
targets = [1e-3, 1e-4]                           # gaps; the run stops at the last one
budget  = 20_000                                 # evaluations of B

# name => (initial evaluations of B, evaluations per iteration, how to run it from x0)
compared = [
    "ATMPI"  => (1, 1, (prob, x0, L, opt) -> solve_ATMPI( prob, x0, x0, x0, ATMPI_Params(),           opt)),
    "MFRBSM" => (2, 1, (prob, x0, L, opt) -> solve_MFRBSM(prob, x0, x0,     MFRBSM_Params(),          opt)),
    "aGRAAL" => (2, 1, (prob, x0, L, opt) -> solve_aGRAAL(prob, x0,         aGRAAL_Params(),          opt)),
    "GFRB"   => (3, 1, (prob, x0, L, opt) -> solve_GFRB(  prob, x0, x0, x0, GFRB_Params(γ = 0.25 / L), opt)),
    "FBF"    => (0, 2, (prob, x0, L, opt) -> solve_FBF(   prob, x0,         FBF_Params(λ = 0.5 / L),  opt)),
    "aGFRB"  => (3, 1, (prob, x0, L, opt) -> solve_aGFRB( prob, x0, x0, x0, aGFRB_Params(),           opt)),
]

# Evaluations of B made when the gap is ≤ target for the first time (Inf: never).
# history[:stop] starts with the starting point (n = 0), which is not counted.
function evaluations_to(sol, target, per_iteration)
    n = findfirst(<=(target), sol.history[:stop][2:end])
    return n === nothing ? Inf : Float64(sol.evals_B - per_iteration * (sol.iter - n))
end

comparison = NamedTuple[]                        # one row per game and method
println("\nComparison: evaluations of B to reach the gaps ", join(targets, " and "))
for game in games, s in game.seeds
    prob_g, data_g = make_problem(game.p, game.p, s)

    # aGRAAL starts with a resolvent step (z_1) that the solver does not test.
    # Check that this point does not reach a target, so that no hit is missed.
    z1 = prob_g.J(data_g.x0 - 0.1 * prob_g.B(data_g.x0), 0.1)
    @assert prob_g.gap(z1) > maximum(targets)   "aGRAAL: z_1 already reaches a target"

    for (name, (initial, per_iteration, run)) in compared
        opt_g = Options(rule = :gap, tol = targets[end], maxiter = (budget - initial) ÷ per_iteration)
        sol   = run(prob_g, data_g.x0, data_g.L, opt_g)
        @assert sol.evals_B == initial + per_iteration * sol.iter <= budget
        evals = [evaluations_to(sol, t, per_iteration) for t in targets]
        push!(comparison, (p = game.p, seed = s, method = name, evals = evals, iter = sol.iter,
                           total_B = sol.evals_B, gap0 = sol.history[:stop][1],
                           final_gap = sol.history[:stop][end], L = data_g.L))
    end
    @printf("  p = q = %3d, seed %3d: ", game.p, s)
    println(join([@sprintf("%s %g", c.method, c.evals[end])
                  for c in comparison if c.p == game.p && c.seed == s], ", "))
end


# ---- Step 5: save, table and log --------------------------------------------
mkpath(output_folder)
jldsave(output_file; setup = setup, results = results, comparison = comparison, targets = targets)

# Log: the bound of the constant-stepsize corollary, and every run of part II.
open(joinpath(output_folder, "log.txt"), "w") do io
    println(io, "Julia version : ", VERSION)
    @printf(io, "Part I: p = %d, q = %d, seed %d, L = %.6f, R² = %.6f\n", p, q, seed, L, R2)
    for θ in thetas
        r = results[@sprintf("θ = %g, constant", θ)]
        @printf(io, "  θ = %g: λL = %.4f, largest gap(average)/bound over n = %.4f\n",
                θ, λ_const(θ) * L, maximum(r["gap_avg"] ./ r["bound"]))
    end
    println(io, "\nPart II: evaluations of B to reach the gap (Inf: not reached)")
    @printf(io, "%4s %5s %-7s %10s %10s %8s %8s %12s %12s %9s\n", "p=q", "seed", "Method",
            "1e-3", "1e-4", "Iter", "#B", "Initial gap", "Final gap", "L")
    for c in comparison
        @printf(io, "%4d %5d %-7s %10g %10g %8d %8d %12.4e %12.4e %9.4f\n", c.p, c.seed, c.method,
                c.evals[1], c.evals[2], c.iter, c.total_B, c.gap0, c.final_gap, c.L)
    end
end

# Table: median over the games of one size. A game that was not solved counts as
# Inf, so the median is "--" when at least half of the games were not solved
# (at most five of ten solved).
# The number of solved games is added when it is smaller than the number of games.
function cell(name, p, k)
    e = [c.evals[k] for c in comparison if c.method == name && c.p == p]
    return (median = median(e), solved = count(isfinite, e), games = length(e))
end
tex_file = joinpath(output_folder, "game_comparison.tex")
open(tex_file, "w") do io
    println(io, "\\begin{table}[ht]\\centering")
    println(io, "\\caption{Matrix game: median number of evaluations of \$B\$ over ",
                length(games[1].seeds), " random games needed to reach a duality gap of ",
                "\$10^{-3}\$ and \$10^{-4}\$, with at most ", budget, " evaluations. Evaluations ",
                "made to compute the gap are not counted. Best values ",
                "are in bold. The median uses all games, and an unsolved game counts as infinity; the ",
                "number of solved games is in parentheses if some were not solved.}",
                "\\label{tab:game-comparison}")
    println(io, "\\begin{tabular}{l", "r"^(length(games) * length(targets)), "}\\toprule")
    println(io, join([" & \\multicolumn{$(length(targets))}{c}{\$p=q=$(g.p)\$}" for g in games]), "\\\\")
    println(io, "Method", join([@sprintf(" & \$10^{%d}\$", round(Int, log10(t))) for g in games for t in targets]),
            "\\\\ \\midrule")
    println("\nMedian number of evaluations of B (solved games)")
    for (name, _) in compared
        print(io, name)
        @printf("  %-7s", name)
        for g in games, k in 1:length(targets)
            v    = cell(name, g.p, k)
            best = minimum(cell(other, g.p, k).median for (other, _) in compared)
            text = isfinite(v.median) ? @sprintf("%.1f", v.median) : "--"
            shown_text = isfinite(v.median) && v.median == best ? "\\textbf{$text}" : text
            print(io, " & ", shown_text, v.solved < v.games ? " ($(v.solved))" : "")
            print(lpad("$text ($(v.solved))", 14))
        end
        println(io, "\\\\")
        println()
    end
    println(io, "\\bottomrule\\end{tabular}\\end{table}")
end
println("\nSaved: ", output_file)
println("Table: ", tex_file)
