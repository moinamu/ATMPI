#=----------------------------------------------------------------------------
  W8A CHECK  Why do the methods give different test scores on w8a?
             All methods are run on w8a with a tighter tolerance, and the
             final objective value, the number of nonzero coefficients and
             the test scores are compared.
  Run:   julia LogisticRegression/w8a_check.jl

  Setup:
    - Same data, ν, starting point and parameters as benchmark.jl.
    - Stopping rule: ‖x − J_1(x − B(x))‖ ≤ 1e-8, at most 100 000 iterations.
    - Reported for every method: iterations, status, h(x), number of entries
      with |x_i| > 1e-8, test accuracy and F1-score. Also reported: the
      number of test samples with |⟨a_i, x⟩| < 1e-3 (for aGRAAL), the number
      of empty test rows, and the scores of always predicting the larger class.
    - Results are saved in results_w8a/<date_time>/ (w8a_check.jld2,
      w8a_check.tex).

  Execution:
    Step 1. Load the code, read w8a and build the problem.
    Step 2. Run every method with the tighter tolerance.
    Step 3. Print the comparison and write the LaTeX table.
----------------------------------------------------------------------------=#


# ---- Step 1: code, data, problem --------------------------------------------
include("../src/include.jl")
include("problem.jl")
include("load_dataset.jl")
include("metrics.jl")

data_folder = joinpath(@__DIR__, "data")
D_train, b_train, D_test, b_test, split = load_dataset(
    joinpath(data_folder, "w8a.txt"), joinpath(data_folder, "w8a.t"))
m_train = size(D_train, 1)
ν = 0.005 * norm(D_train' * b_train, Inf) / m_train
prob, data = make_problem(D_train, b_train, ν)
L  = largest_singular_value(D_train)^2 / (4 * m_train)
x0 = 4 .* (rand(MersenneTwister(2), data.n) .- 0.5)    # seed of w8a in benchmark.jl

opt = Options(tol = 1e-8, maxiter = 100_000, history = false)

runs = [
    "ATMPI"  => () -> solve_ATMPI( prob, x0, x0, x0, ATMPI_Params(),             opt),
    "MFRBSM" => () -> solve_MFRBSM(prob, x0, x0,     MFRBSM_Params(),            opt),
    "aGRAAL" => () -> solve_aGRAAL(prob, x0,         aGRAAL_Params(),            opt),
    "GFRB"   => () -> solve_GFRB(  prob, x0, x0, x0, GFRB_Params(γ = 0.25 / L),  opt),
    "FBF"    => () -> solve_FBF(   prob, x0,         FBF_Params(λ = 0.5 / L),    opt),
    "aGFRB"  => () -> solve_aGFRB( prob, x0, x0, x0, aGFRB_Params(),             opt),
]

run_id        = Dates.format(now(), "yyyymmdd_HHMMSS")
output_folder = joinpath(@__DIR__, "results_w8a", run_id)
mkpath(output_folder)


# ---- Step 2: run every method -----------------------------------------------
println("w8a, tolerance ", opt.tol, ", at most ", opt.maxiter, " iterations")
rows = []
for (method, run) in runs
    sol = run()
    acc, f1 = classification_metrics(D_test, b_test, sol.x)
    row = (method = method, iter = sol.iter, converged = sol.converged,
           h = objective(D_train, b_train, ν, sol.x),
           nnz = count(v -> abs(v) > 1e-8, sol.x),
           acc = 100 * acc, f1 = f1, x = sol.x)
    push!(rows, row)
    @printf("  %-7s iter = %6d  %-9s h = %.12f  nnz = %3d  acc = %.2f %%  F1 = %.4f\n",
            method, row.iter, row.converged ? "converged" : "maxiter", row.h, row.nnz, row.acc, row.f1)
end


# ---- Step 3: comparison and LaTeX table -------------------------------------
x_ref = rows[findfirst(r -> r.method == "aGRAAL", rows)].x
small = count(v -> abs(v) < 1e-3, D_test * x_ref)
empty = count(i -> nnz(D_test[i, :]) == 0, 1:size(D_test, 1))
maj_acc, maj_f1 = majority_metrics(b_test)
println()
@printf("Test samples with |⟨a_i, x⟩| < 1e-3 (aGRAAL): %d of %d; empty test rows: %d\n",
        small, size(D_test, 1), empty)
@printf("Always predicting the larger class: accuracy = %.2f %%, F1 = %.4f\n", 100maj_acc, maj_f1)

jldsave(joinpath(output_folder, "w8a_check.jld2");
        rows = [Base.structdiff(r, NamedTuple{(:x,)}) for r in rows],
        small_scores = small, empty_rows = empty,
        majority_accuracy = 100maj_acc, majority_f1 = maj_f1)

tex_file = joinpath(output_folder, "w8a_check.tex")
open(tex_file, "w") do io
    println(io, "\\begin{table}[ht]\\centering")
    println(io, "\\caption{Results on w8a with the tolerance \$10^{-8}\$ (at most ",
                opt.maxiter, " iterations): objective value, number of nonzero ",
                "coefficients (\$|x_i|>10^{-8}\$), test accuracy (\\%) and F1-score. ",
                "\$^\\dagger\$ marks runs that did not reach the tolerance. Always ",
                @sprintf("predicting the larger class gives an accuracy of %.2f\\%% ", 100maj_acc),
                @sprintf("and an F1-score of %.4f.}", maj_f1), "\\label{tab:w8a-check}")
    println(io, "\\begin{tabular}{lrrrrr}\\toprule")
    println(io, "Method & Iter. & \$h(x)\$ & Nonzeros & Acc. & F1\\\\ \\midrule")
    for r in rows
        mark = r.converged ? "" : "\$^\\dagger\$"
        println(io, r.method, " & ", r.iter, mark, " & ", @sprintf("%.10f", r.h), " & ",
                r.nnz, " & ", @sprintf("%.2f", r.acc), " & ", @sprintf("%.4f", r.f1), "\\\\")
    end
    println(io, "\\bottomrule\\end{tabular}\\end{table}")
end
println("\nSaved: ", tex_file)
