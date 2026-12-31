#=----------------------------------------------------------------------------
  TABLES  Tables of the logistic regression example:
            logistic_datasets.tex     statistics of the datasets
            logistic_iterations.tex   iterations and evaluations of B
            logistic_objective.tex    final objective value h(x) and residual
            logistic_steps.txt        stepsizes used in the iterations by the adaptive methods
  Run:   julia LogisticRegression/tables.jl
         (after benchmark.jl; the newest results folder is used)

  Rows are methods; an adaptive method has one row for each initial stepsize
  (in parentheses). Iterations and evaluations of a run that did not reach the
  tolerance are "--"; its objective value and residual are shown with †.

  Execution:
    Step 1. Load the common code.
    Step 2. Load the newest results.
    Step 3. Table of the datasets.
    Step 4. Table of iterations and evaluations of B.
    Step 5. Table of the final objective values and residuals.
    Step 6. Stepsizes of the adaptive methods.
----------------------------------------------------------------------------=#


# ---- Step 1: load the code --------------------------------------------------
include("../src/include.jl")


# ---- Step 2: newest results -------------------------------------------------
run_folder     = latest_run(joinpath(@__DIR__, "results"))
setup, results = load_results(joinpath(run_folder, "benchmark.jld2"))
@assert haskey(setup, "log_methods") && length(results) == length(setup["datasets"]) "the newest results are incomplete or from an older version; run benchmark.jl first"
@assert all(haskey(r, m * "_status") for r in results for m in setup["log_methods"]) "the newest results are incomplete"
names          = [r["case"] for r in results]            # dataset names
latex_names    = [replace(n, "_" => "\\_") for n in names]
limit          = setup["max_iterations"]
println("Results folder: ", run_folder)

# Rows of the tables: key in the results => title.
adaptive = setup["adaptive"]
rows = vcat([m => @sprintf("%s (%g)", m, setup["start"]) for m in adaptive],
            [m * "_start2" => @sprintf("%s (%g)", m, setup["second_start"]) for m in adaptive],
            [m => m for m in setup["methods"] if !(m in adaptive)])
keys_   = [k for (k, title) in rows]
titles  = [title for (k, title) in rows]

# Integer with thin spaces between groups of three digits, e.g. 32 561 -> 32\,561.
function group_digits(value, separator)
    digits = string(round(Int, value))
    groups = String[]
    while length(digits) > 3
        pushfirst!(groups, digits[end-2:end])
        digits = digits[1:end-3]
    end
    pushfirst!(groups, digits)
    return join(groups, separator)
end


# ---- Step 3: statistics of the datasets -------------------------------------
println("\nStatistics of the datasets")
@printf("%-12s %10s %8s %12s %12s %10s\n", "Dataset", "Samples", "Features", "Nonzeros", "ν", "L")
for r in results
    @printf("%-12s %10d %8d %12d %12.4g %10.4g\n", r["case"], r["m"], r["n"], r["nnz"], r["nu"], r["L"])
end

tex_file = joinpath(run_folder, "logistic_datasets.tex")
open(tex_file, "w") do io
    println(io, "\\begin{table}[ht]\\centering")
    println(io, "\\caption{LIBSVM datasets: number of samples \$s\$, number of features \$d\$, ",
                "nonzero entries of the data matrix, regularization parameter \$\\nu\$ and ",
                "Lipschitz constant \$L\$ of \$B\$.}\\label{tab:logistic-datasets}")
    println(io, "\\begin{tabular}{lrrrrr}\\toprule")
    println(io, "Dataset & \$s\$ & \$d\$ & Nonzeros & \$\\nu\$ & \$L\$\\\\ \\midrule")
    for (c, r) in enumerate(results)
        println(io, latex_names[c], " & ", group_digits(r["m"], "\\,"), " & ",
                group_digits(r["n"], "\\,"), " & ", group_digits(r["nnz"], "\\,"), " & ",
                @sprintf("%.2e", r["nu"]), " & ", @sprintf("%.3f", r["L"]), "\\\\")
    end
    println(io, "\\bottomrule\\end{tabular}\\end{table}")
end
println("Saved: ", tex_file)


# ---- Step 4: iterations and evaluations of B --------------------------------
println("\nIterations and evaluations of B")
println("Initial stepsize of the adaptive methods: ", setup["start"], ", and ", setup["second_start"], " in the rows _start2")
columns = [Column("Iter.", :iter, "%d"), Column("#B", :evals_B, "%d")]
print_table(results, keys_, columns, names)

columns  = [Column("Iter.", :iter, "%d"), Column("\\#\$B\$", :evals_B, "%d")]
tex_file = joinpath(run_folder, "logistic_iterations.tex")
write_latex_table(tex_file, results, keys_, columns, latex_names;
    names   = titles,
    caption = "Number of iterations and of evaluations of \$B\$ required to reach " *
              "\$\\|x_n - J_1(x_n - B(x_n))\\| \\le 10^{-6}\$ for the " *
              "\$\\ell_1\$-regularized logistic regression problems. The initial stepsize " *
              "of the adaptive methods is in parentheses. Best values are in bold; ``--'' " *
              "means that the tolerance was not reached within $limit iterations. Evaluations of " *
              "\$B\$ made by the stopping test are not counted.",
    label   = "tab:logistic-iterations")
println("Saved: ", tex_file)


# ---- Step 5: final objective values and residuals ---------------------------
println("\nFinal objective value h(x) and residual")
columns = [Column("h(x)", "objective", "%.8f", :none), Column("Residual", "residual", "%.1e", :none)]
print_table(results, keys_, columns, names)

columns  = [Column("\$h(x)\$", "objective", "%.8f", :none), Column("Res.", "residual", "%.1e", :none)]
tex_file = joinpath(run_folder, "logistic_objective.tex")
write_latex_table(tex_file, results, keys_, columns, latex_names;
    names   = titles,
    caption = "Objective value \$h(x)\$ of~\\eqref{eq:logistic-model} and residual at the " *
              "points returned by the methods. \$^\\dagger\$ marks runs that did not reach " *
              "the tolerance.",
    label   = "tab:logistic-objective")
println("Saved: ", tex_file)


# ---- Step 6: stepsizes of the adaptive methods ------------------------------
txt_file = joinpath(run_folder, "logistic_steps.txt")
open(txt_file, "w") do io
    for out in (stdout, io)
        println(out, "\nStepsizes used by the adaptive methods")
        @printf(out, "%-10s %-14s %8s %-10s %11s %11s %11s %11s %8s\n", "Dataset", "Method", "Iter.",
                "Status", "first loop", "median", "largest", "last", "1/L")
        for r in results, (key, title) in rows
            haskey(r[key].history, :step) || continue
            s = r[key].history[:step]
            @printf(out, "%-10s %-14s %8d %-10s %11.4g %11.4g %11.4g %11.4g %8.3g\n", r["case"], title,
                    r[key].iter, r[key * "_status"], s[1], median(s), maximum(s), s[end], 1 / r["L"])
        end
    end
end
println("Saved: ", txt_file)
