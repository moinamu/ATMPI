#=----------------------------------------------------------------------------
  TABLES  Tables of the logistic regression example:
            logistic_datasets.tex          statistics of the datasets
            logistic_iterations_time.tex   iterations and training time
            logistic_classification.tex    test accuracy and F1-score
            logistic_objective.tex         final objective value h(x)
  Run:   julia LogisticRegression/tables.jl
         (after benchmark.jl; the newest results folder is used)

  Rows are datasets, column groups are methods. Best values in bold:
  smallest iterations and time, largest accuracy and F1-score. Iterations
  and time of a run that did not converge are "--"; its accuracy, F1-score
  and objective value are still shown (they are computed from the last
  iterate) and are marked with †. The dataset table also gives the accuracy
  and F1-score of always predicting the larger class of the test set.

  Execution:
    Step 1. Load the common code.
    Step 2. Load the newest results.
    Step 3. Table of the datasets.
    Step 4. Table of iterations and time.
    Step 5. Table of accuracy and F1-score.
    Step 6. Table of the final objective values.
----------------------------------------------------------------------------=#


# ---- Step 1: load the code --------------------------------------------------
include("../src/include.jl")


# ---- Step 2: newest results -------------------------------------------------
run_folder     = latest_run(joinpath(@__DIR__, "results"))
setup, results = load_results(joinpath(run_folder, "benchmark.jld2"))
methods        = setup["methods"]
names          = [r["case"] for r in results]            # dataset names
latex_names    = [replace(n, "_" => "\\_") for n in names]
limit          = setup["max_iterations"]
println("Results folder: ", run_folder)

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
@printf("%-4s %-12s %10s %10s %10s %14s %8s  %s\n", "Sn.", "Dataset", "Training", "Test",
        "Variables", "Larger class %", "F1", "Split")
for (c, r) in enumerate(results)
    @printf("%-4d %-12s %10s %10s %10s %14.2f %8.4f  %s\n", c, r["case"],
            group_digits(r["m_train"], " "), group_digits(r["m_test"], " "),
            group_digits(r["n"], " "), r["majority_accuracy"], r["majority_f1"], r["split"])
end

tex_file = joinpath(run_folder, "logistic_datasets.tex")
open(tex_file, "w") do io
    println(io, "\\begin{table}[ht]\\centering")
    println(io, "\\caption{Statistics of the LIBSVM datasets. The last two columns give ",
                "the test accuracy (\\%) and F1-score of always predicting the larger ",
                "class of the test set.}\\label{tab:logistic-datasets}")
    println(io, "\\begin{tabular}{clrrrrr}\\toprule")
    println(io, "Sn. & Dataset & \\multicolumn{2}{c}{Data points \$m\$} & Variables \$d\$",
                " & \\multicolumn{2}{c}{Larger class}\\\\")
    println(io, "\\cmidrule(lr){3-4}\\cmidrule(lr){6-7}")
    println(io, " & & Training & Test & & Acc. & F1\\\\ \\midrule")
    for (c, r) in enumerate(results)
        println(io, c, " & ", latex_names[c], " & ",
                group_digits(r["m_train"], "\\,"), " & ",
                group_digits(r["m_test"], "\\,"), " & ",
                group_digits(r["n"], "\\,"), " & ",
                @sprintf("%.2f", r["majority_accuracy"]), " & ",
                @sprintf("%.4f", r["majority_f1"]), "\\\\")
    end
    println(io, "\\bottomrule\\end{tabular}\\end{table}")
end
println("Saved: ", tex_file)


# ---- Step 4: iterations and training time -----------------------------------
println("\nIterations and training time (s)")
columns = [Column("Iter.", :iter, "%d"), Column("Time", :time, "%.3f")]
print_table(results, methods, columns, names; layout = :cases)

tex_file = joinpath(run_folder, "logistic_iterations_time.tex")
write_latex_table(tex_file, results, methods, columns, latex_names;
    layout  = :cases,
    caption = "Number of iterations and training time (s) required to reach " *
              "\$\\|x_n - J_1(x_n - B(x_n))\\| \\le 10^{-6}\$ for the " *
              "\$\\ell_1\$-regularized logistic regression problems. Best values " *
              "are in bold; ``--'' means that the tolerance was not reached " *
              "within $limit iterations.",
    label   = "tab:logistic-iterations-time")
println("Saved: ", tex_file)


# ---- Step 5: test accuracy and F1-score -------------------------------------
println("\nTest accuracy (%) and F1-score")
columns = [Column("Acc.", "accuracy", "%.2f", :max), Column("F1", "f1", "%.4f", :max)]
print_table(results, methods, columns, names; layout = :cases)

tex_file = joinpath(run_folder, "logistic_classification.tex")
write_latex_table(tex_file, results, methods, columns, latex_names;
    layout  = :cases,
    caption = "Test accuracy (\\%) and F1-score of the solutions returned by the " *
              "algorithms. The positive class is \$+1\$. Best values are in bold; " *
              "\$^\\dagger\$ marks runs that did not reach the tolerance.",
    label   = "tab:logistic-classification")
println("Saved: ", tex_file)


# ---- Step 6: final objective values -----------------------------------------
println("\nFinal objective value h(x)")
columns = [Column("Objective", "objective", "%.8f", :none)]
print_table(results, methods, columns, names; layout = :cases)

tex_file = joinpath(run_folder, "logistic_objective.tex")
write_latex_table(tex_file, results, methods, columns, latex_names;
    layout  = :cases,
    caption = "Objective value \$h(x)\$ of~\\eqref{eq:logistic-model} at the points " *
              "returned by the algorithms. \$^\\dagger\$ marks runs that did not " *
              "reach the tolerance.",
    label   = "tab:logistic-objective")
println("Saved: ", tex_file)
