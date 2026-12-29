#=----------------------------------------------------------------------------
  TABLES  Iterations and run time of the methods on sparse signal recovery.
  Run:   julia CompressedSensing/tables.jl
         (after benchmark.jl; the newest results folder is used)

  Output: the table on the screen and cs_iterations_time.tex in the results
          folder. Rows are methods, column groups are the cases (K, M, N).
          Best values in bold; "--" means the tolerance was not reached.
          The mean squared error ‖x − x_true‖²/N of the returned x is
          printed below the table.

  Execution:
    Step 1. Load the common code.
    Step 2. Load the newest results.
    Step 3. Table of iterations and time (screen and LaTeX).
    Step 4. Mean squared error of the returned solutions (screen).
----------------------------------------------------------------------------=#


# ---- Step 1: load the code --------------------------------------------------
include("../src/include.jl")


# ---- Step 2: newest results -------------------------------------------------
run_folder     = latest_run(joinpath(@__DIR__, "results"))
setup, results = load_results(joinpath(run_folder, "benchmark.jld2"))
methods        = setup["methods"]
limit          = setup["max_iterations"]
println("Results folder: ", run_folder, "\n")


# ---- Step 3: iterations and time --------------------------------------------
columns = [Column("Iter.", :iter, "%d"), Column("Time", :time, "%.3f")]

screen_titles = ["($(r["K"]), $(r["M"]), $(r["N"]))"         for r in results]
latex_titles  = ["\$($(r["K"]),$(r["M"]),$(r["N"]))\$"     for r in results]

print_table(results, methods, columns, screen_titles)

tex_file = joinpath(run_folder, "cs_iterations_time.tex")
write_latex_table(tex_file, results, methods, columns, latex_titles;
    caption = "Number of iterations and computation time (s) required to reach " *
              "\$\\|x_n - J_1(x_n - B(x_n))\\| \\le 10^{-6}\$ for the sparse " *
              "signal recovery problem, \$(K, M, N)\$ = (spikes, measurements, " *
              "unknowns). Best values are in bold; ``--'' means that the " *
              "tolerance was not reached within $limit iterations.",
    label   = "tab:cs-iterations-time")
println("\nSaved: ", tex_file)


# ---- Step 4: mean squared error of the returned solutions -------------------
println("\nMean squared error ‖x − x_true‖²/N of the returned solution")
@printf("%-8s", "Method")
for t in screen_titles
    print(lpad(t, 18))
end
println()
for m in methods
    @printf("%-8s", m)
    for r in results
        mse = sum(abs2, r[m].x - r["x_true"]) / r["N"]
        print(lpad(@sprintf("%.2e", mse), 18))
    end
    println()
end
