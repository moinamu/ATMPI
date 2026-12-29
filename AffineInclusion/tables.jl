#=----------------------------------------------------------------------------
  TABLES  Table 1 of the paper: iterations and run time of the methods on the
          affine variational inclusion problem, averaged over the ten random
          problems (seeds) of every dimension m.
  Run:   julia AffineInclusion/tables.jl
         (after benchmark.jl; the newest results folder is used)

  Output: the table on the screen and affine_iterations_time.tex in the
          results folder, and the range (min–max) of the iterations on the
          screen. Methods are read from the results, so a method added to
          benchmark.jl appears here without any change. A mean marked with †
          means that not all ten runs of that method reached the tolerance;
          the mean is then taken over the runs that did.

  Execution:
    Step 1. Load the common code.
    Step 2. Load the newest results and average over the seeds.
    Step 3. Choose the quantities (columns) of the table.
    Step 4. Print the table and write the LaTeX file.
    Step 5. Print the range of the iterations and the number of converged runs.
----------------------------------------------------------------------------=#


# ---- Step 1: load the code --------------------------------------------------
include("../src/include.jl")


# ---- Step 2: newest results, averaged over the seeds ------------------------
run_folder     = latest_run(joinpath(@__DIR__, "results"))
setup, results = load_results(joinpath(run_folder, "benchmark.jld2"))
methods        = setup["methods"]
agg, dims      = aggregate_cases(results, methods, "m")     # one entry per m
nseeds         = agg[1]["count"]
println("Results folder: ", run_folder)
println("Averages over $nseeds problems for every m.\n")


# ---- Step 3: quantities of the table ----------------------------------------
columns = [
    Column("Iter.", "iter_mean", "%.1f"),      # mean number of iterations
    Column("Time",  "time_mean", "%.4f"),      # mean run time (s)
]

screen_titles = ["m = $m"          for m in dims]
latex_titles  = ["\$m=$m\$"        for m in dims]


# ---- Step 4: screen and LaTeX -----------------------------------------------
print_table(agg, methods, columns, screen_titles)

tex_file = joinpath(run_folder, "affine_iterations_time.tex")
write_latex_table(tex_file, agg, methods, columns, latex_titles;
    caption = "Mean number of iterations and mean computation time (s) over " *
              "$nseeds random problems for every dimension \$m\$, for the affine " *
              "variational inclusion problem. Best values are in bold.",
    label   = "tab:affine-iterations-time")
println("\nSaved: ", tex_file)


# ---- Step 5: range of the iterations ----------------------------------------
println("\nRange of the iterations (min–max) and converged runs")
@printf("%-8s", "Method")
for m in dims
    print(lpad("m = $m", 18))
end
println()
for method in methods
    @printf("%-8s", method)
    for e in agg
        text = @sprintf("%g–%g (%d/%d)", e[method * "_iter_min"], e[method * "_iter_max"],
                        e[method * "_converged"], e["count"])
        print(lpad(text, 18))
    end
    println()
end
