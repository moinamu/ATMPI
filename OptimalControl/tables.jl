#=----------------------------------------------------------------------------
  TABLES  Iterations, run time and objective value of the methods on the
          optimal control problem.
  Run:   julia OptimalControl/tables.jl
         (after benchmark.jl; the newest results folder is used)

  Output: the table on the screen and oc_iterations_time.tex in the results
          folder. Rows are methods, column groups are the grids N.
          Best iterations and time in bold; "--" means the tolerance was not
          reached. The objective −x₁(2) + x₂(2)² of the returned control is
          shown for every run, without bold (the methods reach the same value).

  Execution:
    Step 1. Load the common code.
    Step 2. Load the newest results.
    Step 3. Table of iterations, time and objective (screen and LaTeX).
----------------------------------------------------------------------------=#


# ---- Step 1: load the code --------------------------------------------------
include("../src/include.jl")


# ---- Step 2: newest results -------------------------------------------------
run_folder     = latest_run(joinpath(@__DIR__, "results"))
setup, results = load_results(joinpath(run_folder, "benchmark.jld2"))
methods        = setup["methods"]
limit          = setup["max_iterations"]
println("Results folder: ", run_folder, "\n")


# ---- Step 3: iterations, time and objective ---------------------------------
columns = [
    Column("Iter.", :iter,       "%d"),
    Column("Time",  :time,       "%.3f"),
    Column("Obj.",  "objective", "%.5f", :none),   # no bold: all methods reach the same value
]

screen_titles = [r["case"]                  for r in results]   # "N = 100"
latex_titles  = ["\$N=$(r["N"])\$"         for r in results]   # "$N=100$"

print_table(results, methods, columns, screen_titles)

tex_file = joinpath(run_folder, "oc_iterations_time.tex")
write_latex_table(tex_file, results, methods, columns, latex_titles;
    caption = "Number of iterations, computation time (s) and objective value " *
              "\$-x_1(2) + x_2(2)^2\$ for the optimal control problem with " *
              "\$N\$ control intervals. Best values are in bold; ``--'' means " *
              "that \$\\|u_n - J_1(u_n - B(u_n))\\|_h \\le 10^{-6}\$ was not " *
              "reached within $limit iterations.",
    label   = "tab:oc-iterations-time")
println("\nSaved: ", tex_file)
