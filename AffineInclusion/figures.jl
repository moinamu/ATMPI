#=----------------------------------------------------------------------------
  FIGURES  Figure 1 of the paper: residual ‖x_n − J_1(x_n − B(x_n))‖ versus
           the iteration n for the affine variational inclusion problem,
           one panel per dimension m (2 × 2), legend on top. For every m,
           the problem with seed 1 is shown.
  Run:   julia AffineInclusion/figures.jl
         (after benchmark.jl; the newest results folder is used)

  Output: affine_residual_convergence.pdf and .png in the results folder.
          The run times are in Table 1 (tables.jl), so no time figure.

  Execution:
    Step 1. Load the common code and the figure helpers.
    Step 2. Load the newest results.
    Step 3. Draw one panel per case.
    Step 4. Put the legend on top and save the figure.
----------------------------------------------------------------------------=#


# ---- Step 1: load the code --------------------------------------------------
include("../src/include.jl")
include("../src/utils/figures.jl")


# ---- Step 2: newest results -------------------------------------------------
run_folder     = latest_run(joinpath(@__DIR__, "results"))
setup, results = load_results(joinpath(run_folder, "benchmark.jld2"))
results        = [r for r in results if r["seed"] == 1]   # one problem per m: seed 1
methods        = setup["methods"]
ncases         = length(results)
println("Results folder: ", run_folder)

if ncases > 4
    error("the 2 × 2 layout holds at most 4 cases")
end


# ---- Step 3: one panel per case ---------------------------------------------
panels = []
for c in 1:ncases
    bottom_row  = c > 2                          # x label only on the bottom row
    left_column = isodd(c)                       # y label only on the left column
    push!(panels, convergence_panel(results, c, methods;
        key    = :stop,
        title  = latexstring("m = $(results[c]["m"])"),
        xlabel = bottom_row  ? L"\mathrm{Iteration}\ n" : "",
        ylabel = left_column ? L"\Vert x_n - J_1(x_n - B(x_n)) \Vert" : ""))
end


# ---- Step 4: legend on top and save -----------------------------------------
fig = plot(legend_panel(methods), panels...;
           layout = @layout([a{0.04h}; grid(2, 2)]),
           size = (640, 520), left_margin = 3Plots.mm, bottom_margin = 2Plots.mm)

save_figure(fig, run_folder, "affine_residual_convergence")
