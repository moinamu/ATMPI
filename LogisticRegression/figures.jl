#=----------------------------------------------------------------------------
  FIGURES  Figures of the logistic regression example:
             logistic_residual_convergence   residual ‖x_n − J_1(x_n − B(x_n))‖
                                             versus n, one panel per dataset
             logistic_training_time          training time per dataset and
                                             method (bars, logarithmic axis)
  Run:   julia LogisticRegression/figures.jl
         (after benchmark.jl; the newest results folder is used)

  Output: .pdf and .png files in the results folder.

  Execution:
    Step 1. Load the common code and the figure helpers.
    Step 2. Load the newest results.
    Step 3. Residual figure: one panel per dataset, legend in the free slot.
    Step 4. Training time figure.
----------------------------------------------------------------------------=#


# ---- Step 1: load the code --------------------------------------------------
include("../src/include.jl")
include("../src/utils/figures.jl")


# ---- Step 2: newest results -------------------------------------------------
run_folder     = latest_run(joinpath(@__DIR__, "results"))
setup, results = load_results(joinpath(run_folder, "benchmark.jld2"))
methods        = setup["methods"]
ndata          = length(results)
println("Results folder: ", run_folder)


# ---- Step 3: residual versus iterations -------------------------------------
# Three panels per row. The legend fills the first free slot of the grid.
ncols = 3
nrows = cld(ndata + 1, ncols)                 # +1 slot for the legend

panels = []
for c in 1:ndata
    bottom_row  = c > ndata + 1 - ncols       # x label on the last panels
    left_column = (c - 1) % ncols == 0        # y label on the first column
    push!(panels, convergence_panel(results, c, methods;
        key    = :stop,
        title  = results[c]["case"],
        xlabel = bottom_row  ? L"\mathrm{Iteration}\ n" : "",
        ylabel = left_column ? L"\Vert x_n - J_1(x_n - B(x_n)) \Vert" : ""))
end
push!(panels, legend_panel(methods; columns = 1))
while length(panels) < nrows * ncols          # empty slots, if any
    push!(panels, plot(; framestyle = :none, grid = false, showaxis = false))
end

fig = plot(panels...; layout = (nrows, ncols), size = (780, 260 * nrows),
           left_margin = 4Plots.mm, bottom_margin = 3Plots.mm)
save_figure(fig, run_folder, "logistic_residual_convergence")


# ---- Step 4: training time --------------------------------------------------
fig = plot(time_bars(results, methods, [r["case"] for r in results];
                     ylabel = "Training time (s)");
           size = (640, 320), left_margin = 3Plots.mm)
save_figure(fig, run_folder, "logistic_training_time")
