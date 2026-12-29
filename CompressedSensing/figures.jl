#=----------------------------------------------------------------------------
  FIGURES  Figures of the sparse signal recovery example:
             cs_mse_convergence   mean squared error ‖x_n − x_true‖²/N versus n,
                                  one panel per case (K, M, N)
             cs_signal_recovery   true signal and the nonzero entries
                                  (|xᵢ| > 10⁻³) of the signal recovered by
                                  ATMPI, for the case chosen below
  Run:   julia CompressedSensing/figures.jl
         (after benchmark.jl; the newest results folder is used)

  Output: .pdf and .png files in the results folder.

  Execution:
    Step 1. Load the common code and the figure helpers.
    Step 2. Load the newest results.
    Step 3. MSE figure: one panel per case, legend on top.
    Step 4. Signal recovery figure for one case and one method.
----------------------------------------------------------------------------=#


# ---- Step 1: load the code --------------------------------------------------
include("../src/include.jl")
include("../src/utils/figures.jl")


# ---- Step 2: newest results -------------------------------------------------
run_folder     = latest_run(joinpath(@__DIR__, "results"))
setup, results = load_results(joinpath(run_folder, "benchmark.jld2"))
methods        = setup["methods"]
ncases         = length(results)
println("Results folder: ", run_folder)

# Signal recovery figure: which case (index) and which method.
recovery_case   = ncases          # the largest case
recovery_method = "ATMPI"


# ---- Step 3: mean squared error versus iterations ---------------------------
# history[:error] holds ‖x_n − x_true‖; the MSE is its square divided by N.
panels = []
for c in 1:ncases
    r   = results[c]
    N   = r["N"]
    mse = e -> e^2 / N
    final = minimum(mse(r[m].history[:error][end]) for m in methods)
    push!(panels, convergence_panel(results, c, methods;
        key       = :error,
        transform = mse,
        bottom    = 10.0^floor(log10(final)),          # just below the final MSE
        title     = latexstring("($(r["K"]), $(r["M"]), $(r["N"]))"),
        xlabel    = L"\mathrm{Iteration}\ n",
        ylabel    = c == 1 ? L"\Vert x_n - x^{\mathrm{true}} \Vert^2 / N" : ""))
end

fig = plot(legend_panel(methods), plot(panels...; layout = (1, ncases));
           layout = @layout([a{0.07h}; b]),
           size = (780, 320), left_margin = 4Plots.mm, bottom_margin = 4Plots.mm)
save_figure(fig, run_folder, "cs_mse_convergence")


# ---- Step 4: signal recovery ------------------------------------------------
r      = results[recovery_case]
x_true = r["x_true"]
x_rec  = r[recovery_method].x
s      = method_style(recovery_method)

fig = plot(; xlabel = "Index i", ylabel = "Value", framestyle = :box,
           legend = :outertop, legend_column = 2, foreground_color_legend = nothing,
           legendfontsize = FONT_SIZE, guidefontsize = FONT_SIZE,
           tickfontsize = FONT_SIZE, gridalpha = 0.2, size = (700, 260),
           left_margin = 3Plots.mm, bottom_margin = 4Plots.mm,
           title = "(K, M, N) = ($(r["K"]), $(r["M"]), $(r["N"]))",
           titlefontsize = FONT_SIZE + 1)
sticks!(fig, 1:length(x_true), x_true; color = :black, linewidth = 1.0,
        label = "true signal")
# Only the entries of the recovered signal that are not (almost) zero.
shown = findall(v -> abs(v) > 1e-3, x_rec)
scatter!(fig, shown, x_rec[shown]; color = s.color, markershape = :circle,
         markersize = 4, markercolor = :white, markerstrokecolor = s.color,
         label = "recovered by $recovery_method (entries with |xᵢ| > 10⁻³)")

save_figure(fig, run_folder, "cs_signal_recovery")
