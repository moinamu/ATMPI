#=----------------------------------------------------------------------------
  FIGURES  Graph gap versus the iteration N on a log–log scale, for the
           matrix game: (a) adaptive stepsize, with a 1/N reference line;
           (b) constant stepsize, with the bound of the constant-stepsize
           corollary. Solid lines: weighted average ȳ_{1,N}; thin dashed
           lines: last iterate y_N.
  Run:   julia MatrixGame/figures.jl   (after benchmark.jl; newest results)

  Output: game_gap.pdf and .png in the results folder.
----------------------------------------------------------------------------=#

include("../src/include.jl")
include("../src/utils/figures.jl")

run_folder = latest_run(joinpath(@__DIR__, "results"))
file       = jldopen(joinpath(run_folder, "benchmark.jld2"))
setup, results = file["setup"], file["results"]
close(file)
println("Results folder: ", run_folder)

thetas = setup["thetas"]
N      = setup["N"]
colors = ["#2166ac", "#e66101", "#35a35a"]              # one colour per θ
shown  = unique(round.(Int, exp10.(range(0, log10(N); length = 400))))  # log-spaced n

positive(v) = [x > 0 ? x : NaN for x in v]               # log axis: drop ≤ 0

function gap_panel(mode, title)
    panel = plot(; xscale = :log10, yscale = :log10, title = title,
                 xlabel = L"\mathrm{Iteration}\ N", ylabel = L"\mathrm{Gap}",
                 framestyle = :box, legend = :bottomleft, legendfontsize = FONT_SIZE - 1,
                 guidefontsize = FONT_SIZE, tickfontsize = FONT_SIZE,
                 titlefontsize = FONT_SIZE + 1, gridalpha = 0.2,
                 foreground_color_legend = nothing, background_color_legend = nothing)
    for (k, θ) in enumerate(thetas)
        r = results[@sprintf("θ = %g, %s", θ, mode)]
        plot!(panel, shown, positive(r["gap_last"][shown]); color = colors[k],
              linestyle = :dash, linewidth = 0.7, alpha = 0.6, label = "")
        plot!(panel, shown, positive(r["gap_avg"][shown]); color = colors[k],
              linewidth = 1.8, label = latexstring("\\theta = $θ"))
        if mode == "constant"
            plot!(panel, shown, r["bound"][shown]; color = colors[k], linestyle = :dot,
                  linewidth = 1.2, label = "")
        end
    end
    if mode == "adaptive"
        r = results[@sprintf("θ = %g, %s", thetas[2], mode)]
        c = r["gap_avg"][N] * N                          # reference c/N through the end point
        plot!(panel, shown, c ./ shown; color = :black, linestyle = :dashdot,
              linewidth = 1.0, label = L"\mathcal{O}(1/N)")
    end
    return panel
end

fig = plot(gap_panel("adaptive", "(a) adaptive stepsize"),
           gap_panel("constant", "(b) constant stepsize (dotted: bound)");
           layout = (1, 2), size = (760, 320), left_margin = 4Plots.mm,
           bottom_margin = 4Plots.mm)
save_figure(fig, run_folder, "game_gap")
