#=----------------------------------------------------------------------------
  FIGURES (common helpers)
  Plot style and convergence panels shared by the figures of every example.
  Loaded only by the figures.jl scripts (it needs the Plots package):

      include("../src/include.jl")
      include("../src/utils/figures.jl")

  How to extend:
    - New method: add one line to METHOD_STYLE. A method without a line
      gets a grey dashed line, so a figure is still produced.

  Functions:
    method_style(name)                       colour, line style, marker, width
    convergence_panel(results, c, methods; key, title, xlabel, ylabel,
                      transform, bottom)     one panel (values versus n)
    legend_panel(methods; columns)           an empty panel with the legend
    time_bars(results, methods, case_titles) run time per case and method (bars)
    save_figure(fig, folder, name)           save as .pdf and .png
----------------------------------------------------------------------------=#

using Plots, LaTeXStrings
gr()                                          # GR backend: works without a display


# ---- Style of every method --------------------------------------------------
# Same colours and lines in every figure of every example.
const METHOD_STYLE = Dict(
    "ATMPI"  => (color = "#2166ac", line = :solid,   marker = :circle,   width = 2.0),
    "MFRBSM" => (color = "#e66101", line = :dashdot, marker = :utriangle, width = 1.2),
    "aGRAAL" => (color = "#35a35a", line = :dot,     marker = :diamond,  width = 1.2),
    "GFRB"   => (color = "#7b3294", line = :dash,    marker = :dtriangle, width = 1.2),
    "FBF"    => (color = "#b2182b", line = :dashdot, marker = :xcross,   width = 1.2),
    "aGFRB"  => (color = "#8c6d31", line = :dot,     marker = :rect,     width = 1.2),
    "FBM"    => (color = "#4d4d4d", line = :dash,    marker = :star5,    width = 1.2),
)
const DEFAULT_STYLE = (color = "#7f7f7f", line = :dash, marker = :rect, width = 1.2)

method_style(name) = get(METHOD_STYLE, name, DEFAULT_STYLE)

# Open markers (white inside); a cross has no inside, so it keeps its colour.
marker_fill(s) = s.marker in (:xcross, :cross) ? s.color : :white

const FONT_SIZE = 8                           # tick and label size
const N_MARKERS = 8                           # markers per curve


# At most five ticks on the iteration axis, at steps 1, 2 or 5 × 10^k.
function iteration_ticks(x_max)
    raw  = x_max / 4
    base = 10.0^floor(log10(raw))
    step = base * (raw <= base ? 1 : raw <= 2base ? 2 : raw <= 5base ? 5 : 10)
    return 0:step:x_max
end


"""
    convergence_panel(results, c, methods; key = :stop, title = "",
                      xlabel = "", ylabel = "", transform = identity,
                      bottom = 2e-7)

One panel with the history `key` (:stop or :error) of every method in case
`c`, versus the iteration n = 0, 1, 2, ... on a logarithmic y-axis.
`transform` is applied to the history before plotting (for example
e -> e^2 / N turns ‖x_n − x*‖ into the mean squared error).
The x-axis ends a little after the slowest method that converged.
"""
function convergence_panel(results, c, methods; key::Symbol = :stop,
                           title = "", xlabel = "", ylabel = "",
                           transform = identity, bottom = 2e-7)
    r = results[c]

    # End of the x-axis: slowest method that reached the tolerance.
    done  = [r[m].iter for m in methods if r[m * "_status"] == "converged"]
    x_max = isempty(done) ? maximum(r[m].iter for m in methods) : ceil(Int, 1.05 * maximum(done))

    panel = plot(; yscale = :log10, xlims = (0, x_max), legend = false,
                 title = title, xlabel = xlabel, ylabel = ylabel,
                 titlefontsize = FONT_SIZE + 1, guidefontsize = FONT_SIZE,
                 tickfontsize = FONT_SIZE, framestyle = :box,
                 gridalpha = 0.2, gridlinewidth = 0.5,
                 xticks = iteration_ticks(x_max),
                 xformatter = v -> string(round(Int, v)))    # plain numbers: 5000, not 5×10³

    top = bottom
    for m in methods
        s = method_style(m)
        y = transform.(r[m].history[key])
        y = [v > 0 && isfinite(v) ? v : NaN for v in y]   # log axis: drop ≤ 0
        n = 0:length(y)-1
        visible = min(length(y), x_max + 1)
        top = max(top, maximum(filter(!isnan, y[1:visible]); init = bottom))

        plot!(panel, n, y; color = s.color, linestyle = s.line, linewidth = s.width)

        # A few markers at equal spacing on the visible part of the curve.
        idx = unique(round.(Int, range(1, visible; length = N_MARKERS)))
        scatter!(panel, n[idx], y[idx]; color = s.color, markershape = s.marker,
                 markersize = 3, markerstrokecolor = s.color,
                 markercolor = marker_fill(s))
    end

    # y-axis: from `bottom` to a little above the largest value,
    # labelled ticks every two decades.
    high = 2 * top
    ylims!(panel, (bottom, high))
    powers = floor(Int, log10(bottom)) + 1 : 2 : ceil(Int, log10(high))
    yticks!(panel, 10.0 .^ powers, [latexstring("10^{$p}") for p in powers])
    return panel
end


"""
    legend_panel(methods; columns = length(methods))

An empty panel that only shows the legend of `methods`. With the default
`columns` the legend is one line (put the panel above the others); with
columns = 1 it is one method per line (put it in a free slot of a grid).
"""
function legend_panel(methods; columns::Int = length(methods))
    panel = plot(; framestyle = :none, grid = false, showaxis = false,
                 legend = columns == 1 ? :inside : :top, legend_column = columns,
                 legendfontsize = FONT_SIZE, foreground_color_legend = nothing,
                 background_color_legend = nothing)
    for m in methods
        s = method_style(m)
        plot!(panel, [NaN], [NaN]; label = m, color = s.color, linestyle = s.line,
              linewidth = s.width, markershape = s.marker, markersize = 3,
              markerstrokecolor = s.color, markercolor = marker_fill(s))
    end
    return panel
end


"""
    time_bars(results, methods, case_titles; ylabel = "Time (s)")

Grouped bar chart of the run time: one group per case, one bar per method,
logarithmic y-axis. Only runs that converged get a bar (as in the tables).
"""
function time_bars(results, methods, case_titles; ylabel = "Time (s)")
    ncases = length(results)
    k      = length(methods)
    width  = 0.8 / k                                  # width of one bar

    times = [results[c][m * "_status"] == "converged" ? results[c][m].time : NaN
             for c in 1:ncases, m in methods]
    low   = 10.0^floor(log10(minimum(filter(!isnan, times))))   # bottom of the bars
    high  = 10.0^ceil(log10(maximum(filter(!isnan, times))))

    panel = plot(; yscale = :log10, ylims = (low, high), ylabel = ylabel,
                 xticks = (1:ncases, case_titles), xlims = (0.5, ncases + 0.5),
                 legend = :outertop, legend_column = k, legendfontsize = FONT_SIZE,
                 foreground_color_legend = nothing, guidefontsize = FONT_SIZE,
                 tickfontsize = FONT_SIZE, framestyle = :box, grid = :y,
                 gridalpha = 0.2)

    for (j, m) in enumerate(methods)
        s = method_style(m)
        x = (1:ncases) .- 0.4 .+ (j - 0.5) * width          # centre of each bar
        bar!(panel, x, times[:, j]; bar_width = width, fillrange = low,
             color = s.color, linecolor = s.color, label = m)
    end
    return panel
end


"""
    save_figure(fig, folder, name)

Save the figure as `name`.pdf (vector, for the paper) and `name`.png.
"""
function save_figure(fig, folder, name)
    savefig(fig, joinpath(folder, name * ".pdf"))
    savefig(fig, joinpath(folder, name * ".png"))
    println("Saved: ", joinpath(folder, name), ".pdf / .png")
end
