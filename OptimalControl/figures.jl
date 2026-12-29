#=----------------------------------------------------------------------------
  FIGURES  Figures of the optimal control example:
             oc_residual_convergence   residual ‖u_n − J_1(u_n − B(u_n))‖_h
                                       versus n, one panel per grid N (2 × 2)
             oc_control_state          control and state computed by ATMPI
                                       for the grid chosen below
  Run:   julia OptimalControl/figures.jl
         (after benchmark.jl; the newest results folder is used)

  Output: .pdf and .png files in the results folder.

  Execution:
    Step 1. Load the common code, the problem and the figure helpers.
    Step 2. Load the newest results.
    Step 3. Residual figure: one panel per grid, legend on top.
    Step 4. Control and state figure for one grid and one method.
----------------------------------------------------------------------------=#


# ---- Step 1: load the code --------------------------------------------------
include("../src/include.jl")
include("problem.jl")                         # control_state for Step 4
include("../src/utils/figures.jl")


# ---- Step 2: newest results -------------------------------------------------
run_folder     = latest_run(joinpath(@__DIR__, "results"))
setup, results = load_results(joinpath(run_folder, "benchmark.jld2"))
methods        = setup["methods"]
ncases         = length(results)
println("Results folder: ", run_folder)

if ncases > 4
    error("the 2 × 2 layout holds at most 4 grids")
end

# Control and state figure: which grid (index) and which method.
control_case   = ncases           # the finest grid
control_method = "ATMPI"


# ---- Step 3: residual versus iterations -------------------------------------
panels = []
for c in 1:ncases
    bottom_row  = c > 2
    left_column = isodd(c)
    push!(panels, convergence_panel(results, c, methods;
        key    = :stop,
        title  = latexstring("N = $(results[c]["N"])"),
        xlabel = bottom_row  ? L"\mathrm{Iteration}\ n" : "",
        ylabel = left_column ? L"\Vert u_n - J_1(u_n - B(u_n)) \Vert_h" : ""))
end

fig = plot(legend_panel(methods), panels...;
           layout = @layout([a{0.04h}; grid(2, 2)]),
           size = (640, 520), left_margin = 3Plots.mm, bottom_margin = 2Plots.mm)
save_figure(fig, run_folder, "oc_residual_convergence")


# ---- Step 4: control and state ----------------------------------------------
r     = results[control_case]
N, h  = r["N"], r["h"]
u     = r[control_method].x
u0    = r["x0"]
t     = collect(0:N) .* h                        # grid points t_0, ..., t_N
state = control_state(u, h)
s     = method_style(control_method)

# Piecewise-constant controls: repeat the last value so the step reaches t_N.
step(v) = vcat(v, v[end])

common = (framestyle = :box, legendfontsize = FONT_SIZE, guidefontsize = FONT_SIZE,
          tickfontsize = FONT_SIZE, titlefontsize = FONT_SIZE + 1, gridalpha = 0.2,
          xlims = (0, t[end]), xlabel = L"t")

left = plot(; ylabel = L"u(t)", legend = :bottomleft, ylims = (-1.15, 1.15),
            title = "Control ($control_method, N = $N)", common...)
plot!(left, t, step(u0); seriestype = :steppost, color = :gray, linewidth = 0.8,
      label = "initial control")
plot!(left, t, step(u); seriestype = :steppost, color = s.color, linewidth = 1.8,
      label = "computed control")

right = plot(; ylabel = "state", legend = :topleft, title = "State", common...)
plot!(right, t, state[1, :]; color = s.color, linewidth = 1.8, label = L"x_1(t)")
plot!(right, t, state[2, :]; color = "#b2182b", linewidth = 1.8, linestyle = :dash,
      label = L"x_2(t)")

fig = plot(left, right; layout = (1, 2), size = (760, 300),
           left_margin = 3Plots.mm, bottom_margin = 4Plots.mm)
save_figure(fig, run_folder, "oc_control_state")
