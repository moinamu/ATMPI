#=----------------------------------------------------------------------------
  THETA TABLE  Table 2 of the paper: mean number of iterations of ATMPI,
               over the ten random problems of every dimension m, for
               different values of θ on the affine variational inclusion
               problem.
  Run:   julia AffineInclusion/theta_table.jl
         (after theta_effect.jl; the newest folder in results_theta/ is used)

  Output: the table on the screen and affine_theta_effect.tex in the same
          folder. Rows are the θ values (with their μ), columns are the
          dimensions m. The row of the θ used in Table 1 is in bold. If no
          run of a θ reached the tolerance, ">20000" is shown; if only some
          did, the mean over those runs is marked with †.

  Execution:
    Step 1. Load the common code.
    Step 2. Load the newest θ results.
    Step 3. Build the text of every cell.
    Step 4. Print the table on the screen.
    Step 5. Write the LaTeX table.
----------------------------------------------------------------------------=#


# ---- Step 1: load the code --------------------------------------------------
include("../src/include.jl")


# ---- Step 2: newest θ results -----------------------------------------------
run_folder     = latest_run(joinpath(@__DIR__, "results_theta"))
setup, results = load_results(joinpath(run_folder, "theta_effect.jld2"))

names  = setup["methods"]                 # "θ = 0", "θ = -0.1", ...
thetas = setup["thetas"]
mus    = setup["mus"]
used   = findfirst(θ -> θ == setup["theta_used"], thetas)   # row in bold
agg, dims = aggregate_cases(results, names, "m")       # averages over the seeds
nseeds = agg[1]["count"]
ncases = length(agg)
println("Results folder: ", run_folder)
println("Averages over $nseeds problems for every m.\n")


# ---- Step 3: text of every cell ---------------------------------------------
# Mean iterations from the common helper (NaN when no run converged).
iters = table_values(agg, names, Column("Iter.", "iter_mean", "%.1f"))

limit = setup["max_iterations"]
cells = [isnan(iters[k, c]) ? ">$limit" :
         @sprintf("%.1f", iters[k, c]) * (agg[c][names[k] * "_status"] == "maxiter" ? "†" : "")
         for k in 1:length(names), c in 1:ncases]              # θ × m


# ---- Step 4: table on the screen --------------------------------------------
@printf("%-14s %8s", "θ", "μ")
for r in agg
    print(lpad(r["case"], 12))
end
println()
println("-"^(23 + 12 * ncases))
for k in 1:length(thetas)
    label = @sprintf("%g", thetas[k]) * (k == used ? " (used)" : "")
    @printf("%-14s %8.3f", label, mus[k])
    for c in 1:ncases
        print(lpad(cells[k, c], 12))
    end
    println()
end


# ---- Step 5: LaTeX table ----------------------------------------------------
# Bold text; a math cell "$...$" needs \mathbf inside the math.
function bold(text)
    if startswith(text, "\$")
        return "\$\\mathbf{" * text[2:end-1] * "}\$"
    end
    return "\\textbf{" * text * "}"
end

tex_file = joinpath(run_folder, "affine_theta_effect.tex")
open(tex_file, "w") do io
    println(io, "\\begin{table}[ht]\\centering")
    println(io, "\\caption{Effect of the parameter \$\\theta\$ on ATMPI for the affine ",
                "variational inclusion problem (mean number of iterations over $nseeds ",
                "random problems for every \$m\$). For each \$\\theta\$, ",
                "\$\\mu=0.9\\sqrt{(1+\\theta)/(2(2+\\theta))}\$. The value ",
                "\$\\theta=", setup["theta_used"], "\$ (bold) is used in ",
                "Table~\\ref{tab:affine-iterations-time}.}\\label{tab:affine-theta}")
    println(io, "\\begin{tabular}{rr", "r"^ncases, "}\\toprule")

    # Header
    print(io, "\$\\theta\$ & \$\\mu\$")
    for r in agg
        print(io, " & \$m=", r["m"], "\$")
    end
    println(io, "\\\\ \\midrule")

    # One row per θ; the row of the θ used in Table 1 in bold
    for k in 1:length(thetas)
        row = [@sprintf("\$%g\$", thetas[k]), @sprintf("%.3f", mus[k])]
        for c in 1:ncases
            cell = replace(cells[k, c], "†" => "\$^\\dagger\$")
            push!(row, startswith(cell, ">") ? "\$" * cell * "\$" : cell)
        end
        if k == used
            row = bold.(row)
        end
        println(io, join(row, " & "), "\\\\")
    end

    println(io, "\\bottomrule\\end{tabular}\\end{table}")
end
println("\nSaved: ", tex_file)
