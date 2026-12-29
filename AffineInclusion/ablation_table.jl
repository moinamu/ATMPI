#=----------------------------------------------------------------------------
  ABLATION TABLE  Mean number of iterations of the ablation variants of
                  ATMPI (θ = 0 / −0.1, with / without stepsize growth) over
                  the ten random problems of every dimension m.
  Run:   julia AffineInclusion/ablation_table.jl
         (after ablation.jl; the newest folder in results_ablation/ is used)

  Output: the table on the screen and affine_ablation.tex in the same folder.
          Rows are the variants, columns the dimensions m. The smallest
          mean of every column is in bold.

  Execution:
    Step 1. Load the common code.
    Step 2. Load the newest results and average over the seeds.
    Step 3. Print the table and write the LaTeX file.
----------------------------------------------------------------------------=#


# ---- Step 1: load the code --------------------------------------------------
include("../src/include.jl")


# ---- Step 2: newest results, averaged over the seeds ------------------------
run_folder     = latest_run(joinpath(@__DIR__, "results_ablation"))
setup, results = load_results(joinpath(run_folder, "ablation.jld2"))
names          = setup["methods"]
agg, dims      = aggregate_cases(results, names, "m")
nseeds         = agg[1]["count"]
println("Results folder: ", run_folder)
println("Averages over $nseeds problems for every m.\n")


# ---- Step 3: screen and LaTeX -----------------------------------------------
columns = [Column("Iter.", "iter_mean", "%.1f")]

print_table(agg, names, columns, ["m = $m" for m in dims])

# LaTeX names of the variants, e.g. "θ = -0.1, no growth" -> "$\theta=-0.1$, no growth"
latex_name(n) = replace(n, r"θ = ([-0-9.]+)" => s"$\\theta=\1$",
                           r"μ = ([0-9.]+)"  => s"$\\mu=\1$")

tex_file = joinpath(run_folder, "affine_ablation.tex")
write_latex_table(tex_file, agg, names, columns, ["\$m=$m\$" for m in dims];
    names   = latex_name.(names),
    caption = "Mean number of iterations of ATMPI over $nseeds random problems for " *
              "every dimension \$m\$, with and without averaging (\$\\theta=-0.1\$ and " *
              "\$\\theta=0\$) and with and without stepsize growth. All variants use " *
              "\$\\mu=$(setup["mu"])\$ and \$\\lambda_1=$(setup["lambda1"])\$. The last row is " *
              "MFRBSM with the same \$\\mu\$ and initial stepsize.",
    label   = "tab:affine-ablation")
println("\nSaved: ", tex_file)
