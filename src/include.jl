# =============================================================================
#  include.jl
#
#  Loads the complete common code in the correct order.
#  Every benchmark.jl, tables.jl and figures.jl starts with
#
#      include("../src/include.jl")
#
#  Order: each file uses only what is loaded before it.
#  Paths are relative to this folder (src/), so this works from any folder.
# =============================================================================

# Packages
include("deps.jl")

# Data types, stopping rules, parameters
include("types.jl")               # Problem, Solution
include("stopping.jl")            # Options, stopping_value   (uses Problem)
include("parameters.jl")          # parameter structs of the methods

# Utilities
include("utils/printing.jl")      # screen output              (uses Solution)
include("utils/logging.jl")       # saving and loading results (uses printing.jl)
include("utils/tables.jl")        # common table helpers (screen and LaTeX)
# utils/figures.jl is not loaded here: it needs Plots, so only the
# figures.jl scripts load it.

# Algorithms
include("algorithms/ATMPI.jl")    # proposed method (Algorithm 1 of the paper)
include("algorithms/MFRBSM.jl")   # Hieu, Anh, Muu (2021)
include("algorithms/aGRAAL.jl")   # Malitsky (2020)
include("algorithms/GFRB.jl")     # Nguyen (2026)
include("algorithms/FBF.jl")      # Tseng (2000)
include("algorithms/aGFRB.jl")    # Soe, Vetrivel, Yao (2026)
include("algorithms/FBM.jl")      # forward-backward (B cocoercive; logistic regression only)
