# =============================================================================
#  deps.jl
#  The packages that the whole project needs.
#  include.jl loads this file first.
#
#  A package that only one problem needs is loaded in that problem's folder:
#    - SparseArrays : only LogisticRegression (to read the LIBSVM data files)
#    - Plots, LaTeXStrings : only the figures (loaded by src/utils/figures.jl)
# =============================================================================

# ---- Packages that come with Julia ------------------------------------------
using LinearAlgebra     # norm, dot and other vector and matrix tools
using Random            # random numbers with a fixed seed, so runs can be repeated
using Printf            # print numbers in a fixed format (screen, log files, tables)
using Dates             # today's date and time (used to name the results folder)
using Statistics        # median of the run times of repeated runs

# ---- Package that must be installed -----------------------------------------
using JLD2              # save the results of a run to a file and read them back
