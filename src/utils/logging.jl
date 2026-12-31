# =============================================================================
#  logging.jl
#  Saving and loading of benchmark results, and a readable text log.
#    save_results   stores the setup and the results of a run in a .jld2 file
#    load_results   reads them back (used by tables.jl and figures.jl)
#    write_log      writes a readable text log of the run
#
#  Files are written to the folder  <ProblemName>/results/<run_id>/ ,
#  where run_id is the date and time of the run, e.g. 20261222_103000.
#
#  Layout of the saved data (the same for all four problems)
#    setup     Dict with the settings of the run; setup["methods"] is the list
#              of method names in the order used in tables and figures
#              (optional setup["log_methods"]: the runs listed in the log)
#    results   one Dict per case, with
#                results[c]["case"]              name of the case
#                results[c][method]              Solution of that method
#                results[c][method * "_status"]  "converged", "maxiter" or "nonfinite"
#              and further values of the problem (for example "L" or "x0").
# =============================================================================


# ---- Save -------------------------------------------------------------------
#  Stores the setup and the results in a .jld2 file (the file is overwritten).

function save_results(path::String, setup, results)
    mkpath(dirname(path))                           # create the folder if needed
    jldsave(path; setup, results)
end


# ---- Load -------------------------------------------------------------------
#  Reads the setup and the results back from a .jld2 file.

function load_results(path::String)
    setup   = load(path, "setup")
    results = load(path, "results")
    return setup, results
end


# ---- Text log ---------------------------------------------------------------
#  Writes a readable text log: date, machine, Julia version, settings, and one
#  table per case. The machine data are used to describe the experiments in
#  the paper.

function write_log(path::String, setup, results)
    mkpath(dirname(path))
    open(path, "w") do io
        println(io, "Date          : ", Dates.format(now(), "yyyy-mm-dd HH:MM"))
        println(io, "Julia version : ", VERSION)
        println(io, "CPU           : ", Sys.cpu_info()[1].model)
        @printf(io, "Memory        : %.1f GiB\n", Sys.total_memory() / 2^30)
        println(io)

        println(io, "Setup")
        for key in sort(collect(keys(setup)))
            println(io, "  ", rpad(key, 16), ": ", setup[key])
        end

        for r in results
            println(io)
            println(io, r["case"])
            @printf(io, "  %-14s %8s %12s %8s %8s %12s  %s\n",
                    "Method", "Iter", "Time (s)", "#B", "#J", "Stop value", "Status")
            for method in get(setup, "log_methods", setup["methods"])
                sol = r[method]
                @printf(io, "  %-14s %8d %12.6f %8d %8d %12.2e  %s\n",
                        method, sol.iter, sol.time, sol.evals_B, sol.evals_J,
                        last_stop_value(sol), r[method * "_status"])
            end
        end
    end
end
