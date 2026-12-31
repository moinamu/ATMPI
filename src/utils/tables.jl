#=----------------------------------------------------------------------------
  TABLES (common helpers)
  Turn the saved results of a benchmark into a table on the screen and a
  LaTeX table for the paper. The same helpers are used by every example.

  A table shows, for every method and every case, one or more quantities
  (for example "Iter." and "Time"). Two layouts are available:
    layout = :methods   one row per method, one column group per case
    layout = :cases     one row per case,   one column group per method
  The best value of each case and quantity is printed in bold. Iterations
  and time of a run that did not converge are shown as "--"; a saved value
  (accuracy, objective, ...) of such a run is shown with the mark †.

  How to extend:
    - New method:   nothing to do here. The methods are read from
                    setup["methods"], which the benchmark writes.
    - New quantity: add one Column in the example's tables.jl, e.g.
                    Column("#B", :evals_B, "%d")                (Solution field)
                    Column("Acc.", "accuracy", "%.2f", :max)    (saved value)

  Functions:
    latest_run(results_root)                 path of the newest results folder
    Column(title, source, format[, best])    one quantity of the table
    table_values(results, methods, column)   matrix of values (methods × cases)
    print_table(results, methods, columns, case_titles; layout)
    write_latex_table(file, results, methods, columns, case_titles;
                      caption, label, layout)
    aggregate_cases(results, methods, key)   averages over cases with the same
                                             value of `key` (e.g. "m" over seeds)
----------------------------------------------------------------------------=#


"""
    latest_run(results_root)

Return the path of the newest results folder inside `results_root`.
Folder names are date and time (yyyymmdd_HHMMSS), so sorting the names
puts the newest one last.
"""
function latest_run(results_root::String)
    if !isdir(results_root) || isempty(readdir(results_root))
        error("no results found in $results_root; run the benchmark first")
    end
    return joinpath(results_root, last(sort(readdir(results_root))))
end


"""
    Column(title, source, format, best = :min)

One quantity shown in the table.
- `title`  : header text, e.g. "Iter."
- `source` : where the value is read:
               a Symbol  -> field of the Solution, e.g. :iter, :time
               a String  -> value saved by the benchmark as
                            results[c][method * "_" * source], e.g. "accuracy"
- `format` : printf format of one value, e.g. "%d" or "%.3f"
- `best`   : :min (smaller is better), :max (larger is better) or :none
"""
struct Column
    title  :: String
    source :: Union{Symbol, String}
    format :: String
    best   :: Symbol
end
Column(title, source, format) = Column(title, source, format, :min)


"""
    table_values(results, methods, column)

Matrix `V` with `V[i, c]` = value of `column` for method `i` in case `c`.
NaN (printed "--") means:
  - Solution field (iterations, time, ...): the run did not converge;
  - saved value (accuracy, objective, ...): the iterate is not finite.
"""
function table_values(results, methods, column::Column)
    V = fill(NaN, length(methods), length(results))
    for c in 1:length(results), (i, method) in enumerate(methods)
        status = results[c][method * "_status"]
        if column.source isa Symbol
            if status == "converged"
                V[i, c] = getfield(results[c][method], column.source)
            end
        else
            if status != "nonfinite"
                V[i, c] = results[c][method * "_" * column.source]
            end
        end
    end
    return V
end


# Text of one value with the format of its column ("--" for NaN).
function value_text(value, column::Column)
    if isnan(value)
        return "--"
    end
    return Printf.format(Printf.Format(column.format), value)
end


# Text of the best value of every case (as printed, so equal printed values
# are all marked as best). Empty text when nothing is marked.
function best_texts(V, column::Column)
    best = String[]
    for c in 1:size(V, 2)
        finite = filter(!isnan, V[:, c])
        if isempty(finite) || column.best == :none
            push!(best, "")
        elseif column.best == :max
            push!(best, value_text(maximum(finite), column))
        else
            push!(best, value_text(minimum(finite), column))
        end
    end
    return best
end


# All cells of the table in the chosen layout.
# Returns row titles, group titles and cells[row][group][quantity] as text,
# with `bold[row][group][quantity]` = true for the best values.
# `mark` is appended to a saved value of a run that did not converge.
function table_cells(results, methods, columns, case_titles, layout; mark = "†")
    values = [table_values(results, methods, col) for col in columns]
    best   = [best_texts(values[k], columns[k]) for k in 1:length(columns)]

    function text(i, c, k)
        t = value_text(values[k][i, c], columns[k])
        unconverged = results[c][methods[i] * "_status"] == "maxiter"
        if columns[k].source isa String && unconverged && t != "--"
            t = t * mark
        end
        return t
    end
    # Compare the value without the mark, so a marked value can also be best.
    isbest(i, c, k) = best[k][c] != "" &&
                      value_text(values[k][i, c], columns[k]) == best[k][c]

    if layout == :methods                       # rows = methods, groups = cases
        rows, groups = collect(methods), collect(case_titles)
        cells = [[[text(i, c, k)   for k in 1:length(columns)] for c in 1:length(results)] for i in 1:length(methods)]
        bold  = [[[isbest(i, c, k) for k in 1:length(columns)] for c in 1:length(results)] for i in 1:length(methods)]
    elseif layout == :cases                     # rows = cases, groups = methods
        rows, groups = collect(case_titles), collect(methods)
        cells = [[[text(i, c, k)   for k in 1:length(columns)] for i in 1:length(methods)] for c in 1:length(results)]
        bold  = [[[isbest(i, c, k) for k in 1:length(columns)] for i in 1:length(methods)] for c in 1:length(results)]
    else
        error("layout must be :methods or :cases")
    end
    return rows, groups, cells, bold
end


"""
    print_table(results, methods, columns, case_titles; layout = :methods)

Print the table on the screen. Best values are marked with "*".
"""
function print_table(results, methods, columns::Vector{Column}, case_titles;
                     layout::Symbol = :methods)
    rows, groups, cells, bold = table_cells(results, methods, columns, case_titles, layout)
    k     = length(columns)
    width = 11                                   # width of one sub-column
    first = max(10, maximum(length, rows) + 2)   # width of the first column

    print(rpad(layout == :methods ? "Method" : "Case", first))
    for g in groups
        print(lpad(g, width * k))
    end
    println()
    print(rpad("", first))
    for g in groups, col in columns
        print(lpad(col.title, width))
    end
    println()
    println("-"^(first + width * k * length(groups)))

    for r in 1:length(rows)
        print(rpad(rows[r], first))
        for g in 1:length(groups), j in 1:k
            mark = bold[r][g][j] ? " *" : "  "
            print(lpad(cells[r][g][j] * mark, width))
        end
        println()
    end
    println("(* = best value)")
end


"""
    write_latex_table(file, results, methods, columns, case_titles;
                      caption, label, layout = :methods, names = nothing)

Write the table as a LaTeX `table` environment (needs the booktabs package).
`case_titles` are the LaTeX titles of the cases, e.g. "\$m=200\$" or "a9a".
`names` are optional LaTeX titles of the methods (default: the method names).
"""
function write_latex_table(file, results, methods, columns::Vector{Column},
                           case_titles; caption::String, label::String,
                           layout::Symbol = :methods, names = nothing)
    rows, groups, cells, bold = table_cells(results, methods, columns,
                                            case_titles, layout; mark = "\$^\\dagger\$")
    latex = names === nothing ? [replace(m, "_" => "\\_") for m in methods] : names
    if layout == :methods
        rows = latex
    else
        groups = latex
    end
    k = length(columns)

    open(file, "w") do io
        println(io, "\\begin{table}[ht]\\centering")
        println(io, "\\caption{", caption, "}\\label{", label, "}")
        println(io, "\\setlength{\\tabcolsep}{4pt}")
        println(io, "\\begin{tabular}{l", "r"^(k * length(groups)), "}\\toprule")

        # Header: group titles over their sub-columns
        for g in groups
            print(io, " & \\multicolumn{$k}{c}{", g, "}")
        end
        println(io, "\\\\")
        for g in 1:length(groups)
            from = 2 + (g - 1) * k
            print(io, "\\cmidrule(lr){$from-$(from + k - 1)}")
        end
        println(io)
        print(io, layout == :methods ? "Method" : "Dataset")
        for g in groups, col in columns
            print(io, " & ", col.title)
        end
        println(io, "\\\\ \\midrule")

        # Rows; best values in bold
        for r in 1:length(rows)
            print(io, rows[r])
            for g in 1:length(groups), j in 1:k
                text = cells[r][g][j]
                if bold[r][g][j]
                    text = "\\textbf{" * text * "}"
                end
                print(io, " & ", text)
            end
            println(io, "\\\\")
        end

        println(io, "\\bottomrule\\end{tabular}\\end{table}")
    end
end


"""
    aggregate_cases(results, methods, key) -> (agg, values)

Average the runs of all cases that have the same value of `key`, for
example the ten random problems (seeds) of every dimension m:

    agg, dims = aggregate_cases(results, methods, "m")

For every value v of `key` (in the order of first appearance), agg contains
one entry with, for every method:
    method * "_iter_mean"  mean number of iterations of the converged runs
    method * "_time_mean"  mean run time of the converged runs (s)
    method * "_iter_min", method * "_iter_max"   range of the iterations
    method * "_converged"  number of converged runs
    method * "_status"     "converged" if all runs converged, else "maxiter"
                           (or "nonfinite" if no run converged)
These are saved values, so they are used with Column("Iter.", "iter_mean", ...).
"""
function aggregate_cases(results, methods, key)
    values = unique([r[key] for r in results])
    agg = Dict{String, Any}[]
    for v in values
        group = [r for r in results if r[key] == v]
        entry = Dict{String, Any}("case" => "$key = $v", key => v, "count" => length(group))
        for m in methods
            done = [r[m] for r in group if r[m * "_status"] == "converged"]
            entry[m * "_converged"] = length(done)
            if isempty(done)
                entry[m * "_status"] = "nonfinite"
                for f in ("iter_mean", "time_mean", "iter_min", "iter_max")
                    entry[m * "_" * f] = NaN
                end
                continue
            end
            entry[m * "_status"]    = length(done) == length(group) ? "converged" : "maxiter"
            entry[m * "_iter_mean"] = sum(s.iter for s in done) / length(done)
            entry[m * "_time_mean"] = sum(s.time for s in done) / length(done)
            entry[m * "_iter_min"]  = minimum(s.iter for s in done)
            entry[m * "_iter_max"]  = maximum(s.iter for s in done)
        end
        push!(agg, entry)
    end
    return agg, values
end
