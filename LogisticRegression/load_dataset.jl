#=----------------------------------------------------------------------------
  LOAD DATASET  Read a LIBSVM file.

  Functions:
    read_libsvm(file)     sparse matrix D (one sample per row) and the labels b,
                          as in the file
    load_dataset(file)    the same data with the labels mapped to {-1,+1}

  Every sample of the file is used. Labels:
    {-1,+1} kept;  {0,1}: 1 → +1, 0 → −1;  {1,2}: 1 → +1, 2 → −1.
----------------------------------------------------------------------------=#

using SparseArrays


"""
    read_libsvm(file) -> (D, b)

Read a file in LIBSVM format. Every line is
    label index:value index:value ...
`D` is a sparse matrix with one sample per row; `b` holds the labels.
"""
function read_libsvm(file::String)
    rows    = Int[]                     # row index of every stored entry
    columns = Int[]                     # column index of every stored entry
    values  = Float64[]                 # value of every stored entry
    b       = Float64[]                 # one label per sample

    for line in eachline(file)
        parts = split(line)
        if isempty(parts)
            continue                    # skip blank lines
        end

        push!(b, parse(Float64, parts[1]))
        i = length(b)                   # current sample (row)

        for pair in parts[2:end]
            index, value = split(pair, ':')
            push!(rows, i)
            push!(columns, parse(Int, index))
            push!(values, parse(Float64, value))
        end
    end

    n = isempty(columns) ? 0 : maximum(columns)     # number of features
    D = sparse(rows, columns, values, length(b), n)
    return D, b
end


"""
    load_dataset(file) -> (D, b)

All samples of the file, with labels in {-1,+1}.
"""
function load_dataset(file::String)
    D, b = read_libsvm(file)
    labels = unique(b)
    if all(l -> l in (-1.0, 1.0), labels)
        # already in {-1,+1}
    elseif all(l -> l in (0.0, 1.0), labels) || all(l -> l in (1.0, 2.0), labels)
        b = [l == 1 ? 1.0 : -1.0 for l in b]
    else
        error("labels must be binary: {-1,1}, {0,1} or {1,2}")
    end
    return D, b
end
