#=----------------------------------------------------------------------------
  LOAD DATASET  Read LIBSVM files and return training and test data.

  Functions:
    read_libsvm(file)                    sparse matrix D (one sample per row)
                                         and the labels b, as in the file
    load_dataset(train_file, test_file; test_fraction, split_seed)
                                         training and test data, labels in {-1,+1}

  Training and test data:
    - test_file given:  the official LIBSVM training and test files are used.
    - test_file == "":  the training file is split at random into
                        (1 − test_fraction) training and test_fraction test
                        samples, with its own random generator (split_seed).

  Labels are mapped to {-1,+1} with one rule for both parts:
    {-1,+1} kept;  {0,1}: 1 → +1, 0 → −1;  {1,2}: 1 → +1, 2 → −1.
  Both matrices get the same number of columns (a file may contain fewer
  features than the other).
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
    load_dataset(train_file, test_file; test_fraction = 0.2, split_seed = 1)
        -> (D_train, b_train, D_test, b_test, split)

`split` is "official" or "random".
"""
function load_dataset(train_file::String, test_file::String;
                      test_fraction::Float64 = 0.2, split_seed::Int = 1)

    D_train, b_train = read_libsvm(train_file)

    if test_file != ""
        # Official training and test files.
        D_test, b_test = read_libsvm(test_file)
        split = "official"
    else
        # Random split of the single file, with its own random generator.
        m      = size(D_train, 1)
        n_test = round(Int, test_fraction * m)
        order  = randperm(MersenneTwister(split_seed), m)

        test_rows  = order[1:n_test]
        train_rows = order[n_test+1:end]

        D_test,  b_test  = D_train[test_rows, :],  b_train[test_rows]
        D_train, b_train = D_train[train_rows, :], b_train[train_rows]
        split = "random"
    end

    # Labels in {-1,+1}, with one rule for both parts.
    labels = unique(vcat(b_train, b_test))
    if all(l -> l in (-1.0, 1.0), labels)
        # already in {-1,+1}
    elseif all(l -> l in (0.0, 1.0), labels) || all(l -> l in (1.0, 2.0), labels)
        b_train = [l == 1 ? 1.0 : -1.0 for l in b_train]
        b_test  = [l == 1 ? 1.0 : -1.0 for l in b_test]
    else
        error("labels must be binary: {-1,1}, {0,1} or {1,2}")
    end

    # Same number of features in both parts (add zero columns if needed).
    n = max(size(D_train, 2), size(D_test, 2))
    D_train = [D_train spzeros(size(D_train, 1), n - size(D_train, 2))]
    D_test  = [D_test  spzeros(size(D_test, 1),  n - size(D_test, 2))]

    return D_train, b_train, D_test, b_test, split
end
