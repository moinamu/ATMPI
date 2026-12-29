#=----------------------------------------------------------------------------
  METRICS  Test accuracy and F1-score of a computed coefficient vector x.

  Prediction: +1 when ⟨dᵢ, x⟩ > 0, otherwise −1. The positive class is +1.
  A sample with ⟨dᵢ, x⟩ = 0 (for example an empty row of D) is predicted −1.

      accuracy  = (TP + TN) / (number of samples)
      F1-score  = 2TP / (2TP + FP + FN)

  Both are NaN when x or the scores contain NaN or Inf.

  Functions:
    classification_metrics(D, b, x)     (accuracy, f1), accuracy in [0, 1]
    majority_metrics(b)                 (accuracy, f1) of always predicting the
                                        larger class of the labels b
----------------------------------------------------------------------------=#


"""
    classification_metrics(D, b, x) -> (accuracy, f1)
"""
function classification_metrics(D, b, x)
    if !all(isfinite, x)
        return NaN, NaN
    end
    score = D * x
    if !all(isfinite, score)
        return NaN, NaN
    end

    prediction = [s > 0 ? 1.0 : -1.0 for s in score]

    TP = count((prediction .==  1) .& (b .==  1))     # true positives
    TN = count((prediction .== -1) .& (b .== -1))     # true negatives
    FP = count((prediction .==  1) .& (b .== -1))     # false positives
    FN = count((prediction .== -1) .& (b .==  1))     # false negatives

    accuracy = (TP + TN) / length(b)
    f1       = (2TP + FP + FN) > 0 ? 2TP / (2TP + FP + FN) : 0.0
    return accuracy, f1
end


"""
    majority_metrics(b) -> (accuracy, f1)

Accuracy and F1-score of the trivial classifier that always predicts the
larger class of the labels b (a baseline for imbalanced test sets). The F1-score
is 0 when the larger class is −1, since then no sample is predicted positive.
"""
function majority_metrics(b)
    positives = count(==(1), b)
    negatives = length(b) - positives
    if positives >= negatives
        return positives / length(b), 2positives / (2positives + negatives)
    else
        return negatives / length(b), 0.0
    end
end
