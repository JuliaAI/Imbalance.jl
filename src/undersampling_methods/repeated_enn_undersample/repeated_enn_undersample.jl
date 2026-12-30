"""
    repeated_enn_undersample(
        X, y; k = 5, keep_condition = "mode", max_iter = 100,
        min_ratios = 1.0, force_min_ratios = false,
        rng = default_rng(), try_preserve_type = true
    )

# Description

Undersample a dataset using Repeated Edited Nearest Neighbors (RENN) [1], which
    repeatedly applies Edited Nearest Neighbors (`enn_undersample`) until no further
    observations are removed or `max_iter` iterations are reached.

# Positional Arguments

$(COMMON_DOCS["INPUTS"])

# Keyword Arguments

$(COMMON_DOCS["K-FULL"])

- `keep_condition::AbstractString="mode"`: The condition that leads to removing a point upon violation. Takes one of `"exists"`, `"mode"`, `"only mode"` and `"all"`
    - `"exists"`: the point has at least one neighbor from the same class
    - `"mode"`: the class of the point is one of the most frequent classes of the neighbors (there may be many)
    - `"only mode"`: the class of the point is the single most frequent class of the neighbors
    - `"all"`: the class of the point is the same as all the neighbors

- `max_iter::Integer=100`: Maximum number of ENN iterations to perform. Must be greater than `0`.

$(COMMON_DOCS["MIN-RATIOS-UNDERSAMPLE"])

$(COMMON_DOCS["FORCE-MIN-RATIOS"])

$(COMMON_DOCS["RNG"])

$(COMMON_DOCS["TRY_PRESERVE_TYPE"])

# Returns

$(COMMON_DOCS["OUTPUTS-UNDER"])


# Example
```julia
using Imbalance

# set probability of each class
class_probs = [0.5, 0.2, 0.3]
num_rows, num_continuous_feats = 100, 5
# generate a table and categorical vector accordingly
X, y = generate_imbalanced_data(num_rows, num_continuous_feats;
                                min_sep=0.01, stds=[3.0 3.0 3.0], class_probs, rng=42)

# apply repeated enn undersampling
X_under, y_under = repeated_enn_undersample(X, y; k=3, keep_condition="only mode",
                                            max_iter=10, min_ratios=0.5, rng=42)
```

# MLJ Model Interface

Simply pass the keyword arguments while initiating the `RepeatedENNUndersampler` model and pass the
    positional arguments `X, y` to the `transform` method.

```julia
using MLJ
RepeatedENNUndersampler = @load RepeatedENNUndersampler pkg=Imbalance

# Wrap the model in a machine
undersampler = RepeatedENNUndersampler(k=3, keep_condition="only mode", max_iter=10, min_ratios=0.5, rng=42)
mach = machine(undersampler)

# Provide the data to transform (there is nothing to fit)
X_under, y_under = transform(mach, X, y)
```
You can read more about this `MLJ` interface by accessing it from MLJ's [model browser](https://alan-turing-institute.github.io/MLJ.jl/dev/model_browser/).


# TableTransforms Interface

This interface assumes that the input is one table `Xy` and that `y` is one of the columns. Hence, an integer `y_ind`
    must be specified to the constructor to specify which column `y` is followed by other keyword arguments.
    Only `Xy` is provided while applying the transform.

```julia
using Imbalance
using Imbalance.TableTransforms

# Generate imbalanced data
num_rows = 100
num_features = 5
y_ind = 3
Xy, _ = generate_imbalanced_data(num_rows, num_features;
                                 min_sep=0.01, stds=[3.0 3.0 3.0], class_probs=[0.5, 0.2, 0.3], insert_y=y_ind, rng=42)

# Initiate RepeatedENNUndersampler model
undersampler = RepeatedENNUndersampler(y_ind; k=3, keep_condition="only mode", max_iter=10, rng=42)
Xy_under = Xy |> undersampler
Xy_under, cache = TableTransforms.apply(undersampler, Xy)    # equivalently
```
The `reapply(undersampler, Xy, cache)` method from `TableTransforms` simply falls back to `apply(undersampler, Xy)` and `revert(undersampler, Xy, cache)`
is not supported.

# References
[1] Tomek, I. (1976). An Experiment with the Edited Nearest-Neighbor Rule.
    IEEE Transactions on Systems, Man, and Cybernetics, SMC-6(6), 448–452.
"""
function repeated_enn_undersample(
    X::AbstractMatrix{<:Real},
    y::AbstractVector;
    k::Integer = 5,
    keep_condition::AbstractString = "mode",
    max_iter::Integer = 100,
    min_ratios = 1.0,
    force_min_ratios::Bool = false,
    rng::Union{AbstractRNG,Integer} = default_rng(),
    try_preserve_type::Bool = true,
)
    max_iter < 1 && throw(ERR_NONPOS_MAX_ITER(max_iter))
    rng = rng_handler(rng)
    X_curr, y_curr = X, y
    for _ in 1:max_iter
        X_next, y_next = enn_undersample(
            X_curr,
            y_curr;
            k,
            keep_condition,
            min_ratios,
            force_min_ratios,
            rng,
            try_preserve_type,
        )
        length(y_next) == length(y_curr) && break
        X_curr, y_curr = X_next, y_next
        size(X_curr, 1) <= 1 && break
    end
    return X_curr, y_curr
end

# dispatch for when X is a table
function repeated_enn_undersample(
    X,
    y::AbstractVector;
    k::Integer = 5,
    keep_condition::AbstractString = "mode",
    max_iter::Integer = 100,
    min_ratios = 1.0,
    force_min_ratios::Bool = false,
    rng::Union{AbstractRNG,Integer} = default_rng(),
    try_preserve_type::Bool = true,
)
    X_under, y_under = tablify(
        repeated_enn_undersample,
        X,
        y;
        try_preserve_type = try_preserve_type,
        encode_func = generic_encoder,
        decode_func = generic_decoder,
        k,
        keep_condition,
        max_iter,
        min_ratios,
        force_min_ratios,
        rng,
    )
    return X_under, y_under
end

# dispatch for table inputs where y is one of the columns
function repeated_enn_undersample(
    Xy,
    y_ind::Integer;
    k::Integer = 5,
    keep_condition::AbstractString = "mode",
    max_iter::Integer = 100,
    min_ratios = 1.0,
    force_min_ratios::Bool = false,
    rng::Union{AbstractRNG,Integer} = default_rng(),
    try_preserve_type::Bool = true,
)
    Xy_under = tablify(
        repeated_enn_undersample,
        Xy,
        y_ind;
        try_preserve_type = try_preserve_type,
        encode_func = generic_encoder,
        decode_func = generic_decoder,
        k,
        keep_condition,
        max_iter,
        min_ratios,
        force_min_ratios,
        rng,
    )
    return Xy_under
end
