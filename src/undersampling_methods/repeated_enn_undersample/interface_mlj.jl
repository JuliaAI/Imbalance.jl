### RepeatedENNUndersampler with MLJ Interface

mutable struct RepeatedENNUndersampler{
    T,
    S<:AbstractString,
    I<:Integer,
    R<:Union{Integer,AbstractRNG},
} <: Static
    k::I
    keep_condition::S
    max_iter::I
    min_ratios::T
    force_min_ratios::Bool
    rng::R
    try_preserve_type::Bool
end

"""
Check whether the given model hyperparameters are valid and clean them if necessary.
"""
function MMI.clean!(r::RepeatedENNUndersampler)
    message = ""
    if r.k < 1
        throw(ERR_NONPOS_K(r.k))
    end
    if r.max_iter < 1
        throw(ERR_NONPOS_MAX_ITER(r.max_iter))
    end
    if !(r.keep_condition in ["exists", "mode", "only mode", "all"])
        throw(ERR_KEEP_CONDS)
    end
    return message
end

"""
Initiate a RepeatedENNUndersampler model with the given hyper-parameters.
"""
function RepeatedENNUndersampler(;
    k::Integer = 5,
    keep_condition::AbstractString = "mode",
    max_iter::Integer = 100,
    min_ratios::Union{Nothing,AbstractFloat,Dict{T,<:AbstractFloat}} = 1.0,
    force_min_ratios::Bool = false,
    rng::Union{AbstractRNG,Integer} = default_rng(),
    try_preserve_type::Bool = true,
) where {T}
    model = RepeatedENNUndersampler(
        k,
        keep_condition,
        max_iter,
        min_ratios,
        force_min_ratios,
        rng,
        try_preserve_type,
    )
    MMI.clean!(model)
    return model
end

"""
Undersample data X, y using RepeatedENNUndersampler
"""
function MMI.transform(r::RepeatedENNUndersampler, _, X, y)
    return repeated_enn_undersample(
        X,
        y;
        k = r.k,
        keep_condition = r.keep_condition,
        max_iter = r.max_iter,
        min_ratios = r.min_ratios,
        force_min_ratios = r.force_min_ratios,
        rng = r.rng,
        try_preserve_type = r.try_preserve_type,
    )
end
function MMI.transform(r::RepeatedENNUndersampler, _, X::AbstractMatrix{<:Real}, y)
    return repeated_enn_undersample(
        X,
        y;
        k = r.k,
        keep_condition = r.keep_condition,
        max_iter = r.max_iter,
        min_ratios = r.min_ratios,
        force_min_ratios = r.force_min_ratios,
        rng = r.rng,
    )
end

MMI.metadata_pkg(
    RepeatedENNUndersampler,
    name = "Imbalance",
    package_uuid = "c709b415-507b-45b7-9a3d-1767c89fde68",
    package_url = "https://github.com/JuliaAI/Imbalance.jl",
    is_pure_julia = true,
)

MMI.metadata_model(
    RepeatedENNUndersampler,
    input_scitype = Tuple{Union{Table(Continuous),AbstractMatrix{Continuous}},AbstractVector},
    output_scitype = Tuple{Union{Table(Continuous),AbstractMatrix{Continuous}},AbstractVector},
    load_path = "Imbalance.MLJ.RepeatedENNUndersampler",
)
function MMI.transform_scitype(s::RepeatedENNUndersampler)
    return Tuple{
        Union{Table(Continuous),AbstractMatrix{Continuous}},
        AbstractVector{<:Finite},
    }
end

"""
$(MMI.doc_header(RepeatedENNUndersampler))

`RepeatedENNUndersampler` undersamples a dataset using Repeated Edited Nearest Neighbors (RENN),
  which repeatedly applies Edited Nearest Neighbors (`ENNUndersampler`) until convergence or
  `max_iter` iterations are reached, as proposed in Tomek, I. (1976). An Experiment with the
  Edited Nearest-Neighbor Rule. IEEE Transactions on Systems, Man, and Cybernetics, SMC-6(6), 448–452.


# Training data

In MLJ or MLJBase, wrap the model in a machine by
    mach = machine(model)

There is no need to provide any data here because the model is a static transformer.

Likewise, there is no need to `fit!(mach)`.

For default values of the hyper-parameters, model can be constructed by
    model = RepeatedENNUndersampler()


# Hyperparameters

$(COMMON_DOCS["K"])

- `keep_condition::AbstractString="mode"`: The condition that leads to cleaning a point upon violation. Takes one of `"exists"`, `"mode"`, `"only mode"` and `"all"`
    - `"exists"`: the point has at least one neighbor from the same class
    - `"mode"`: the class of the point is one of the most frequent classes of the neighbors (there may be many)
    - `"only mode"`: the class of the point is the single most frequent class of the neighbors
    - `"all"`: the class of the point is the same as all the neighbors

- `max_iter::Integer=100`: Maximum number of ENN iterations to perform. Must be greater than `0`.

$(COMMON_DOCS["MIN-RATIOS-UNDERSAMPLE"])

$(COMMON_DOCS["FORCE-MIN-RATIOS"])

$(COMMON_DOCS["RNG"])

$(COMMON_DOCS["TRY_PRESERVE_TYPE"])

# Transform Inputs

$((COMMON_DOCS["INPUTS"]))

# Transform Outputs

$(COMMON_DOCS["OUTPUTS-UNDER"])

# Operations

- `transform(mach, X, y)`: resample the data `X` and `y` using RepeatedENNUndersampler, returning the undersampled
  versions


# Example

```julia
using MLJ
import Imbalance

# set probability of each class
class_probs = [0.5, 0.2, 0.3]
num_rows, num_continuous_feats = 100, 5
# generate a table and categorical vector accordingly
X, y = Imbalance.generate_imbalanced_data(num_rows, num_continuous_feats;
                                min_sep=0.01, stds=[3.0 3.0 3.0], class_probs, rng=42)

# load RepeatedENN model type:
RepeatedENNUndersampler = @load RepeatedENNUndersampler pkg=Imbalance

# undersample the majority classes to sizes relative to the minority class:
undersampler = RepeatedENNUndersampler(max_iter=10, min_ratios=0.5, rng=42)
mach = machine(undersampler)
X_under, y_under = transform(mach, X, y)
```

"""
RepeatedENNUndersampler
