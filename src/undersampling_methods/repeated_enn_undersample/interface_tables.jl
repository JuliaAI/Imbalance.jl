### RepeatedENNUndersampler TableTransforms Interface

struct RepeatedENNUndersampler{T,I<:Integer,S<:AbstractString,R<:Union{AbstractRNG,Integer}} <:
       Transform
    y_ind::I
    k::I
    keep_condition::S
    max_iter::I
    min_ratios::T
    force_min_ratios::Bool
    rng::R
    try_preserve_type::Bool
end

"""
Instantiate a RepeatedENNUndersampler table transform
"""
function RepeatedENNUndersampler(
    y_ind::Integer;
    k::Integer = 5,
    keep_condition::AbstractString = "mode",
    max_iter::Integer = 100,
    min_ratios::Union{Nothing,AbstractFloat,Dict{T,<:AbstractFloat}} = 1.0,
    force_min_ratios::Bool = false,
    rng::Union{AbstractRNG,Integer} = default_rng(),
    try_preserve_type::Bool = true,
) where {T}
    return RepeatedENNUndersampler(
        y_ind,
        k,
        keep_condition,
        max_iter,
        min_ratios,
        force_min_ratios,
        rng,
        try_preserve_type,
    )
end

TransformsBase.isrevertible(::Type{RepeatedENNUndersampler}) = false
TransformsBase.isinvertible(::Type{RepeatedENNUndersampler}) = false

"""
Apply the RepeatedENNUndersampler transform to a table Xy

# Arguments

- `r::RepeatedENNUndersampler`: A RepeatedENNUndersampler table transform
- `Xy::AbstractTable`: A table where each row is an observation

# Returns

- `Xy_under::AbstractTable`: A table with the undersampled observations due to RepeatedENNUndersampler
"""
function TransformsBase.apply(r::RepeatedENNUndersampler, Xy)
    Xy_under = repeated_enn_undersample(
        Xy,
        r.y_ind;
        k = r.k,
        keep_condition = r.keep_condition,
        max_iter = r.max_iter,
        min_ratios = r.min_ratios,
        force_min_ratios = r.force_min_ratios,
        rng = r.rng,
        try_preserve_type = r.try_preserve_type,
    )
    return Xy_under, nothing
end

"""
Equivalent to `apply(r, Xy)`
"""
TransformsBase.reapply(r::RepeatedENNUndersampler, Xy, cache) = TransformsBase.apply(r, Xy)
