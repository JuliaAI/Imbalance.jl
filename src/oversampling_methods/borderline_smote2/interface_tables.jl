### BorderlineSMOTE2 TableTransforms Interface

struct BorderlineSMOTE2{T,R<:Union{Integer,AbstractRNG},I<:Integer} <: TransformsBase.Transform
    y_ind::I
    m::I
    k::I
    ratios::T
    rng::R
    try_preserve_type::Bool
    verbosity::I
end

TransformsBase.isrevertible(::Type{BorderlineSMOTE2}) = true
TransformsBase.isinvertible(::Type{BorderlineSMOTE2}) = false

"""
Instantiate a BorderlineSMOTE2 table transform
"""
function BorderlineSMOTE2(
    y_ind::Integer;
    m::Integer = 5,
    k::Integer = 5,
    ratios::Union{Nothing,AbstractFloat,Dict{T,<:AbstractFloat}} = 1.0,
    rng::Union{Integer,AbstractRNG} = default_rng(),
    try_preserve_type::Bool = true,
    verbosity::Integer = 1,
) where {T}
    return BorderlineSMOTE2(y_ind, m, k, ratios, rng, try_preserve_type, verbosity)
end

"""
Apply the BorderlineSMOTE2 transform to a table Xy

# Arguments

- `s::BorderlineSMOTE2`: A BorderlineSMOTE2 table transform

- `Xy::AbstractTable`: A table where each row is an observation

# Returns

- `Xyover::AbstractTable`: A table with both the original and new observations due to BorderlineSMOTE2
- `cache`: A cache that can be used to revert the oversampling
"""
function TransformsBase.apply(s::BorderlineSMOTE2, Xy)
    Xyover = borderline_smote2(
        Xy,
        s.y_ind;
        m = s.m,
        k = s.k,
        ratios = s.ratios,
        rng = s.rng,
        try_preserve_type = s.try_preserve_type,
        verbosity = s.verbosity,
    )
    cache = rowcount(Xy)
    return Xyover, cache
end

"""
Revert the oversampling done by BorderlineSMOTE2 by removing the new observations

# Arguments

- `s::BorderlineSMOTE2`: A BorderlineSMOTE2 table transform
- `Xyover::AbstractTable`: A table with both the original and new observations due to BorderlineSMOTE2
- `cache`: cache returned from `apply`

# Returns

- `Xy::AbstractTable`: A table with the original observations only
"""
TransformsBase.revert(::BorderlineSMOTE2, Xyover, cache) = revert_oversampling(Xyover, cache)

"""
Equivalent to `apply(s, Xy)`
"""
TransformsBase.reapply(s::BorderlineSMOTE2, Xy, cache) = TransformsBase.apply(s, Xy)
