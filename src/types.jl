# types.jl
abstract type AbstractMaximizationMethod end

"""
Abstract supertype for methods used to maximise entropy with fixed marginal constraints.
"""
abstract type AbstractMarginalMethod <: AbstractMaximizationMethod end

"""
Marginal method that uses cone programming via the specified optimizer.

# Parameters
- `optimizer::MathOptInterface.AbstractOptimizer`: Optimizer used for cone programming.
"""
struct Cone <: AbstractMarginalMethod
	optimizer::MathOptInterface.AbstractOptimizer
end
Cone() = Cone(SCS.Optimizer())
Base.show(io::IO, ::MIME"text/plain", method::Cone) =
	print(io, "Cone programming\n\toptimizer = ", first(split(repr(method.optimizer), '\n')))
Base.show(io::IO, method::Cone) =
	print(io, "Cone(optimizer = ", first(split(repr(method.optimizer), '\n')), "())")
"""
Marginal method that uses a gradient-based approach for entropy maximisation.

# Parameters
- `iterations::Int`: Number of iterations to run, defaults to `10`.
- `optimizer::MathOptInterface.AbstractOptimizer`: Optimizer used for gradient updates.
"""
struct Gradient <: AbstractMarginalMethod
	iterations::Int
	optimizer::MathOptInterface.AbstractOptimizer
end
Gradient() = Gradient(10, SCS.Optimizer())
Gradient(iterations::Int) = Gradient(iterations, SCS.Optimizer())
Base.show(io::IO, ::MIME"text/plain", method::Gradient) =
	print(io, "Gradient Descent\n\toptimizer = ", first(split(repr(method.optimizer), '\n')), "\n\titerations = ", method.iterations)
Base.show(io::IO, method::Gradient) =
	print(io, "Gradient(optimizer = ", first(split(repr(method.optimizer), '\n')), "(), iterations = ", method.iterations, ")")

"""
Marginal method that uses the Iterative Proportional Fitting Procedure (IPFP).

# Parameters
- `iterations::Int`: Number of iterations for IPFP, defaults to `1000`.
- `tol::Float64`: Tolerance for IPFP, defaults to `1e-10`.
"""
struct Ipfp <: AbstractMarginalMethod
	iterations::Int
	tol::Float64
end
Ipfp() = Ipfp(1000, 1e-10)
Ipfp(iterations::Int) = Ipfp(iterations, 1e-10)
Base.show(io::IO, ::MIME"text/plain", method::Ipfp) =
	print(io, "Iterative Proportional Fitting\n\tmaximum iterations = ", method.iterations, "\n\ttolerance = ", method.tol)
Base.show(io::IO, method::Ipfp) =
	print(io, "Ipfp(iterations = ", method.iterations, ", tol = ", method.tol, ")")


"""
Abstract supertype for different entropy maximisation strategies.
"""
abstract type AbstractEntropyMethod <: AbstractMaximizationMethod end

"""
Abstract supertype for entropy methods based on polymatroid (submodular) constraints.
"""
abstract type PolymatroidEntropyMethod <: AbstractEntropyMethod end

"""
Polymatroid-based entropy method that uses empirical marginal entropies, with options for MLE correction and Zhang–Yeung inequalities.

# Parameters
- `mle_correction::Bool`: Apply Miller-Madow MLE bias correction (default `false`).
- `zhang_yeung::Bool`: Whether to include Zhang–Yeung inequalities (default `false`).
- `optimizer::MathOptInterface.AbstractOptimizer`: Optimizer to use.
"""
mutable struct RawPolymatroid <: PolymatroidEntropyMethod
	mle_correction::Bool
	zhang_yeung::Bool
	tolerance::NamedTuple{(:eps_abs,:eps_rel),Tuple{Float64,Float64}}
	optimizer::MathOptInterface.AbstractOptimizer
end

RawPolymatroid() = RawPolymatroid(false, false, (1e-4,1e-4), SCS.Optimizer())
RawPolymatroid(tolerance::Float64) = RawPolymatroid(false, false, (tolerance,tolerance), SCS.Optimizer())
RawPolymatroid(tolerance::Union{Tuple{Float64,Float64},NamedTuple{(:eps_abs,:eps_rel),Tuple{Float64,Float64}}}) = RawPolymatroid(false, false, tolerance, SCS.Optimizer())
RawPolymatroid(mle_correction::Bool) = RawPolymatroid(mle_correction, false, (1e-4,1e-4), SCS.Optimizer())
RawPolymatroid(mle_correction::Bool,tolerance::Float64) = RawPolymatroid(mle_correction, false, (tolerance,tolerance), SCS.Optimizer())
RawPolymatroid(mle_correction::Bool,tolerance::Union{Tuple{Float64,Float64},NamedTuple{(:eps_abs,:eps_rel),Tuple{Float64,Float64}}}) = RawPolymatroid(mle_correction, false, tolerance, SCS.Optimizer())
RawPolymatroid(mle_correction::Bool, zhang_yeung::Bool) = RawPolymatroid(mle_correction, zhang_yeung, (1e-4,1e-4), SCS.Optimizer())
RawPolymatroid(mle_correction::Bool, zhang_yeung::Bool,tolerance::Float64) = RawPolymatroid(mle_correction, zhang_yeung, (tolerance,tolerance), SCS.Optimizer())
RawPolymatroid(mle_correction::Bool, zhang_yeung::Bool,tolerance::Union{Tuple{Float64,Float64},NamedTuple{(:eps_abs,:eps_rel),Tuple{Float64,Float64}}}) = RawPolymatroid(mle_correction, zhang_yeung, tolerance, SCS.Optimizer())
Base.show(io::IO, ::MIME"text/plain", method::RawPolymatroid) =
	print(io, "Polymatroid approximation with naïve entropy estimation\n\tMLE correction = ", method.mle_correction, "\n\tZhang–Yeung inequalities included = ", method.zhang_yeung, "\n\tTolerance on constraints = ", method.tolerance, "\n\toptimizer = ", first(split(repr(method.optimizer), '\n')))
Base.show(io::IO, method::RawPolymatroid) =
	print(io, "RawPolymatroid(mle_correction = ", method.mle_correction, ", zhang_yeung = ", method.zhang_yeung, ", optimizer = ", first(split(repr(method.optimizer), '\n')), "())")

"""
	GCache

Lightweight cache for the auxiliary sequence `G` used by the G estimator.
The cache grows on demand and can be reused across calls to avoid recomputation.
"""
mutable struct GCache
	G::Vector{Float64}
	max_len::Int
end

"""
Polymatroid-based entropy method that uses the Grassberger entropy estimator for marginals.

# Parameters
- `zhang_yeung::Bool`: Whether to include Zhang–Yeung inequalities (default `false`).
- `optimizer::MathOptInterface.AbstractOptimizer`: Optimizer to use.
- `tolerance::Float64`: Relative tolerance for constraints (default `0`).
"""
struct GPolymatroid <: PolymatroidEntropyMethod
	zhang_yeung::Bool
	optimizer::MathOptInterface.AbstractOptimizer
	tolerance::NamedTuple{(:eps_abs,:eps_rel),Tuple{Float64,Float64}}
	cache::GCache
end

GPolymatroid() = GPolymatroid(false, SCS.Optimizer(), (1e-4,1e-4), GCache(; init_len=2))
GPolymatroid(zhang_yeung::Bool) = GPolymatroid(zhang_yeung, SCS.Optimizer(), 1e-4, GCache(; init_len=2))
GPolymatroid(tolerance::Float64) = GPolymatroid(false, SCS.Optimizer(), (tolerance, tolerance), GCache(; init_len=2))
GPolymatroid(tolerance::Union{Tuple{Float64,Float64},NamedTuple{(:eps_abs,:eps_rel),Tuple{Float64,Float64}}}) = GPolymatroid(false, SCS.Optimizer(), tolerance, GCache(; init_len=2))
GPolymatroid(zhang_yeung::Bool, optimizer::MathOptInterface.AbstractOptimizer, tolerance::Float64) = GPolymatroid(zhang_yeung, optimizer, (tolerance, tolerance), GCache(; init_len=2))
GPolymatroid(zhang_yeung::Bool, optimizer::MathOptInterface.AbstractOptimizer, tolerance::Union{Tuple{Float64,Float64},NamedTuple{(:eps_abs,:eps_rel),Tuple{Float64,Float64}}}) = GPolymatroid(zhang_yeung, optimizer, tolerance, GCache(; init_len=2))
GPolymatroid(zhang_yeung::Bool, tolerance::Float64, cache::GCache) = GPolymatroid(zhang_yeung, SCS.Optimizer(), (tolerance, tolerance), cache)
GPolymatroid(zhang_yeung::Bool, tolerance::Union{Tuple{Float64,Float64},NamedTuple{(:eps_abs,:eps_rel),Tuple{Float64,Float64}}}, cache::GCache) = GPolymatroid(zhang_yeung, SCS.Optimizer(), tolerance, cache)
GPolymatroid(zhang_yeung::Bool, tolerance::Float64) = GPolymatroid(zhang_yeung, SCS.Optimizer(), (tolerance, tolerance), GCache(; init_len=2))
GPolymatroid(zhang_yeung::Bool, tolerance::Union{Tuple{Float64,Float64},NamedTuple{(:eps_abs,:eps_rel),Tuple{Float64,Float64}}}) = GPolymatroid(zhang_yeung, SCS.Optimizer(), tolerance, GCache(; init_len=2))
Base.show(io::IO, ::MIME"text/plain", method::GPolymatroid) =
	print(io, "Polymatroid approximation with Grassberger estimator\n\tZhang–Yeung inequalities included = ", method.zhang_yeung, "\n\tTolerance on constraints = ", method.tolerance, "\n\toptimizer = ", first(split(repr(method.optimizer), '\n')))
Base.show(io::IO, method::GPolymatroid) =
	print(io, "GPolymatroid(zhang_yeung = ", method.zhang_yeung, ", optimizer = ", first(split(repr(method.optimizer), '\n')), "(), tolerance = ", method.tolerance, ", cache = GCache(max_len = ", method.cache.max_len, "))")

"""
Abstract supertype for structs containing the results of entropy maximisation.
"""
abstract type EResult end

"""
Holds the result of an entropy maximisation, storing the computed entropy value and the corresponding joint probability distribution.

# Parameters
- `entropy::Float64`: The computed entropy value.
- `joint_probability::Array{T}`: The joint probability distribution.
"""
struct EMResult <: EResult
	entropy::Float64
	joint_probability::Array{T} where T <: Real
	method:: Union{AbstractMarginalMethod, Nothing}
end

EMResult(joint_probability::Array{T}) where T <: Real =
	EMResult(distribution_entropy(joint_probability), joint_probability, nothing)
EMResult(entropy::Float64) =
	EMResult(entropy, Array{Float64}(undef, 0), nothing)
EMResult(entropy::Float64, joint_probability::Array{T}) where T <: Real =
	EMResult(entropy, joint_probability, nothing)
EMResult(entropy::Float64, method::AbstractMarginalMethod) =
	EMResult(entropy, Array{Float64}(undef, 0), method)
Base.show(io::IO, ::MIME"text/plain", result::EMResult) =
	print(io, "Entropy: ", result.entropy, "\nDistribution:\n\t", result.joint_probability, "\nMethod: ", repr(MIME"text/plain"(), result.method))
Base.show(io::IO, result::EMResult) =
	print(io, "EMResult(", result.entropy, ", ", result.joint_probability, ", ", result.method, ")")

"""
Holds the result of an entropy maximisation with fixed marginal entropies, storing the computed entropy value and the corresponding marginal entropies.

# Parameters
- `entropy::Float64`: The computed entropy value.
- `marginal_entropies::Dict{Vector{Int64}, T}`: The joint probability distribution.
- `method::Union{AbstractEntropyMethod, Nothing}`: The method used for entropy maximisation.
"""
struct EMFMEResult <: EResult
	entropy::Float64
	marginal_entropies::Dict{Vector{Int64}, T} where T <: Real
	method::Union{AbstractEntropyMethod, Nothing}
end
EMFMEResult(entropy::Float64) =
	EMFMEResult(entropy, Dict{Vector{Int64}, Float64}(), nothing)
EMFMEResult(entropy::Float64, method::AbstractEntropyMethod) =
	EMFMEResult(entropy, Dict{Vector{Int64}, Float64}(), method)
Base.show(io::IO, ::MIME"text/plain", result::EMFMEResult) =
	print(io, "Entropy: ", result.entropy, "\nMarginal Entropies:\n\t", result.marginal_entropies, "\nMethod: ", repr(MIME"text/plain"(), result.method))
Base.show(io::IO, result::EMFMEResult) =
	print(io, "EMFMEResult(", result.entropy, ", ", result.marginal_entropies, ", ", result.method, ")")
