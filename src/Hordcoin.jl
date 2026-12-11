# Hordcoin.jl:

module Hordcoin

using ProgressMeter

using Combinatorics

using SCS
using MathOptInterface
using JuMP
using MosekTools

using CDDLib

export AbstractMarginalMethod
export Cone
export Gradient
export Ipfp

export PolymatroidEntropyMethod
export RawPolymatroid
export GPolymatroid
export GCache

export maximize_entropy
export connected_information

export distribution_entropy
export permutations_of_length
export precompute_entropies

export EResult
export EMResult
export EMFMEResult

include("types.jl")
include("utils.jl")
include("Gcorr.jl")
include("ipfp.jl")
include("exponentialCone.jl")
include("projectedGradient.jl")
include("polymatroid.jl")


"""
	maximize_entropy(joint_probability::Array{<:Real}, marginal_size::S, method::AbstractMaximizationMethod) -> EMResult where S<:Integer

Find the maximum-entropy distribution whose marginals of size `marginal_size` match those of `joint_probability`.

# Arguments
- `joint_probability::Array{<:Real}`: N-dimensional probability table (array) whose elements (non-negative) sum to ≈ 1 or an N-dimensional table of counts.
- `marginal_size::Int`: Order of the marginals of the constraint.
- `method::AbstractMaximizationMethod`: The method used for the maximization.

# Returns
- `EResult`: A result object holding the maximum **entropy** and more information about the maximally entropic distribution.
"""
function maximize_entropy end

"""
	maximize_entropy(joint_probability::Array{<:AbstractFloat}, marginal_size::S, method::AbstractMarginalMethod) where S<:Integer -> EMResult

When called with a MarginalMethod fixes **all** marginals of order `marginal_size` and maximizes Shannon entropy over the feasible set.

# Arguments
- `marginal_size::Int`: Order of the marginals to hold fixed. For example, `2` fixes every pairwise marginal.
- `method::AbstractMarginalMethod = Ipfp()`:
	- `Cone([optimizer])`: entropy maximization via exponential cone programming, by default with SCS optimizer.
	- `Gradient(iterations, optimizer)`: gradient-based approach, the default number of iterations is 10m the default optimizer is SCS.
	- `Ipfp([iterations, tol])`: Iterative proportional fitting, the default maximum number of iterations is 1000, the deafault tollerance is 1e-10.

# Returns
- `EResult`: A result object holding the maximum **entropy** and the **maximally entropic distribution**

# Throws
- `DomainError` if `marginal_size > ndims(joint_probability)`.
- `DomainError` if `marginal_size < 1`.
- `DomainError` if `sum(joint_probability)` is not approximately `1`.

If `marginal_size == ndims(joint_probability)`, the input is already fully specified; the function returns it unchanged.

# Examples
```julia-repl
julia> x = [0.1 0.4; 0.4 0.1]
2×2 Matrix{Float64}:
	0.1  0.4
	0.4  0.1

julia> maximize_entropy(x, 2)
Entropy: 1.7219280948873623
Distribution:
[0.1 0.4; 0.4 0.1]

julia> maximize_entropy(x, 1, Ipfp())
Entropy: 2.0
Distribution:
[0.25 0.25; 0.25 0.25]
```
"""
function maximize_entropy(joint_probability::Array{<:AbstractFloat}, marginal_size::S, method::AbstractMarginalMethod)::EMResult where S<:Integer

	marginal_size > ndims(joint_probability) &&
		throw(DomainError("Marginal size cannot be greater than number of dimensions of joint probability"))
	marginal_size < 1 &&
		throw(DomainError("Marginal size has to be positive"))
	!isapprox(sum(joint_probability), 1) &&
		throw(DomainError("Joint probability has to sum to 1"))

	if marginal_size == ndims(joint_probability)
		return EMResult(joint_probability)
	end

	marginals = permutations_of_length(marginal_size, ndims(joint_probability))

	return maximize_method(joint_probability, marginals, method)
end

"""
	maximize_entropy(joint_probability::Array{<:AbstractFloat}, marginal_size::S) where S<:Integer -> EMResult

When called with an array of floats assume fixed marginal distributions and defaults to the Ipfp method.
"""
function maximize_entropy(joint_probability::Array{<:AbstractFloat}, marginal_size::S)::EMResult where S<:Integer
	return maximize_entropy(joint_probability, marginal_size, Ipfp())
end

"""
	maximize_entropy(counts::Array{<:Integer}, marginal_size::S, method::AbstractMarginalMethod) where S<:Integer -> EMResult

When called with an array of integer counts and requiring maximization with fixed marginal distributions estimate the probability with the frequency.
"""
function maximize_entropy(counts::Array{<:Integer}, marginal_size::S, method::AbstractMarginalMethod)::EMResult where S<:Integer
	total = sum(counts)
	if total < 5*length(counts)
		@warn "Total counts ($total) is less than 5 times the number of elements ($(length(counts))) in the joint distribution. This may lead to poor estimates of the maximum entropy distribution."
	end
	return maximize_entropy(counts./total, marginal_size, method)
end

function maximize_method(joint_probability::Array{<:AbstractFloat}, marginals, method::Cone)
	maximum_entropy = cone_for_optimizer(joint_probability, marginals, method.optimizer)
	return EMResult(maximum_entropy.entropy, maximum_entropy.joint_probability, method)
end

function maximize_method(joint_probability::Array{<:AbstractFloat}, marginals, method::Gradient)
	maximum_entropy = descent(joint_probability, marginals; iterations = method.iterations, optimizer = method.optimizer)
	return EMResult(maximum_entropy.entropy, maximum_entropy.joint_probability, method)
end

function maximize_method(joint_probability::Array{<:AbstractFloat}, marginals, method::Ipfp)
	maximum_entropy = ipfp(joint_probability, marginals, iterations = method.iterations, tol = method.tol)
	return EMResult(maximum_entropy.entropy, maximum_entropy.joint_probability, method)
end

"""
	connected_information(joint_probability::Array, orders, method; precalculated_entropies, full_output::Bool=false) -> Tuple{Dict{Int, Float64}, Dict{Int, EResult}}

Compute connected information for **multiple orders** efficiently evaluating the maximum entropy for constraints at orders `m` and `m-1` for each requested order `m`.

# Arguments
- `joint_probability::Array{<:Real}`: N-dimensional probability table (array) whose elements (non-negative) sum to ≈ 1 or an N-dimensional table of counts.
- `orders`: Integer or vector of Integers. Order of the CI to compute. Values must satisfy `2 ≤ orders[i] ≤ ndims(joint_probability)`.
- `method::AbstractMaximizationMethod`: The method used for the maximization.

# Keywords
- `precalculated_entropies`: A dictionary of precalculated entropies used only by AbstractEntropyMethods.

# Returns
- `Tuple{Dict{Int, Float64}, Dict{Int, Float64}}`: A tuple containing two dictionaries: the first one maps order to connected information and the second one maps marginal size to entropy for the orders actually computed.
"""

function connected_information end

"""
	connected_information(joint_probability::Array{<:Real}, orders::Vector{Int}, method = Ipfp(); precalculated_entropies, full_output::Bool=false) -> Tuple{Dict{Int, Float64}, Dict{Int, EMResult}}

When called with a MarginalMethod fixes **all** marginals of order `marginal_size` and maximizes Shannon entropy over the feasible set.

# Arguments
- `joint_probability::Array{<:Real}`: N-dimensional probability table summing to ~1.
- `method = Ipfp()`: Optimization strategy used inside repeated `maximize_entropy` calls. Can be one of:
	- `Cone(optimizer = SCS.Optimizer())`: entropy maximization via exponential cone programming, by default with SCS optimizer.
	- `Gradient(iterations, optimizer = SCS.Optimizer())`: gradient-based approach, the default number of iterations is 10m the default optimizer is SCS.
	- `Ipfp([iterations, tol])`: Iterative proportional fitting, the default maximum number of iterations is 1000, the deafault tollerance is 1e-10.

# Keywords
- `precalculated_entropies`: Ignored.

# Throws
- `DomainError` if any `orders[i] > ndims(joint_probability)` or if any `orders[i] < 2`.

# Example
```julia-repl
julia> x = [0.25; 0;; 0; 0.25;;; 0; 0.25;; 0.25; 0]
2×2×2 Array{Float64, 3}:
[:, :, 1] =
 0.25  0.0
 0.0   0.25

[:, :, 2] =
 0.0   0.25
 0.25  0.0

julia> connected_information(x, [2, 3], Ipfp())
(Dict(2 => 0.0, 3 => 1.0), Dict{Int64, EMResult}(2 => EMResult(3.0, Float64[]), 3 => EMResult(2.0, Float64[]), 1 => EMResult(3.0, Float64[])))

julia> connected_information(x, [2, 3], Ipfp(); full_output=true)
(Dict(2 => 0.0, 3 => 1.0), Dict{Int64, EMResult}(2 => EMResult(3.0, [0.125 0.125; 0.125 0.125;;; 0.125 0.125; 0.125 0.125]), 3 => EMResult(2.0, [0.25 0.0; 0.0 0.25;;; 0.0 0.25; 0.25 0.0]), 1 => EMResult(3.0, [0.125 0.125; 0.125 0.125;;; 0.125 0.125; 0.125 0.125])))
```
"""
function connected_information(joint_probability::Array{T}, orders::Vector{<:Integer}, method::AbstractMarginalMethod; precalculated_entropies = Dict{Vector{Int}, Real}(), full_output::Bool=false)::Tuple{Dict{Int, Float64}, Dict{Int, EMResult}} where T <: Real

	sort!(orders)

	max_size = orders[end]
	min_size = orders[1]

	max_size > ndims(joint_probability) &&
		throw(DomainError("Marginal size cannot be greater than number of dimensions of joint probability"))
	min_size < 2 &&
		throw(DomainError("Marginal size for connected information cannot be less than 2"))

	set_marginals = Set([orders..., (orders .- 1)...])
	dict_results = Dict{Int, EMResult}()

	for m in set_marginals
		emresult = maximize_entropy(joint_probability, m, method)
		if full_output
			dict_results[m] = emresult
		else
			dict_results[m] = EMResult(emresult.entropy, method)
		end
	end

	ret_dict = Dict{Int, Float64}()

	for m in orders
		if (isnan(dict_results[m].entropy) || isnan(dict_results[m-1].entropy))
			n = m-1
			println("WARNING, order $m or $n has NaN entropy, skipping...")
			ret_dict[m] = NaN
			continue
		end
		ret_dict[m] = dict_results[m-1].entropy - dict_results[m].entropy
		if ret_dict[m] < 0
			@warn "Connected information at order $m is negative: $(ret_dict[m])"
		end
	end

	return ret_dict, dict_results
end

"""
	connected_information(joint_probability::Array{T}, orders::Vector{<:Integer}; precalculated_entropies = Dict{Vector{Int}, Real}()) where T <: AbstractFloat -> Tuple{Dict{Int, Float64}, Dict{Int, Float64}}

When called with an array of floats assume fixed marginal distributions and defaults to the Ipfp method.
"""
function connected_information(joint_probability::Array{T}, orders::Vector{<:Integer}; precalculated_entropies = Dict{Vector{Int}, Real}(), full_output::Bool=false)::Tuple{Dict{Int, Float64}, Dict{Int, EMResult}} where T <: AbstractFloat
	return connected_information(joint_probability, orders, Ipfp(); full_output)
end

"""
	connected_information(counts::Array{<:Integer}, orders::Vector{<:Integer}, method::AbstractMarginalMethod; precalculated_entropies = Dict{Vector{Int}, Real}()) -> Tuple{Dict{Int, Float64}, Dict{Int, Float64}}

When called with an array of integer counts and requiring maximization with fixed marginal distributions estimate the probability with the frequency.
"""
function connected_information(counts::Array{<:Integer}, orders::Vector{<:Integer}, method::AbstractMarginalMethod; precalculated_entropies = Dict{Vector{Int}, Real}(), full_output::Bool=false)::Tuple{Dict{Int, Float64}, Dict{Int, EMResult}}
	connected_information(counts ./ sum(counts), orders, method; full_output)
end

"""
	maximize_entropy(joint_probability::Array{<:Real}, marginal_size::S, method::AbstractEntropyMethod; precalculated_entropies = Dict{Vector{Integer}, Real}()) where S<:Integer -> EResult

When called with an EntropyMethod fixes the marginal distribution entropies for all marginals up to order `marginal_size` and maximizes the probability of the distribution.

# Arguments
- `marginal_size::Int`: Order of marginals up to which the **entropy** is kept fixed. For example, `2` fixes the entropy of 1D and 2D marginals.
- `method::AbstractEntropyMethod = RawPolymatroid()`:
	- `RawPolymatroid([mle_correction, zhang_yeung, optimizer])`: Polymatroid optimization with naive estimate of marginal entropies. Optionally include MLE correction and Zhang–Yeung inequalities. The optimizer can be an instance of "SCS" or "Mosek".
	- `GPolymatroid([zhang_yeung, optimizer, tolerance])`: Polymatroid optimization with Grassberger entropy estimator. Optionally include Zhang–Yeung inequalities. The optimizer can be an instance of "SCS" or "Mosek". The tolerance is a relaxation of the constraints to help convergence, can lead to negative CI.

# Throws
- `DomainError` if `marginal_size > ndims(joint_probability)` or `marginal_size < 1`.
- `DomainError` if `sum(joint_probability)` is not approximately `1` when using floats.
"""
function maximize_entropy(
	joint_probability::Array{<:Real},
	marginal_size::S,
	method::AbstractEntropyMethod;
	precalculated_entropies = Dict{Vector{Integer}, Real}())::EResult where S<:Integer
	marginal_size > ndims(joint_probability) &&
		throw(DomainError("Marginal size cannot be greater than number of dimensions of joint probability"))
	marginal_size < 1 &&
		throw(DomainError("Marginal size has to be positive"))

	if joint_probability isa Array{<:AbstractFloat}
		if ! (method isa RawPolymatroid)
			throw(DomainError("Method must be RawPolymatroid for fixed entropy maximization and normalized distribution."))
		end # better failing soon with a better error message
		!isapprox(sum(joint_probability), 1) &&
			throw(DomainError("Joint probability has to sum to 1"))
	else
		total = sum(joint_probability)
		if total < 5*length(joint_probability)
			@warn "Total counts ($total) is less than 5 times the number of elements ($(length(joint_probability))) in the joint distribution. This may lead to poor estimates of the maximum entropy distribution."
		end
	end

	return _max_ent(joint_probability, marginal_size, method; precalculated_entropies)
end

"""
	maximize_entropy(counts::Array{<:Integer}, marginal_size::S; precalculated_entropies = Dict{Vector{Integer}, Real}()) where S<:Integer -> EMFMEResult

When called with an array of integers assume fixed marginal distributions entropies and defaults to the RawPolymatroid method.
"""
function maximize_entropy(counts::Array{<:Integer}, marginal_size::S; precalculated_entropies = Dict{Vector{Integer}, Real}())::EMFMEResult where S<:Integer
	return maximize_entropy(counts, marginal_size, RawPolymatroid(); precalculated_entropies = precalculated_entropies)
end

function _max_ent(joint_probability::Array{T}, marginal_size::S, method::PolymatroidEntropyMethod;precalculated_entropies = Dict{Vector{Integer}, Real}())::EMFMEResult where {T<:Real} where S<:Integer
	res = polymatroid_optim(method, joint_probability, marginal_size; precalculated_entropies)
	ents = Dict{Vector{Int64}, Real}()
	for k in res[4]
		ents[k[1]]=res[2][k[2]]
    end
	return EMFMEResult(res[1], ents, method)
end

"""
	connected_information(joint_probability::Array{T}, orders::Vector{<:Integer}, method::AbstractEntropyMethod; precalculated_entropies = Dict{Vector{Integer}, Real}(), full_output::Bool=false) where T <: Real -> Tuple{Dict{Int, Float64}, Dict{Int, EResult}}

When called with an EntropyMethod fixes the marginal distribution entropies for all marginals up to order `marginal_size` and maximizes the probability of the distribution. When used with polymatroid-based methods reuses cached entropies across orders.

# Arguments
- `method::AbstractEntropyMethod = RawPolymatroid()`:
	- `RawPolymatroid([mle_correction, zhang_yeung, optimizer])`: Polymatroid optimization with naive estimate of marginal entropies. Optionally include MLE correction and Zhang–Yeung inequalities. The optimizer can be an instance of "SCS" or "Mosek".
	- `GPolymatroid([zhang_yeung, optimizer, tolerance])`: Polymatroid optimization with Grassberger entropy estimator. Optionally include Zhang–Yeung inequalities. The optimizer can be an instance of "SCS" or "Mosek". The tolerance is a relaxation of the constraints to help convergence, can lead to negative CI.

# Keywords
- `precalculated_entropies::Dict = Dict{Vector{Int}, Real}()`: Optional cache to speed up repeated entropy evaluations. Entropies should be computed using log2. See also: `precompute_entropies()`.

# Throws
- `DomainError` if any `orders[i] > ndims(unnormalized)` or if any `orders[i] < 2`.

If a required entropy is `NaN` for some order, a warning is printed and `NaN` is returned for that order.
"""
function connected_information(joint_probability::Array{T}, orders::Vector{<:Integer}, method::AbstractEntropyMethod; precalculated_entropies = Dict{Vector{Integer}, Real}(), full_output::Bool=false)::Tuple{Dict{Int, Float64}, Dict{Int, EResult}} where T <: Real
	if joint_probability isa Array{<:AbstractFloat}
		if ! (method isa RawPolymatroid)
			throw(DomainError("Method must be RawPolymatroid for fixed entropy maximization and normalized joint distribution."))
		end # better failing soon with a better error message
		!isapprox(sum(joint_probability), 1) &&
			throw(DomainError("Joint probability has to sum to 1"))
	else
		total = sum(joint_probability)
		if total < 5*length(joint_probability)
			@warn "Total counts ($total) is less than 5 times the number of elements ($(length(joint_probability))) in the joint distribution. This may lead to poor estimates of the connected information."
		end
	end
	sort!(orders)

	max_size = orders[end]
	min_size = orders[1]

	max_size > ndims(joint_probability) &&
		throw(DomainError("Marginal size cannot be greater than number of dimensions of joint probability"))
	min_size < 2 &&
		throw(DomainError("Marginal size for connected information cannot be less than 2"))

	set_marginals = Set([orders..., (orders .- 1)...])

	dict_results = _max_entropy_for_set(joint_probability, set_marginals, method; precalculated_entropies, full_output)


	ret_dict = Dict{Int, Float64}()

	for m in orders
		if (isnan(dict_results[m].entropy) || isnan(dict_results[m-1].entropy))
			n=m-1
			println("WARNING, order $m or $n has NaN entropy, skipping...")
			ret_dict[m] = NaN
			continue
		end
		ret_dict[m] = dict_results[m-1].entropy - dict_results[m].entropy
		if ret_dict[m] < 0
			@warn "Connected information at order $m is negative: $(ret_dict[m])"
		end
	end

	return ret_dict, dict_results
end

"""
	connected_information(counts::Array{<:Integer}, orders::Vector{<:Integer}; precalculated_entropies = Dict{Vector{Integer}, Real}()) -> Tuple{Dict{Int, Float64}, Dict{Int, Float64}}

When called with an array of integers assume fixed marginal distributions entropies and defaults to the RawPolymatroid method.
"""
function connected_information(counts::Array{<:Integer}, orders::Vector{<:Integer}; precalculated_entropies = Dict{Vector{Integer}, Real}(), full_output::Bool=false)::Tuple{Dict{Int, Float64}, Dict{Int, EMFMEResult}}
	return connected_information(counts, orders, RawPolymatroid(); precalculated_entropies = precalculated_entropies, full_output = full_output)
end

function connected_information(joint_probability::Array{T}, orders::S, method::AbstractMaximizationMethod; precalculated_entropies = Dict{Vector{Integer}, Real}(), full_output::Bool=false)::Tuple{Dict{Int, Float64}, Dict{Int, EResult}} where T <: Real where S <: Integer
	return connected_information(joint_probability, [orders], method; precalculated_entropies = precalculated_entropies, full_output = full_output)
end

function connected_information(joint_probability::Array{T}, orders::S; precalculated_entropies = Dict{Vector{Int}, Real}(), full_output::Bool=false)::Tuple{Dict{Int, Float64}, Dict{Int, EResult}} where T <: Real where S <: Integer
	return connected_information(joint_probability, [orders]; precalculated_entropies = precalculated_entropies, full_output = full_output)
end


"""
	connected_information(joint_probability::Array{T}, method::AbstractMaximizationMethod; precalculated_entropies = Dict{Vector{Integer}, Real}(), full_output::Bool=false) where T <: Real where S <: Integer -> Tuple{Dict{Int, Float64}, Dict{Int, EResult}} 

When called without specifying the orders, compute CI at all orders by default.
"""
function connected_information(joint_probability::Array{T}, method::AbstractMaximizationMethod; precalculated_entropies = Dict{Vector{Integer}, Real}(), full_output::Bool=false)::Tuple{Dict{Int, Float64}, Dict{Int, EResult}} where T <: Real
	return connected_information(joint_probability, collect(2:ndims(joint_probability)), method; precalculated_entropies = precalculated_entropies, full_output = full_output)
end

function connected_information(joint_probability::Array{T}; precalculated_entropies = Dict{Vector{Int}, Real}(), full_output::Bool=false)::Tuple{Dict{Int, Float64}, Dict{Int, EResult}} where T <: Real
	return connected_information(joint_probability, collect(2:ndims(joint_probability)); precalculated_entropies = precalculated_entropies, full_output = full_output)
end

function _max_entropy_for_set(joint_probability::Array{<:T}, marginal_size::Set{<:Integer}, method::PolymatroidEntropyMethod; precalculated_entropies = Dict{Vector{Int}, Real}(), full_output::Bool=false)::Dict{Int, EMFMEResult}  where T <: Real
	ent = precalculated_entropies
	si = Dict()
	result = Dict{Int, EMFMEResult}()
	for m in sort(collect(marginal_size), rev=true)
		val, h, ent, si = polymatroid_optim(
			method,
			joint_probability,
			m;
			precalculated_entropies = ent,
			set_to_index = si,
		)
		if full_output
			ents = Dict{Vector{Int64}, Real}()
			for k in si
				ents[k[1]]=h[k[2]]
			end
			result[m] = EMFMEResult(val, ents, method)
		else
			result[m] = EMFMEResult(val, method)
		end
	end
	return result
end

end # module

