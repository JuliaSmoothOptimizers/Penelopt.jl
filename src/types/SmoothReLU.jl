abstract type AbstractSmoothReLU{T,S} end

set_penalty!(h::AbstractSmoothReLU, lambda) = (h.lambda = lambda)
set_smoothing!(h::AbstractSmoothReLU, β) = (h.β = β)
get_smoothing(h::AbstractSmoothReLU) = h.β

# Each concrete `AbstractSmoothReLU` is a smoothing ρ(s; β) of max(0, -s), where s is the
# distance to a bound (s = x - l or s = u - x). It only has to implement
#   smoothrelu(h, s, β)   = ρ(s; β),
#   dsmoothrelu(h, s, β)  = ρ'(s; β),
#   d2smoothrelu(h, s, β) = ρ''(s; β);
# the generic functions below handle the loops over the bounds.

# TODO: add softplus

"""
    build_smooth_relu(kind::Symbol, l, u, z_l, z_u, β, lambda)

Return the smooth ReLU selected by `kind`:
- `:squareplus`: `SquarePlus` (CHKS smoothing, default);
- `:logbarrier`: `LogBarrierPlus` (log barrier of the elastic formulation).
"""
function build_smooth_relu(kind::Symbol, l, u, z_l, z_u, β, lambda)
  kind == :squareplus && return SquarePlus(l, u, z_l, z_u, β, lambda)
  kind == :logbarrier && return LogBarrierPlus(l, u, z_l, z_u, β, lambda)
  throw(
    ArgumentError(
      "Penelopt.jl: unknown smooth ReLU `$(repr(kind))`. Supported values are :squareplus and :logbarrier.",
    ),
  )
end

"""
    SquarePlus(l, u, z_l, z_u, β, lambda)

CHKS smoothing ρ(s; β) = (√(s² + 4β²) - s) / 2 of max(0, -s).
"""
mutable struct SquarePlus{T,S} <: AbstractSmoothReLU{T,S}
  l::S
  u::S
  z_l::S
  z_u::S
  β::T
  lambda::T
end

function NLPModels.obj(φ::AbstractSmoothReLU, x; β = nothing)
  v, vβ = zero(eltype(x)), isnothing(β) ? φ.β : β
  for i in eachindex(x)
    isfinite(φ.l[i]) && (v += smoothrelu(φ, x[i] - φ.l[i], vβ))
    isfinite(φ.u[i]) && (v += smoothrelu(φ, φ.u[i] - x[i], vβ))
  end
  return v * φ.lambda
end

function add_grad!(φ::AbstractSmoothReLU, x, g; α = one(eltype(g)), β = nothing)
  vβ = isnothing(β) ? φ.β : β
  for i in eachindex(x)
    isfinite(φ.l[i]) && (g[i] += α * φ.lambda * dsmoothrelu(φ, x[i] - φ.l[i], vβ))
    isfinite(φ.u[i]) && (g[i] -= α * φ.lambda * dsmoothrelu(φ, φ.u[i] - x[i], vβ))
  end
end

function add_l_grad!(φ::AbstractSmoothReLU, x, g; α = one(eltype(g)), β = nothing)
  vβ = isnothing(β) ? φ.β : β
  for i in eachindex(x)
    isfinite(φ.l[i]) && (g[i] += α * φ.lambda * dsmoothrelu(φ, x[i] - φ.l[i], vβ))
  end
end

function add_u_grad!(φ::AbstractSmoothReLU, x, g; α = one(eltype(g)), β = nothing)
  vβ = isnothing(β) ? φ.β : β
  for i in eachindex(x)
    isfinite(φ.u[i]) && (g[i] -= α * φ.lambda * dsmoothrelu(φ, φ.u[i] - x[i], vβ))
  end
end

function add_hess_diag!(φ::AbstractSmoothReLU, x, d; β = nothing)
  vβ = isnothing(β) ? φ.β : β
  for i in eachindex(x)
    isfinite(φ.l[i]) && (d[i] += φ.lambda * d2smoothrelu(φ, x[i] - φ.l[i], vβ))
    isfinite(φ.u[i]) && (d[i] += φ.lambda * d2smoothrelu(φ, φ.u[i] - x[i], vβ))
  end
end

smoothrelu(::SquarePlus, s, β) = squareplus(s, β)
dsmoothrelu(::SquarePlus, s, β) = dsquareplus(s, β)
d2smoothrelu(::SquarePlus, s, β) = d2squareplus(s, β)

function squareplus(x, β)
  iszero(β) && return max(zero(x), -x)
  r = sqrt(x^2 + 4 * β^2)
  return x ≥ 0 ? (2 * β^2) / (r + x) : (r - x) / 2
end

function dsquareplus(x, β)
  if iszero(β)
    return x > 0 ? zero(x) : -one(x)
  else
    return - squareplus(x, β) / sqrt(x^2 + 4 * β^2)
  end
end

function d2squareplus(x, β)
  iszero(β) && return zero(x)
  return (2 * β^2) / sqrt(x^2 + 4 * β^2)^3
end

"""
    LogBarrierPlus(l, u, z_l, z_u, β, lambda)

Smoothing of max(0, -s) given by the log barrier of its elastic formulation

    ρ(s; β) = min_{σ > max(0, -s)} σ - β log(σ) - β log(s + σ)   (+ constant),

which has the closed form

    ρ(s; β) = (√(s² + 4β²) - s) / 2 - β log((√(s² + 4β²) + 2β) / (4β)).

With μ = λβ and the multiplier z = -λρ'(s; β) ∈ (0, λ), the pair (s, z) satisfies

    s z (λ - z) = μ (λ - 2z),

which behaves like s z = μ when z → 0 and like (-s)(λ - z) = μ when z → λ.
Unlike `SquarePlus`, ρ is unbounded below: ρ(s; β) ≈ -β log(s / (4β)) for s ≫ β.
"""
mutable struct LogBarrierPlus{T,S} <: AbstractSmoothReLU{T,S}
  l::S
  u::S
  z_l::S
  z_u::S
  β::T
  lambda::T
end

smoothrelu(::LogBarrierPlus, s, β) = logbarrierplus(s, β)
dsmoothrelu(::LogBarrierPlus, s, β) = dlogbarrierplus(s, β)
d2smoothrelu(::LogBarrierPlus, s, β) = d2logbarrierplus(s, β)

# With r = √(s² + 4β²), the optimal elastic slack is σ = β + (r - s) / 2 and
# t = s + σ = β + (r + s) / 2. Both are computed with `squareplus` to avoid cancellation.
function logbarrierplus(s, β)
  iszero(β) && return max(zero(s), -s)
  r = sqrt(s^2 + 4 * β^2)
  return squareplus(s, β) - β * log((r + 2 * β) / (4 * β))
end

# ρ'(s; β) = -β / t
function dlogbarrierplus(s, β)
  if iszero(β)
    return s > 0 ? zero(s) : -one(s)
  else
    return -β / (β + squareplus(-s, β))
  end
end

# ρ''(s; β) = β / (σ² + t²)
function d2logbarrierplus(s, β)
  iszero(β) && return zero(s)
  σ = β + squareplus(s, β)
  t = β + squareplus(-s, β)
  return β / (σ^2 + t^2)
end
