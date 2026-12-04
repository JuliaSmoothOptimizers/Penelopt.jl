abstract type AbstractBarrier{T,S} end

mutable struct LogBarrier{T,S} <: AbstractBarrier{T,S}
  l::S
  u::S
  z_l::S
  z_u::S
  μ::T
end

# Utils
function set_barrier!(h::AbstractBarrier, μ)
  μ < 0 && throw(ArgumentError("L2Penalty: Barrier parameter μ must be non-negative."))
  h.μ = μ
end
get_barrier(h::AbstractBarrier) = h.μ

function get_bound_multipliers(h::LogBarrier, x) # TODO update in dual method
  h.z_l .= zero(eltype(x))
  h.z_u .= zero(eltype(x))
  for i in eachindex(x)
    isfinite(h.l[i]) && (h.z_l[i] = -dlogbarrier(x[i] - h.l[i], h.μ))
    isfinite(h.u[i]) && (h.z_u[i] = -dlogbarrier(h.u[i] - x[i], h.μ))
  end
  return h.z_l, h.z_u
end

function initialize_bound_multipliers!(h::LogBarrier)
  for i in eachindex(h.l)
    h.z_l[i] = isfinite(h.l[i]) ? one(eltype(h.z_l)) : zero(eltype(h.z_l))
    h.z_u[i] = isfinite(h.u[i]) ? one(eltype(h.z_u)) : zero(eltype(h.z_u))
  end
  return h.z_l, h.z_u
end

# NLPModels API
function NLPModels.obj(φ::LogBarrier, x)
  v = zero(eltype(x))
  for i in eachindex(x)
    isfinite(φ.l[i]) && (v += logbarrier(x[i] - φ.l[i], φ.μ))
    isfinite(φ.u[i]) && (v += logbarrier(φ.u[i] - x[i], φ.μ))
  end
  return v
end

function add_grad!(φ::LogBarrier, x, g; α = one(eltype(g)))
  for i in eachindex(x)
    isfinite(φ.l[i]) && (g[i] += α * dlogbarrier(x[i] - φ.l[i], φ.μ))
    isfinite(φ.u[i]) && (g[i] -= α * dlogbarrier(φ.u[i] - x[i], φ.μ))
  end
end

function add_hess_diag!(φ::LogBarrier, x, d)
  for i in eachindex(x)
    isfinite(φ.l[i]) && (d[i] += d2logbarrier(x[i] - φ.l[i], φ.μ))
    isfinite(φ.u[i]) && (d[i] += d2logbarrier(φ.u[i] - x[i], φ.μ))
  end
end

# Definition of the log-barrier function and its derivatives
function logbarrier(x, μ)
  return x > 0 ? -μ * log(x) : Inf
end

function dlogbarrier(x, μ)
  return x > 0 ? -μ / x : Inf
end

function d2logbarrier(x, μ)
  return x > 0 ? μ / x^2 : Inf
end

