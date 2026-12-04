abstract type AbstractBarrier{T,S} end

mutable struct LogBarrier{T,S} <: AbstractBarrier{T,S}
  l::S
  u::S
  z_l::S
  z_u::S
  d_l::S
  d_u::S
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
    isfinite(φ.l[i]) && (d[i] += primal_dual_ratio(x[i] - φ.l[i], φ.z_l[i]))
    isfinite(φ.u[i]) && (d[i] += primal_dual_ratio(φ.u[i] - x[i], φ.z_u[i]))
  end
end

function update_bound_multipliers!(φ::LogBarrier, x, s)
  T = eltype(x)
  fraction_to_boundary = max(T(0.99), 1 - φ.μ)
  alpha_l, alpha_u = one(T), one(T)
  l, u, z_l, z_u, d_l, d_u = φ.l, φ.u, φ.z_l, φ.z_u, φ.d_l, φ.d_u
  for i in eachindex(x)
    d_l[i] = isfinite(l[i]) ? dlogbarrier(x[i] - l[i], φ.μ) - z_l[i] - 
        primal_dual_ratio(x[i] - l[i], z_l[i]) * s[i] : zero(T)
    d_u[i] = isfinite(u[i]) ? -dlogbarrier(u[i] - x[i], φ.μ) - z_u[i] + 
        primal_dual_ratio(φ.u[i] - x[i], z_u[i]) * s[i] : zero(T)
    d_l[i] < 0 && (alpha_l = min(alpha_l, fraction_to_boundary * z_l[i] / d_l[i]))
    d_u[i] < 0 && (alpha_u = min(alpha_u, fraction_to_boundary * z_u[i] / d_u[i]))
  end
  φ.z_l .+= alpha_l .* φ.d_l
  φ.z_u .+= alpha_u .* φ.d_u
end

# Definition of the log-barrier function and its derivatives
function logbarrier(x, μ)
  fraction_to_boundary = max(eltype(x)(0.99), 1 - μ)
  return x > 0 ? -μ * log(x) : Inf
end

function dlogbarrier(x, μ)
  return x > 0 ? -μ / x : Inf
end

function primal_dual_ratio(x, z)
  return x > 0 ? z/x : Inf
end

