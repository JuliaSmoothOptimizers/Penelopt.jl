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

function get_bound_multipliers(h::LogBarrier, x)
  return h.z_l, h.z_u
end

"""
    complementarity(h::LogBarrier, x; μ = 0)

Return max |zₗᵢ (xᵢ - lᵢ) - μ|, |zᵤᵢ (uᵢ - xᵢ) - μ| over the finite bounds, with the iterated multipliers of `h`.
"""
function complementarity(h::LogBarrier, x; μ = zero(eltype(x)))
  feas = zero(eltype(x))
  for i in eachindex(x)
    isfinite(h.l[i]) &&
      x[i] >= h.l[i] &&
      (feas = max(feas, abs(h.z_l[i] * (x[i] - h.l[i]) - μ)))
    isfinite(h.u[i]) &&
      x[i] <= h.u[i] &&
      (feas = max(feas, abs(h.z_u[i] * (h.u[i] - x[i]) - μ)))
  end
  return feas
end

"""
    dual_residual_with_multipliers!(r, h::LogBarrier, x)

Turn the barrier residual `r = ∇f + Jᵀy + ∇φ(x; μ)` into the dual residual `∇f + Jᵀy - z_l + z_u`.
"""
function dual_residual_with_multipliers!(r, h::LogBarrier, x)
  add_grad!(h, x, r; α = -one(eltype(r)))
  r .+= h.z_u .- h.z_l
  return r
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

function add_dual_grad!(φ::LogBarrier, x, g; α = one(eltype(g)))
  for i in eachindex(x)
    isfinite(φ.l[i]) && (g[i] -= α * φ.z_l[i])
    isfinite(φ.u[i]) && (g[i] += α * φ.z_u[i])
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
  τ = max(T(0.99), 1 - φ.μ)
  alpha = one(T)
  l, u, z_l, z_u, d_l, d_u = φ.l, φ.u, φ.z_l, φ.z_u, φ.d_l, φ.d_u
  for i in eachindex(x)
    d_l[i] =
      isfinite(l[i]) ?
      -dlogbarrier(x[i] - l[i], φ.μ) - z_l[i] -
      primal_dual_ratio(x[i] - l[i], z_l[i]) * s[i] : zero(T)
    d_u[i] =
      isfinite(u[i]) ?
      -dlogbarrier(u[i] - x[i], φ.μ) - z_u[i] +
      primal_dual_ratio(φ.u[i] - x[i], z_u[i]) * s[i] : zero(T)
    d_l[i] < 0 && (alpha = min(alpha, -τ * z_l[i] / d_l[i]))
    d_u[i] < 0 && (alpha = min(alpha, -τ * z_u[i] / d_u[i]))
  end
  φ.z_l .+= alpha .* φ.d_l
  φ.z_u .+= alpha .* φ.d_u
end

function check_fraction_to_boundary(φ::LogBarrier, x, s; move_to_interior = false)
  T = eltype(x)
  τ, alpha = max(T(0.99), 1 - φ.μ), one(T)
  for i in eachindex(x)
    isfinite(φ.l[i]) && s[i] < 0 && (alpha = min(alpha, -τ * (x[i] - φ.l[i]) / s[i]))
    isfinite(φ.u[i]) && s[i] > 0 && (alpha = min(alpha, τ * (φ.u[i] - x[i]) / s[i]))
  end
  check = alpha == one(T)
  if move_to_interior && !check
    s .*= alpha                    # largest step that keeps x + s strictly inside
    check = true
  end
  return check
end

# Definition of the log-barrier function and its derivatives
function logbarrier(x, μ)
  return x > 0 ? -μ * log(x) : Inf
end

function dlogbarrier(x, μ)
  return x > 0 ? -μ / x : Inf
end

function primal_dual_ratio(x, z)
  return x > 0 ? z/x : Inf
end
