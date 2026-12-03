abstract type AbstractSmoothReLU{T,S} end

set_penalty!(h::AbstractSmoothReLU, lambda) = (h.lambda = lambda)
set_smoothing!(h::AbstractSmoothReLU, β) = (h.β = β)
get_smoothing(h::AbstractSmoothReLU) = h.β

mutable struct LogSquarePlus{T,S} <: AbstractSmoothReLU{T,S}
  l::S
  u::S
  z_l::S
  z_u::S
  β::T
  lambda::T
end

function NLPModels.obj(φ::LogSquarePlus, x; β = nothing)
  v, vβ = zero(eltype(x)), isnothing(β) ? φ.β : β
  for i in eachindex(x)
    isfinite(φ.l[i]) && (v += logsquareplus(x[i] - φ.l[i], vβ))
    isfinite(φ.u[i]) && (v += logsquareplus(φ.u[i] - x[i], vβ))
  end
  return v * φ.lambda
end

function add_grad!(φ::LogSquarePlus, x, g; α = one(eltype(g)), β = nothing)
  vβ = isnothing(β) ? φ.β : β
  for i in eachindex(x)
    isfinite(φ.l[i]) && (g[i] += α * φ.lambda * dlogsquareplus(x[i] - φ.l[i], vβ))
    isfinite(φ.u[i]) && (g[i] -= α * φ.lambda * dlogsquareplus(φ.u[i] - x[i], vβ))
  end
end

function add_l_grad!(φ::LogSquarePlus, x, g; α = one(eltype(g)), β = nothing)
  vβ = isnothing(β) ? φ.β : β
  for i in eachindex(x)
    isfinite(φ.l[i]) && (g[i] += α * φ.lambda * dlogsquareplus(x[i] - φ.l[i], vβ))
  end
end

function add_u_grad!(φ::LogSquarePlus, x, g; α = one(eltype(g)), β = nothing)
  vβ = isnothing(β) ? φ.β : β
  for i in eachindex(x)
    isfinite(φ.u[i]) && (g[i] -= α * φ.lambda * dlogsquareplus(φ.u[i] - x[i], vβ))
  end
end

function add_hess_diag!(φ::LogSquarePlus, x, d; β = nothing)
  vβ = isnothing(β) ? φ.β : β
  for i in eachindex(x)
    isfinite(φ.l[i]) && (d[i] += φ.z_l[i] * ratio_logsquareplus(x[i] - φ.l[i], vβ))
    isfinite(φ.u[i]) && (d[i] += φ.z_u[i] * ratio_logsquareplus(φ.u[i] - x[i], vβ))
  end
end

function update_multipliers!(φ::LogSquarePlus, x, s; β = nothing)
  vβ = isnothing(β) ? φ.β : β
  iszero(vβ) && return φ
  λ = φ.lambda
  for i in eachindex(x)
    if isfinite(φ.l[i])
      φ.z_l[i] = newton_multiplier(φ.z_l[i], x[i] - φ.l[i], s[i], vβ, λ)
    end
    if isfinite(φ.u[i])
      φ.z_u[i] = newton_multiplier(φ.z_u[i], φ.u[i] - x[i], -s[i], vβ, λ)
    end
  end
  return φ
end

# One bound: distance d, step Δd in d, current multiplier z = z¹.
function newton_multiplier(z, d, Δd, β, λ)
  μ = λ * β
  s¹ = β + squareplus(-d, β)  # slacks on the curve at d, so s¹ - s² = d
  s² = β + squareplus(d, β)
  (0 < z < λ) || (z = μ / s¹)  # not set yet: start from the curve
  z¹, z² = z, λ - z
  # Newton step on  s¹z¹ = μ,  s²z² = μ,  s¹ - s² = d,  z¹ + z² = λ,
  # with Δs¹ - Δs² = Δd and Δz² = -Δz¹, solved for Δz¹:
  Δz = (μ * (z² - z¹) - z¹ * z² * (d + Δd)) / (s¹ * z² + s² * z¹)
  # Fraction to the boundary: keep z¹ > 0 and z² > 0.
  η = oftype(z, 99 // 100)
  α = one(z)
  Δz < 0 && (α = min(α, η * z¹ / -Δz))
  Δz > 0 && (α = min(α, η * z² / Δz))
  return z¹ + α * Δz
end

function squareplus(x, β)
  iszero(β) && return max(zero(x), -x)
  r = sqrt(x^2 + 4 * β^2)
  return x ≥ 0 ? (2 * β^2) / (r + x) : (r - x) / 2
end

function logsquareplus(x, β)
  iszero(β) && return max(zero(x), -x)
  r = sqrt(x^2 + 4 * β^2)
  return squareplus(x, β) - β * log((r + 2 * β) / (4 * β))
end

function dlogsquareplus(x, β)
  iszero(β) && return x > 0 ? zero(x) : -one(x)
  return -β / (β + squareplus(-x, β))
end

function d2logsquareplus(x, β)
  iszero(β) && return zero(x)
  r = sqrt(x^2 + 4 * β^2)
  return β / (r^2 + 2 * β * r)
end

# -φ''(x) / φ'(x), without dividing by φ'
function ratio_logsquareplus(x, β)
  iszero(β) && return zero(x)
  r = sqrt(x^2 + 4 * β^2)
  return (β + squareplus(-x, β)) / (r * (r + 2 * β))
end
