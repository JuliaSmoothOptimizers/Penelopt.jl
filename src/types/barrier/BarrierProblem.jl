abstract type AbstractBarrierProblem{T,S} <: AbstractNLPModel{T,S} end

"""
  barrier_problem = BarrierProblem(nlp::AbstractNLPModel)

Given an NLP model `nlp` representing the bound constrained problem

  minimize f(x) subject to l ≤ x ≤ u,

construct the smooth inequality relaxation barrier problem

  minimize f(x) + φ(x; l, u, μ)ᵀe.

The BarrierProblem is made of the following components:
- `model`: the original NLP model `nlp`;
- `h`: the barrier term, representing φ(x; l, u, μ)ᵀe, which is an `AbstractBarrier` object.
"""
mutable struct BarrierProblem{T,S,M<:AbstractNLPModel{T,S},P<:AbstractBarrier{T,S}} <:
               AbstractBarrierProblem{T,S}
  model::M
  h::P
  meta::NLPModelMeta{T,S}
end

function BarrierProblem(nlp::AbstractNLPModel{T,S}) where {T,S}
  m = nlp.meta
  lvar = fill!(similar(m.lvar), T(-Inf))
  uvar = fill!(similar(m.uvar), T(Inf))
  meta = NLPModelMeta(m; lvar = lvar, uvar = uvar, nnzh = m.nnzh + m.nvar)
  return BarrierProblem(
    nlp,
    LogBarrier(
      nlp.meta.lvar,
      nlp.meta.uvar,
      zero(nlp.meta.lvar),
      zero(nlp.meta.uvar),
      zero(nlp.meta.lvar),
      zero(nlp.meta.uvar),
      one(T),
    ),
    meta,
  )
end

## Utils

NLPModels.@default_counters BarrierProblem model
NLPModelsModifiers.get_model(nlp::BarrierProblem) = nlp.model

set_barrier!(nlp::BarrierProblem, μ) = set_barrier!(nlp.h, μ)
get_barrier(nlp::BarrierProblem) = get_barrier(nlp.h)

get_bound_multipliers(nlp::BarrierProblem, x) = get_bound_multipliers(nlp.h, x)
initialize_bound_multipliers!(nlp::BarrierProblem) = initialize_bound_multipliers!(nlp.h)
update_bound_multipliers!(nlp::BarrierProblem, x, s) =
  update_bound_multipliers!(nlp.h, x, s)

function update_barrier_gradient!(nlp::BarrierProblem, x, g, μ_old)
  μ_new = get_barrier(nlp)
  set_barrier!(nlp.h, μ_old)
  add_grad!(nlp.h, x, g; α = -one(eltype(g)))
  set_barrier!(nlp.h, μ_new)
  add_grad!(nlp.h, x, g; α = one(eltype(g)))
  return g
end

## NLPModels API
function NLPModels.obj(nlp::BarrierProblem, x)
  return obj(nlp.model, x) + obj(nlp.h, x)
end

function NLPModels.grad!(nlp::BarrierProblem, x, g)
  grad!(nlp.model, x, g)
  add_grad!(nlp.h, x, g)
  return g
end

function dual_grad!(nlp::BarrierProblem, x, g)
  grad!(nlp.model, x, g)
  add_dual_grad!(nlp.h, x, g)
  return g
end

function NLPModels.hess_structure!(
  nlp::BarrierProblem,
  rows::Vector{Int},
  cols::Vector{Int},
)
  @views hess_structure!(
    nlp.model,
    rows[1:get_nnzh(nlp.model)],
    cols[1:get_nnzh(nlp.model)],
  )
  @views rows[(get_nnzh(nlp.model)+1):end] .= 1:get_nvar(nlp)
  @views cols[(get_nnzh(nlp.model)+1):end] .= 1:get_nvar(nlp)
  return rows, cols
end

function NLPModels.hess_coord!(
  nlp::BarrierProblem,
  x,
  y,
  vals;
  obj_weight = one(eltype(vals)),
)
  @views hess_coord!(nlp.model, x, y, vals[1:get_nnzh(nlp.model)]; obj_weight = obj_weight)
  @views vals[(get_nnzh(nlp.model)+1):end] .= zero(eltype(vals))
  @views add_hess_diag!(nlp.h, x, vals[(get_nnzh(nlp.model)+1):end])
  return vals
end

# Pass to the original model
NLPModels.cons!(nlp::BarrierProblem, x::AbstractVector, c::AbstractVector) =
  cons!(nlp.model, x, c)
NLPModels.jac_structure!(
  nlp::BarrierProblem,
  rows::AbstractVector{<:Integer},
  cols::AbstractVector{<:Integer},
) = jac_structure!(nlp.model, rows, cols)
NLPModels.jac_coord!(nlp::BarrierProblem, x::AbstractVector, vals::AbstractVector) =
  jac_coord!(nlp.model, x, vals)
