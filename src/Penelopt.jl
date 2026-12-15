@doc """
Penelopt.jl: A Large-Scale Equality-Constrained Optimization Solver.

* 📖 Documentation: [https://jso.dev/Penelopt.jl/stable](https://jso.dev/Penelopt.jl/stable)
* 🗂️ Repository: [github.com/JuliaSmoothOptimizers/Penelopt.jl](https://github.com/JuliaSmoothOptimizers/Penelopt.jl)
* 🎯 Issues: [github.com/JuliaSmoothOptimizers/Penelopt.jl/issues](https://github.com/JuliaSmoothOptimizers/Penelopt.jl/issues)
"""
module Penelopt

using LinearAlgebra, Printf, SparseArrays
using NLPModels, NLPModelsModifiers
using LinearOperators, QuadraticModels, SolverCore, SparseMatricesCOO
using MUMPS

# Import BLAS functions
import LinearAlgebra.BLAS: @blasfunc
import LinearAlgebra: BlasInt, libblastrampoline

import NLPModelsModifiers: get_model, get_op
import SolverCore: get_status, reset!

abstract type AbstractPenalizedProblemSolver <: AbstractOptimizationSolver end

include("stats.jl")

include("types/utils.jl")
include("types/quasi-newton/NullHessian.jl")
include("types/quasi-newton/CompactBFGS.jl")

include("types/norm/NormL2.jl")
include("types/norm/CompositeNormL2.jl")
include("types/norm/ShiftedCompositeNormL2.jl")

include("types/barrier/LogBarrier.jl")
include("types/barrier/BarrierProblem.jl")

include("types/pre-processing/FixedVariable.jl")

include("linear_algebra/K2.jl")
include("linear_algebra/workspace.jl")
include("linear_algebra/mumps.jl")
include("linear_algebra/lapack.jl")
include("linear_algebra/lapack_workspace.jl")

include("types/PenalizedProblem.jl")
include("types/ShiftedPenalizedProblem.jl")
include("types/Watchdog.jl")

include("subsolvers/more-sorensen.jl")

include("ir2n.jl")

include("algorithm.jl")

include("extrapolate.jl")
include("feas_computer.jl")

# Fix for https://github.com/JuliaSmoothOptimizers/CUTEst.jl/issues/493 FIXME
function _nln_entries(model::AbstractNLPModel)
  rows, cols = jac_structure(model)
  rel = zeros(Int, model.meta.ncon)
  rel[model.meta.nln] .= 1:(model.meta.nnln)
  keep = findall(r -> rel[r] > 0, rows)
  return keep, rel[rows[keep]], cols[keep]
end

function NLPModels.jac_nln_structure!(
  nlp::SlackModel,
  rows::AbstractVector{<:Integer},
  cols::AbstractVector{<:Integer},
)
  invoke(
    jac_nln_structure!,
    Tuple{NLPModelsModifiers.SlackModels,AbstractVector{<:Integer},AbstractVector{<:Integer}},
    nlp,
    rows,
    cols,
  ) # fills the slack entries
  _, r, c = _nln_entries(nlp.model)
  rows[1:length(r)] .= r
  cols[1:length(c)] .= c
  return rows, cols
end

function NLPModels.jac_nln_coord!(nlp::SlackModel, x::AbstractVector, vals::AbstractVector)
  @lencheck nlp.meta.nvar x
  @lencheck nlp.meta.nln_nnzj vals
  model = nlp.model
  keep, _, _ = _nln_entries(model)
  vals[1:length(keep)] .= view(jac_coord(model, view(x, 1:(model.meta.nvar))), keep)
  vals[(length(keep) + 1):end] .= -1
  decrement!(model, :neval_jac) # keep the counters as before
  increment!(model, :neval_jac_nln)
  return vals
end

end
