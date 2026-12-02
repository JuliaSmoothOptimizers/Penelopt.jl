export L2Penalty, L2PenaltySolver, solve!

import SolverCore.solve!

mutable struct L2PenaltySolver{
  T<:Real,
  V<:AbstractVector{T},
  S<:AbstractOptimizationSolver,
  PB<:L2PenalizedProblem,
  ST<:AbstractExecutionStats,
} <: AbstractOptimizationSolver
  x::V
  xn::V
  y::V
  cn::V
  dual_res::V
  s::V
  s0::V
  ∇fk::V
  temp_b::V
  subsolver::S
  subpb::PB
  substats::ST
end

"""
    solver = L2PenaltySolver(nlp; r2n_m_monotone = 12, linear_solver = :mumps)

Preallocate all the memory needed to solve `nlp` with the exact ℓ₂-penalty method.
The solver can then be passed to [`solve!`](@ref) any number of times without further
allocation, as long as the problem dimensions do not change. See [Preallocation](@ref).

Unlike [`L2Penalty`](@ref), no preprocessing is applied: if `nlp` has fixed variables or
shifted constraints, see [Fixed Variables](@ref) and [Shifted Constraints](@ref).

# Keyword arguments
These options determine the size of the workspace and can only be passed here, not to `solve!`:
- `r2n_m_monotone::Int = 12`: non-monotone memory of the inner (R2N) solver;
- `linear_solver::Symbol = :mumps`: linear solver used for step computations;
- `smooth_relu::Symbol = :squareplus`: smoothing of the bound penalty, `:squareplus`
  or `:logbarrier` (log barrier of the elastic formulation).

See [Options Reference](@ref) for details.
"""
function L2PenaltySolver(
  nlp::AbstractNLPModel{T,V};
  r2n_m_monotone::Int = 12,
  linear_solver::Symbol = :mumps,
  smooth_relu::Symbol = :squareplus,
) where {T,V}
  x0 = nlp.meta.x0
  x, xn, s, s0 = similar(x0), similar(x0), similar(x0), zero(x0)
  temp_b = similar(x0, nlp.meta.ncon)
  dual_res = similar(x0)
  cn = similar(x0, nlp.meta.ncon)
  y = similar(x0, nlp.meta.ncon)
  ∇fk = similar(x0)

  ir_nlp = IRPenalizedProblem(nlp; smooth_relu = smooth_relu)
  penalty_subproblem = ir_nlp |> L2PenalizedProblem # f(x) + τ‖c(x)‖₂
  substats = PenaltyR2NExecutionStats(penalty_subproblem)
  solver = PenaltyR2NSolver(
    penalty_subproblem;
    m_monotone = r2n_m_monotone,
    linear_solver = linear_solver,
  )

  return L2PenaltySolver{T,V,typeof(solver),typeof(penalty_subproblem),typeof(substats)}(
    x,
    xn,
    y,
    cn,
    dual_res,
    s,
    s0,
    ∇fk,
    temp_b,
    solver,
    penalty_subproblem,
    substats,
  )
end

function SolverCore.reset!(solver::L2PenaltySolver)
  SolverCore.reset!(solver.subsolver)
end

include("logging.jl")

"""
    stats = L2Penalty(nlp; kwargs...)

Solve the equality-constrained problem

    min f(x)  s.t.  c(x) = 0

described by the `AbstractNLPModel` `nlp` (see
[NLPModels.jl](https://github.com/JuliaSmoothOptimizers/NLPModels.jl)) with an exact
ℓ₂-penalty method. At each outer iteration, the nonsmooth subproblem

    min f(x) + τₖ‖c(x)‖₂

is solved approximately by a regularized Newton method (R2N), and the penalty parameter τₖ is
updated. Variables may not have bounds, except fixed variables (`lvar[i] == uvar[i]`).

Fixed variables and constraint right-hand sides are handled internally; the returned
solution is expressed in terms of the original `nlp`.

# Example

    using ADNLPModels, Penelopt
    nlp = ADNLPModel(x -> (x[1] - 1)^2 + x[2]^2, [2.0, 2.0], x -> [x[1] + x[2] - 1], [0.0], [0.0])
    stats = L2Penalty(nlp; print_level = 1)

# Keyword arguments
See [Options Reference](@ref) for the full list of options, [Callbacks](@ref) for the
`callback` keyword, and [Outputs](@ref) for a description of `stats`.
To reuse memory across several solves, see [`L2PenaltySolver`](@ref) and [`solve!`](@ref).
"""
function L2Penalty(
  nlp::AbstractNLPModel{T,V};
  r2n_m_monotone::Int = 12,
  linear_solver::Symbol = :mumps,
  smooth_relu::Symbol = :squareplus,
  qn_hessian_approximation::Symbol = :exact,
  qn_mem::Int = 6,
  qn_scaling::Bool = true,
  qn_max_skip::Int = 2,
  kwargs...,
) where {T<:Real,V}

  # Check options
  if qn_hessian_approximation ∉ (:exact, :bfgs, :null)
    @warn "Penelopt.jl: unknown Hessian approximation `$(repr(qn_hessian_approximation))`. Supported values are :exact, :bfgs and :null. Switching to :exact..."
    qn_hessian_approximation = :exact
  end

  # Preprocessing
  preprocessed_nlp = nlp |> remove_fixed_variables |> remove_constraint_shift

  if qn_hessian_approximation == :bfgs
    preprocessed_nlp = CompactBFGSModel(
      preprocessed_nlp;
      mem = qn_mem,
      scaling = qn_scaling,
      max_skip = qn_max_skip,
    )
  elseif qn_hessian_approximation == :null
    preprocessed_nlp = NullHessianModel(preprocessed_nlp)
  end

  # Preallocation
  solver = L2PenaltySolver(
    preprocessed_nlp;
    r2n_m_monotone = r2n_m_monotone,
    linear_solver = linear_solver,
    smooth_relu = smooth_relu,
  )
  stats = PeneloptExecutionStats(preprocessed_nlp)

  # Solve
  solve!(solver, preprocessed_nlp, stats; kwargs...)

  # Postprocess (in case there are fixed variables)
  stats.solution = recover_full_solution(preprocessed_nlp, stats.solution)

  return stats
end

"""
    solve!(solver::L2PenaltySolver, nlp, stats; kwargs...)

Solve `nlp` with the preallocated `solver`, writing the results in `stats`
(see [`PeneloptExecutionStats`](@ref)). `solver` must have been built from a problem with
the same dimensions as `nlp`.

All keyword arguments of [`L2Penalty`](@ref) are accepted, except `r2n_m_monotone`,
`linear_solver`, `smooth_relu` and the `qn_*` options, which must be set when constructing
the solver or the model. See [Options Reference](@ref).

Call `SolverCore.reset!(solver)` between two solves to discard the state kept from the previous one.
"""
function SolverCore.solve!(
  solver::L2PenaltySolver{T,V},
  nlp::AbstractNLPModel{T,V},
  stats::GenericExecutionStats{T,V,V};
  callback = (args...) -> nothing,
  x::V = nlp.meta.x0,

  ## Termination arguments
  atol::T = √eps(T),
  rtol::T = √eps(T),
  dual_inf_atol::T = zero(T),
  dual_inf_rtol::T = zero(T),
  primal_inf_atol::T = zero(T),
  primal_inf_rtol::T = zero(T),
  compl_inf_atol::T = zero(T),
  compl_inf_rtol::T = zero(T),
  max_eval::Int = -1,
  max_time::Float64 = 30.0,
  max_iter::Int = 100,
  μ::T = T(1e-2),
  infeasible_tol::T = T(1e-3),
  infeasible_iter::Int = 2,

  ## Logging arguments
  print_level::Int = 0,
  verbose::Int = 1,

  ## Outer Loop specific arguments
  τmin::T = T(1),
  τmax::T = eps(T)^(-3//2),
  τ0::T = T(1),

  ## Subsolver arguments
  kwargs...,
) where {T,V}
  reset!(stats)

  # Check that the problem has been correctly preprocessed
  if length(nlp.meta.ifix) > 0
    error(
      "L2Penalty: The problem has fixed variables. Refer to the documentation for information on how to preprocess the problem.",
    )
  end

  # Retrieve workspace
  x = solver.x .= x
  y = solver.y

  initialize_constraints!(solver, x) # Compute c(x) and J(x)
  fx = obj(nlp, x)                   # f(x)
  hx = norm(get_constraints(solver)) # ‖c(x)‖₂
  px = get_ir_obj(solver, x)         # Φ(x; β)

  set_iter!(stats, 0)
  rem_eval = max_eval
  start_time = time()
  set_time!(stats, 0.0)
  set_objective!(stats, fx)

  ## Compute Feasibility

  ### c(x) and bounds
  primal_feas = kkt_primal_feas!(solver)
  bound_feas = kkt_bound_feas!(solver)

  primal_tol = max(primal_inf_atol, atol) + max(primal_inf_rtol, rtol) * primal_feas
  bound_tol = max(primal_inf_atol, atol) + max(primal_inf_rtol, rtol) * bound_feas
  primal_ktol, bound_ktol = one(primal_tol), one(bound_tol)

  # Complementarity
  τ_b = initialize_bound_penalty!(solver)
  μ_compl = 10 * μ # TODO: add as kwarg
  compl_ktol_init = min(one(T), max(μ_compl * one(T), max(compl_inf_atol, atol)))
  compl_ktol = compl_ktol_init
  set_scaled_smoothing!(solver, compl_ktol)
  z_l, z_u = get_bound_multipliers!(solver, x)

  compl_feas = kkt_compl_feas!(solver)
  compl_tol = max(compl_inf_atol, atol) + max(compl_inf_rtol, rtol) * compl_feas

  # Dual feasibility
  set_solver_specific!(solver.substats, :smooth_obj, fx + px)

  compute_ir_gradient!(solver, x)
  initialize_multipliers!(solver)
  dual_feas = least_square_dual_feas!(solver)
  set_multipliers!(solver.subsolver, y)

  dual_tol = max(dual_inf_atol, atol) + max(dual_inf_rtol, rtol) * dual_feas
  dual_ktol = min(one(dual_tol), max(μ * dual_feas, dual_tol))
  dual_krtol = T(0)

  set_solver_specific!(solver.substats, :primal_ktol, primal_ktol)
  set_solver_specific!(solver.substats, :dual_ktol, dual_ktol)
  set_residuals!(stats, max(primal_feas, bound_feas), dual_feas)
  set_solver_specific!(solver.substats, :compl_feas, compl_feas) # FIXME https://github.com/JuliaSmoothOptimizers/SolverCore.jl/issues/138

  solved =
    dual_feas ≤ dual_tol &&
    primal_feas ≤ primal_tol &&
    bound_feas ≤ bound_tol &&
    compl_feas ≤ compl_tol

  ## Initialize penalty parameter
  τ = min(max(norm(solver.y, 1), τ0), τmax)
  set_penalty!(solver, τ)
  σk = -one(T) # Use subsolver's default σk (max(σ0, σmin))

  ## Logging
  if print_level > 0
    @info introduction_message(solver, nlp)
    @info separator()
    @info header_message()
    @info separator()
    @info log_iteration(solver, nlp, stats)
  end

  ## Initialize Model
  shift!(
    solver,
    x,
    ∇f = get_gradient(solver),
    y = y,
    J = get_jacobian(solver),
    c = get_constraints(solver),
  )

  infeasible = false
  not_desc = false
  primal_decrease = false
  first_increase = true
  stalled = false

  set_status!(
    stats,
    get_status(
      nlp,
      elapsed_time = stats.elapsed_time,
      iter = stats.iter,
      optimal = solved,
      infeasible = infeasible,
      not_desc = not_desc,
      max_eval = max_eval,
      max_time = max_time,
      max_iter = max_iter - 1,
    ),
  )

  callback(nlp, solver, stats)

  done = stats.status != :unknown

  while !done

    solve!(
      solver.subsolver,
      solver.subpb,
      solver.substats;
      x = x,
      atol = dual_ktol,
      rtol = dual_krtol,
      max_time = max_time - stats.elapsed_time,
      max_eval = rem_eval,
      print_level = print_level - 1,
      is_shifted = true,
      primal_decrease = primal_decrease,
      first_increase = first_increase,
      σk = σk,
      kwargs...,
    )

    if solver.substats.status == :unbounded
      τ *= 10
      τ_b *= 10
      set_penalty!(solver, τ)
      set_bound_penalty!(solver, τ_b)
      σk = -one(T)
      compl_ktol = compl_ktol_init
      set_scaled_smoothing!(solver, compl_ktol)

      px = get_ir_obj(solver, x)     # Φ(x;β)
      set_solver_specific!(solver.substats, :smooth_obj, fx + px)
      shift!(solver, x, y = y)

      (τ > τmax || τ_b > τmax) ? (stalled = true) : continue
    end

    if solver.substats.status == :not_desc
      not_desc = true
    end

    x .= solver.substats.solution
    y .= solver.substats.multipliers
    px = get_ir_obj(solver, x)
    fx = get_smooth_obj(solver.substats) - px # (fx + px) - px
    hx_prev = copy(hx)
    hx = get_nonsmooth_obj(solver.substats)/τ
    set_gradient!(solver, get_gradient(solver.subsolver))
    z_l, z_u = get_bound_multipliers!(solver, x)

    ## Compute feasibility 
    primal_feas = kkt_primal_feas!(solver)
    bound_feas = kkt_bound_feas!(solver)
    compl_feas = kkt_compl_feas!(solver)
    dual_feas = kkt_dual_feas!(solver)

    ## Update c(x) penalty parameter
    penalty_increase = false
    τ_old, τ_b_old, β_old = τ, τ_b, get_smoothing(solver)
    if primal_feas > primal_ktol || (dual_ktol ≤ dual_tol && primal_feas > primal_tol)

      penalty_increase = true

      # Update penalty parameter
      τ = max(τ + τmin, norm(y, 1))
      set_penalty!(solver, τ)
      stalled = τ > τmax

      # Subsolver: Impose primal decrease
      primal_decrease = true

      # Subsolver: Activate the aggressive regularization parameter update if sigma is too small
      first_increase = true

      # Add a relative tolerance for the subsolver
      dual_ktol = dual_tol
      set_solver_specific!(solver.substats, :dual_ktol, dual_ktol)
      dual_krtol = μ
    end

    ## Update bounds penalty parameter
    if bound_feas > bound_ktol || (dual_ktol ≤ dual_tol && bound_feas > bound_tol)

      penalty_increase = true

      # Update penalty parameter
      τ_b₊ = max(τ_b + τmin, max(norm(z_l, 2), norm(z_u, 2)))
      # TODO: add extrapolation etc.
      τ_b = τ_b₊
      primal_decrease = true
      set_bound_penalty!(solver, τ_b)
      stalled = τ_b > τmax

      # Subsolver: Activate the aggressive regularization parameter update if sigma is too small
      first_increase = true

      # Add a relative tolerance for the subsolver
      dual_ktol = dual_tol
      set_solver_specific!(solver.substats, :dual_ktol, dual_ktol)
      dual_krtol = μ
    end

    ## Update smoothing parameter
    compl_ktol = penalty_increase ? compl_ktol : max(μ_compl*compl_feas, compl_tol)
    set_scaled_smoothing!(solver, compl_ktol)

    ## Extrapolation
    τ_extrap = extrapolate!(x, solver, τ, τ_old)
    τ_extrap && (primal_decrease = false)

    β = get_smoothing(solver)
    β_extrap = β_extrapolate!(x, solver, β, β_old)

    if β_extrap || τ_extrap
      shift!(solver, x, y = y, c = solver.cn)
    elseif β_old != β # smoothing parameter has changed; update gradient and hessian.
      shift!(solver, x, y = y) #FIXME: we should simply update the gradient and hessian because only beta
      set_solver_specific!(solver.substats, :smooth_obj, obj(nlp, x)) #FIXME
    end
    z_l, z_u = get_bound_multipliers!(solver, x)

    ## Tighten tolerances
    if !penalty_increase
      primal_ktol = max(μ*primal_feas, primal_tol)
      bound_ktol = max(μ*bound_feas, bound_tol)
      dual_ktol = max(μ*dual_feas, dual_tol)
      dual_krtol = T(0)
      set_solver_specific!(solver.substats, :primal_ktol, primal_ktol)
      set_solver_specific!(solver.substats, :dual_ktol, dual_ktol)

      # Subsolver: Do not impose primal decrease
      primal_decrease = false

      # Subsolver: Deactivate the aggressive regularization parameter update if sigma is too small
      first_increase = false
    end

    # Initialize regularization parameter
    σk = get_sigma(solver.substats)

    # Check whether the primal feasibility has decreased. If not, increase the penalty parameter more aggressively.
    if primal_feas > primal_ktol && hx_prev < hx
      τmin *= 10
    end

    solved =
      dual_feas ≤ dual_tol &&
      primal_feas ≤ primal_tol &&
      bound_feas ≤ bound_tol &&
      compl_feas ≤ compl_tol

    # Infeasibility detection
    if stats.iter % infeasible_iter == 0
      θ = compute_θ!(solver)

      infeasible =
        hx > primal_tol &&
        sqrt(max(θ, 0))/hx < infeasible_tol &&
        sqrt(max(θ, 0)) < primal_ktol
    end

    set_iter!(stats, stats.iter + 1)
    rem_eval = max_eval - neval_obj(nlp)
    set_time!(stats, time() - start_time)
    set_objective!(stats, fx)
    set_residuals!(stats, max(primal_feas, bound_feas), dual_feas)
    set_solver_specific!(solver.substats, :compl_feas, compl_feas) # FIXME https://github.com/JuliaSmoothOptimizers/SolverCore.jl/issues/138
    set_constraint_multipliers!(stats, solver.y)
    has_bounds(nlp) && set_bounds_multipliers!(stats, z_l, z_u)
    set_solver_specific!(stats, :n_fact, get_n_fact(solver.substats))

    set_status!(
      stats,
      get_status(
        nlp,
        elapsed_time = stats.elapsed_time,
        iter = stats.iter,
        optimal = solved,
        infeasible = infeasible,
        not_desc = not_desc,
        small_step = solver.substats.status == :small_step,
        max_eval = max_eval,
        max_time = max_time,
        max_iter = max_iter - 1,
        stalled = stalled,
      ),
    )

    ## Log status
    if print_level > 0 && stats.iter % verbose == 0
      if stats.iter % (20 * verbose) == 0 && stats.iter > 0
        @info separator()
        @info header_message()
        @info separator()
      end
      @info log_iteration(solver, nlp, stats)
    end

    callback(nlp, solver, stats)

    done = stats.status != :unknown
  end

  if print_level > 0
    @info conclusion_message(solver, nlp, stats)
  end

  set_solution!(stats, x)
  return stats
end

# Utilities

"""
    set_penalty!(solver::L2PenaltySolver, τ)

Set the penalty parameter of the subproblem to `τ` and record it in `solver.substats`.
"""
function set_penalty!(solver::L2PenaltySolver{T}, τ::T) where {T}
  set_penalty!(solver.subsolver, τ)
  set_solver_specific!(solver.substats, :tau, τ)
  return solver
end

"""
    get_constraints(solver::L2PenaltySolver)

Return c(x) at the current iterate of the subsolver.
"""
get_constraints(solver::L2PenaltySolver) = get_constraints(solver.subsolver)

"""
    get_jacobian(solver::L2PenaltySolver)

Return J(x) at the current iterate of the subsolver.
"""
get_jacobian(solver::L2PenaltySolver) = get_jacobian(solver.subsolver)

"""
    get_gradient(solver::L2PenaltySolver)

Return ∇f(x) at the current iterate of the solver.
"""
get_gradient(solver::L2PenaltySolver) = solver.∇fk

"""
    get_bound_multipliers(solver::L2PenaltySolver, x)

Return the multipliers associated with the variable bounds at `x`.
"""
function get_bound_multipliers!(solver::L2PenaltySolver, x; β = nothing)
  ir_nlp = find_model(IRPenalizedProblem, solver.subpb)
  @assert !isnothing(ir_nlp) "InequalityRelaxationModel not found in model hierarchy."
  get_bound_multipliers!(ir_nlp, x; β = β)
end

function set_bound_penalty!(solver::L2PenaltySolver, τ::T) where {T}
  ir_nlp = find_model(IRPenalizedProblem, solver.subpb)
  @assert !isnothing(ir_nlp) "InequalityRelaxationModel not found in model hierarchy."
  set_solver_specific!(solver.substats, :tau_b, τ)
  set_penalty!(ir_nlp, τ)
end

function initialize_bound_penalty!(solver::L2PenaltySolver)
  ir_nlp = find_model(IRPenalizedProblem, solver.subpb)
  @assert !isnothing(ir_nlp) "InequalityRelaxationModel not found in model hierarchy."
  τ = initialize_bound_penalty!(ir_nlp)
  set_solver_specific!(solver.substats, :tau_b, τ)
  return τ
end

function set_scaled_smoothing!(solver::L2PenaltySolver, β::T) where {T}
  ir_nlp = find_model(IRPenalizedProblem, solver.subpb)
  @assert !isnothing(ir_nlp) "InequalityRelaxationModel not found in model hierarchy."
  set_solver_specific!(solver.substats, :compl_ktol, β)
  set_scaled_smoothing!(ir_nlp, β)
end

function get_smoothing(solver::L2PenaltySolver)
  ir_nlp = find_model(IRPenalizedProblem, solver.subpb)
  @assert !isnothing(ir_nlp) "InequalityRelaxationModel not found in model hierarchy."
  return get_smoothing(ir_nlp)
end

function get_ir_obj(solver::L2PenaltySolver, x::AbstractVector)
  ir_nlp = find_model(IRPenalizedProblem, solver.subpb)
  @assert !isnothing(ir_nlp) "InequalityRelaxationModel not found in model hierarchy."
  return obj(ir_nlp.h, x)
end

function compute_ir_gradient!(solver::L2PenaltySolver, x::AbstractVector)
  ir_nlp = find_model(IRPenalizedProblem, solver.subpb)
  @assert !isnothing(ir_nlp) "InequalityRelaxationModel not found in model hierarchy."
  grad!(ir_nlp, x, get_gradient(solver))
end

"""
    set_gradient!(solver::L2PenaltySolver, ∇f::AbstractVector)

Set the gradient of the objective function at the current iterate of the solver.
"""
function set_gradient!(solver::L2PenaltySolver, ∇f::AbstractVector)
  solver.∇fk .= ∇f
  return solver
end

"""
    initialize_constraints!(solver::L2PenaltySolver, x)

Evaluate c(x) and J(x), so that they can be retrieved with `get_constraints`
and `get_jacobian`.
"""
initialize_constraints!(solver::L2PenaltySolver, x::AbstractVector) =
  initialize_constraints!(solver.subsolver, x)

"""
    shift!(solver::L2PenaltySolver, x; kwargs...)

Initialize the subsolver at `x`. The keyword arguments `∇f`, `y`, `J` and `c`
can be passed to avoid reevaluating these quantities.
"""
shift!(solver::L2PenaltySolver, x::AbstractVector; kwargs...) =
  shift!(solver.subsolver, x; kwargs...)
