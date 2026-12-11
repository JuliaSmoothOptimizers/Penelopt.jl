import SolverCore.solve!

mutable struct PenaltyR2NSolver{
  T<:Real,
  V<:AbstractVector{T},
  ST<:AbstractOptimizationSolver,
  PB<:AbstractShiftedPenalizedProblem,
  WC<:watchdog_checkpoint,
} <: AbstractOptimizationSolver
  xk::V
  y::V
  y_prev::V
  dual_res::V
  xkn::V
  s::V
  s_full::V
  m_fh_hist::V
  subsolver::ST
  subpb::PB
  substats::GenericExecutionStats{T,V,V,T}
  checkpoint::WC
end

function PenaltyR2NSolver(
  penalty_nlp::AbstractPenalizedProblem{T,V};
  m_monotone::Int = 12,
  linear_solver::Symbol = :mumps,
) where {T,V}
  x0 = penalty_nlp.model.meta.x0

  xk = similar(x0)
  ∇fk = similar(x0)
  y = zeros(T, get_ncon(penalty_nlp))
  y_prev = similar(y)
  dual_res = similar(x0)
  xkn = similar(x0)
  s = similar(x0)
  s_full = similar(s)

  m_fh_hist = fill(T(-Inf), m_monotone - 1)

  subpb = shifted(penalty_nlp, xk, ∇f = ∇fk)
  substats = GenericExecutionStats(subpb, solver_specific = Dict{Symbol,T}())
  set_solver_specific!(substats, :alpha, 0)
  set_solver_specific!(substats, :alpha_min, 0)
  set_solver_specific!(substats, :is_pos_def, false)
  subsolver = MoreSorensenSolver(subpb; solver = linear_solver)

  checkpoint = watchdog_checkpoint(subpb; m_monotone = m_monotone)

  return PenaltyR2NSolver{T,V,typeof(subsolver),typeof(subpb),typeof(checkpoint)}(
    xk,
    y,
    y_prev,
    dual_res,
    xkn,
    s,
    s_full,
    m_fh_hist,
    subsolver,
    subpb,
    substats,
    checkpoint,
  )
end

function SolverCore.reset!(solver::PenaltyR2NSolver{T}) where {T}
  fill!(solver.m_fh_hist, T(-Inf))
  reset!(solver.subsolver)
  reset!(solver.subpb)
end

SolverCore.reset!(solver::PenaltyR2NSolver, model) = SolverCore.reset!(solver)

function SolverCore.solve!(
  solver::PenaltyR2NSolver{T,V},
  reg_nlp::AbstractPenalizedProblem{T,V},
  stats::PenaltyR2NExecutionStats{T,V};
  callback = (args...) -> nothing,
  x::V = reg_nlp.model.meta.x0,
  atol::T = √eps(T),
  rtol::T = √eps(T),
  compl_atol::T = √eps(T),
  compl_rtol::T = √eps(T),
  print_level::Int = 0,
  r2n_verbose::Int = 1,
  r2n_max_iter::Int = 1000,
  max_time::Float64 = 30.0,
  max_eval::Int = -1,
  r2n_σmin::T = eps(T)^2,
  r2n_σ0::T = eps(T),
  σk::T = -one(T), # < 0 -> fallback to max(r2n_σ0, r2n_σmin)
  r2n_η1::T = √√eps(T),
  r2n_η2::T = isnothing(find_model(QuasiNewtonModel{T,V}, reg_nlp)) ? T(0.1) : T(0.9),
  r2n_η3::T = r2n_η2,
  r2n_γ::T = T(3),
  r2n_watchdog::Bool = isnothing(find_model(NullHessianModel{T,V}, reg_nlp)),
  r2n_watchdog_max_iter::Int = 10,
  r2n_watchdog_η0::T = √eps(T),
  r2n_diverging_tol::T = 1 / eps(T),
  r2n_tiny_step_tol::T = eps(T),
  r2n_nmax_tiny_step::Int = 2,
  is_shifted::Bool = false,
  primal_decrease::Bool = false,
  first_increase::Bool = true,

  ## Subsolver arguments
  ms_ηC::T = eps(T),
  ms_μσ::T = T(10),
  ms_σmax::T = 1 / eps(T)^(4//5),
  kwargs...,
) where {T,V}
  reset!(stats)
  σk = (σk < 0) ? max(r2n_σ0, r2n_σmin) : max(σk, r2n_σmin)

  # Retrieve workspace
  nlp, h = reg_nlp.model, reg_nlp.h
  mk = solver.subpb
  φ, ψ = mk.model, mk.h

  xk = solver.xk .= x

  # Make sure ψ has the correct shift 
  !is_shifted && shift!(mk, xk)

  ∇fk = solver.subpb.model.data.c
  barrier = find_model(AbstractBarrierProblem, reg_nlp).h
  xkn = solver.xkn
  s, y, dual_res = solver.s, solver.y, solver.dual_res
  m_fh_hist = solver.m_fh_hist
  watchdog_checkpoint = solver.checkpoint

  m_monotone = length(m_fh_hist) + 1

  local ξ1::T
  local ρk::T = zero(T)

  # initialize parameters
  hk = !is_shifted ? h(xk) : h.h(ψ.b)
  h0 = copy(hk)
  c0 = get_complementarity(solver, xk)
  fk = !is_shifted ? obj(nlp, xk) : stats.solver_specific[:smooth_obj]

  # Initialize stats
  set_iter!(stats, 0)
  start_time = time()
  set_time!(stats, 0.0)
  set_objective!(stats, fk + hk)
  set_solver_specific!(stats, :smooth_obj, fk)
  set_solver_specific!(stats, :nonsmooth_obj, hk)
  set_solver_specific!(stats, :sigma, σk)
  set_solver_specific!(stats, :rho, T(0))
  m_monotone > 1 && (m_fh_hist[stats.iter%(m_monotone-1)+1] = fk + hk)
  n_tiny_step = 0

  solved = false

  set_status!(
    stats,
    get_status(
      reg_nlp,
      elapsed_time = stats.elapsed_time,
      iter = stats.iter,
      optimal = solved,
      max_eval = max_eval,
      max_time = max_time,
      max_iter = r2n_max_iter - 1,
    ),
  )

  ## Logging
  if print_level > 0
    @info introduction_message(solver, nlp, stats)
    @info separator(type = :inner_loop)
    @info header_message(type = :inner_loop)
    @info separator(type = :inner_loop)
    @info log_iteration(
      solver,
      nlp,
      stats;
      type = :inner_loop,
      η1 = r2n_η1,
      η2 = r2n_η2,
      active_watchdog = is_active(watchdog_checkpoint),
    )
  end

  callback(reg_nlp, solver, stats)

  done = stats.status != :unknown

  while !done

    # Check stopping criteria
    set_primal_residual!(stats, norm(ψ.b, Inf))
    compute_dual_feas!(solver, stats)
    μ_compl_feas = complementarity(barrier, xk; μ = barrier.μ)

    solved =
      stats.dual_feas ≤ atol && μ_compl_feas ≤ compl_atol

    if stats.iter == 0
      atol += stats.dual_feas * rtol
      atol = min(atol, one(T))
      set_solver_specific!(stats, :dual_ktol, atol)

      compl_atol += μ_compl_feas * compl_rtol
      compl_atol = min(compl_atol, one(T))
    end

    solved = primal_decrease ? solved && hk < h0 : solved

    if solved
      set_status!(stats, :first_order)
      done = true
      continue
    end

    # Check the watchdog
    if check_watchdog!(
      watchdog_checkpoint,
      stats,
      mk,
      xk,
      r2n_watchdog_max_iter,
      r2n_watchdog_η0,
    )
      fallback!(mk, xk, y, watchdog_checkpoint)
      φ.data.σ *= r2n_γ^r2n_watchdog_max_iter
      σk = φ.data.σ
      hk, fk = watchdog_checkpoint.hk, watchdog_checkpoint.fk
      m_fh_hist .= watchdog_checkpoint.m_fh_hist
      deactivate!(watchdog_checkpoint)
    end


    # Compute a step 
    solver.subpb.model.data.σ = σk
    solve!(
      solver.subsolver,
      solver.subpb,
      solver.substats;
      print_level = print_level - 1,
      ms_ηC = ms_ηC,
      ms_μσ = ms_μσ,
      ms_σmax = ms_σmax,
      kwargs...,
    )

    solver.y_prev .= y
    get_primal_dual_sol!(s, y, solver.subsolver)
    solver.s_full .= s

    while solver.substats.status == :exception || !check_fraction_to_boundary(solver, xk, s)

      is_pos_def = Bool(solver.substats.solver_specific[:is_pos_def])
      if solver.substats.status != :exception
        check_fraction_to_boundary(solver, xk, s; move_to_interior = true) # apply the same to y ?
        α = norm(s) / norm(solver.s_full)
        y .= solver.y_prev .+ α .* (y .- solver.y_prev)
        break
      end

      solver.subpb.model.data.σ *= ms_μσ
      solver.subpb.model.data.σ >= ms_σmax && break
      solve!(
        solver.subsolver,
        solver.subpb,
        solver.substats;
        print_level = print_level - 1,
        ms_ηC = ms_ηC,
        ms_μσ = ms_μσ,
        ms_σmax = ms_σmax,
        kwargs...,
        ms_α0 = solver.substats.solver_specific[:alpha_min],
      )

      get_primal_dual_sol!(s, y, solver.subsolver)
      solver.s_full .= s          # add this
    end

    σk = solver.subpb.model.data.σ
    
    # Step acceptance
    xkn .= xk .+ s
    fkn, hkn = obj(nlp, xkn), h(xkn)
    ckn = h.b
    mks = dot(∇fk, s) + ψ(s)

    fhmax =
      (m_monotone > 1) && !is_active(watchdog_checkpoint) ? maximum(m_fh_hist) : fk + hk
    Δobj = fhmax - (fkn + hkn) + max(1, abs(fhmax)) * 10 * eps(T)
    Δmod = fhmax - (fk + mks) + max(1, abs(fhmax)) * 10 * eps(T)


    ρk = Δmod < 0 ? 0 : Δobj / Δmod
    ρk = isfinite(Δobj) && isfinite(Δmod) ? ρk : -T(Inf)

    ## Check step assumption 3.4
    pos_def_check = Bool(solver.substats.solver_specific[:is_pos_def])
    if !pos_def_check
      # Step Assumption 3.1 in implementation paper:
      # Δmod = f + τ‖c‖ - (f + ∇fᵀs + τ‖c + Js‖) ≥ 0.5 * ηC * dual_feas²
      pos_def_check =
        Δmod >= 1/2 * min(stats.dual_feas, 1)^2 * ms_ηC || is_active(watchdog_checkpoint)
    end
    ρk = pos_def_check ? ρk : zero(T)

    if r2n_η1 ≤ ρk < Inf
      update_bound_multipliers!(solver, xk, solver.s_full)
      xk .= xkn

      #update functions
      fk, hk = fkn, hkn

      shift!(mk, xk, y = y, c = ckn)

    end

    if r2n_η2 ≤ ρk < Inf
      σk = max(σk / r2n_γ, r2n_σmin)
    end

    if ρk < r2n_η1 || ρk == Inf
      if first_increase
        σk = max(sqrt(stats.dual_feas), σk * r2n_γ)
        first_increase = false
      elseif r2n_watchdog &&
             ρk > -1 / eps(T) &&
             !is_active(watchdog_checkpoint) &&
             isfinite(fkn) &&
             isfinite(hkn)

        # Check acceptance w.r.t f
        # Predicted decrease: f - (f + ∇fᵀs) = -∇fᵀs
        pk, pkn = get_ir_obj(solver, xk), get_ir_obj(solver, xkn)
        pgk = get_ir_grad!(solver, xk)

        fk_obj, fkn_obj = fk - pk, fkn - pkn
        ∇fk .-= pgk

        d∇fks = dot(∇fk, s)
        fρk =
          d∇fks <= 0 ?
          (fk_obj - fkn_obj + max(1, abs(fk)) * 10 * eps(T))/(
            -d∇fks + max(1, abs(fk)) * 10 * eps(T)
          ) : zero(T)
        ∇fk .+= pgk

        # Check acceptance w.r.t. h
        # Predicted decrease: τ‖c‖ - τ‖c + Js‖ = hk - ψ(s)
        dψks = hk - ψ(s)
        hρk =
          dψks >= 0 ?
          (hk - hkn + max(1, abs(hk)) * 10 * eps(T))/(
            dψks + max(1, abs(hk)) * 10 * eps(T)
          ) : zero(T)

        # Check acceptance w.r.t. the inequality relaxation model
        d∇pks = dot(pgk, s)
        pρk =
          (d∇pks <= 0 && pk != pkn) ?
          (pk - pkn + max(1, abs(pk)) * 10 * eps(T))/(
            -d∇pks + max(1, abs(pk)) * 10 * eps(T)
          ) : zero(T)

        if (r2n_η3 ≤ fρk < Inf || r2n_η3 ≤ hρk < Inf) # Activate watchdog
          activate!(watchdog_checkpoint)
          save!(watchdog_checkpoint, mk, xk, y, stats)
          watchdog_checkpoint.m_fh_hist .= m_fh_hist
          update_bound_multipliers!(solver, xk, solver.s_full)
          xk .= xkn

          #update functions
          fk, hk = fkn, hkn
          ckn = h.b

          shift!(mk, xk, y = y, c = ckn)
        else
          σk = σk * r2n_γ
        end
      else
        σk = σk * r2n_γ
      end
    end

    m_monotone > 1 && (m_fh_hist[stats.iter%(m_monotone-1)+1] = fk + hk)

    # Update stats
    set_objective!(stats, fk + hk)
    set_solver_specific!(stats, :smooth_obj, fk)
    set_solver_specific!(stats, :nonsmooth_obj, hk)
    set_solver_specific!(stats, :sigma, σk)
    set_solver_specific!(stats, :rho, ρk)
    set_solver_specific!(stats, :n_fact, get_n_fact(solver.subsolver.workspace))
    set_iter!(stats, stats.iter + 1)
    set_time!(stats, time() - start_time)

    n_tiny_step =
      all(i -> abs(s[i]) < r2n_tiny_step_tol * (1 + abs(xk[i])), eachindex(s, xk)) ?
      n_tiny_step + 1 : 0

    diverging_iterate = any(x -> !isfinite(x) || abs(x) > r2n_diverging_tol, xk)

    set_status!(
      stats,
      get_status(
        reg_nlp,
        elapsed_time = stats.elapsed_time,
        iter = stats.iter,
        optimal = solved,
        unbounded = fk < - 1 / eps(T) || diverging_iterate,
        max_eval = max_eval,
        max_time = max_time,
        max_iter = r2n_max_iter - 1,
        small_step = n_tiny_step > r2n_nmax_tiny_step,
      ),
    )

    ## Log status
    if print_level > 0 && stats.iter % r2n_verbose == 0
      if stats.iter % (20 * r2n_verbose) == 0 && stats.iter > 0
        @info separator(type = :inner_loop)
        @info header_message(type = :inner_loop)
        @info separator(type = :inner_loop)
      end
      @info log_iteration(
        solver,
        nlp,
        stats;
        type = :inner_loop,
        η1 = r2n_η1,
        η2 = r2n_η2,
        active_watchdog = is_active(watchdog_checkpoint),
      )
    end

    callback(reg_nlp, solver, stats)

    done = stats.status != :unknown

    if done && is_active(watchdog_checkpoint)
      fallback!(mk, xk, y, watchdog_checkpoint)
      hk, fk = watchdog_checkpoint.hk, watchdog_checkpoint.fk
      deactivate!(watchdog_checkpoint)
      set_objective!(stats, fk + hk)
      set_solver_specific!(stats, :smooth_obj, fk)
      set_solver_specific!(stats, :nonsmooth_obj, hk)
      set_primal_residual!(stats, watchdog_checkpoint.primal_feas)
      set_dual_residual!(stats, watchdog_checkpoint.dual_feas)
    end
  end

  if print_level > 0
    @info conclusion_message(solver, nlp, stats; type = :inner_loop)
  end

  set_solution!(stats, xk)
  set_constraint_multipliers!(stats, y)
  set_residuals!(stats, zero(eltype(xk)), stats.dual_feas)
  return stats
end

# Utilities

"""
    set_penalty!(solver::PenaltyR2NSolver, τ)

Set the penalty parameter of the subproblem handled by `solver` to `τ`.
Both the shifted model and its parent `L2PenalizedProblem` are updated.
"""
set_penalty!(solver::PenaltyR2NSolver{T}, τ::T) where {T} = set_penalty!(solver.subpb, τ)

"""
    set_multipliers!(solver::PenaltyR2NSolver, y)

Set the Lagrange multiplier estimates used by `solver` to `y`,
with the convention ∇f(x) + J(x)ᵀy = 0.
"""
function set_multipliers!(solver::PenaltyR2NSolver, y::AbstractVector)
  solver.y .= y
  return solver
end

"""
    get_constraints(solver::PenaltyR2NSolver)

Return c(x) at the point around which the subproblem of `solver` is currently shifted.
"""
get_constraints(solver::PenaltyR2NSolver) = solver.subpb.h.b

"""
    get_jacobian(solver::PenaltyR2NSolver)

Return J(x) at the point around which the subproblem of `solver` is currently shifted.
"""
get_jacobian(solver::PenaltyR2NSolver) = solver.subpb.h.A

"""
    get_gradient(solver::PenaltyR2NSolver)

Return ∇f(x) at the point around which the subproblem of `solver` is currently shifted.
"""
get_gradient(solver::PenaltyR2NSolver) = solver.subpb.model.data.c

"""
    initialize_constraints!(solver::PenaltyR2NSolver, x)

Evaluate c(x) and J(x) and store them in the subproblem of `solver`.
"""
initialize_constraints!(solver::PenaltyR2NSolver, x::AbstractVector) =
  shift!(solver.subpb.h, x)

"""
    shift!(solver::PenaltyR2NSolver, x; ∇f = nothing, y = nothing, J = nothing, c = nothing)

Shift the subproblem of `solver` around `x`. The quantities that are passed are not reevaluated.
"""
shift!(solver::PenaltyR2NSolver, x::AbstractVector; kwargs...) =
  shift!(solver.subpb, x; kwargs...)

function get_ir_obj(solver::PenaltyR2NSolver, x::AbstractVector)
  ir_nlp = find_model(BarrierProblem, solver.subpb.parent)
  @assert !isnothing(ir_nlp) "InequalityRelaxationModel not found in model hierarchy."
  return obj(ir_nlp.h, x)
end

function get_ir_grad!(solver::PenaltyR2NSolver, x::AbstractVector)
  v = solver.subpb.model.data.v .= zero(eltype(x)) # Use preallocated buffer
  ir_nlp = find_model(BarrierProblem, solver.subpb.parent)
  @assert !isnothing(ir_nlp) "InequalityRelaxationModel not found in model hierarchy."
  add_grad!(ir_nlp.h, x, v)
  return v
end

function update_bound_multipliers!(solver::PenaltyR2NSolver, x, s)
  barrier_nlp = find_model(AbstractBarrierProblem, solver.subpb.parent)
  @assert !isnothing(barrier_nlp) "AbstractBarrierProblem not found in model hierarchy."
  update_bound_multipliers!(barrier_nlp, x, s)
end

function get_complementarity(solver::PenaltyR2NSolver, x::AbstractVector)
  barrier_nlp = find_model(AbstractBarrierProblem, solver.subpb.parent)
  @assert !isnothing(barrier_nlp) "AbstractBarrierProblem not found in model hierarchy."
  return complementarity(barrier_nlp.h, x)
end

function check_fraction_to_boundary(solver::PenaltyR2NSolver, x, s; move_to_interior = false)
  barrier_nlp = find_model(AbstractBarrierProblem, solver.subpb.parent)
  @assert !isnothing(barrier_nlp) "AbstractBarrierProblem not found in model hierarchy."
  return check_fraction_to_boundary(barrier_nlp.h, x, s; move_to_interior = move_to_interior)
end

"""
    compute_dual_feas!(solver::PenaltyR2NSolver, stats)

Compute the dual residuals at `solver.xk` with the multipliers `solver.y` and the bound
multipliers of the barrier.
"""
function compute_dual_feas!(solver::PenaltyR2NSolver{T}, stats) where {T}
  # Retrieve workspace
  mk, dual_res = solver.subpb, solver.dual_res
  barrier_nlp = find_model(AbstractBarrierProblem, mk.parent)
  @assert !isnothing(barrier_nlp) "AbstractBarrierProblem not found in model hierarchy."

  dual_res .= mk.model.data.c                       # ∇f + ∇φ(x; μ)
  mul!(dual_res, mk.h.A', solver.y, one(T), one(T))
  dual_residual_with_multipliers!(dual_res, barrier_nlp.h, solver.xk) # ∇f + Jᵀy - z_l + z_u
  set_dual_residual!(stats, norm(dual_res, Inf))
  return stats.dual_feas
end
