function compute_θ!(solver::L2PenaltySolver{T,V,<:PenaltyR2NSolver}) where {T,V}
  # Computes a model decrease for the feasibility problem minₓ ‖c(x)‖₂

  ## Retrieve workspace
  r2n_solver, r2n_stats = solver.subsolver, solver.substats

  ms_problem, ms_solver, ms_stats =
    r2n_solver.subpb, r2n_solver.subsolver, r2n_solver.substats
  ls_workspace = ms_solver.workspace
  u1, x1 = ms_solver.u1, ms_solver.x1
  nlp, ψ = ms_problem.model, ms_problem.h
  τ = ψ.h.lambda
  n, m = nlp.meta.nvar, length(ψ.b)

  # Step 1: Compute
  # ( I     Jᵀ )( s ) = - ( 0 )
  # ( J    -αI )( y ) = - ( c )
  @. u1[1:n] = 0
  @. u1[(n+1):(n+m)] = - ψ.b

  α = one(T)
  update_workspace!(ls_workspace, ψ.A, one(T), α)

  solve_linear_system!(ls_workspace, u1)
  get_solution!(x1, ls_workspace)

  # With a CompactBFGSK2, solve_linear_system! automatically performs the Sherman-Morrison update.
  # x1 is the preallocated space for the solution of the linear system with a block identity.
  # Refer to the CompactBFGSK2 code.
  if isa(ls_workspace.H, CompactBFGSK2Matrix)
    # ( I     Jᵀ )( s ) = - ( 0 )
    # ( J    -αI )( y ) = - ( c )
    x1 .= ls_workspace.H.x1
  end

  s, y = view(x1, 1:n), view(x1, (n+1):(n+m))

  # Step 2: Compute θ = (ψ(0; x) - ψ(s; x)) / (τ * ‖y‖₂)
  norm_y = norm(y, 2)
  iszero(norm_y) && return zero(T)

  θ = (ψ(solver.s0) - ψ(s)) / (τ * norm_y)

  set_solver_specific!(r2n_stats, :n_fact, get_n_fact(ls_workspace))

  return θ
end

function kkt_primal_feas!(solver::L2PenaltySolver{T}) where {T}
  return norm(get_constraints(solver), Inf)
end

function initialize_multipliers!(
  solver::L2PenaltySolver{T,V,<:PenaltyR2NSolver},
) where {T,V}

  ## Retrieve workspace
  r2n_solver, r2n_stats = solver.subsolver, solver.substats

  ms_problem, ms_solver, ms_stats =
    r2n_solver.subpb, r2n_solver.subsolver, r2n_solver.substats
  ls_workspace = ms_solver.workspace
  u1, x1 = ms_solver.u1, ms_solver.x1
  nlp, ψ = ms_problem.model, ms_problem.h
  n, m = nlp.meta.nvar, length(ψ.b)

  norm_∇f = norm(solver.∇fk)
  # Step 1: Compute
  # ( I     Jᵀ )( s ) = - ( ∇f )
  # ( J     0I )( y ) = - ( 0  )
  # If ∇f != 0, otherwise, solve
  # ( I     Jᵀ )( s ) = - ( 0 )
  # ( J     0I )( y ) = - ( c )
  @. u1[1:n] = - solver.∇fk
  @. u1[(n+1):(n+m)] = 0
  iszero(norm_∇f) && (@. u1[(n+1):(n+m)] = - ψ.b)

  α = eps(T)
  update_workspace!(ls_workspace, ψ.A, one(T), α)

  solve_linear_system!(ls_workspace, u1)
  get_solution!(x1, ls_workspace)

  # With a CompactBFGSK2, solve_linear_system! automatically performs the Sherman-Morrison update.
  # x1 is the preallocated space for the solution of the linear system with a block identity.
  # Refer to the CompactBFGSK2 code.
  if isa(ls_workspace.H, CompactBFGSK2Matrix)
    # ( I     Jᵀ )( s ) = - ( 0 )
    # ( J    -αI )( y ) = - ( c )
    x1 .= ls_workspace.H.x1
  end

  # Step 2: Check Jacobian full row rank and recompute if necessary
  # Step 2.1: Compute a lower bound on the condition number of the KKT matrix

  # κ∞(K) ≥ ‖K‖∞ ‖x‖∞ / ‖u‖∞
  # Then, we use a cheap lower bound of ‖K‖∞ by taking the maximum of the absolute values of the entries of K.
  # From the definition of K, the maximum value is the maximum between 
  # I (upper left block), αI (lower right block) and J (upper right block).
  κ_lb =
    max(one(T), α, maximum(abs, ψ.A.vals; init = zero(T))) * norm(x1, Inf) / norm(u1, Inf)
  status = get_status(ls_workspace)
  if status != :success || κ_lb > 1 / eps(T)
    α = eps(T)^(4//5)
    update_workspace!(ls_workspace, ψ.A, one(T), α)
    solve_linear_system!(ls_workspace, u1)
    get_solution!(x1, ls_workspace)

    if isa(ls_workspace.H, CompactBFGSK2Matrix)
      # ( I     Jᵀ )( s ) = - ( 0 )
      # ( J    -αI )( y ) = - ( c )
      x1 .= ls_workspace.H.x1
    end
  end

  κ_lb =
    max(one(T), α, maximum(abs, ψ.A.vals; init = zero(T))) * norm(x1, Inf) / norm(u1, Inf)
  status = get_status(ls_workspace)
  if status != :success || κ_lb > 1 / eps(T)
    α = eps(T)^(3//5)
    update_workspace!(ls_workspace, ψ.A, one(T), α)
    solve_linear_system!(ls_workspace, u1)
    get_solution!(x1, ls_workspace)

    if isa(ls_workspace.H, CompactBFGSK2Matrix)
      # ( I     Jᵀ )( s ) = - ( 0 )
      # ( J    -αI )( y ) = - ( c )
      x1 .= ls_workspace.H.x1
    end
  end

  # Step 3: Extract the solution
  s, y = view(x1, 1:n), view(x1, (n+1):(n+m))
  solver.y .= y

  # Set factorization counters
  set_solver_specific!(r2n_stats, :n_fact, get_n_fact(ls_workspace))
end

function kkt_compl_feas!(solver::L2PenaltySolver)
  barrier_nlp = find_model(AbstractBarrierProblem, solver.subpb)
  @assert !isnothing(barrier_nlp) "AbstractBarrierProblem not found in model hierarchy."
  return complementarity(barrier_nlp.h, solver.x)
end

function kkt_dual_feas!(solver::L2PenaltySolver{T}) where {T}
  return solver.substats.dual_feas
end

function least_square_dual_feas!(solver::L2PenaltySolver{T}) where {T}
  dual_res, y = solver.dual_res, solver.y
  g, J = solver.∇fk, get_jacobian(solver)

  # dual_res = ∇f + Jᵀy
  dual_res .= g
  mul!(dual_res, J', y, one(T), one(T))
  return norm(dual_res, Inf)
end

function move_to_interior!(
  solver::L2PenaltySolver,
  x::AbstractVector;
  κ₁ = eltype(x)(1e-2),
  κ₂ = eltype(x)(1e-2),
)
  barrier_nlp = find_model(AbstractBarrierProblem, solver.subpb)
  @assert !isnothing(barrier_nlp) "AbstractBarrierProblem not found in model hierarchy."

  for i in eachindex(x)
    l, u = barrier_nlp.h.l[i], barrier_nlp.h.u[i]
    if isfinite(l) && !isfinite(u)
      x[i] = max(x[i], l + κ₁ * max(one(eltype(x)), abs(l)))
    elseif !isfinite(l) && isfinite(u)
      x[i] = min(x[i], u - κ₂ * max(one(eltype(x)), abs(u)))
    elseif isfinite(l) && isfinite(u)
      pl = min(κ₁ * max(one(eltype(x)), abs(l)), κ₂ * (u - l))
      pu = min(κ₁ * max(one(eltype(x)), abs(u)), κ₂ * (u - l))
      x[i] = clamp(x[i], l + pl, u - pu)
    end
  end
end

function initialize_slack_variables!(solver::L2PenaltySolver, x::AbstractVector)

  slack_model = find_model(SlackModel, solver.subpb)
  isnothing(slack_model) && return

  c = get_constraints(solver) # (c(x), g(x) - s)
  n = get_nvar(slack_model.model)
  meta = slack_model.model.meta
  ns = get_nvar(slack_model) - get_nvar(slack_model.model)
  s = view(x, (length(x) - ns + 1):length(x))

  k = 0
  for J in (meta.jlow, meta.jupp, meta.jrng), j in J
    k += 1
    c[j] += s[k]          # c[j] = g_j(x)
    s[k] = c[j]           # slack starts at g_j(x)
  end

  move_to_interior!(solver, x)                   # clamp the slacks into their bounds

  k = 0
  for J in (meta.jlow, meta.jupp, meta.jrng), j in J
    k += 1
    c[j] -= s[k]          # c[j] = g_j(x) - s_k (nonzero only where the clamp moved s_k)
  end

end
