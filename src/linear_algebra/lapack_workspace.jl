# Dense LAPACK workspace for the K2 matrix.
mutable struct LAPACKWorkspace{T}
  A::Matrix{T} # Dense copy of the K2 matrix, overwritten by its factors U and D
  lda::BlasInt
  ipiv::Vector{BlasInt}
  work::Vector{T}
  lwork::BlasInt
  info::Base.RefValue{BlasInt}
end

mutable struct PenaltyLAPACKWorkspace{
  T,
  WP<:LAPACKWorkspace{T},
  K2<:AbstractK2Matrix,
  V<:AbstractVector{T},
} <: AbstractLAPACKWorkspace{WP,K2}
  M::WP
  H::K2
  x::V
  dx::V # Correction of the iterative refinement
  r::V  # Residual of the iterative refinement
  status::Symbol
  factorized::Bool
  _n_fact::Int
end

function construct_lapack_workspace(
  K::AbstractK2Matrix{T,M1,M2,M3},
  u1,
  n,
  m,
) where {T,M1,M2,M3<:SparseSymmetricCOO{T}}
  N = BlasInt(n + m)
  A = zeros(T, N, N)
  ipiv = ones(BlasInt, N) # Valid pivots (1×1 blocks) until the first factorization.
  info = Ref{BlasInt}(0)

  # Workspace query: with lwork = -1, sytrf only writes the optimal lwork into work[1].
  work = Vector{T}(undef, 1)
  sytrf!('U', N, A, N, ipiv, work, BlasInt(-1), info)
  lwork = max(BlasInt(1), ceil(BlasInt, work[1]))
  resize!(work, lwork)

  W = LAPACKWorkspace{T}(A, N, ipiv, work, lwork, info)
  x = similar(u1)
  return PenaltyLAPACKWorkspace{T,typeof(W),typeof(K),typeof(x)}(
    W,
    K,
    x,
    similar(u1), # dx
    similar(u1), # r
    :uninitialized,
    false,
    0,
  )
end

# Copies the COO entries of H into the upper triangle of the dense matrix A.
# As with MUMPS, duplicate entries are summed and lower-triangle entries are mirrored.
function copy_to_dense!(A::Matrix{T}, H::SparseMatrixCOO{T}) where {T}
  fill!(A, zero(T))
  rows, cols, vals = H.rows, H.cols, H.vals
  @inbounds for k in eachindex(vals)
    i, j = minmax(rows[k], cols[k])
    A[i, j] += vals[k]
  end
  return A
end

# Computes r = u - H*x, where H stores one triangle of a symmetric matrix in COO format.
# Entries are interpreted as in copy_to_dense!.
function residual!(r::V, H::SparseMatrixCOO{T}, x::V, u::AbstractVector{T}) where {T,V}
  r .= u
  rows, cols, vals = H.rows, H.cols, H.vals
  @inbounds for k in eachindex(vals)
    i, j, v = rows[k], cols[k], vals[k]
    r[i] -= v * x[j]
    i == j || (r[j] -= v * x[i])
  end
  return r
end

# Overwrites b with A⁻¹b using the factorization computed by sytrf.
function lapack_solve!(workspace::PenaltyLAPACKWorkspace, b::AbstractVecOrMat)
  W = workspace.M
  nrhs = BlasInt(size(b, 2))
  ldb = BlasInt(max(1, stride(b, 2)))
  return sytrs!('U', W.lda, nrhs, W.A, W.lda, W.ipiv, b, ldb, W.info)
end

# Given Ax ≈ u, refine the solution by solving AΔx = u - Ax and updating x += Δx.
# The residual uses the sparse matrix of the K2 matrix: the dense copy holds the factors.
function refine!(
  workspace::PenaltyLAPACKWorkspace,
  u::V;
  max_iter::Int = 5,
  tol::T = eps(T),
) where {T,V<:AbstractVector{T}}
  x, dx, r = workspace.x, workspace.dx, workspace.r
  H = get_H(workspace.H)
  solved = false
  k = 0
  while k < max_iter && !solved
    residual!(r, H, x, u) # r = u - H*x
    solved = backward_error(workspace, u) <= tol
    solved && continue
    dx .= r
    lapack_solve!(workspace, dx) # H*dx = r
    x .+= dx
    k = k + 1
  end
  solved || residual!(r, H, x, u) # r for the final x, if the loop stopped at max_iter.
  return workspace.x
end

function factorize!(workspace::PenaltyLAPACKWorkspace)
  factorized(workspace) && return
  W = workspace.M
  copy_to_dense!(W.A, get_H(workspace.H))
  info = sytrf!('U', W.lda, W.A, W.lda, W.ipiv, W.work, W.lwork, W.info)
  set_n_fact!(workspace, get_n_fact(workspace) + 1)

  # sytrf info < 0: illegal argument.
  if info < 0
    set_status!(workspace, :failed)
    return
  end
  workspace.factorized = true
end

function solve_system!(workspace::PenaltyLAPACKWorkspace, u::AbstractVector)
  set_status!(workspace, :success)

  factorize!(workspace)

  if !factorized(workspace)
    set_status!(workspace, :failed)
    return
  end

  x = workspace.x
  x .= u
  info = lapack_solve!(workspace, x)

  if info != 0 || !all(isfinite, x)
    set_status!(workspace, :failed)
    return
  end

  refine!(workspace, u)
  if !all(isfinite, x) || backward_error(workspace, u) > sqrt(eps(eltype(x)))
    set_status!(workspace, :failed)
    return
  end
  return
end

function solve_system!(workspace::PenaltyLAPACKWorkspace, Z::AbstractMatrix)
  set_status!(workspace, :success)

  factorize!(workspace)

  if !factorized(workspace)
    set_status!(workspace, :failed)
    return
  end

  info = lapack_solve!(workspace, Z)

  if info != 0 || !all(isfinite, Z)
    set_status!(workspace, :failed)
  end
  return
end

# Adds the eigenvalue λ to the inertia (npos, nzero, nneg).
# Same zero threshold as the LDLT workspace.
@inline function add_to_inertia(λ::T, (npos, nzero, nneg)) where {T}
  abs(λ) < eps(T) && return (npos, nzero + 1, nneg)
  return λ > 0 ? (npos + 1, nzero, nneg) : (npos, nzero, nneg + 1)
end

# By Sylvester's law of inertia, the inertia of H is the inertia of the block diagonal D.
function get_inertia(workspace::PenaltyLAPACKWorkspace)
  A, ipiv = workspace.M.A, workspace.M.ipiv
  N = get_n(workspace) + get_m(workspace)
  inertia = (0, 0, 0)

  k = 1
  while k <= N
    if ipiv[k] > 0
      # 1×1 block: D(k, k).
      inertia = add_to_inertia(A[k, k], inertia)
      k += 1
    else
      # 2×2 block: D(k:k+1, k:k+1), with ipiv[k] == ipiv[k+1] < 0.
      # With uplo = 'U', its off-diagonal entry is stored in A[k, k+1].
      a, b, c = A[k, k], A[k, k+1], A[k+1, k+1]
      μ = (a + c) / 2
      r = hypot((a - c) / 2, b)
      inertia = add_to_inertia(μ + r, inertia)
      inertia = add_to_inertia(μ - r, inertia)
      k += 2
    end
  end

  return inertia
end

# Componentwise backward error of x as a solution of H*x = u
#   ω₁ = maxᵢ |rᵢ| / (|H||x| + |u|)ᵢ
function backward_error(workspace::PenaltyLAPACKWorkspace, u::AbstractVector)
  # Retrieve workspace
  x, r = workspace.x, workspace.r
  buf, H = workspace.dx, get_H(workspace.H)

  buf .= zero(eltype(x))
  for i in eachindex(H.vals)
    buf[H.rows[i]] += abs(H.vals[i])
    (H.rows[i] != H.cols[i]) && (buf[H.cols[i]] += abs(H.vals[i]))
  end

  norm_x = norm(x, Inf)
  A = workspace.M.A
  ω = zero(eltype(x))
  for i in eachindex(r)
    d = buf[i] * norm_x + abs(u[i])
    ω = max(ω, abs(r[i]) / d)
  end
  return ω
end
