using CUTEst, LinearAlgebra, NLPModels, Penelopt, SolverCore, Test

include("allocations-macro.jl")

const tol = 1e-3

primal_residual(nlp, x) = cons(nlp, x) - get_lcon(nlp)

dual_residual(nlp, x, y) =
  nlp.meta.ncon > 0 ? jtprod(nlp, x, y) + grad(nlp, x) : grad(nlp, x)

function test_problem(
  name,
  primal_solution,
  dual_solution,
  expected_status;
  linear_solver::Symbol = :mumps,
  ignore_null_hessian::Bool = false,
  ignore_bfgs::Bool = false,
  ignore_exact::Bool = false,
  T = Float64,
)
  nlp = CUTEstModel{T}(name)

  # Test with R2

  !ignore_null_hessian && @testset "NullHessian" begin
    stats = L2Penalty(
      nlp,
      atol = T(tol),
      rtol = T(tol),
      qn_hessian_approximation = :null,
      linear_solver = linear_solver,
      τ0 = T(1.0),
    )

    # Test whether the outputs are well defined
    @test stats.status == expected_status
    if expected_status == :first_order
      @test norm(primal_solution - stats.solution) ≤ 100*tol
      @test abs(stats.objective - obj(nlp, primal_solution)) ≤ 100*tol
      @test norm(stats.multipliers - dual_solution) ≤ 100*tol
      @test norm(dual_residual(nlp, stats.solution, stats.multipliers), Inf) ≤ 100*tol
    end
    @test stats.primal_feas == norm(primal_residual(nlp, stats.solution), Inf)

    # Test stability and allocations
    preprocessed_nlp = Penelopt.remove_fixed_variables(nlp)
    null_model = NullHessianModel(preprocessed_nlp)

    solver = L2PenaltySolver(null_model, linear_solver = linear_solver)
    stats_optimized = PeneloptExecutionStats(null_model)
    if linear_solver != :mumps && T == Float64
      @test @wrappedallocs(
        solve!(solver, null_model, stats_optimized, atol = 1e-3, rtol = 1e-3, τ0 = 1.0)
      ) == 0
    elseif linear_solver == :ldlt && T == Float32
      @test @wrappedallocs(
        solve!(
          solver,
          null_model,
          stats_optimized,
          atol = Float32(1e-3),
          rtol = Float32(1e-3),
          τ0 = Float32(1.0),
        )
      ) == 0
    else
      solve!(solver, null_model, stats_optimized, atol = T(1e-3), rtol = T(1e-3), τ0 = T(1.0))
    end

    stats_optimized.solution =
      Penelopt.recover_full_solution(null_model, stats_optimized.solution)

    # Test that the second calling form gives the same output
    @test stats_optimized.status == stats.status
    @test stats_optimized.objective == stats.objective
    @test stats_optimized.primal_feas == stats.primal_feas
    @test stats_optimized.dual_feas == stats.dual_feas
    @test all(stats_optimized.multipliers .== stats.multipliers)
    @test all(stats_optimized.solution .== stats.solution)
    @test stats_optimized.iter == stats.iter
  end

  # Test with BFGS (the compact BFGS model calls LAPACK, which only supports Float32 and Float64)
  !ignore_bfgs &&
    T <: LinearAlgebra.BlasReal &&
    @testset "BFGS" begin
      stats = L2Penalty(
        nlp,
        atol = T(tol),
        rtol = T(tol),
        qn_hessian_approximation = :bfgs,
        linear_solver = linear_solver,
        τ0 = T(1.0),
      )

      @test stats.status == expected_status
      if expected_status == :first_order
        @test norm(primal_solution - stats.solution) ≤ 100*tol
        @test abs(stats.objective - obj(nlp, primal_solution)) ≤ 100*tol
        @test norm(stats.multipliers - dual_solution) ≤ 100*tol
        @test norm(dual_residual(nlp, stats.solution, stats.multipliers), Inf) ≤ 100*tol
      end
      @test abs(stats.primal_feas - norm(primal_residual(nlp, stats.solution), Inf)) ≤
            1000*tol
      @test stats.solver_specific[:n_fact] > 0

      # Test stability and allocations
      preprocessed_nlp = Penelopt.remove_fixed_variables(nlp)
      LBFGS_model = CompactBFGSModel(preprocessed_nlp)

      solver = L2PenaltySolver(LBFGS_model, linear_solver = linear_solver)
      stats_optimized = PeneloptExecutionStats(LBFGS_model)
      if linear_solver != :mumps && T == Float64
        @test @wrappedallocs(
          solve!(solver, LBFGS_model, stats_optimized, atol = 1e-3, rtol = 1e-3, τ0 = 1.0)
        ) == 0
      elseif linear_solver != :mumps && T == Float32
        @test @wrappedallocs(
          solve!(
            solver,
            LBFGS_model,
            stats_optimized,
            atol = Float32(1e-3),
            rtol = Float32(1e-3),
            τ0 = Float32(1.0),
          )
        ) == 0
      else
        solve!(
          solver,
          LBFGS_model,
          stats_optimized,
          atol = T(1e-3),
          rtol = T(1e-3),
          τ0 = T(1.0),
        )
      end

      stats_optimized.solution =
        Penelopt.recover_full_solution(LBFGS_model, stats_optimized.solution)

      # Test that the second calling form gives the same output
      @test stats_optimized.status == stats.status
      @test stats_optimized.objective == stats.objective
      @test stats_optimized.primal_feas == stats.primal_feas
      @test stats_optimized.dual_feas == stats.dual_feas
      @test all(stats_optimized.multipliers .== stats.multipliers)
      @test all(stats_optimized.solution .== stats.solution)
      @test stats_optimized.iter == stats.iter
      @test stats_optimized.solver_specific[:n_fact] == stats.solver_specific[:n_fact]
    end

  !ignore_exact && @testset "Exact" begin

    stats = L2Penalty(
      nlp,
      atol = T(tol),
      rtol = T(tol);
      linear_solver = linear_solver,
      τ0 = T(1.0),
    )

    # Test whether the outputs are well defined
    @test stats.status == expected_status
    if expected_status == :first_order
      @test norm(primal_solution - stats.solution) ≤ 100*tol
      @test abs(stats.objective - obj(nlp, primal_solution)) ≤ 100*tol
      @test norm(stats.multipliers - dual_solution) ≤ 100*tol
      @test norm(dual_residual(nlp, stats.solution, stats.multipliers), Inf) ≤ 100*tol
    end
    @test abs(stats.primal_feas - norm(primal_residual(nlp, stats.solution), Inf)) ≤
          1000*tol
    @test stats.solver_specific[:n_fact] > 0

    # Test stability and allocations
    preprocessed_nlp = Penelopt.remove_fixed_variables(nlp)

    solver = L2PenaltySolver(preprocessed_nlp, linear_solver = linear_solver)
    stats_optimized = PeneloptExecutionStats(preprocessed_nlp)
    if linear_solver != :mumps && T == Float64
      @test @wrappedallocs(
        solve!(
          solver,
          preprocessed_nlp,
          stats_optimized,
          atol = 1e-3,
          rtol = 1e-3,
          τ0 = 1.0,
        )
      ) == 0
    elseif linear_solver == :ldlt && T == Float32
      @test @wrappedallocs(
        solve!(
          solver,
          preprocessed_nlp,
          stats_optimized,
          atol = Float32(1e-3),
          rtol = Float32(1e-3),
          τ0 = Float32(1.0),
        )
      ) == 0
    else
      solve!(
        solver,
        preprocessed_nlp,
        stats_optimized,
        atol = T(1e-3),
        rtol = T(1e-3),
        τ0 = T(1.0),
      )
    end

    stats_optimized.solution =
      Penelopt.recover_full_solution(preprocessed_nlp, stats_optimized.solution)

    # Test that the second calling form gives the same output
    @test stats_optimized.status == stats.status
    @test stats_optimized.objective == stats.objective
    @test stats_optimized.primal_feas == stats.primal_feas
    @test stats_optimized.dual_feas == stats.dual_feas
    @test all(stats_optimized.multipliers .== stats.multipliers)
    @test all(stats_optimized.solution .== stats.solution)
    @test stats_optimized.iter == stats.iter
    @test stats_optimized.solver_specific[:n_fact] == stats.solver_specific[:n_fact]
  end

  finalize(nlp)
end

function test_cutest(; linear_solver::Symbol = :mumps, T = Float64)
  # Test a simple problem
  @testset "BT1" begin
    primal_solution = T[1, 0]
    dual_solution = T[-99.5]
    test_problem(
      "BT1",
      primal_solution,
      dual_solution,
      :first_order;
      linear_solver = linear_solver,
      T = T,
    )
  end

  # Test a problem where the function f is unbounded from below
  @testset "MARATOS" begin
    primal_solution = T[1, 0]
    dual_solution = T[0.499999]
    linear_solver =
      !isnothing(Base.get_extension(Penelopt, :PeneloptLDLFactorizationsExt)) ? :ldlt :
      :mumps
    test_problem(
      "MARATOS",
      primal_solution,
      dual_solution,
      :first_order;
      linear_solver = linear_solver,
      T = T,
    )
  end

  # Test an infeasible problem
  @testset "VANDANIUMS" begin
    if isnothing(Base.get_extension(Penelopt, :PeneloptLDLFactorizationsExt))
      test_problem("VANDANIUMS", T[], T[], :infeasible, T = T)
    end
  end

  # Test a problem that requires the watchdog technique
  @testset "SSINE" begin
    # The problem is infeasible but the primal feas is arbitrarily small for some ||x|| -> inf.
    # Only test that we converge to first order
    nlp = CUTEstModel{T}("SSINE")
    # The default linear solver (MUMPS) and BFGS only support Float32 and Float64.
    blas_type = T <: LinearAlgebra.BlasReal
    solver_kwargs = blas_type ? (;) : (; linear_solver = linear_solver)
    stats = L2Penalty(
      nlp;
      atol = T(1e-3),
      rtol = T(0.0),
      r2n_watchdog_max_iter = 1,
      solver_kwargs...,
    )
    @test stats.status in (:first_order, :infeasible)

    if blas_type
      stats = L2Penalty(
        nlp,
        atol = T(1e-3),
        rtol = T(0.0),
        r2n_watchdog_max_iter = 1,
        qn_hessian_approximation = :bfgs,
      )
      @test stats.status in (:first_order, :infeasible)
    end
    finalize(nlp)
  end

  # Test a problem with fixed variables
  @testset "AIRCRFTA" begin
    primal_solution = T[
      0.005652720539657081,
      -0.00653774373397042,
      -0.0006212466680082355,
      -0.12333555374458006,
      -0.0003874221934374081,
      0.1,
      0.0,
      0.0,
    ]
    dual_solution = zeros(T, 5)
    linear_solver =
      !isnothing(Base.get_extension(Penelopt, :PeneloptLDLFactorizationsExt)) ? :ldlt :
      :mumps
    test_problem(
      "AIRCRFTA",
      primal_solution,
      dual_solution,
      :first_order;
      linear_solver = linear_solver,
      T = T,
    )
  end

  # Test a problem s.t f(x) + tau ||c(x)|| is unbounded for a small tau.
  @testset "HS56" begin
    primal_solution = T[
      2.4,
      1.2,
      1.2,
      0.857071947850131,
      0.5639426413606289,
      0.5639426413606289,
      1.5707963267948966,
    ]
    dual_solution = T[0.0, 0.0, 0.0, 1.44]
    linear_solver =
      !isnothing(Base.get_extension(Penelopt, :PeneloptLDLFactorizationsExt)) ? :ldlt :
      :mumps
    test_problem(
      "HS56",
      primal_solution,
      dual_solution,
      :first_order;
      linear_solver = linear_solver,
      ignore_null_hessian = true,
      T = T,
    )
  end

  # Test a problem without constraints
  @testset "DENSCHNB" begin
    primal_solution = T[2.0, -1.0]
    dual_solution = T[]
    test_problem(
      "DENSCHNB",
      primal_solution,
      dual_solution,
      :first_order;
      linear_solver = linear_solver,
      T = T,
    )
  end
end

if abspath(PROGRAM_FILE) == @__FILE__
  test_cutest()
end
