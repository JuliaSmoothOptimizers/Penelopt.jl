import MathOptInterface as MOI
import NLPModelsJuMP
import Penelopt
using Test

@testset "MathOptInterface" begin
  model = MOI.instantiate(NLPModelsJuMP.Optimizer, with_bridge_type = Float64)
  MOI.set(model, MOI.RawOptimizerAttribute("solver"), Penelopt.L2Penalty)
  MOI.set(model, MOI.Silent(), true)
  config = MOI.Test.Config(
    atol = 1e-6,
    optimal_status = MOI.LOCALLY_SOLVED,
    exclude = Any[
      MOI.ConstraintBasisStatus,
      MOI.VariableBasisStatus,
      MOI.ConstraintName,
      MOI.VariableName,
      MOI.ObjectiveBound,
      MOI.SolverVersion,
      MOI.DualObjectiveValue,
      MOI.ConstraintDual,
    ],
  )
  MOI.Test.runtests(
    model,
    config;
    exclude = [
      # These models contain inequality constraints or nonfixed variable bounds.
      r"^test_conic_NormInfinityCone_(3|INFEASIBLE|VectorAffineFunction|VectorOfVariables)$",
      r"^test_conic_NormOneCone(_INFEASIBLE|_VectorAffineFunction|_VectorOfVariables)?$",
      r"^test_conic_linear_(INFEASIBLE|VectorAffineFunction|VectorOfVariables)(_2)?$",
      r"^test_constraint_ScalarAffineFunction_(GreaterThan|Interval|LessThan|duplicate)$",
      r"^test_constraint_VectorAffineFunction_duplicate$",
      r"^test_constraint_qcp_duplicate_(diagonal|off_diagonal)$",
      r"^test_infeasible(_affine)?_(MIN|MAX)_SENSE(_offset)?$",
      r"^test_linear_(DUAL_)?INFEASIBLE(_2)?$",
      r"^test_linear_FEASIBILITY_SENSE$",
      r"^test_linear_HyperRectangle_(VectorAffineFunction|VectorOfVariables)$",
      r"^test_linear_Interval_inactive$",
      r"^test_linear_LessThan_and_GreaterThan$",
      r"^test_linear_VariablePrimalStart_partial$",
      r"^test_linear_VectorAffineFunction$",
      r"^test_linear_add_constraints$",
      r"^test_linear_complex_Zeros(_duplicate)?$",
      r"^test_linear_inactive_bounds$",
      r"^test_linear_integration(_2|_Interval|_delete_variables|_modification)?$",
      r"^test_linear_modify_GreaterThan_and_LessThan_constraints$",
      r"^test_linear_open_intervals$",
      r"^test_linear_transform$",
      r"^test_linear_variable_open_intervals$",
      r"^test_modification_(coef|const)_scalar_objective$",
      r"^test_modification_(coef|func|set)_scalaraffine_lessthan$",
      r"^test_modification_(set|transform)_singlevariable_lessthan$",
      r"^test_modification_affine_deletion_edge_cases$",
      r"^test_modification_const_vectoraffine_nonpos$",
      r"^test_modification_delete_variable_with_single_variable_obj$",
      r"^test_modification_delete_variables_in_a_batch$",
      r"^test_modification_func_vectoraffine_nonneg$",
      r"^test_modification_multirow_vectoraffine_nonpos$",
      r"^test_nonlinear_constraint_(log|scalar_affine_function|uminus)$",
      r"^test_nonlinear_expression_hs(071|071_epigraph|109|110)$",
      r"^test_nonlinear_expression_overrides_objective$",
      r"^test_nonlinear_expression_quartic$",
      r"^test_nonlinear_quadratic_[1-4]$",
      r"^test_nonlinear_with_scalar_quadratic_function_with_off_diag$",
      r"^test_objective_FEASIBILITY_SENSE_clears_objective$",
      r"^test_objective_ObjectiveFunction_(VariableIndex|constant|duplicate_terms)$",
      r"^test_objective_qp_ObjectiveFunction_(edge_cases|zero_ofdiag)$",
      r"^test_quadratic_SecondOrderCone_basic$",
      r"^test_quadratic_constraint_(GreaterThan|LessThan|basic|integration|minimize)$",
      r"^test_quadratic_duplicate_terms$",
      r"^test_quadratic_integration$",
      r"^test_quadratic_nonconvex_constraint_(basic|integration)$",
      r"^test_quadratic_nonhomogeneous$",
      r"^test_solve_optimize_twice$",
      r"^test_solve_result_index$",
      r"^test_unbounded_(MIN|MAX)_SENSE(_offset)?$",
      r"^test_variable_solve_with_(lowerbound|upperbound)$",
      # These evaluators do not supply the Hessian required by L2Penalty.
      r"^test_nonlinear_expression_multivariate_function$",
      r"^test_vector_nonlinear_oracle_no_hessian$",
      # L2Penalty reports SLOW_PROGRESS on this unbounded problem.
      r"^test_solve_TerminationStatus_DUAL_INFEASIBLE$",
    ],
  )
end
