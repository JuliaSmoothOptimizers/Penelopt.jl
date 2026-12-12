import MathOptInterface as MOI
import NLPModelsJuMP
import Penelopt
using Test

@testset "MathOptInterface" begin
  model = MOI.instantiate(NLPModelsJuMP.Optimizer, with_bridge_type = Float64)
  MOI.set(model, MOI.RawOptimizerAttribute("solver"), Penelopt.L2PenaltySolver)
  MOI.set(model, MOI.Silent(), true)
  config = MOI.Test.Config(
    atol = 1e-6,
    optimal_status = MOI.LOCALLY_SOLVED,
    exclude = Any[MOI.ConstraintDual],
  )
  # Exercise minimization with free variables and equality constraints.
  MOI.Test.runtests(
    model,
    config;
    include = [
      "test_constraint_ScalarAffineFunction_EqualTo",
      "test_nonlinear_expression_univariate_function",
    ],
  )
end
