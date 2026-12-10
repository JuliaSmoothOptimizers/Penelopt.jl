using ADNLPModels, Penelopt, Test

@testset "Nonzero equality right-hand side" begin
  nlp = ADNLPModel(x -> sum(abs2, x), zeros(2), x -> [sum(x)], [2.0], [2.0])
  solver = L2PenaltySolver(nlp)
  stats = PeneloptExecutionStats(nlp)
  solve!(solver, nlp, stats)
  for result in (stats, L2Penalty(nlp))
    @test result.status == :first_order
    @test result.solution ≈ [1.0, 1.0]
    @test result.primal_feas ≈ abs(sum(result.solution) - 2)
  end
end

@testset "Nonzero equality right-hand side with a fixed variable" begin
  nlp = ADNLPModel(
    x -> sum(abs2, x),
    [1.0, 0.0],
    [1.0, -Inf],
    [1.0, Inf],
    x -> [sum(x)],
    [3.0],
    [3.0],
  )
  result = L2Penalty(nlp)
  @test result.status == :first_order
  @test result.solution ≈ [1.0, 2.0]
end
