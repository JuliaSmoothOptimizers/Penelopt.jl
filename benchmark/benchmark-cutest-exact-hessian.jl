using JLD2

using CUTEst, Penelopt, SolverBenchmark, SolverCore

include(joinpath(@__DIR__, "utils", "infeasibility-checker.jl"))

const BENCHMARK_TOL = 1e-6
const BENCHMARK_MAX_TIME = 300.0

problem_names = CUTEst.select_sif_problems(
  min_con = 1,
  custom_filter = meta -> (
    meta["variables"]["number"] - meta["variables"]["fixed"] >=
    meta["constraints"]["equality"]
  ),
)

# `select_sif_problems` iterates over a Dict: sort so that every run assigns the
# problems to the same splits and stores the results in the same order.
sort!(problem_names)

# Speedup benchmark time for exact Hessian.
# Split problems across n runners.
split = parse(Int, get(ENV, "CUTEST_SPLIT", "1"))
n_splits = parse(Int, get(ENV, "CUTEST_N_SPLITS", "1"))

@assert 1 <= split <= n_splits

# Round-robin assignment, so that the large problems are spread across the splits.
problem_names = problem_names[split:n_splits:end]

@info "Running CUTEst split $split/$n_splits ($(length(problem_names)) problems)"

problem_list = (CUTEstModel(name) for name in problem_names)

solvers = Dict(
  :l2penalty_exact =>
    nlp -> begin
      # Solve the problem
      stats = L2Penalty(
        nlp,
        print_level = 0,
        atol = BENCHMARK_TOL,
        rtol = 0.0,
        max_time = BENCHMARK_MAX_TIME,
        max_iter = typemax(Int),
        linear_solver = :mumps,
      )

      set_solver_specific!(stats, :certified_infeasible, false)
      return stats
    end,
)

stats = bmark_solvers(solvers, problem_list)
@save "benchmark/result/stats_exact_$(split).jld2" stats
