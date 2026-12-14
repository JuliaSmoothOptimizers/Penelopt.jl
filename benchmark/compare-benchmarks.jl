using DataFrames
using JLD2
using Measures
using Printf
using SolverBenchmark
using Plots

include(joinpath(@__DIR__, "utils", "compare-utils.jl"))

current_dir = joinpath("artifacts", "current")
reference_dir = joinpath("artifacts", "reference")

# Step 1: Load benchmark stats
stats = Dict{Symbol,DataFrame}()

@info "Loading current benchmark results"
load_stats(current_dir, stats, "_current")

@info "Loading reference benchmark results"
load_stats(reference_dir, stats, "_reference")

mkpath("benchmark/result")

# Only the exact-Hessian benchmark runs for now (the LBFGS job is disabled
# and there is no Ipopt comparison, see .github/workflows/RunBenchmark.yml).
p = plot(
  pairwise_plot(
    stats,
    [:l2penalty_exact_reference, :l2penalty_exact_current],
    compare_n_fact = true,
  ),
  layout = (1, 1),
  size = (1920, 540),
)

savefig(p, "benchmark/result/benchmark_comparison.svg")
