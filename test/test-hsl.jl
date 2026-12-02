# Tests for the MA57 linear solver provided by PeneloptHSLExt.
#
# On the licensed runner, the workflow sets PENELOPT_TEST_HSL=true so that a
# non-functional HSL_jll.jl makes the test suite fail instead of silently
# skipping every MA57 test.

const REQUIRE_HSL = lowercase(get(ENV, "PENELOPT_TEST_HSL", "false")) == "true"

@test LIBHSL_isfunctional() || !REQUIRE_HSL
@test Penelopt.hsl_functional() == LIBHSL_isfunctional()

if !LIBHSL_isfunctional()
  @info "HSL_jll.jl is not functional: only testing the fallback to MUMPS."

  @testset "Fallback to MUMPS" begin
    nlp = CUTEstModel("BT1")
    @test_warn "Penelopt.jl: HSL extension is not functional." begin
      L2Penalty(nlp, linear_solver = :ma57)
    end
    finalize(nlp)
  end
else

  @testset "CUTEst (MA57)" begin
    for T in (Float32, Float64)
      @testset "CUTEst-MA57-$(T)" begin
        test_cutest(linear_solver = :ma57, T = T)
      end
    end
  end
end
