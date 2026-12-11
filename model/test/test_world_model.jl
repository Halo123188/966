# Run:  julia --project=model model/test/test_world_model.jl
using Test
include(joinpath(@__DIR__, "..", "src", "world_model.jl"))
include(joinpath(@__DIR__, "..", "src", "scenes.jl"))

scenes = load_scenes()
params = WMParams(obs_noise = 20.0)

@testset "scenes" begin
    @test length(scenes) == 125
    @test all(s -> length(s.objects) == 8 && length(s.regions) == 3, scenes)
end

@testset "decision rule matches the experiment's ground truth" begin
    # With perfect knowledge of the positions the model must give the experiment's answer.
    @test all(s -> is_clear(s.objects, target_center(s), params) == s.truth_clear, scenes)
    # p_clear is a share of particles
    s = scenes[1]
    @test p_clear([s.objects, s.objects], target_center(s), params) == (s.truth_clear ? 1.0 : 0.0)
end

@testset "world model density" begin
    s = scenes[1]
    xs = sample_observation(s.objects, params)
    constraints = merge(state_choicemap(s.objects), obs_choicemap(xs))
    trace, w = Gen.generate(world_model, (params,), constraints)
    # everything is constrained, so the score is log Pr(S) + log Pr(X | S)
    log_prior = -params.n * log(params.width * params.height)
    sig = params.obs_noise
    log_lik = sum(-log(2pi * sig^2) - sum(abs2, x - o) / (2 * sig^2) for (x, o) in zip(xs, s.objects))
    @test get_score(trace) ≈ log_prior + log_lik
    @test w ≈ log_prior + log_lik
    @test get_retval(trace) == s.objects
    # unconstrained simulation stays on the canvas
    tr = Gen.simulate(world_model, (params,))
    @test all(o -> 0 <= o[1] <= params.width && 0 <= o[2] <= params.height, get_retval(tr))
end
println("piece 1 OK")
