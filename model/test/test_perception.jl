# Run:  julia --project=model model/test/test_perception.jl
using Test
using Random
include(joinpath(@__DIR__, "..", "src", "world_model.jl"))
include(joinpath(@__DIR__, "..", "src", "scenes.jl"))
include(joinpath(@__DIR__, "..", "src", "perception.jl"))

Random.seed!(1)
params = WMParams(obs_noise = 20.0)
scene = first(load_scenes())
xs = sample_observation(scene.objects, params)

loglik(state) = sum(-log(2pi * params.obs_noise^2) - sum(abs2, x - s) / (2 * params.obs_noise^2)
                    for (x, s) in zip(xs, state))

@testset "one move touches one object and reports the MH ratio" begin
    ip = InferenceParams(nparticles = 1)
    trace = init_belief(xs, params, ip)[1]
    old = get_retval(trace)
    checked = 0
    for _ = 1:50
        new_trace, log_alpha = object_move(trace, 3, ip.step)
        isfinite(log_alpha) || continue
        new = get_retval(new_trace)
        @test all(new[j] == old[j] for j in 1:params.n if j != 3)
        @test new[3] != old[3]
        # symmetric proposal and flat prior: the ratio is the likelihood ratio
        @test log_alpha ≈ loglik(new) - loglik(old) atol = 1e-8
        checked += 1
    end
    @test checked > 0
end

@testset "moves off the canvas are rejected" begin
    ip = InferenceParams(nparticles = 1)
    corner = [S2V(0.5, 0.5) for _ in 1:params.n]
    trace, _ = Gen.generate(world_model, (params,), merge(obs_choicemap(xs), state_choicemap(corner)))
    rejected = count(_ -> object_move(trace, 1, 50.0)[2] == -Inf, 1:200)
    @test rejected > 100
end

@testset "more moves -> tighter and more accurate belief" begin
    ip = InferenceParams(nparticles = 200, init_noise = 80.0, step = 15.0)
    before = init_belief(xs, params, ip)
    after = fixed_perception_model(xs, params, ip; rejuv = 200)
    for k = 1:params.n
        @test belief_spread(before, k) > 45.0                 # still close to init_noise
        @test 12.0 < belief_spread(after, k) < 30.0           # close to obs_noise = 20
        @test sqrt(sum(abs2, belief_mean(after, k) - xs[k])) < 8.0   # centred on the reading
    end
    # a few moves leave the belief in between
    few = fixed_perception_model(xs, params, ip; rejuv = 3)
    @test sum(belief_spread(few, k) for k in 1:params.n) > sum(belief_spread(after, k) for k in 1:params.n)
end
println("piece 2 OK")
