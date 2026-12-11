# Run:  julia --project=model model/test/test_allocation.jl
using Test
using Random
include(joinpath(@__DIR__, "..", "src", "model.jl"))

Random.seed!(2)
params = WMParams(obs_noise = 6.0)
ip = InferenceParams(nparticles = 10, init_noise = 100.0, step = 15.0)
bp = BudgetParams(cycles = 4, load = 32, base_steps = 1)
rp = ResponseParams()
scenes = load_scenes()
byid = Dict(s.layout_id => s for s in scenes)

@testset "relevance bookkeeping" begin
    tr = TaskRelevance(2)
    update_impacts!(tr, 0.0, log(0.5), 1)      # flips the verdict, accepted half the time
    update_impacts!(tr, -Inf, 0.0, 1)          # no flip
    update_impacts!(tr, -Inf, 0.0, 2)
    update_task_relevance!(tr)
    @test tr.deltas[1] ≈ log(0.25)             # mean of (0.5, 0)
    @test tr.deltas[2] == -Inf
    @test tr.steps == [0, 0]
    @test decision_impact(true, false) == 0.0 && decision_impact(true, true) == -Inf
    @test perceptual_impact(2.0) == 0.0 && perceptual_impact(-1.0) == -1.0
end

@testset "softmax and ration" begin
    @test softmax([0.0, 0.0]) ≈ [0.5, 0.5]
    @test softmax([-Inf, 0.0]) ≈ [0.0, 1.0]
    @test softmax([-Inf, -Inf]) ≈ [0.5, 0.5]
    tr = TaskRelevance(8)
    @test ration(TaskDirected(1.0), tr, nothing, S2V(0, 0), bp)[1] == 0     # nothing relevant yet
    tr.deltas[3] = log(0.2)
    load, imp = ration(TaskDirected(1.0), tr, nothing, S2V(0, 0), bp)
    @test load == bp.load && imp[3] ≈ 1.0
    @test ration(Uniform(), tr, nothing, S2V(0, 0), bp)[2] ≈ fill(1 / 8, 8)
end

@testset "perceive: moves are counted and rules differ" begin
    s = first(x for x in scenes if x.target_type == "just-blocked" && x.phase == "main")
    xs = sample_observation(s.objects, params)
    c = target_center(s)
    _, mu, _ = perceive(Uniform(), xs, c, params, ip, bp)
    @test all(==(bp.cycles * (bp.base_steps + bp.load ÷ 8)), mu)
    _, mp, _ = perceive(Proximity(50.0), xs, c, params, ip, bp)
    near = argmin([norm(o - c) for o in s.objects]); far = argmax([norm(o - c) for o in s.objects])
    @test mp[near] > mp[far]
    _, mt, imps = perceive(TaskDirected(1.0), xs, c, params, ip, bp)
    @test all(>=(bp.cycles * bp.base_steps), mt)
    @test all(i -> isapprox(sum(i), 1.0; atol = 1e-8), imps)
end

@testset "task-directed: edge object gets more moves without a blocker than with one" begin
    function edge_moves(target_type)
        tot = 0.0; cnt = 0
        for s in scenes
            (s.phase == "main" && s.target_type == target_type) || continue
            ks = [k for k in 1:8 if s.roles[k] == "boundary" && s.circles[k] == s.target]
            isempty(ks) && continue
            pred = predict_scene(TaskDirected(1.0), s, params, ip, bp, rp; nsim = 4)
            tot += sum(pred.mean_moves[k] for k in ks) / length(ks); cnt += 1
            cnt >= 8 && break
        end
        tot / cnt
    end
    @test edge_moves("just-blocked") > edge_moves("inside-blocker")
end

@testset "predictions are probabilities" begin
    s = scenes[1]
    pred = predict_scene(Uniform(), s, params, ip, bp, rp; nsim = 5)
    @test 0.0 <= pred.p_resp_clear <= 1.0
    @test all(p -> 0.0 <= p <= 1.0, pred.p_miss)
    @test length(pred.median_error) == 8
    @test probe_cell(s, 1) in CELL_ORDER
end
println("pieces 3-5 OK")
