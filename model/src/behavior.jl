# Piece 5: from the final belief to the two responses of a trial.
#
#   Judgment      P(clear) = share of particles in which the target circle is clear;
#                 the model answers "clear" with that probability.
#   Localization  the reported position of an object is its position in one particle drawn
#                 at random, plus motor noise; a click more than `miss_radius` px from the
#                 true position is a miss (the experiment's 50 px criterion).
# The paper links allocated computation to localization error only qualitatively (Study 3c).
# The read-out rule here (one random particle + motor noise) is this project's own choice.

struct ResponseParams
    "Standard deviation of click noise in px"
    motor_noise::Float64
    "A click farther than this from the true position is a miss (px)"
    miss_radius::Float64
end

ResponseParams(; motor_noise::Float64 = 10.0, miss_radius::Float64 = 50.0) =
    ResponseParams(motor_noise, miss_radius)

struct TrialSim
    p_clear::Float64
    resp_clear::Bool
    "Click error for every object, had it been the probe (px)"
    errors::Vector{Float64}
    "Moves spent on every object, per particle"
    moves::Vector{Int64}
end

"Simulate one trial of `scene` from scratch (new noisy readings, new inference run)."
function simulate_trial(rule::AllocationRule, scene::Scene, params::WMParams,
                        ip::InferenceParams, bp::BudgetParams, rp::ResponseParams)
    center = target_center(scene)
    xs = sample_observation(scene.objects, params)
    traces, moves, _ = perceive(rule, xs, center, params, ip, bp)
    pc = p_clear(particle_states(traces), center, params)
    errors = Vector{Float64}(undef, params.n)
    for k = 1:params.n
        pos = get_retval(traces[rand(1:length(traces))])[k]
        click = pos + rp.motor_noise * S2V(randn(), randn())
        errors[k] = norm(click - scene.objects[k])
    end
    return TrialSim(pc, rand() < pc, errors, moves)
end

struct ScenePrediction
    layout_id::String
    "Probability that the model answers clear"
    p_resp_clear::Float64
    "Probability that the model's answer is correct"
    p_correct::Float64
    "Per object: probability of a miss if that object is probed"
    p_miss::Vector{Float64}
    "Per object: median click error (px)"
    median_error::Vector{Float64}
    "Per object: mean moves per particle"
    mean_moves::Vector{Float64}
end

function median_of(v::Vector{Float64})
    s = sort(v); m = length(s)
    isodd(m) ? s[(m + 1) ÷ 2] : (s[m ÷ 2] + s[m ÷ 2 + 1]) / 2
end

"Average `nsim` simulated trials of one scene."
function predict_scene(rule::AllocationRule, scene::Scene, params::WMParams, ip::InferenceParams,
                       bp::BudgetParams, rp::ResponseParams; nsim::Int = 30)
    sims = [simulate_trial(rule, scene, params, ip, bp, rp) for _ = 1:nsim]
    n = params.n
    p_resp_clear = count(s -> s.resp_clear, sims) / nsim
    p_correct = scene.truth_clear ? p_resp_clear : 1.0 - p_resp_clear
    p_miss = [count(s -> s.errors[k] > rp.miss_radius, sims) / nsim for k = 1:n]
    med = [median_of([s.errors[k] for s in sims]) for k = 1:n]
    mv = [sum(s.moves[k] for s in sims) / nsim for k = 1:n]
    return ScenePrediction(scene.layout_id, p_resp_clear, p_correct, p_miss, med, mv)
end

"Predictions for many scenes, keyed by layout id."
function predict_scenes(rule::AllocationRule, scenes::Vector{Scene}, params::WMParams,
                        ip::InferenceParams, bp::BudgetParams, rp::ResponseParams; nsim::Int = 30)
    Dict(s.layout_id => predict_scene(rule, s, params, ip, bp, rp; nsim = nsim) for s in scenes)
end
