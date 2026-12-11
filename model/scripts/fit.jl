# Grid search: for each rule, find the parameters that give the human data the highest
# log-likelihood. Slow; start with a small nsim.
# Run:  julia --project=model model/scripts/fit.jl path/to/trials.csv [nsim]
include(joinpath(@__DIR__, "..", "src", "model.jl"))
include(joinpath(@__DIR__, "defaults.jl"))
using Random
Random.seed!(1)

length(ARGS) >= 1 || error("usage: fit.jl path/to/trials.csv [nsim]")
nsim = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : 15
all_scenes = load_scenes()
trials = load_trials(ARGS[1], all_scenes)
used = Set(t.layout_id for t in trials)
scenes = [s for s in all_scenes if s.layout_id in used]

# the grid; shared parameters first, then the rule-specific temperature
obs_noises = (4.0, 6.0, 8.0)
init_noises = (100.0, 150.0, 220.0)
loads = (16, 32, 64)
rule_grid = Dict("task-directed" => [TaskDirected(t) for t in (0.5, 1.0, 2.0)],
                 "proximity" => [Proximity(t) for t in (25.0, 60.0, 120.0)],
                 "uniform" => [Uniform()])

for name in ("task-directed", "proximity", "uniform")
    best = (ll = -Inf, desc = "")
    for rule in rule_grid[name], obs in obs_noises, init in init_noises, load in loads
        wm = WMParams(obs_noise = obs)
        ip = InferenceParams(nparticles = DEFAULT_INFERENCE.nparticles, init_noise = init,
                             step = DEFAULT_INFERENCE.step)
        bp = BudgetParams(cycles = DEFAULT_BUDGET.cycles, load = load, base_steps = DEFAULT_BUDGET.base_steps)
        preds = predict_scenes(rule, scenes, wm, ip, bp, DEFAULT_RESPONSE; nsim = nsim)
        ll = log_likelihood(trials, preds).total
        desc = "obs_noise=$obs init_noise=$init load=$load rule=$rule"
        println(rpad(name, 15), round(ll, digits = 1), "   ", desc)
        if ll > best.ll
            best = (ll = ll, desc = desc)
        end
    end
    println(">>> best ", name, ": ", round(best.ll, digits = 1), "   ", best.desc, "\n")
end
