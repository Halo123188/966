# Compare the three rules with the human trials at the default parameters.
# Run:  julia --project=model model/scripts/compare_human.jl path/to/trials.csv [nsim]
include(joinpath(@__DIR__, "..", "src", "model.jl"))
include(joinpath(@__DIR__, "defaults.jl"))
using Random
Random.seed!(1)

length(ARGS) >= 1 || error("usage: compare_human.jl path/to/trials.csv [nsim]")
nsim = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : 30
all_scenes = load_scenes()
trials = load_trials(ARGS[1], all_scenes)
used = Set(t.layout_id for t in trials)
scenes = [s for s in all_scenes if s.layout_id in used]
println(length(trials), " trials from ", length(Set(t.participant for t in trials)),
        " participants on ", length(scenes), " scenes; ", nsim, " simulations per scene")

for rule in DEFAULT_RULES
    t0 = time()
    preds = predict_scenes(rule, scenes, DEFAULT_WM, DEFAULT_INFERENCE, DEFAULT_BUDGET, DEFAULT_RESPONSE; nsim = nsim)
    ll = log_likelihood(trials, preds)
    println("\n=== ", rule_name(rule), "   log-likelihood ", round(ll.total, digits = 1),
            "  (miss ", round(ll.miss, digits = 1), ", judgment ", round(ll.judgment, digits = 1),
            ")   ", round(time() - t0, digits = 1), " s")
    print_cell_table(cell_table(trials, preds))
    for r in judgment_table(trials, scenes, preds)
        println("  ", rpad(r.target_type, 16), "accuracy  human ", round(r.human_acc, digits = 2),
                "  model ", round(r.model_acc, digits = 2))
    end
end
