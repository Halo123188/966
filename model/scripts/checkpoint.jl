# TA checkpoint: judgment accuracy against computational cost for the three allocation rules.
# Run:  julia --project=model model/scripts/checkpoint.jl [nsim]
include(joinpath(@__DIR__, "..", "src", "model.jl"))
include(joinpath(@__DIR__, "defaults.jl"))
using Random
Random.seed!(1)

nsim = length(ARGS) >= 1 ? parse(Int, ARGS[1]) : 20
scenes = [s for s in load_scenes() if s.phase == "main"]

println("judgment accuracy vs. cost   (", length(scenes), " scenes, ", nsim, " simulations each)")
println(rpad("rule", 16), lpad("load", 6), lpad("moves/particle", 16), lpad("accuracy", 10),
        lpad("edge cases", 12))
for load in (0, 8, 16, 32, 64)
    bp = BudgetParams(cycles = DEFAULT_BUDGET.cycles, load = load, base_steps = DEFAULT_BUDGET.base_steps)
    for rule in DEFAULT_RULES
        preds = predict_scenes(rule, scenes, DEFAULT_WM, DEFAULT_INFERENCE, bp, DEFAULT_RESPONSE; nsim = nsim)
        cost = sum(sum(preds[s.layout_id].mean_moves) for s in scenes) / length(scenes)
        acc = sum(preds[s.layout_id].p_correct for s in scenes) / length(scenes)
        hard = [s for s in scenes if s.target_type in ("just-blocked", "near-miss")]
        acc_hard = sum(preds[s.layout_id].p_correct for s in hard) / length(hard)
        println(rpad(rule_name(rule), 16), lpad(load, 6), lpad(round(cost, digits = 1), 16),
                lpad(round(acc, digits = 3), 10), lpad(round(acc_hard, digits = 3), 12))
    end
end
