# Piece 4: three ways to ration the moves, sharing one mechanism.
#
# Notebook counterparts: AdaptiveComputation, ration, adaptive_computation!, ac_model.
# The notebook loops over video frames; a static scene has none, so the loop is over
# processing cycles on the same observation. In each cycle every object gets `base_steps`
# moves, and `load` further moves are divided according to the rule's importance weights:
#   TaskDirected  importance = softmax(log Delta, tau)        (paper Eq. 3 / notebook `ration`)
#   Proximity     importance = softmax(-distance to target circle centre, tau)   (comparison model)
#   Uniform       importance = 1/n                              (fixed-resource baseline)
# Simplification agreed earlier: `load` is a fixed number per cycle instead of the paper's
# adaptive load curve (Eq. 2). As in the notebook, the task-directed rule spends no extra
# load while no object has shown any impact on the decision.

abstract type AllocationRule end

struct TaskDirected <: AllocationRule
    "Importance temperature (on log Delta); 1.0 makes importance proportional to Delta"
    tau::Float64
end
struct Proximity <: AllocationRule
    "Temperature in px: smaller = more concentrated on the nearest objects"
    tau::Float64
end
struct Uniform <: AllocationRule end

rule_name(::TaskDirected) = "task-directed"
rule_name(::Proximity) = "proximity"
rule_name(::Uniform) = "uniform"

struct BudgetParams
    "Number of processing cycles"
    cycles::Int64
    "Extra moves per cycle (per particle) to divide among objects"
    load::Int64
    "Moves every object receives in every cycle (per particle)"
    base_steps::Int64
end

BudgetParams(; cycles::Int = 4, load::Int = 16, base_steps::Int = 1) =
    BudgetParams(cycles, load, base_steps)

"Temperature softmax, as in the notebook; entries of -Inf get weight 0."
function softmax(x::Vector{Float64}, t::Float64 = 1.0)
    maxx = maximum(x)
    maxx == -Inf && return fill(1.0 / length(x), length(x))
    out = exp.((x .- maxx) ./ t)
    return out ./ sum(out)
end

"Returns (load, importance) for the coming cycle."
function ration(rule::TaskDirected, tr::TaskRelevance, traces, center::S2V, bp::BudgetParams)
    n = length(tr.deltas)
    all(isinf, tr.deltas) && return (0, fill(1.0 / n, n))
    return (bp.load, softmax(tr.deltas, rule.tau))
end

function ration(rule::Proximity, tr::TaskRelevance, traces, center::S2V, bp::BudgetParams)
    n = length(tr.deltas)
    dists = [norm(belief_mean(traces, k) - center) for k = 1:n]
    return (bp.load, softmax(-dists, rule.tau))
end

function ration(::Uniform, tr::TaskRelevance, traces, center::S2V, bp::BudgetParams)
    n = length(tr.deltas)
    return (bp.load, fill(1.0 / n, n))
end

"""
Perceive one scene from its noisy readings `xs` under an allocation rule.
Returns
    traces       the final particles
    moves        moves spent on each object, per particle, summed over cycles
    importances  the importance weights used in each cycle
"""
function perceive(rule::AllocationRule, xs::AbstractVector{S2V}, center::S2V,
                  params::WMParams, ip::InferenceParams, bp::BudgetParams)
    n = params.n
    traces = init_belief(xs, params, ip)
    tr = TaskRelevance(n)
    moves = zeros(Int64, n)
    importances = Vector{Vector{Float64}}(undef, bp.cycles)
    for c = 1:bp.cycles
        load, importance = ration(rule, tr, traces, center, bp)
        cks = [round(Int, importance[k] * load) + bp.base_steps for k = 1:n]
        for p = 1:length(traces)
            trace = traces[p]
            for k = 1:n
                trace = refine_object_tracked!(tr, trace, k, cks[k], ip.step, center)
            end
            traces[p] = trace
        end
        moves .+= cks
        importances[c] = importance
        update_task_relevance!(tr)
    end
    return (traces, moves, importances)
end
