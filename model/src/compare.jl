# Piece 6: compare model predictions with the human trials.

struct HumanTrial
    participant::String
    layout_id::String
    resp_clear::Bool
    miss::Bool
    error_px::Float64
    "Index of the probed object in the scene's object list"
    probe::Int64
    "Analysis cell of the probed object (see `probe_cell`)"
    cell::String
end

"""
What the probed object meant for the decision:
    inside                 inside the target circle
    edge, no blocker       on the target circle's edge, nothing inside the circle
    edge, blocker inside   on the target circle's edge, while another object is inside it
    companion 15/30/45     belongs to the target circle, 15/30/45 px outside it
    other circle           belongs to one of the two non-target circles
    far                    belongs to no circle
"""
function probe_cell(scene::Scene, k::Int)
    scene.circles[k] == 0 && return "far"
    scene.circles[k] != scene.target && return "other circle"
    role = scene.roles[k]
    role == "inside" && return "inside"
    if role == "boundary"
        blocker = any(j -> j != k && scene.roles[j] == "inside" && scene.circles[j] == scene.target,
                      1:length(scene.objects))
        return blocker ? "edge, blocker inside" : "edge, no blocker"
    end
    role == "companion" && return "companion $(scene.tiers[k])"
    return role
end

const CELL_ORDER = ["inside", "edge, no blocker", "edge, blocker inside", "companion 15",
                    "companion 30", "companion 45", "other circle", "far"]

"""
Read the experiment's trials CSV (main phase only). Participants with fewer than
`min_trials` main trials are dropped.
"""
function load_trials(path::AbstractString, scenes::Vector{Scene}; min_trials::Int = 33)
    byid = Dict(s.layout_id => s for s in scenes)
    lines = readlines(path)
    header = split(lines[1], ',')
    col(name) = findfirst(==(name), header)
    trials = HumanTrial[]
    for line in lines[2:end]
        f = split(line, ',')
        length(f) == length(header) || continue
        f[col("phase")] == "main" || continue
        haskey(byid, f[col("layout_id")]) || continue
        scene = byid[f[col("layout_id")]]
        probe_pos = S2V(parse(Float64, f[col("probe_x")]), parse(Float64, f[col("probe_y")]))
        k = argmin([norm(o - probe_pos) for o in scene.objects])
        push!(trials, HumanTrial(String(f[col("participant")]), scene.layout_id,
                                 f[col("resp_clear")] == "1", f[col("miss")] == "1",
                                 parse(Float64, f[col("error_px")]), k, probe_cell(scene, k)))
    end
    counts = Dict{String, Int}()
    for t in trials
        counts[t.participant] = get(counts, t.participant, 0) + 1
    end
    return [t for t in trials if counts[t.participant] >= min_trials]
end

"""
Log-likelihood of the human responses (miss / no miss, clear / blocked) under a model's
predicted probabilities. Probabilities are kept inside [lapse, 1 - lapse].
"""
function log_likelihood(trials::Vector{HumanTrial}, preds::Dict{String, ScenePrediction};
                        lapse::Float64 = 0.02)
    ll_miss = 0.0; ll_judge = 0.0
    for t in trials
        pr = preds[t.layout_id]
        pm = clamp(pr.p_miss[t.probe], lapse, 1.0 - lapse)
        pc = clamp(pr.p_resp_clear, lapse, 1.0 - lapse)
        ll_miss += log(t.miss ? pm : 1.0 - pm)
        ll_judge += log(t.resp_clear ? pc : 1.0 - pc)
    end
    return (total = ll_miss + ll_judge, miss = ll_miss, judgment = ll_judge)
end

"Rows of (cell, n trials, human miss rate, model miss rate, model mean moves on the probe)."
function cell_table(trials::Vector{HumanTrial}, preds::Dict{String, ScenePrediction})
    rows = []
    for cell in CELL_ORDER
        ts = [t for t in trials if t.cell == cell]
        isempty(ts) && continue
        human = count(t -> t.miss, ts) / length(ts)
        model = sum(preds[t.layout_id].p_miss[t.probe] for t in ts) / length(ts)
        moves = sum(preds[t.layout_id].mean_moves[t.probe] for t in ts) / length(ts)
        push!(rows, (cell = cell, n = length(ts), human_miss = human, model_miss = model, moves = moves))
    end
    return rows
end

function print_cell_table(rows)
    println(rpad("cell", 24), lpad("n", 5), lpad("human", 8), lpad("model", 8), lpad("moves", 8))
    for r in rows
        println(rpad(r.cell, 24), lpad(r.n, 5), lpad(round(r.human_miss, digits = 2), 8),
                lpad(round(r.model_miss, digits = 2), 8), lpad(round(r.moves, digits = 1), 8))
    end
end

"Human and model accuracy on the blocked / clear judgment, by scene type."
function judgment_table(trials::Vector{HumanTrial}, scenes::Vector{Scene},
                        preds::Dict{String, ScenePrediction})
    byid = Dict(s.layout_id => s for s in scenes)
    rows = []
    for tt in ["inside-blocker", "just-blocked", "near-miss", "clear-near"]
        ts = [t for t in trials if byid[t.layout_id].target_type == tt]
        isempty(ts) && continue
        human = count(t -> t.resp_clear == byid[t.layout_id].truth_clear, ts) / length(ts)
        model = sum(preds[t.layout_id].p_correct for t in ts) / length(ts)
        push!(rows, (target_type = tt, n = length(ts), human_acc = human, model_acc = model))
    end
    return rows
end
