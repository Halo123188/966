# The human trials (data/human_trials.csv): the blocked / clear answer and the click.

const HUMAN_TRIALS_PATH = joinpath(@__DIR__, "..", "..", "data", "human_trials.csv")

struct HumanTrial
    participant::String
    layout_id::String
    answered_clear::Bool
    "Was the blocked / clear answer correct?"
    judged_correctly::Bool
    "Index of the probed object in the scene's object list"
    probed_object::Int64
    "Where the participant clicked"
    click::Point
    "Distance from the click to the probed object's true position (px)"
    click_error::Float64
    "What the probed object meant for the decision (see `probe_category`)"
    category::String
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
function probe_category(scene::Scene, k::Int)
    scene.home_circle[k] == 0 && return "far"
    scene.home_circle[k] != scene.target_circle && return "other circle"
    role = scene.roles[k]
    role == "inside" && return "inside"
    if role == "boundary"
        blocker = any(j -> j != k && scene.roles[j] == "inside" &&
                           scene.home_circle[j] == scene.target_circle,
                      1:length(scene.objects))
        return blocker ? "edge, blocker inside" : "edge, no blocker"
    end
    role == "companion" && return "companion $(scene.companion_distance[k])"
    return role
end

"""
Read the trials CSV (main phase only). A participant is kept only with at least
`min_trials` main trials (the full set is 33) and at least `min_correct` correct
blocked / clear answers (a participant who guesses reaches 22 of 33 about 4% of the time).
"""
function load_trials(path::AbstractString, scenes::Vector{Scene};
                     min_trials::Int = 33, min_correct::Int = 22)
    scene_by_id = Dict(s.layout_id => s for s in scenes)
    lines = readlines(path)
    header = split(lines[1], ',')
    column(name) = findfirst(==(name), header)
    trials = HumanTrial[]
    for line in lines[2:end]
        fields = split(line, ',')
        length(fields) == length(header) || continue
        fields[column("phase")] == "main" || continue
        haskey(scene_by_id, fields[column("layout_id")]) || continue
        scene = scene_by_id[fields[column("layout_id")]]
        probe_position = Point(parse(Float64, fields[column("probe_x")]),
                               parse(Float64, fields[column("probe_y")]))
        k = argmin([norm(o - probe_position) for o in scene.objects])
        click = Point(parse(Float64, fields[column("click_x")]), parse(Float64, fields[column("click_y")]))
        click_error = parse(Float64, fields[column("error_px")])
        # the click must reproduce the recorded error
        abs(norm(click - scene.objects[k]) - click_error) < 1.0 ||
            error("click does not match error_px for ", fields[column("participant")], " ", scene.layout_id)
        answered_clear = fields[column("resp_clear")] == "1"
        push!(trials, HumanTrial(String(fields[column("participant")]), scene.layout_id,
                                 answered_clear, answered_clear == scene.truly_clear,
                                 k, click, click_error, probe_category(scene, k)))
    end
    n_trials = Dict{String, Int}(); n_correct = Dict{String, Int}()
    for t in trials
        n_trials[t.participant] = get(n_trials, t.participant, 0) + 1
        n_correct[t.participant] = get(n_correct, t.participant, 0) + t.judged_correctly
    end
    return [t for t in trials
            if n_trials[t.participant] >= min_trials && n_correct[t.participant] >= min_correct]
end

"The kept trials and the scenes they use."
struct Data
    scenes::Vector{Scene}
    trials::Vector{HumanTrial}
    "index into `scenes` for every trial"
    scene_of_trial::Vector{Int}
end

function load_data(path::AbstractString = HUMAN_TRIALS_PATH; scenes_path::AbstractString = SCENES_PATH)
    all_scenes = load_scenes(scenes_path)
    trials = load_trials(path, all_scenes)
    used = Set(t.layout_id for t in trials)
    scenes = [s for s in all_scenes if s.layout_id in used]
    index_of = Dict(s.layout_id => i for (i, s) in enumerate(scenes))
    return Data(scenes, trials, [index_of[t.layout_id] for t in trials])
end
