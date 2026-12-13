# Cross-validation over scenes. The scenes are split into folds; for every fold, the model's
# settings are chosen on the trials of all other folds and scored on the fold's own trials.
# Several random splits (fold seeds) are averaged.

"Assign every scene to one of `n_folds` folds at random (the same split for a given seed)."
function assign_scene_folds(layout_ids::Vector{String}; n_folds::Int = 5, seed::Int = 1)
    shuffled = shuffle(Xoshiro(seed), sort(layout_ids))
    return Dict(id => mod1(i, n_folds) for (i, id) in enumerate(shuffled))
end

"One split of the trials into folds, by scene."
struct Folds
    fold_of_trial::Vector{Int}
    n_folds::Int
end

function Folds(data::Data; n_folds::Int = 5, seed::Int = 1)
    fold_of_scene = assign_scene_folds([s.layout_id for s in data.scenes]; n_folds = n_folds, seed = seed)
    return Folds([fold_of_scene[t.layout_id] for t in data.trials], n_folds)
end

test_trials(folds::Folds, f::Int) = findall(==(f), folds.fold_of_trial)
training_trials(folds::Folds, f::Int) = findall(!=(f), folds.fold_of_trial)

"Difference of two models' per-trial scores, summed, with a standard error computed over scenes."
function paired_difference(a::Vector{Float64}, b::Vector{Float64}, data::Data)
    per_scene = zeros(length(data.scenes))
    for t in eachindex(a); per_scene[data.scene_of_trial[t]] += a[t] - b[t]; end
    return (sum(per_scene), std(per_scene) * sqrt(length(per_scene)))
end
