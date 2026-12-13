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

function Folds(data::HumanData; n_folds::Int = 5, seed::Int = 1)
    fold_of_scene = assign_scene_folds([scene.layout_id for scene in data.scenes]; n_folds = n_folds, seed = seed)
    return Folds([fold_of_scene[trial.layout_id] for trial in data.trials], n_folds)
end

"Trials in fold `fold` (scored there)."
test_trials(folds::Folds, fold::Int) = findall(==(fold), folds.fold_of_trial)
"Trials in all other folds (used to fit when `fold` is held out)."
training_trials(folds::Folds, fold::Int) = findall(!=(fold), folds.fold_of_trial)

"Sum of `scores_a - scores_b` over trials, with a standard error computed over scenes."
function paired_difference(scores_a::Vector{Float64}, scores_b::Vector{Float64}, data::HumanData)
    difference_per_scene = zeros(length(data.scenes))
    for t in eachindex(scores_a)
        difference_per_scene[data.scene_of_trial[t]] += scores_a[t] - scores_b[t]
    end
    return (sum(difference_per_scene), std(difference_per_scene) * sqrt(length(difference_per_scene)))
end
