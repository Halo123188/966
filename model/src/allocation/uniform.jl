# Uniform: every object gets the same share of the extra moves (fixed-resource baseline).

struct Uniform <: AllocationRule end

function split_extra_moves(::Uniform, relevance::TaskRelevance, particles,
                           circle_center::Point, scene_params::SceneParams, budget::MoveBudget)
    n = length(relevance.log_relevance)
    return (budget.extra_moves, fill(1.0 / n, n))
end

fitted_parameters(::Uniform) = ""
