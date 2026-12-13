# Threat: an object gets more moves the more particles have it overlapping the target circle.
#   weight_k proportional to (share of particles in which k overlaps the circle + floor)^(1 / temperature)

struct Threat <: AllocationRule
    temperature::Float64
    "Added to every share, so that objects no particle puts in the circle still get some moves"
    floor::Float64
end

blocks(position::Point, circle_center::Point, scene_params::SceneParams) =
    edge_gap(position, circle_center, scene_params) < 0.0

"Share of particles in which object k overlaps the target circle."
blocking_share(particles, k::Int, circle_center::Point, scene_params::SceneParams) =
    count(particle -> blocks(particle.positions[k], circle_center, scene_params), particles) / length(particles)

function split_extra_moves(rule::Threat, relevance::TaskRelevance, particles,
                           circle_center::Point, scene_params::SceneParams, budget::MoveBudget)
    n_objects = length(relevance.log_relevance)
    weights = [(blocking_share(particles, k, circle_center, scene_params) + rule.floor)^(1 / rule.temperature)
               for k = 1:n_objects]
    return (budget.extra_moves, normalise(weights))
end

fitted_parameters(rule::Threat) = "temperature=$(rule.temperature) floor=$(rule.floor)"
