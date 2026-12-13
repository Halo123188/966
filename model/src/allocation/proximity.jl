# Proximity: objects that the current belief puts near the target circle get more moves.
#   ProximityToCenter  weights = softmax(-distance to the target circle's centre, temperature)
#   ProximityToEdge    weights = softmax(-distance to the target circle's edge, temperature)

struct ProximityToCenter <: AllocationRule
    "Temperature in px: smaller = more concentrated on the objects nearest the centre"
    temperature::Float64
end

struct ProximityToEdge <: AllocationRule
    "Temperature in px: smaller = more concentrated on the objects nearest the edge"
    temperature::Float64
end

function split_extra_moves(rule::ProximityToCenter, relevance::TaskRelevance, particles,
                           circle_center::Point, scene_params::SceneParams, budget::MoveBudget)
    n_objects = length(relevance.log_relevance)
    distance_to_center = [norm(mean_position(particles, k) - circle_center) for k = 1:n_objects]
    return (budget.extra_moves, softmax(-distance_to_center, rule.temperature))
end

function split_extra_moves(rule::ProximityToEdge, relevance::TaskRelevance, particles,
                           circle_center::Point, scene_params::SceneParams, budget::MoveBudget)
    n_objects = length(relevance.log_relevance)
    # distance between the object's edge and the circle's edge, the same inside and outside
    distance_to_edge = [abs(edge_gap(mean_position(particles, k), circle_center, scene_params))
                        for k = 1:n_objects]
    return (budget.extra_moves, softmax(-distance_to_edge, rule.temperature))
end

fitted_parameters(rule::Union{ProximityToCenter, ProximityToEdge}) = "temperature=$(rule.temperature)"
