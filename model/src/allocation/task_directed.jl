# Task-directed (Belledonne et al., Eq. 3 / notebook `ration`):
#   weights = softmax(log Delta, temperature), Delta_k from perception/task_relevance.jl.
# Simplification: `extra_moves` is a fixed number per cycle instead of the paper's adaptive
# load curve (Eq. 2).

struct TaskDirected <: AllocationRule
    "Temperature on log Delta; 1.0 makes the weights proportional to Delta"
    temperature::Float64
    """
    What happens in a cycle where no object has shown any impact on the decision yet:
    false  spend no extra moves (as in the paper and the notebook), so the total number of
           moves can be smaller than under the other rules;
    true   share the extra moves evenly, so every rule spends the same total.
    """
    always_spends_extra_moves::Bool
end
TaskDirected(temperature::Float64) = TaskDirected(temperature, false)

function split_extra_moves(rule::TaskDirected, relevance::TaskRelevance, particles,
                           circle_center::Point, scene_params::SceneParams, budget::MoveBudget)
    n_objects = length(relevance.log_relevance)
    if all(isinf, relevance.log_relevance)      # no object has shown any impact yet
        extra = rule.always_spends_extra_moves ? budget.extra_moves : 0
        return (extra, fill(1.0 / n_objects, n_objects))
    end
    return (budget.extra_moves, softmax(relevance.log_relevance, rule.temperature))
end

fitted_parameters(rule::TaskDirected) = "temperature=$(rule.temperature)"
