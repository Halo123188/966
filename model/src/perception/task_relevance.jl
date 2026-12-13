# Task relevance (used by the task-directed allocation rule).
#
# Paper (Belledonne et al., Eq. 1): Delta_k = delta_k^pi * delta_k^S
#   delta_k^S  perceptual impact: min(MH acceptance ratio, 1)
#   delta_k^pi decision impact:   L1 distance between the decision variable before and after the move
# Notebook name -> name here:
#   TaskRelevance -> TaskRelevance, update_impacts! -> record_impact!,
#   update_task_relevance! -> finish_cycle!, deltas -> log_relevance.
# Everything is kept in log space, as in the notebook.
#
# Task-specific part: the decision variable of one particle is "is the target circle clear?"
# (0 or 1). So the decision impact of a proposed move is 1 if it would flip that particle's
# verdict and 0 otherwise, and Delta_k estimates how often a look at object k would change
# the answer, weighted by how likely the new position is to be adopted.
#
# With the shrink update rules (particles.jl) no move is rejected, so delta^S is always 1 and
# Delta_k is the decision impact alone.
#
# Note: the notebook writes dS = max(alpha, 0.) with alpha a log ratio. The paper defines
# delta^S = min(c, 1), which is min(alpha, 0.) in log space; that is what is used here.

mutable struct TaskRelevance
    "log Delta_k for each object, from the last finished cycle (-Inf = no impact seen)"
    log_relevance::Vector{Float64}
    "running log of the summed impacts of each object in the current cycle"
    log_impact_sum::Vector{Float64}
    "number of moves on each object that went into log_impact_sum"
    n_moves_recorded::Vector{Int64}
end

TaskRelevance(n_objects::Int) =
    TaskRelevance(fill(-Inf, n_objects), fill(-Inf, n_objects), zeros(Int64, n_objects))

"log delta^pi for one particle: 0.0 (= log 1) if the verdict flips, -Inf (= log 0) if not."
decision_impact(was_clear::Bool, now_clear::Bool) = was_clear == now_clear ? -Inf : 0.0

"log delta^S: log of min(acceptance ratio, 1)."
perceptual_impact(log_accept_ratio::Float64) = min(log_accept_ratio, 0.0)

"log(exp(a) + exp(b)), safe when either is -Inf."
function logaddexp(a::Float64, b::Float64)
    largest = max(a, b)
    largest == -Inf ? -Inf : largest + log(exp(a - largest) + exp(b - largest))
end

"Add the impact of one proposed move on object k."
function record_impact!(relevance::TaskRelevance, log_decision_impact::Float64,
                        log_perceptual_impact::Float64, k::Int)
    relevance.log_impact_sum[k] = logaddexp(relevance.log_impact_sum[k],
                                            log_decision_impact + log_perceptual_impact)
    relevance.n_moves_recorded[k] += 1
    return nothing
end

"Close a cycle: Delta_k = average impact over all moves made on object k (all particles)."
function finish_cycle!(relevance::TaskRelevance)
    for k = 1:length(relevance.log_relevance)
        n = relevance.n_moves_recorded[k]
        relevance.log_relevance[k] = n == 0 ? -Inf : relevance.log_impact_sum[k] - log(n)
    end
    fill!(relevance.log_impact_sum, -Inf)
    fill!(relevance.n_moves_recorded, 0)
    return nothing
end

"""
Spend `n_moves` moves on object `k` of `particle` (changed in place), and record the two
impacts of every proposed move. `circle_center` is the centre of the target circle.
"""
function refine_object_and_record!(relevance::TaskRelevance, update::UpdateRule,
                                   particle::Particle, k::Int, n_moves::Int,
                                   readings::AbstractVector{Point}, circle_center::Point,
                                   scene_params::SceneParams)
    positions = particle.positions
    # Only object k moves, so the other objects' part of the verdict is computed once.
    others_clear = all(j -> j == k || edge_gap(positions[j], circle_center, scene_params) >= 0.0,
                       eachindex(positions))
    clear_with_k_at(position) = others_clear && edge_gap(position, circle_center, scene_params) >= 0.0
    clear = clear_with_k_at(positions[k])
    for _ = 1:n_moves
        new_position, log_accept_ratio = propose_move(update, particle, k, readings, scene_params)
        particle.moves_made[k] += 1
        new_clear = clear_with_k_at(new_position)
        record_impact!(relevance, decision_impact(clear, new_clear),
                       perceptual_impact(log_accept_ratio), k)
        # Metropolis-Hastings acceptance rule (shrink moves have ratio 1: always accepted)
        if log(rand()) < log_accept_ratio
            positions[k] = new_position
            clear = new_clear
        end
    end
    return nothing
end
