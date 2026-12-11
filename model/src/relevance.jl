# Piece 3: task relevance.
#
# Paper (Belledonne et al., Eq. 1): Delta_k = delta_k^pi * delta_k^S
#   delta_k^S  perceptual impact: min(MH acceptance ratio, 1)
#   delta_k^pi decision impact:   L1 distance between the decision variable before and after the move
# Notebook counterparts: TaskRelevance, update_impacts!, update_task_relevance!, and the
# bookkeeping lines inside adaptive_computation!. Everything is kept in log space, as there.
#
# Task-specific part: the decision variable of one particle is "is the target circle clear?"
# (0 or 1). So the decision impact of a proposed move is 1 if it would flip that particle's
# verdict and 0 otherwise, and Delta_k estimates how often a look at object k would change
# the answer, weighted by how likely the new position is to be adopted.
#
# Note: the notebook writes dS = max(alpha, 0.) with alpha a log ratio. The paper defines
# delta^S = min(c, 1), which is min(alpha, 0.) in log space; that is what is used here.

mutable struct TaskRelevance
    "log Delta_k estimated in the previous cycle (-Inf = no impact seen)"
    deltas::Vector{Float64}
    "running log-sum of impacts in the current cycle"
    new_deltas::Vector{Float64}
    "number of moves contributing to new_deltas"
    steps::Vector{Int64}
end

TaskRelevance(n::Int) = TaskRelevance(fill(-Inf, n), fill(-Inf, n), zeros(Int64, n))

"log delta^pi for one particle: 0.0 (= log 1) if the verdict flips, -Inf (= log 0) if not."
decision_impact(old_clear::Bool, new_clear::Bool) = old_clear == new_clear ? -Inf : 0.0

"log delta^S: log of min(acceptance ratio, 1)."
perceptual_impact(log_alpha::Float64) = min(log_alpha, 0.0)

"log(exp(a) + exp(b)), safe when either is -Inf."
function logaddexp(a::Float64, b::Float64)
    m = max(a, b)
    m == -Inf ? -Inf : m + log(exp(a - m) + exp(b - m))
end

function update_impacts!(tr::TaskRelevance, dPi::Float64, dS::Float64, i::Int)
    tr.new_deltas[i] = logaddexp(tr.new_deltas[i], dPi + dS)
    tr.steps[i] += 1
    return nothing
end

"Close a cycle: Delta_k = average impact over all moves made on object k (all particles)."
function update_task_relevance!(tr::TaskRelevance)
    for i = 1:length(tr.deltas)
        tr.deltas[i] = tr.steps[i] == 0 ? -Inf : tr.new_deltas[i] - log(tr.steps[i])
    end
    fill!(tr.new_deltas, -Inf)
    fill!(tr.steps, 0)
    return nothing
end

"""
Like `refine_object` (piece 2), but every proposed move also reports its two impacts.
`center` is the centre of the target circle.
"""
function refine_object_tracked!(tr::TaskRelevance, trace::Gen.Trace, k::Int, nmoves::Int,
                                step::Float64, center::S2V)
    params = first(get_args(trace))
    clear = is_clear(get_retval(trace), center, params)
    for _ = 1:nmoves
        new_trace, log_alpha = object_move(trace, k, step)
        new_clear = isfinite(log_alpha) ? is_clear(get_retval(new_trace), center, params) : clear
        update_impacts!(tr, decision_impact(clear, new_clear), perceptual_impact(log_alpha), k)
        # Metropolis-Hastings acceptance function
        if log(rand()) < log_alpha
            trace = new_trace
            clear = new_clear
        end
    end
    return trace
end
