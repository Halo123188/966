# What every allocation rule shares.
#
# Perception runs in cycles over the same readings (perception/perceive.jl). In each cycle every
# object gets `base_moves` moves, and `extra_moves` further moves are divided among the
# objects by the allocation rule's weights. A rule is a subtype of `AllocationRule` with a
# method
#
#     split_extra_moves(rule, relevance, particles, circle_center, scene_params, budget)
#         -> (number of extra moves this cycle, weight of each object)
#
# The rules are in the other files of this folder:
#   uniform.jl        every object the same
#   proximity.jl      objects near the target circle's centre / edge
#   task_directed.jl  objects whose moves change the answer (Belledonne et al.)
#   threat.jl         objects that overlap the target circle in many particles

abstract type AllocationRule end

struct MoveBudget
    "Number of processing cycles"
    n_cycles::Int64
    "Extra moves per cycle (per particle) to divide among objects"
    extra_moves::Int64
    "Moves every object receives in every cycle (per particle)"
    base_moves::Int64
end

MoveBudget(; n_cycles::Int = 5, extra_moves::Int = 32, base_moves::Int = 1) =
    MoveBudget(n_cycles, extra_moves, base_moves)

"Softmax with a temperature, as in the notebook; entries of -Inf get weight 0."
function softmax(x::Vector{Float64}, temperature::Float64 = 1.0)
    largest = maximum(x)
    largest == -Inf && return fill(1.0 / length(x), length(x))
    out = exp.((x .- largest) ./ temperature)
    return out ./ sum(out)
end

normalise(weights) = weights ./ sum(weights)
