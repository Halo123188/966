# The perception loop: cycles of moves on the same readings, divided by an allocation rule.
#
# Notebook name -> name here:
#   AdaptiveComputation -> MoveBudget, ration -> split_extra_moves,
#   adaptive_computation! -> perceive, importance -> weights.
# The notebook loops over video frames; a static scene has none, so the loop is over
# processing cycles on the same readings.

"Everything that defines one perception model, apart from the scene's reading noise."
struct PerceptionModel
    allocation::AllocationRule
    initial_guess::InitialGuess
    update::UpdateRule
    n_particles::Int64
    budget::MoveBudget
end

"""
Turn weights into whole numbers of moves that add up to exactly `n_moves`.
Every object first gets its share rounded down; the moves left over go to the objects whose
shares were cut the most (ties are broken at random).
"""
function divide_moves(weights::Vector{Float64}, n_moves::Int)
    exact_share = weights .* n_moves
    moves = floor.(Int, exact_share .+ 1e-9)
    n_left_over = n_moves - sum(moves)
    amount_cut = exact_share .- moves
    random_order = shuffle(1:length(weights))
    most_cut_first = random_order[sortperm(amount_cut[random_order]; rev = true)]
    for k in most_cut_first[1:n_left_over]
        moves[k] += 1
    end
    return moves
end

"""
Perceive one scene from its noisy `readings`. Returns
    particles          the final particles
    moves_per_object   moves spent on each object, per particle, summed over cycles
    weights_per_cycle  the weights used in each cycle
"""
function perceive(model::PerceptionModel, readings::AbstractVector{Point}, circle_center::Point,
                  scene_params::SceneParams)
    n_objects = length(readings)
    budget = model.budget
    particles = initial_particles(model.initial_guess, readings, circle_center, scene_params,
                                  model.n_particles)
    relevance = TaskRelevance(n_objects)
    moves_per_object = zeros(Int64, n_objects)
    weights_per_cycle = Vector{Vector{Float64}}(undef, budget.n_cycles)
    for cycle = 1:budget.n_cycles
        extra, weights = split_extra_moves(model.allocation, relevance, particles, circle_center,
                                           scene_params, budget)
        moves_this_cycle = divide_moves(weights, extra) .+ budget.base_moves
        for particle in particles, k = 1:n_objects
            refine_object_and_record!(relevance, model.update, particle, k, moves_this_cycle[k],
                                      readings, circle_center, scene_params)
        end
        moves_per_object .+= moves_this_cycle
        weights_per_cycle[cycle] = weights
        finish_cycle!(relevance)
    end
    return (particles, moves_per_object, weights_per_cycle)
end
