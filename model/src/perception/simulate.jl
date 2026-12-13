# Simulated trials. Every simulated trial starts from new noisy readings and runs the whole
# inference again. From each one, what the predictions need is kept:
#   the share of particles that say "clear"          (judgment)
#   the moves spent on every object                  (remember prediction)
#   every particle's final guess of every object     (particle prediction; optional)

struct SceneSimulations
    "share_clear[sim]: share of particles that say clear at the end of simulated trial `sim`"
    share_clear::Vector{Float64}
    "moves[sim, object]: moves per particle spent on the object in simulated trial `sim`"
    moves::Matrix{Float64}
    "final_guesses[sim, particle, object]: the particle's final guess of the object's position (empty if not kept)"
    final_guesses::Array{Point, 3}
end

"Simulate `n_sims` trials of one scene."
function simulate_scene(model::PerceptionModel, scene::Scene, scene_params::SceneParams, n_sims::Int;
                        keep_guesses::Bool = false)
    n_objects = length(scene.objects)
    circle_center = target_circle_center(scene)
    share_clear = zeros(n_sims)
    moves = zeros(n_sims, n_objects)
    final_guesses = Array{Point, 3}(undef, keep_guesses ? n_sims : 0, model.n_particles, n_objects)
    for sim = 1:n_sims
        readings = sample_readings(scene.objects, scene_params)
        particles, moves_per_object, _ = perceive(model, readings, circle_center, scene_params)
        share_clear[sim] = prob_clear(particle_positions(particles), circle_center, scene_params)
        moves[sim, :] .= moves_per_object
        if keep_guesses
            for (particle_index, particle) in enumerate(particles), object = 1:n_objects
                final_guesses[sim, particle_index, object] = particle.positions[object]
            end
        end
    end
    return SceneSimulations(share_clear, moves, final_guesses)
end

"""
Simulate every scene. Every scene has its own random seed, so the result depends on `seed`
only, not on the number of threads or on which other scenes are simulated.
"""
function simulate_scenes(model::PerceptionModel, scenes::Vector{Scene}, scene_params::SceneParams;
                         n_sims::Int = 60, seed::Int = 1, keep_guesses::Bool = false,
                         threaded::Bool = true)
    simulations = Vector{SceneSimulations}(undef, length(scenes))
    function simulate_scene_number(i)
        Random.seed!(hash((seed, scenes[i].layout_id)))
        simulations[i] = simulate_scene(model, scenes[i], scene_params, n_sims; keep_guesses = keep_guesses)
    end
    if threaded
        Threads.@threads for i in eachindex(scenes)
            simulate_scene_number(i)
        end
    else
        foreach(simulate_scene_number, eachindex(scenes))
    end
    return simulations
end
