# Simulated trials. Every simulated trial starts from new noisy readings and runs the whole
# inference again. From each one, what the read-outs need is kept:
#   the share of particles that say "clear"          (judgment)
#   the moves spent on every object                  (remember read-out)
#   every particle's final guess of every object     (particle read-out; optional)

struct SceneSims
    "p_clear[s]: share of particles that say clear, in simulation s"
    p_clear::Vector{Float64}
    "moves[s, k]: moves per particle spent on object k in simulation s"
    moves::Matrix{Float64}
    "positions[s, p, k]: particle p's final guess of object k in simulation s (empty if not kept)"
    positions::Array{Point, 3}
end

"Simulate `n_sims` trials of one scene."
function simulate_scene(model::PerceptionModel, scene::Scene, scene_params::SceneParams, n_sims::Int;
                        keep_positions::Bool = false)
    n = length(scene.objects)
    circle_center = target_circle_center(scene)
    p_clear = zeros(n_sims); moves = zeros(n_sims, n)
    positions = Array{Point, 3}(undef, keep_positions ? n_sims : 0, model.n_particles, n)
    for s = 1:n_sims
        readings = sample_readings(scene.objects, scene_params)
        particles, moves_per_object, _ = perceive(model, readings, circle_center, scene_params)
        p_clear[s] = prob_clear(particle_positions(particles), circle_center, scene_params)
        moves[s, :] .= moves_per_object
        if keep_positions
            for (p, particle) in enumerate(particles), k = 1:n
                positions[s, p, k] = particle.positions[k]
            end
        end
    end
    return SceneSims(p_clear, moves, positions)
end

"""
Simulate every scene. Every scene has its own random seed, so the result depends on `seed`
only, not on the number of threads or on which other scenes are simulated.
"""
function simulate_scenes(model::PerceptionModel, scenes::Vector{Scene}, scene_params::SceneParams;
                         n_sims::Int = 60, seed::Int = 1, keep_positions::Bool = false, threaded::Bool = true)
    sims = Vector{SceneSims}(undef, length(scenes))
    simulate_one(i) = begin
        Random.seed!(hash((seed, scenes[i].layout_id)))
        sims[i] = simulate_scene(model, scenes[i], scene_params, n_sims; keep_positions = keep_positions)
    end
    if threaded
        Threads.@threads for i in eachindex(scenes); simulate_one(i); end
    else
        for i in eachindex(scenes); simulate_one(i); end
    end
    return sims
end
