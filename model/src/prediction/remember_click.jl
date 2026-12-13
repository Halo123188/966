# Remember prediction. The judgment and the later click are not read from the same thing: the
# particles give the judgment, while the click depends on whether the probed object was
# remembered, and how likely that is depends on how much computation (moves) it received.
#
#   remembered (probability 1 - exp(-moves / tau)): the object's colour and place are bound
#       together. The click is Gaussian around the true place (sd `remembered_click_sd`), with a
#       category adjustment at the target circle's edge (Huttenlocher, Hedges & Duncan 1991).
#   not remembered: the observer falls back on a rough map of where objects were, without
#       colours. With probability `map_guess_share` the click goes to one of the places on that
#       map (sd `map_guess_sd`); otherwise it is anywhere on the canvas. The places are every
#       object's own place, the probed object's included. A place is less likely the more surely
#       it is remembered as another colour, and more likely near the target circle
#       (`map_centre_preference`).
#
# Moves are those of the simulated trials (perception/simulate.jl): P(remembered) is averaged
# over simulations. The score of a trial is the log density of the click position (per px^2).

Base.@kwdef struct RememberParams
    "Time constant, in moves, of remembering an object: P(remembered) = 1 - exp(-moves / tau)"
    tau::Float64 = 64.0
    "sd of the click on a remembered object, per coordinate (px)"
    remembered_click_sd::Float64 = 20.0
    "Share of not-remembered clicks that go to a place on the rough map (the rest: anywhere)"
    map_guess_share::Float64 = 0.8
    "sd of a click on a place of the rough map, per coordinate (px)"
    map_guess_sd::Float64 = 40.0
    "How much more likely places near the target circle are, per 100 px closer to its centre (log scale)"
    map_centre_preference::Float64 = 0.0
    "Share of a remembered click's variance that is memory cut off at the circle's edge (0 = no category effect)"
    edge_category_weight::Float64 = 0.5
end

"Each fitted parameter's transform to the real line, and back, for the optimiser."
const REMEMBER_PARAM_TRANSFORMS = (
    tau = (log, exp),
    remembered_click_sd = (log, exp),
    map_guess_share = (logit, expit),
    map_guess_sd = (log, exp),
    map_centre_preference = (identity, identity),
    edge_category_weight = (logit, expit),
)
const REMEMBER_PARAM_NAMES = keys(REMEMBER_PARAM_TRANSFORMS)

to_unbounded(params::RememberParams) =
    [REMEMBER_PARAM_TRANSFORMS[name][1](getfield(params, name)) for name in REMEMBER_PARAM_NAMES]
from_unbounded(values) =
    RememberParams(; (name => REMEMBER_PARAM_TRANSFORMS[name][2](value)
                      for (name, value) in zip(REMEMBER_PARAM_NAMES, values))...)

describe(params::RememberParams) =
    join(("$name=$(round(getfield(params, name), digits = 2))" for name in REMEMBER_PARAM_NAMES), " ")

# ---------- what the density needs from every trial, computed once ----------

struct ClickGeometry
    "squared distance from the click to the probed object"
    squared_distance_to_probe::Vector{Float64}
    "indices of the other objects in the scene"
    other_objects::Vector{Vector{Int}}
    "squared distance from the click to each other object"
    squared_distance_to_others::Vector{Vector{Float64}}
    "distance from each other object to the target circle's centre, in units of 100 px"
    others_distance_to_centre::Vector{Vector{Float64}}
    "distance from the probed object to the target circle's centre, in units of 100 px"
    probe_distance_to_centre::Vector{Float64}
    "click error along the line from the target circle's centre through the probed object (+ = outwards), px"
    radial_click_error::Vector{Float64}
    "signed distance from the probed object's edge to the target circle's edge (px); NaN if the edge is too far to matter"
    probe_edge_gap::Vector{Float64}
end

function ClickGeometry(data::HumanData)
    geometry = ClickGeometry(Float64[], Vector{Int}[], Vector{Float64}[], Vector{Float64}[],
                             Float64[], Float64[], Float64[])
    scene_params = SceneParams()
    for (t, trial) in enumerate(data.trials)
        scene = data.scenes[data.scene_of_trial[t]]
        probed = trial.probed_object
        probe_position = scene.objects[probed]
        circle_center = target_circle_center(scene)
        others = [k for k in eachindex(scene.objects) if k != probed]
        push!(geometry.squared_distance_to_probe, sum(abs2, trial.click - probe_position))
        push!(geometry.other_objects, others)
        push!(geometry.squared_distance_to_others, [sum(abs2, trial.click - scene.objects[k]) for k in others])
        push!(geometry.others_distance_to_centre, [norm(scene.objects[k] - circle_center) / 100 for k in others])
        outward = probe_position - circle_center
        push!(geometry.probe_distance_to_centre, norm(outward) / 100)
        gap = edge_gap(probe_position, circle_center, scene_params)
        if norm(outward) > 40.0 && abs(gap) < 80.0      # a direction exists and the edge is close enough to matter
            push!(geometry.radial_click_error, sum((trial.click - probe_position) .* outward) / norm(outward))
            push!(geometry.probe_edge_gap, gap)
        else
            push!(geometry.radial_click_error, 0.0)
            push!(geometry.probe_edge_gap, NaN)
        end
    end
    return geometry
end

# ---------- the density ----------

"Density of a 2D isotropic Gaussian with standard deviation `sd`, at squared distance `squared_distance`."
gaussian_density_2d(squared_distance, sd) = exp(-squared_distance / (2 * sd^2)) / (2pi * sd^2)

"Standard normal cdf (Abramowitz & Stegun 7.1.26, absolute error below 1.5e-7)."
function normal_cdf(x::Float64)
    t = 1 / (1 + 0.3275911 * abs(x) / sqrt(2))
    poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))))
    half_erfc = 0.5 * poly * exp(-x^2 / 2)
    return x >= 0 ? 1 - half_erfc : half_erfc
end

"""
Density of a click on a remembered object, with the category adjustment. The remembered
position is a noisy memory (sd `sd * sqrt(category_weight)`) cut off at the circle's edge,
because the observer also remembers on which side of the edge the object was; the click adds
the rest of the noise. `category_weight` = 0 gives the plain Gaussian.
`radial_error` is the click error along the outward direction, `gap_to_edge` the object's
signed distance to the circle's edge (NaN: no adjustment).
"""
function remembered_click_density(squared_distance, radial_error, gap_to_edge, sd, category_weight)
    plain = gaussian_density_2d(squared_distance, sd)
    (category_weight <= 1e-6 || isnan(gap_to_edge)) && return plain
    memory_sd = sd * sqrt(category_weight)
    click_sd = sd * sqrt(1 - category_weight)
    conditional_sd = memory_sd * click_sd / sd
    side = gap_to_edge >= 0 ? 1.0 : -1.0
    return plain * normal_cdf(side * (category_weight * radial_error + gap_to_edge) / conditional_sd) /
           max(normal_cdf(side * gap_to_edge / memory_sd), 1e-9)
end

prob_remembered(params::RememberParams, moves) = 1.0 - exp(-moves / params.tau)

"Click density of every trial in `trial_indices`, written into `densities`."
function click_density!(densities::Vector{Float64}, params::RememberParams, data::HumanData,
                        geometry::ClickGeometry, simulations::Vector{SceneSimulations}, trial_indices)
    for t in trial_indices
        moves = simulations[data.scene_of_trial[t]].moves        # [simulated trial, object]
        moves_on_probe = @view moves[:, data.trials[t].probed_object]
        # remembered: a precise click (averaged over simulated trials)
        share_remembered = 0.0
        density_if_remembered = 0.0
        for probe_moves in moves_on_probe
            p_remembered = prob_remembered(params, probe_moves)
            share_remembered += p_remembered
            density_if_remembered += p_remembered * remembered_click_density(
                geometry.squared_distance_to_probe[t], geometry.radial_click_error[t],
                geometry.probe_edge_gap[t], params.remembered_click_sd, params.edge_category_weight)
        end
        share_remembered /= length(moves_on_probe)
        density_if_remembered /= length(moves_on_probe)
        # not remembered: a place on the rough map; places near the target circle are preferred,
        # places remembered as another colour are avoided
        map_density = 0.0
        total_weight = 0.0
        for (i, other) in enumerate(geometry.other_objects[t])
            weight = exp(-params.map_centre_preference * geometry.others_distance_to_centre[t][i])
            weight *= 1 - mean(prob_remembered(params, other_moves) for other_moves in @view moves[:, other])
            map_density += weight * gaussian_density_2d(geometry.squared_distance_to_others[t][i], params.map_guess_sd)
            total_weight += weight
        end
        probe_weight = exp(-params.map_centre_preference * geometry.probe_distance_to_centre[t])
        map_density += probe_weight * gaussian_density_2d(geometry.squared_distance_to_probe[t], params.map_guess_sd)
        total_weight += probe_weight
        map_density /= total_weight
        density_if_guessed = params.map_guess_share * map_density + (1 - params.map_guess_share) / CANVAS_AREA
        densities[t] = density_if_remembered + (1 - share_remembered) * density_if_guessed
    end
    return densities
end

"Log density of every trial's click."
click_log_densities(params::RememberParams, data::HumanData, geometry::ClickGeometry,
                    simulations::Vector{SceneSimulations}) =
    log.(click_density!(zeros(length(data.trials)), params, data, geometry, simulations, eachindex(data.trials)))

# ---------- maximum-likelihood fit ----------

"Minimise `f` from `start` with the Nelder-Mead simplex method. Returns (best point, its value)."
function nelder_mead(f, start::Vector{Float64}; step = 0.3, max_evals = 600, tolerance = 1e-4)
    n = length(start)
    simplex = [copy(start) for _ = 1:n+1]
    for i = 1:n
        simplex[i+1][i] += step
    end
    values = [f(point) for point in simplex]
    n_evals = n + 1
    while n_evals < max_evals
        order = sortperm(values)
        simplex = simplex[order]; values = values[order]
        values[end] - values[1] < tolerance && break
        centroid = sum(simplex[1:n]) / n
        reflected = centroid + (centroid - simplex[end])
        reflected_value = f(reflected); n_evals += 1
        if reflected_value < values[1]
            expanded = centroid + 2 * (centroid - simplex[end])
            expanded_value = f(expanded); n_evals += 1
            simplex[end], values[end] = expanded_value < reflected_value ? (expanded, expanded_value) :
                                                                           (reflected, reflected_value)
        elseif reflected_value < values[n]
            simplex[end], values[end] = reflected, reflected_value
        else
            contracted = centroid + 0.5 * (simplex[end] - centroid)
            contracted_value = f(contracted); n_evals += 1
            if contracted_value < values[end]
                simplex[end], values[end] = contracted, contracted_value
            else            # shrink everything towards the best point
                for i = 2:n+1
                    simplex[i] = simplex[1] + 0.5 * (simplex[i] - simplex[1])
                    values[i] = f(simplex[i]); n_evals += 1
                end
            end
        end
    end
    best = argmin(values)
    return simplex[best], values[best]
end

"Fit the remember parameters on the trials `trial_indices`, starting from `start`. Returns (params, log-likelihood)."
function fit_remember(start::RememberParams, data::HumanData, geometry::ClickGeometry,
                      simulations::Vector{SceneSimulations}, trial_indices; max_evals = 600)
    densities = zeros(length(data.trials))
    function negative_log_likelihood(unbounded)
        any(abs.(unbounded) .> 12) && return Inf          # keep the optimiser in a sensible range
        click_density!(densities, from_unbounded(unbounded), data, geometry, simulations, trial_indices)
        return -sum(log(densities[t]) for t in trial_indices)
    end
    best, value = nelder_mead(negative_log_likelihood, to_unbounded(start); max_evals = max_evals)
    return from_unbounded(best), -value
end
