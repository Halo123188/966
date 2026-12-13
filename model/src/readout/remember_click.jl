# Remember read-out. The judgment and the later click are not read from the same thing: the
# particles give the judgment, while the click depends on whether the probed object was
# remembered, and how likely that is depends on how much computation (moves) it received.
#
#   remembered (prob 1 - exp(-moves / tau)): the object's colour and place are bound together.
#       The click is Gaussian around the true place (sd memory_noise per coordinate), with a
#       category adjustment at the target circle's edge (Huttenlocher, Hedges & Duncan 1991).
#   not remembered: the observer falls back on a rough map of where objects were, without
#       colours. With probability `swap` the click goes to one of the places on that map
#       (sd swap_noise); otherwise it is anywhere on the canvas. The places are every object's
#       own place, the probed object's included; a place is less likely the more surely it is
#       remembered as another colour, and more likely near the target circle (swap_by_centre).
#
# Moves are those of the simulated trials (perception/simulate.jl): P(remembered) is averaged
# over simulations. The score of a trial is the log density of the click position (per px^2).

Base.@kwdef struct RememberParams
    "time constant (in moves) of remembering an object"
    tau::Float64 = 64.0
    "sd of a remembered click per coordinate (px)"
    memory_noise::Float64 = 20.0
    "share of not-remembered clicks that go to a place on the rough map (the rest: anywhere)"
    swap::Float64 = 0.8
    "sd of a click on a place of the rough map (px)"
    swap_noise::Float64 = 40.0
    "how much more likely places near the target circle are (per 100 px closer)"
    swap_by_centre::Float64 = 0.0
    "share of a remembered click's variance that is metric memory cut off at the circle's edge"
    category::Float64 = 0.5
end

"The fitted parameters, with their transforms to the real line and back."
const REMEMBER_TRANSFORMS = (
    tau = (log, exp), memory_noise = (log, exp), swap = (logit, expit),
    swap_noise = (log, exp), swap_by_centre = (identity, identity), category = (logit, expit))
const REMEMBER_NAMES = keys(REMEMBER_TRANSFORMS)

to_vector(p::RememberParams) = [REMEMBER_TRANSFORMS[n][1](getfield(p, n)) for n in REMEMBER_NAMES]
from_vector(x) = RememberParams(; (n => REMEMBER_TRANSFORMS[n][2](xi) for (n, xi) in zip(REMEMBER_NAMES, x))...)

describe(p::RememberParams) =
    join(("$n=$(round(getfield(p, n), digits = 2))" for n in REMEMBER_NAMES), " ")

# ---------- what the density needs from every trial, computed once ----------

struct ClickGeometry
    "squared distance from the click to the probed object"
    d2_probe::Vector{Float64}
    "indices of the other objects"
    others::Vector{Vector{Int}}
    "squared distances from the click to every other object"
    d2_others::Vector{Vector{Float64}}
    "distance from every other object to the target circle's centre, in units of 100 px"
    other_to_centre::Vector{Vector{Float64}}
    "distance from the probed object to the target circle's centre, in units of 100 px"
    probe_to_centre::Vector{Float64}
    "click error along the line from the target centre through the probed object (+ = outwards), px"
    radial_error::Vector{Float64}
    "signed distance from the probed object's edge to the target circle's edge (px); NaN if the probe is not near it"
    probe_gap::Vector{Float64}
end

function ClickGeometry(data::Data)
    d2p = Float64[]; oth = Vector{Int}[]; d2o = Vector{Float64}[]; o2c = Vector{Float64}[]
    p2c = Float64[]; radial = Float64[]; gaps = Float64[]
    scene_params = SceneParams()
    for (t, trial) in enumerate(data.trials)
        scene = data.scenes[data.scene_of_trial[t]]; click = trial.click; k = trial.probed_object
        centre = target_circle_center(scene)
        others = [j for j in eachindex(scene.objects) if j != k]
        push!(d2p, sum(abs2, click - scene.objects[k]))
        push!(oth, others)
        push!(d2o, [sum(abs2, click - scene.objects[j]) for j in others])
        push!(o2c, [norm(scene.objects[j] - centre) / 100 for j in others])
        outward = scene.objects[k] - centre
        push!(p2c, norm(outward) / 100)
        gap = edge_gap(scene.objects[k], centre, scene_params)
        if norm(outward) > 40.0 && abs(gap) < 80.0      # a direction exists and the edge is close enough to matter
            push!(radial, sum((click - scene.objects[k]) .* outward) / norm(outward)); push!(gaps, gap)
        else
            push!(radial, 0.0); push!(gaps, NaN)
        end
    end
    return ClickGeometry(d2p, oth, d2o, o2c, p2c, radial, gaps)
end

# ---------- the density ----------

gauss2(d2, sd) = exp(-d2 / (2 * sd^2)) / (2pi * sd^2)

"Standard normal cdf (Abramowitz & Stegun 7.1.26, absolute error below 1.5e-7)."
function normal_cdf(x::Float64)
    t = 1 / (1 + 0.3275911 * abs(x) / sqrt(2))
    poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))))
    half_erfc = 0.5 * poly * exp(-x^2 / 2)
    return x >= 0 ? 1 - half_erfc : half_erfc
end

"""
Category adjustment. The remembered position is a noisy metric memory (sd `sd * sqrt(category)`)
cut off at the circle's edge, because the observer also remembers on which side of the edge
the object was; the click adds the rest of the noise. `category` = 0 gives the plain Gaussian.
`radial` is the click error along the outward direction, `gap` the object's signed distance
to the edge.
"""
function remembered_density(d2, radial, gap, sd, category)
    plain = gauss2(d2, sd)
    (category <= 1e-6 || isnan(gap)) && return plain
    memory_sd = sd * sqrt(category); rest_sd = sd * sqrt(1 - category)
    s = memory_sd * rest_sd / sd
    side = gap >= 0 ? 1.0 : -1.0
    return plain * normal_cdf(side * (category * radial + gap) / s) / max(normal_cdf(side * gap / memory_sd), 1e-9)
end

prob_remembered(p::RememberParams, moves) = 1.0 - exp(-moves / p.tau)

"Density of the click of every trial in `idx`, written into `out`."
function click_density!(out::Vector{Float64}, p::RememberParams, data::Data, geometry::ClickGeometry,
                        sims::Vector{SceneSims}, idx)
    for t in idx
        k = data.trials[t].probed_object
        scene_moves = sims[data.scene_of_trial[t]].moves
        moves = @view scene_moves[:, k]
        # remembered: precise click
        remembered = 0.0; density_remembered = 0.0
        for m in moves
            pr = prob_remembered(p, m)
            remembered += pr
            density_remembered += pr * remembered_density(geometry.d2_probe[t], geometry.radial_error[t],
                                                          geometry.probe_gap[t], p.memory_noise, p.category)
        end
        remembered /= length(moves); density_remembered /= length(moves)
        # not remembered: a place on the rough map, weighted by nearness to the target circle and
        # by how unlikely that place is to be remembered as another colour
        on_map = 0.0; weight_sum = 0.0
        for (i, j) in enumerate(geometry.others[t])
            w = exp(-p.swap_by_centre * geometry.other_to_centre[t][i])
            w *= 1 - mean(prob_remembered(p, m) for m in @view scene_moves[:, j])
            on_map += w * gauss2(geometry.d2_others[t][i], p.swap_noise); weight_sum += w
        end
        w = exp(-p.swap_by_centre * geometry.probe_to_centre[t])      # the probed object's own place
        on_map += w * gauss2(geometry.d2_probe[t], p.swap_noise); weight_sum += w
        on_map /= weight_sum
        guess = p.swap * on_map + (1 - p.swap) / CANVAS_AREA
        out[t] = density_remembered + (1 - remembered) * guess
    end
    return out
end

"Log density of every trial's click."
click_scores(p::RememberParams, data::Data, geometry::ClickGeometry, sims::Vector{SceneSims}) =
    log.(click_density!(zeros(length(data.trials)), p, data, geometry, sims, eachindex(data.trials)))

# ---------- maximum-likelihood fit ----------

"A small Nelder-Mead minimiser."
function nelder_mead(f, x0::Vector{Float64}; step = 0.3, max_evals = 600, tolerance = 1e-4)
    n = length(x0)
    simplex = [copy(x0) for _ = 1:n+1]
    for i = 1:n; simplex[i+1][i] += step; end
    values = [f(x) for x in simplex]; evals = n + 1
    while evals < max_evals
        order = sortperm(values); simplex = simplex[order]; values = values[order]
        values[end] - values[1] < tolerance && break
        centroid = sum(simplex[1:n]) / n
        reflected = centroid + (centroid - simplex[end]); fr = f(reflected); evals += 1
        if fr < values[1]
            expanded = centroid + 2 * (centroid - simplex[end]); fe = f(expanded); evals += 1
            simplex[end], values[end] = fe < fr ? (expanded, fe) : (reflected, fr)
        elseif fr < values[n]
            simplex[end], values[end] = reflected, fr
        else
            contracted = centroid + 0.5 * (simplex[end] - centroid); fc = f(contracted); evals += 1
            if fc < values[end]
                simplex[end], values[end] = contracted, fc
            else
                for i = 2:n+1
                    simplex[i] = simplex[1] + 0.5 * (simplex[i] - simplex[1]); values[i] = f(simplex[i]); evals += 1
                end
            end
        end
    end
    best = argmin(values)
    return simplex[best], values[best]
end

"Fit the remember parameters on the trials in `idx`, starting from `start`. Returns (params, log-likelihood)."
function fit_remember(start::RememberParams, data::Data, geometry::ClickGeometry,
                      sims::Vector{SceneSims}, idx; max_evals = 600)
    buffer = zeros(length(data.trials))
    function negative_loglik(x)
        any(abs.(x) .> 12) && return Inf
        click_density!(buffer, from_vector(x), data, geometry, sims, idx)
        return -sum(log(buffer[t]) for t in idx)
    end
    x, value = nelder_mead(negative_loglik, to_vector(start); max_evals = max_evals)
    return from_vector(x), -value
end
