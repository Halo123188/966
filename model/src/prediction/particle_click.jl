# Particle prediction (the baseline): the click is where a random particle puts the probed
# object. Its density is a mixture of Gaussians (sd fitted) at every simulated particle's
# guess of the probed object, plus a fitted share of clicks anywhere on the canvas.
# The two parameters are fitted on a grid (40 sds, log-spaced 3-300 px; 120 shares on the
# logit scale); this agrees with a continuous fit to within 1 log-likelihood point and is
# several hundred times faster.

logit(probability) = log(probability / (1 - probability))
expit(x) = 1 / (1 + exp(-x))

const CANVAS_AREA = 720.0 * 480.0
const PARTICLE_CLICK_SDS = exp.(range(log(3.0), log(300.0), length = 40))
const ANYWHERE_SHARES = expit.(range(-8.0, 3.0, length = 120))

"""
The part of the particle prediction's density that does not depend on the fitted share:
mixture_density[t, i] = density of trial t's click under a Gaussian with sd
PARTICLE_CLICK_SDS[i] around each simulated particle's guess of the probed object,
averaged over all particles of all simulated trials.
"""
struct ParticleClicks
    mixture_density::Matrix{Float64}
end

function ParticleClicks(data::HumanData, simulations::Vector{SceneSimulations})
    mixture_density = zeros(length(data.trials), length(PARTICLE_CLICK_SDS))
    for (t, trial) in enumerate(data.trials)
        guesses = @view simulations[data.scene_of_trial[t]].final_guesses[:, :, trial.probed_object]
        # simulation by simulation, particle by particle
        squared_distances = [sum(abs2, trial.click - guesses[sim, particle])
                             for sim in axes(guesses, 1) for particle in axes(guesses, 2)]
        for (i, sd) in enumerate(PARTICLE_CLICK_SDS)
            precision = 1 / (2 * sd^2)
            total = 0.0
            for squared_distance in squared_distances
                total += exp(-precision * squared_distance)
            end
            mixture_density[t, i] = total / length(squared_distances) / (2pi * sd^2)
        end
    end
    return ParticleClicks(mixture_density)
end

"Click density of trial t with sd PARTICLE_CLICK_SDS[sd_index] and a share `anywhere_share` of clicks anywhere."
particle_click_density(clicks::ParticleClicks, t, sd_index, anywhere_share) =
    (1 - anywhere_share) * clicks.mixture_density[t, sd_index] + anywhere_share / CANVAS_AREA

"Best (sd index, share anywhere) on the trials `trial_indices`, and the log-likelihood there."
function fit_particle_clicks(clicks::ParticleClicks, trial_indices)
    best_log_likelihood, best_sd_index, best_anywhere_share = -Inf, 1, 0.0
    for sd_index in eachindex(PARTICLE_CLICK_SDS), anywhere_share in ANYWHERE_SHARES
        log_likelihood = 0.0
        for t in trial_indices
            log_likelihood += log(particle_click_density(clicks, t, sd_index, anywhere_share))
        end
        if log_likelihood > best_log_likelihood
            best_log_likelihood, best_sd_index, best_anywhere_share = log_likelihood, sd_index, anywhere_share
        end
    end
    return best_sd_index, best_anywhere_share, best_log_likelihood
end
