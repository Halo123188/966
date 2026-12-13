# Particle read-out (the baseline): the click is where a random particle puts the probed
# object. Its density is a mixture of Gaussians (sd fitted) at every simulated particle's
# guess of the probed object, plus a fitted share of clicks anywhere on the canvas.
# The two parameters are fitted on a grid (40 sds, log-spaced 3-300 px; 120 shares on the
# logit scale); this agrees with a continuous fit to within 1 log-likelihood point and is
# several hundred times faster.

logit(p) = log(p / (1 - p))
expit(x) = 1 / (1 + exp(-x))

const CANVAS_AREA = 720.0 * 480.0
const PARTICLE_SDS = exp.(range(log(3.0), log(300.0), length = 40))
const PARTICLE_ANYWHERE = expit.(range(-8.0, 3.0, length = 120))

"K[t, j] = mean over simulated particles of a Gaussian (sd PARTICLE_SDS[j]) at the particle's guess of trial t's probed object, evaluated at the click."
struct ParticleClicks
    K::Matrix{Float64}
end

function ParticleClicks(data::Data, sims::Vector{SceneSims})
    K = zeros(length(data.trials), length(PARTICLE_SDS))
    for (t, trial) in enumerate(data.trials)
        guesses = @view sims[data.scene_of_trial[t]].positions[:, :, trial.probed_object]
        # simulation by simulation, particle by particle
        d2 = [sum(abs2, trial.click - guesses[s, p]) for s in axes(guesses, 1) for p in axes(guesses, 2)]
        for (j, sd) in enumerate(PARTICLE_SDS)
            a = 1 / (2 * sd^2); total = 0.0
            for d in d2; total += exp(-a * d); end
            K[t, j] = total / length(d2) / (2pi * sd^2)
        end
    end
    return ParticleClicks(K)
end

particle_density(pc::ParticleClicks, t, j, anywhere) = (1 - anywhere) * pc.K[t, j] + anywhere / CANVAS_AREA

"Best (sd index, share anywhere) on the trials in `idx`, and the log-likelihood there."
function fit_particle_clicks(pc::ParticleClicks, idx)
    best = (-Inf, 1, 0.0)
    for j in eachindex(PARTICLE_SDS), a in PARTICLE_ANYWHERE
        ll = 0.0
        for t in idx; ll += log(particle_density(pc, t, j, a)); end
        ll > best[1] && (best = (ll, j, a))
    end
    return best[2], best[3], best[1]
end
