# The blocked / clear judgment: the model answers what one particle, drawn at random, says.
# So P(answer clear) in one simulated trial is the share of particles in which the target
# circle is clear, and a scene's prediction is the mean over its simulated trials.

"Keeps a predicted probability inside [lapse, 1 - lapse], so that no single trial scores -Inf."
const LAPSE = 0.02
clamp_probability(probability) = clamp(probability, LAPSE, 1.0 - LAPSE)

"Log-likelihood of every trial's blocked / clear answer."
function judgment_log_likelihoods(data::HumanData, simulations::Vector{SceneSimulations})
    map(enumerate(data.trials)) do (t, trial)
        prob_answer_clear = clamp_probability(mean(simulations[data.scene_of_trial[t]].share_clear))
        log(trial.answered_clear ? prob_answer_clear : 1.0 - prob_answer_clear)
    end
end
