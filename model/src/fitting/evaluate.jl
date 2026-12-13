# Scoring a model against the human data.
#
# Every candidate is simulated once (N_SIMS simulated trials per scene, the same random
# numbers for every candidate). For every fold of every fold seed, the candidate and the
# prediction's parameters are chosen on the training folds by judgment + click log-likelihood,
# and the held-out fold is scored. Predictions: "remember" (prediction/remember_click.jl) and
# "particle" (prediction/particle_click.jl); the judgment is the same for both.

const N_SIMS = 60
const FOLD_SEEDS = 1:5
"With screening, only the TOP_K candidates of a model (by the fit on all trials) are cross-validated."
const TOP_K = 30
const PREDICTIONS = ("remember", "particle")

simulate_candidate(candidate::Candidate, data::HumanData; keep_guesses::Bool = false) =
    simulate_scenes(candidate.model, data.scenes, candidate.scene_params; n_sims = N_SIMS, seed = 1,
                    keep_guesses = keep_guesses, threaded = false)

"One candidate's scores under one prediction."
struct PredictionScores
    "training_fit[seed, fold]: judgment + click log-likelihood on the training folds, prediction fitted there"
    training_fit::Matrix{Float64}
    "heldout_click[seed][t]: log density of trial t's click, prediction fitted without t's fold"
    heldout_click::Vector{Vector{Float64}}
    "judgment + click log-likelihood on all trials, prediction fitted on all trials"
    full_fit::Float64
    "the prediction parameters fitted on all trials, as text"
    full_fit_params::String
end

struct CandidateScores
    "log-likelihood of every trial's judgment (nothing is fitted after the simulation)"
    judgment::Vector{Float64}
    "per prediction, in the order of `predictions`"
    predictions::Vector{PredictionScores}
end

function score_candidate(candidate::Candidate, data::HumanData, geometry::ClickGeometry,
                         fold_splits::Vector{Folds}, predictions)
    n_trials = length(data.trials)
    simulations = simulate_candidate(candidate, data; keep_guesses = "particle" in predictions)
    judgment = judgment_log_likelihoods(data, simulations)
    particle_clicks = "particle" in predictions ? ParticleClicks(data, simulations) : nothing
    prediction_scores = PredictionScores[]
    for prediction in predictions
        training_fit = zeros(length(fold_splits), fold_splits[1].n_folds)
        heldout_click = [zeros(n_trials) for _ in fold_splits]
        densities = zeros(n_trials)
        if prediction == "remember"
            params_all, click_fit_all = fit_remember(RememberParams(), data, geometry, simulations, 1:n_trials)
            full_fit_params = describe(params_all)
        else
            sd_index_all, anywhere_all, click_fit_all = fit_particle_clicks(particle_clicks, 1:n_trials)
            full_fit_params = "sd=$(round(PARTICLE_CLICK_SDS[sd_index_all], digits = 1)) anywhere=$(round(anywhere_all, digits = 3))"
        end
        for (split_index, folds) in enumerate(fold_splits), fold = 1:folds.n_folds
            test = test_trials(folds, fold)
            training = training_trials(folds, fold)
            if prediction == "remember"
                # start from the fit on all trials: faster, and the same optimum
                params, click_fit = fit_remember(params_all, data, geometry, simulations, training; max_evals = 300)
                click_density!(densities, params, data, geometry, simulations, test)
            else
                sd_index, anywhere, click_fit = fit_particle_clicks(particle_clicks, training)
                for t in test
                    densities[t] = particle_click_density(particle_clicks, t, sd_index, anywhere)
                end
            end
            training_fit[split_index, fold] = click_fit + sum(judgment[training])
            for t in test
                heldout_click[split_index][t] = log(densities[t])
            end
        end
        push!(prediction_scores, PredictionScores(training_fit, heldout_click, click_fit_all + sum(judgment), full_fit_params))
    end
    return CandidateScores(judgment, prediction_scores)
end

"""
Score one model (all its candidates) with each of `predictions`. Returns a Dict prediction =>
    judgment, click     per fold seed: the held-out score of every trial
    best_label          the candidate that fits all trials best
    best_click_params   its fitted prediction parameters
    best_full_fit       its judgment + click log-likelihood on all trials
    worst_rank_chosen   with screening: the worst screening rank of any candidate a fold chose
With `top_k`, all candidates are first fitted once on all trials (remember prediction only) and
only the best `top_k` are cross-validated; `worst_rank_chosen` well below `top_k` shows that
this changed nothing.
"""
function evaluate_model(candidates::Vector{Candidate}, data::HumanData; predictions = PREDICTIONS,
                        fold_seeds = FOLD_SEEDS, top_k = nothing)
    geometry = ClickGeometry(data)
    fold_splits = [Folds(data; seed = seed) for seed in fold_seeds]
    if top_k !== nothing && length(candidates) > top_k
        collect(predictions) == ["remember"] || error("screening is only implemented for the remember prediction")
        screening_fit = zeros(length(candidates))
        Threads.@threads :dynamic for c in eachindex(candidates)
            simulations = simulate_candidate(candidates[c], data)
            _, click_fit = fit_remember(RememberParams(), data, geometry, simulations, eachindex(data.trials))
            screening_fit[c] = click_fit + sum(judgment_log_likelihoods(data, simulations))
        end
        candidates = candidates[sortperm(screening_fit; rev = true)[1:top_k]]   # now in screening order
    end
    scores = Vector{CandidateScores}(undef, length(candidates))
    Threads.@threads :dynamic for c in eachindex(candidates)
        scores[c] = score_candidate(candidates[c], data, geometry, fold_splits, predictions)
    end
    n_trials = length(data.trials)
    results = Dict{String, Any}()
    for (r, prediction) in enumerate(predictions)
        chosen_ranks = Int[]
        judgment = [zeros(n_trials) for _ in fold_splits]
        click = [zeros(n_trials) for _ in fold_splits]
        for (split_index, folds) in enumerate(fold_splits), fold = 1:folds.n_folds
            chosen = argmax([candidate_scores.predictions[r].training_fit[split_index, fold] for candidate_scores in scores])
            push!(chosen_ranks, chosen)
            test = test_trials(folds, fold)
            judgment[split_index][test] .= scores[chosen].judgment[test]
            click[split_index][test] .= scores[chosen].predictions[r].heldout_click[split_index][test]
        end
        best = argmax([candidate_scores.predictions[r].full_fit for candidate_scores in scores])
        results[prediction] = (judgment = judgment, click = click, best_label = candidates[best].label,
                            best_click_params = scores[best].predictions[r].full_fit_params,
                            best_full_fit = scores[best].predictions[r].full_fit,
                            worst_rank_chosen = maximum(chosen_ranks))
    end
    return results
end

"Held-out total of one model's result, averaged over fold seeds."
total_score(result) = mean(sum(result.judgment[split_index]) + sum(result.click[split_index]) for split_index in eachindex(result.judgment))

"Difference of `result` to `reference` (held-out totals), with its standard error over scenes, averaged over fold seeds."
function difference_to(result, reference, data::HumanData)
    differences = [paired_difference(result.judgment[split_index] .+ result.click[split_index],
                                     reference.judgment[split_index] .+ reference.click[split_index], data)
                   for split_index in eachindex(result.judgment)]
    return (mean(first.(differences)), mean(last.(differences)))
end
