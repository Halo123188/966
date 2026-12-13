# Scoring a model against the human data.
#
# Every candidate is simulated once (N_SIMS simulated trials per scene, the same random
# numbers for every candidate). For every fold of every fold seed, the candidate and the
# read-out's parameters are chosen on the training folds by judgment + click log-likelihood,
# and the held-out fold is scored. Read-outs: "remember" (readout/remember_click.jl) and
# "particle" (readout/particle_click.jl); the judgment is the same for both.

const N_SIMS = 60
const FOLD_SEEDS = 1:5
"With screening, only the TOP_K candidates of a model (by the fit on all trials) are cross-validated."
const TOP_K = 30
const READOUTS = ("remember", "particle")

simulate_candidate(c::Candidate, data::Data; keep_positions::Bool = false) =
    simulate_scenes(c.model, data.scenes, c.scene_params; n_sims = N_SIMS, seed = 1,
                    keep_positions = keep_positions, threaded = false)

struct CandidateScores
    judgment::Vector{Float64}
    "train[readout][seed, fold]: judgment + click log-likelihood on the training folds"
    train::Vector{Matrix{Float64}}
    "heldout[readout][seed]: held-out click log-likelihood of every trial"
    heldout::Vector{Vector{Vector{Float64}}}
    "fit on all trials: (judgment + click log-likelihood, description of the click parameters)"
    full::Vector{Tuple{Float64, String}}
end

function score_candidate(candidate::Candidate, data::Data, geometry::ClickGeometry,
                         all_folds::Vector{Folds}, readouts)
    n = length(data.trials)
    sims = simulate_candidate(candidate, data; keep_positions = "particle" in readouts)
    judgment = judgment_scores(data, sims)
    pc = "particle" in readouts ? ParticleClicks(data, sims) : nothing
    train = Matrix{Float64}[]; heldout = Vector{Vector{Float64}}[]; full = Tuple{Float64, String}[]
    for r in readouts
        tr = zeros(length(all_folds), all_folds[1].n_folds); ho = [zeros(n) for _ in all_folds]; buffer = zeros(n)
        if r == "remember"
            p_all, ll_all = fit_remember(RememberParams(), data, geometry, sims, 1:n)
            push!(full, (ll_all + sum(judgment), describe(p_all)))
        else
            j_all, a_all, ll_all = fit_particle_clicks(pc, 1:n)
            push!(full, (ll_all + sum(judgment),
                         "sd=$(round(PARTICLE_SDS[j_all], digits = 1)) anywhere=$(round(a_all, digits = 3))"))
        end
        for (si, folds) in enumerate(all_folds), f = 1:folds.n_folds
            test = test_trials(folds, f); rest = training_trials(folds, f)
            if r == "remember"
                p, ll = fit_remember(p_all, data, geometry, sims, rest; max_evals = 300)
                click_density!(buffer, p, data, geometry, sims, test)
            else
                j, a, ll = fit_particle_clicks(pc, rest)
                for t in test; buffer[t] = particle_density(pc, t, j, a); end
            end
            tr[si, f] = ll + sum(judgment[rest])
            for t in test; ho[si][t] = log(buffer[t]); end
        end
        push!(train, tr); push!(heldout, ho)
    end
    return CandidateScores(judgment, train, heldout, full)
end

"""
Score one model (all its candidates) with each of `readouts`. Returns a Dict readout =>
    judgment, click     per fold seed: the held-out score of every trial
    best_label          the candidate that fits all trials best
    best_click          its fitted read-out parameters
    best_full           its judgment + click log-likelihood on all trials
    max_rank_used       with screening: the worst screening rank of any candidate a fold chose
With `top_k`, all candidates are first fitted once on all trials (remember read-out only) and
only the best `top_k` are cross-validated; `max_rank_used` well below `top_k` shows this
changed nothing.
"""
function evaluate_model(candidates::Vector{Candidate}, data::Data; readouts = READOUTS,
                        fold_seeds = FOLD_SEEDS, top_k = nothing)
    geometry = ClickGeometry(data)
    all_folds = [Folds(data; seed = s) for s in fold_seeds]
    ranks = collect(eachindex(candidates))
    if top_k !== nothing && length(candidates) > top_k
        collect(readouts) == ["remember"] || error("screening is only implemented for the remember read-out")
        screen = zeros(length(candidates))
        Threads.@threads :dynamic for c in eachindex(candidates)
            sims = simulate_candidate(candidates[c], data)
            _, ll = fit_remember(RememberParams(), data, geometry, sims, eachindex(data.trials))
            screen[c] = ll + sum(judgment_scores(data, sims))
        end
        candidates = candidates[sortperm(screen; rev = true)[1:top_k]]; ranks = collect(1:top_k)
    end
    scores = Vector{CandidateScores}(undef, length(candidates))
    Threads.@threads :dynamic for c in eachindex(candidates)
        scores[c] = score_candidate(candidates[c], data, geometry, all_folds, readouts)
    end
    n = length(data.trials)
    out = Dict{String, Any}()
    for (ri, r) in enumerate(readouts)
        used = Int[]
        judgment = [zeros(n) for _ in all_folds]; click = [zeros(n) for _ in all_folds]
        for (si, folds) in enumerate(all_folds), f = 1:folds.n_folds
            c = argmax([s.train[ri][si, f] for s in scores]); push!(used, ranks[c])
            test = test_trials(folds, f)
            judgment[si][test] .= scores[c].judgment[test]; click[si][test] .= scores[c].heldout[ri][si][test]
        end
        best = argmax([s.full[ri][1] for s in scores])
        out[r] = (judgment = judgment, click = click, best_label = candidates[best].label,
                  best_click = scores[best].full[ri][2], best_full = scores[best].full[ri][1],
                  max_rank_used = maximum(used))
    end
    return out
end

"Held-out total of one model's result, averaged over fold seeds."
total_score(result) = mean(sum(result.judgment[i]) + sum(result.click[i]) for i in eachindex(result.judgment))

"Difference of `result` to `reference` (held-out totals), with its standard error over scenes, averaged over fold seeds."
function difference_to(result, reference, data::Data)
    diffs = [paired_difference(result.judgment[i] .+ result.click[i], reference.judgment[i] .+ reference.click[i], data)
             for i in eachindex(result.judgment)]
    return (mean(d[1] for d in diffs), mean(d[2] for d in diffs))
end
