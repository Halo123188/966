# Piece 2: the particle belief and one unit of perceptual computation.
#
# Notebook counterparts (lab-09, adaptive_computation.ipynb):
#   object_move           -> object_move           (one rejuvenation move on ONE object)
#   fixed_resource_step!  -> fixed_resource_step!  (same number of moves for every object)
#   fixed_perception_model-> fixed_perception_model (the uniform-allocation baseline)
#
# Differences from the notebook, because the scene is static and shown once:
#   * no particle-filter time steps and no resampling: there is a single observation, so the
#     belief is L particles that are each refined by MH moves;
#   * the move proposes a small shift of the object's position (random-walk proposal).
#     The notebook re-draws the object's recent motion from the prior, which has no
#     counterpart for an object that does not move;
#   * the notebook's fixed_resource_step! never stores the updated trace back; here it does.

"Inference settings (all free parameters of the perception model besides obs_noise)."
struct InferenceParams
    "Number of particles L"
    nparticles::Int64
    "Spread (px) of the initial, unrefined belief about each object"
    init_noise::Float64
    "Standard deviation (px) of the shift proposed by one move"
    step::Float64
end

InferenceParams(; nparticles::Int = 20, init_noise::Float64 = 80.0, step::Float64 = 15.0) =
    InferenceParams(nparticles, init_noise, step)

# ---------- the belief ----------

"""
Initial belief after the first glimpse: L particles. In each particle every object sits
somewhere within about `init_noise` px of its noisy reading (kept on the canvas).
Each particle is a trace of `world_model` with the readings `xs` fixed as observations.
"""
function init_belief(xs::AbstractVector{S2V}, params::WMParams, ip::InferenceParams)
    obs = obs_choicemap(xs)
    traces = Vector{Gen.Trace}(undef, ip.nparticles)
    for p = 1:ip.nparticles
        guess = [S2V(clamp(x[1] + ip.init_noise * randn(), 0.0, params.width),
                     clamp(x[2] + ip.init_noise * randn(), 0.0, params.height)) for x in xs]
        trace, _ = Gen.generate(world_model, (params,), merge(obs, state_choicemap(guess)))
        traces[p] = trace
    end
    return traces
end

"Object positions held by each particle."
particle_states(traces::AbstractVector{<:Gen.Trace}) = [get_retval(t) for t in traces]

"Mean position of object k across particles."
function belief_mean(traces::AbstractVector{<:Gen.Trace}, k::Int)
    sum(get_retval(t)[k] for t in traces) / length(traces)
end

"Spread of object k across particles: root-mean-square distance from the mean, per coordinate (px)."
function belief_spread(traces::AbstractVector{<:Gen.Trace}, k::Int)
    m = belief_mean(traces, k)
    sqrt(sum(sum(abs2, get_retval(t)[k] - m) for t in traces) / (2 * length(traces)))
end

# ---------- one unit of computation: a move on one object ----------

"Proposal: shift object k by a small Gaussian step. Everything else stays as it is."
@gen function drift_proposal(trace, k::Int, step::Float64)
    pos = get_retval(trace)[k]
    {:objects => k => :x} ~ normal(pos[1], step)
    {:objects => k => :y} ~ normal(pos[2], step)
    return nothing
end

"""
Propose a new position for object `k` and return `(new_trace, log_alpha)`.
`log_alpha` is the log Metropolis-Hastings acceptance ratio
    log [ Pr(X, S') q(S | S') / ( Pr(X, S) q(S' | S) ) ].
The move is NOT applied here; the caller accepts it when `log(rand()) < log_alpha`,
exactly as in the notebook.
"""
function object_move(trace::Gen.Trace, k::Int, step::Float64)
    params = first(get_args(trace))
    proposed, fwd_score, _ = Gen.propose(drift_proposal, (trace, k, step))
    x = proposed[:objects => k => :x]
    y = proposed[:objects => k => :y]
    # a position off the canvas has prior probability zero: certain rejection
    if !(0.0 <= x <= params.width && 0.0 <= y <= params.height)
        return (trace, -Inf)
    end
    new_trace, weight, _, discard = Gen.update(trace, get_args(trace), (NoChange(),), proposed)
    bwd_score, _ = Gen.assess(drift_proposal, (new_trace, k, step), discard)
    return (new_trace, weight - fwd_score + bwd_score)
end

"Apply `nmoves` moves to object `k` of one particle; returns the refined trace."
function refine_object(trace::Gen.Trace, k::Int, nmoves::Int, step::Float64)
    for _ = 1:nmoves
        new_trace, log_alpha = object_move(trace, k, step)
        # Metropolis-Hastings acceptance function
        if log(rand()) < log_alpha
            trace = new_trace
        end
    end
    return trace
end

# ---------- fixed-resource (uniform) perception ----------

"Every object in every particle receives the same number of moves."
function fixed_resource_step!(traces::AbstractVector{<:Gen.Trace}, nrejuv::Int, step::Float64)
    for p = 1:length(traces)
        trace = traces[p]
        nobj = length(get_retval(trace))
        for k = 1:nobj
            trace = refine_object(trace, k, nrejuv, step)
        end
        traces[p] = trace
    end
    return nothing
end

"""
Uniform-allocation baseline: glimpse, then `rejuv` moves on every object of every particle.
Total computation = nparticles * n * rejuv moves.
"""
function fixed_perception_model(xs::AbstractVector{S2V}, params::WMParams, ip::InferenceParams;
                                rejuv::Int = 10)
    traces = init_belief(xs, params, ip)
    fixed_resource_step!(traces, rejuv, ip.step)
    return traces
end
