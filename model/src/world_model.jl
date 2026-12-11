# Piece 1: the world model.
#
# Follows the structure of the 9.66 teaching notebook (lab-09, adaptive_computation.ipynb):
# WMParams -> per-object prior -> Map over objects -> likelihood -> full world model.
# Differences from the notebook, because this task is a static scene, not object tracking:
#   * no velocity and no motion prior (objects do not move);
#   * no random finite sets: every object has its own colour, so which detection
#     belongs to which object is known, and the likelihood is one Gaussian per object;
#   * the decision variable is "is the target circle clear?", not "which discs are targets?".

using Gen
using StaticArrays
using LinearAlgebra

"A 2D point in canvas pixels (origin top-left, same coordinates as the experiment page)."
const S2V = SVector{2, Float64}

struct WMParams
    "Number of objects in a scene"
    n::Int64
    "Canvas width in px"
    width::Float64
    "Canvas height in px"
    height::Float64
    "Radius of an object in px"
    obj_radius::Float64
    "Radius of a dashed circle (region) in px"
    region_radius::Float64
    "Standard deviation of observation noise in px (free parameter)"
    obs_noise::Float64
end

"Experiment geometry (720 x 480 canvas, object radius 18, circle radius 100)."
WMParams(; n::Int = 8, obs_noise::Float64 = 20.0) =
    WMParams(n, 720.0, 480.0, 18.0, 100.0, obs_noise)

# ---------- prior: Pr(S) ----------

"One object: its centre is uniform over the canvas."
@gen function object_prior(params::WMParams)
    x ~ uniform(0.0, params.width)
    y ~ uniform(0.0, params.height)
    return S2V(x, y)
end

# ---------- likelihood: Pr(X | S) ----------

"One noisy reading of one object's centre."
@gen function observe_object(pos::S2V, sigma::Float64)
    x ~ normal(pos[1], sigma)
    y ~ normal(pos[2], sigma)
    return S2V(x, y)
end

# ---------- full world model: Pr(S) * Pr(X | S) ----------

"""
Addresses:
    :objects => k => :x, :objects => k => :y    true centre of object k   (latent S)
    :obs     => k => :x, :obs     => k => :y    noisy reading of object k (observed X)
Returns the vector of object centres.
"""
@gen function world_model(params::WMParams)
    objects ~ Map(object_prior)(fill(params, params.n))
    obs ~ Map(observe_object)(collect(objects), fill(params.obs_noise, params.n))
    return collect(objects)
end

# ---------- decision: blocked or clear ----------

"""
Signed distance from the object's edge to the circle's edge, in px.
Negative: the object overlaps the circle. Same definition as `probe_gap_px` in the data.
"""
gap(pos::S2V, center::S2V, params::WMParams) =
    norm(pos - center) - (params.region_radius + params.obj_radius)

"The circle is clear when no object overlaps it."
is_clear(objects::AbstractVector{S2V}, center::S2V, params::WMParams) =
    all(o -> gap(o, center, params) >= 0.0, objects)

"P(clear) under a set of particles = share of particles in which the circle is clear."
function p_clear(particles::AbstractVector{<:AbstractVector{S2V}}, center::S2V, params::WMParams)
    count(s -> is_clear(s, center, params), particles) / length(particles)
end

# ---------- helpers to move between scenes and Gen choice maps ----------

"Choice map that fixes the latent object centres."
function state_choicemap(objects::AbstractVector{S2V})
    cm = choicemap()
    for (k, o) in enumerate(objects)
        cm[:objects => k => :x] = o[1]
        cm[:objects => k => :y] = o[2]
    end
    return cm
end

"Choice map that fixes the noisy readings."
function obs_choicemap(xs::AbstractVector{S2V})
    cm = choicemap()
    for (k, x) in enumerate(xs)
        cm[:obs => k => :x] = x[1]
        cm[:obs => k => :y] = x[2]
    end
    return cm
end

"Draw one set of noisy readings for a scene whose true object centres are `objects`."
function sample_observation(objects::AbstractVector{S2V}, params::WMParams)
    [S2V(o[1] + params.obs_noise * randn(), o[2] + params.obs_noise * randn()) for o in objects]
end
