# The world model: prior over object positions, noisy readings, blocked / clear decision.
#
# Follows the structure of the 9.66 teaching notebook (lab-09, adaptive_computation.ipynb):
# WMParams -> per-object prior -> Map over objects -> likelihood -> full world model.
# (Notebook name -> name here: WMParams -> SceneParams.)
# Differences from the notebook, because this task is a static scene, not object tracking:
#   * no velocity and no motion prior (objects do not move);
#   * no random finite sets: every object has its own colour, so which reading
#     belongs to which object is known, and the likelihood is one Gaussian per object;
#   * the decision variable is "is the target circle clear?", not "which discs are targets?".

using Gen
using StaticArrays
using LinearAlgebra

"A 2D point in canvas pixels (origin top-left, same coordinates as the experiment page)."
const Point = SVector{2, Float64}

struct SceneParams
    "Number of objects in a scene"
    n_objects::Int64
    "Canvas width in px"
    canvas_width::Float64
    "Canvas height in px"
    canvas_height::Float64
    "Radius of an object in px"
    object_radius::Float64
    "Radius of a dashed circle in px"
    circle_radius::Float64
    "Standard deviation of the noise in one visual reading of a position, in px (free parameter)"
    reading_noise::Float64
end

"Experiment geometry (720 x 480 canvas, object radius 18, circle radius 100)."
SceneParams(; n_objects::Int = 8, reading_noise::Float64 = 20.0) =
    SceneParams(n_objects, 720.0, 480.0, 18.0, 100.0, reading_noise)

# ---------- prior: Pr(S) ----------

"One object: its centre is uniform over the canvas."
@gen function random_object_position(scene_params::SceneParams)
    x ~ uniform(0.0, scene_params.canvas_width)
    y ~ uniform(0.0, scene_params.canvas_height)
    return Point(x, y)
end

# ---------- likelihood: Pr(X | S) ----------

"One noisy reading of one object's centre."
@gen function noisy_reading(true_position::Point, noise::Float64)
    x ~ normal(true_position[1], noise)
    y ~ normal(true_position[2], noise)
    return Point(x, y)
end

# ---------- full world model: Pr(S) * Pr(X | S) ----------

"""
Addresses (names of the random choices):
    :objects  => k => :x, :objects  => k => :y    true centre of object k   (hidden S)
    :readings => k => :x, :readings => k => :y    noisy reading of object k (seen X)
Returns the vector of true object centres.
"""
@gen function world_model(scene_params::SceneParams)
    n = scene_params.n_objects
    objects ~ Map(random_object_position)(fill(scene_params, n))
    readings ~ Map(noisy_reading)(collect(objects), fill(scene_params.reading_noise, n))
    return Point[object for object in objects]
end

# ---------- decision: blocked or clear ----------

"""
Signed distance from the object's edge to the circle's edge, in px.
Negative: the object overlaps the circle. Same definition as `probe_gap_px` in the data.
"""
edge_gap(object::Point, circle_center::Point, scene_params::SceneParams) =
    norm(object - circle_center) - (scene_params.circle_radius + scene_params.object_radius)

"The circle is clear when no object overlaps it."
circle_is_clear(objects::AbstractVector{Point}, circle_center::Point, scene_params::SceneParams) =
    all(o -> edge_gap(o, circle_center, scene_params) >= 0.0, objects)

"Probability that the circle is clear = share of particles (guesses) in which it is clear."
function prob_clear(guesses::AbstractVector{<:AbstractVector{Point}}, circle_center::Point,
                    scene_params::SceneParams)
    count(g -> circle_is_clear(g, circle_center, scene_params), guesses) / length(guesses)
end

# ---------- helpers to move between scenes and Gen choice maps ----------

"Choice map that fixes the true object centres."
function positions_choicemap(objects::AbstractVector{Point})
    choices = choicemap()
    for (k, o) in enumerate(objects)
        choices[:objects => k => :x] = o[1]
        choices[:objects => k => :y] = o[2]
    end
    return choices
end

"Choice map that fixes the noisy readings."
function readings_choicemap(readings::AbstractVector{Point})
    choices = choicemap()
    for (k, r) in enumerate(readings)
        choices[:readings => k => :x] = r[1]
        choices[:readings => k => :y] = r[2]
    end
    return choices
end

"Draw one set of noisy readings for a scene whose true object centres are `objects`."
function sample_readings(objects::AbstractVector{Point}, scene_params::SceneParams)
    noise = scene_params.reading_noise
    [Point(object[1] + noise * randn(), object[2] + noise * randn()) for object in objects]
end
