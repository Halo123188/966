# The particle belief and one unit of perceptual computation.
#
# A particle is one full guess of where every object is. The belief is a set of particles.
# A move is one unit of computation: it tries to improve one object's position in one particle.
#
# Notebook counterpart (lab-09, adaptive_computation.ipynb): object_move -> propose_move.
#
# Differences from the notebook, because the scene is static and shown once:
#   * no particle-filter time steps and no resampling: there is a single set of readings, so
#     the belief is a set of particles that are each refined by moves;
#   * particles are plain position vectors, not Gen traces. For this world model the
#     Metropolis-Hastings ratio has a closed form (see `propose_move`), which is several
#     hundred times faster than updating a trace; the closed form equals the ratio Gen
#     computes from `world_model`.
#
# Two things can be varied:
#   InitialGuess   how the first, rough particles are drawn      (four variants, 6A-6D)
#   UpdateRule     what one move does                            (three variants)

using Random

struct Particle
    "This particle's guess of every object's position"
    positions::Vector{Point}
    """
    Where each object's guess ends up after unlimited shrink moves: one sample of the
    position given the reading. Used by the shrink update rules only.
    """
    resting_points::Vector{Point}
    "Number of moves this particle has spent on each object so far"
    moves_made::Vector{Int}
end

on_canvas(position::Point, scene_params::SceneParams) =
    0.0 <= position[1] <= scene_params.canvas_width &&
    0.0 <= position[2] <= scene_params.canvas_height

clamp_to_canvas(position::Point, scene_params::SceneParams) =
    Point(clamp(position[1], 0.0, scene_params.canvas_width),
          clamp(position[2], 0.0, scene_params.canvas_height))

# ---------- the first, rough particles ----------

abstract type InitialGuess end

"6A: every object starts near its reading, all with the same spread (px)."
struct SameSpread <: InitialGuess
    spread::Float64
end

"6B: every object starts anywhere on the canvas (nothing is known before any move)."
struct AnywhereOnCanvas <: InitialGuess end

"""
6C: objects near the target circle start near their reading (as in 6A); objects farther
away start anywhere on the canvas (as in 6B). "Near" means the object's edge is within
`near_distance` px of the target circle's edge, or inside the circle.
"""
struct NearSeenFarGuessed <: InitialGuess
    spread::Float64
    near_distance::Float64
end

"6D: the spread of an object's first guess grows with its distance from the target circle's centre."
struct SpreadGrowsWithDistance <: InitialGuess
    "Spread in px per px of distance from the target circle's centre"
    spread_per_px::Float64
end

"""
A position drawn around `reading` with the given spread. A draw that falls off the canvas
is thrown away and drawn again, because no object can be there (prior probability zero).
"""
function around_reading(reading::Point, spread::Float64, scene_params::SceneParams)
    for _ = 1:100
        position = reading + spread * Point(randn(), randn())
        on_canvas(position, scene_params) && return position
    end
    return clamp_to_canvas(reading, scene_params)    # only if the canvas is practically out of reach
end

"A position drawn uniformly over the canvas."
anywhere_on_canvas(scene_params::SceneParams) =
    Point(rand() * scene_params.canvas_width, rand() * scene_params.canvas_height)

"First guess of one object's position, given its reading."
initial_position(guess::SameSpread, reading::Point, circle_center::Point, scene_params::SceneParams) =
    around_reading(reading, guess.spread, scene_params)

initial_position(::AnywhereOnCanvas, reading::Point, circle_center::Point, scene_params::SceneParams) =
    anywhere_on_canvas(scene_params)

function initial_position(guess::NearSeenFarGuessed, reading::Point, circle_center::Point,
                          scene_params::SceneParams)
    is_near = edge_gap(reading, circle_center, scene_params) <= guess.near_distance
    return is_near ? around_reading(reading, guess.spread, scene_params) :
                     anywhere_on_canvas(scene_params)
end

function initial_position(guess::SpreadGrowsWithDistance, reading::Point, circle_center::Point,
                          scene_params::SceneParams)
    spread = guess.spread_per_px * norm(reading - circle_center)
    return around_reading(reading, spread, scene_params)
end

"`n_particles` first, rough particles for a scene seen as `readings`."
function initial_particles(guess::InitialGuess, readings::AbstractVector{Point},
                           circle_center::Point, scene_params::SceneParams, n_particles::Int)
    noise = scene_params.reading_noise
    particles = Vector{Particle}(undef, n_particles)
    for i = 1:n_particles
        positions = Point[initial_position(guess, reading, circle_center, scene_params) for reading in readings]
        resting_points = Point[around_reading(reading, noise, scene_params) for reading in readings]
        particles[i] = Particle(positions, resting_points, zeros(Int, length(readings)))
    end
    return particles
end

"Object positions held by each particle."
particle_positions(particles::AbstractVector{Particle}) = [particle.positions for particle in particles]

"Mean position of object k across particles."
mean_position(particles::AbstractVector{Particle}, k::Int) =
    sum(particle.positions[k] for particle in particles) / length(particles)

"Spread of object k across particles: root-mean-square distance from the mean, per coordinate (px)."
function position_spread(particles::AbstractVector{Particle}, k::Int)
    center = mean_position(particles, k)
    sqrt(sum(sum(abs2, particle.positions[k] - center) for particle in particles) / (2 * length(particles)))
end

# ---------- one unit of computation: a move on one object ----------

abstract type UpdateRule end

"""
Metropolis-Hastings with a random-walk proposal: shift the object by a Gaussian step of
size `move_size` (px) and accept the shift with the usual MH probability.
"""
struct RandomWalk <: UpdateRule
    move_size::Float64
end

"""
Every move pulls the object's guess towards its resting point: the distance left is
multiplied by `factor` (between 0 and 1). No move is ever rejected.
"""
struct ShrinkByFactor <: UpdateRule
    factor::Float64
end

"""
Every move pulls the object's guess towards its resting point, as if the guess were the
average of all looks so far: after n moves the distance left is 1/sqrt(n + 1) of the
initial distance. No move is ever rejected.
"""
struct ShrinkLikeAveraging <: UpdateRule end

"Log density of seeing `reading` when the object is at `position`: Pr(X_k | S_k)."
log_reading_density(reading::Point, position::Point, noise::Float64) =
    -sum(abs2, reading - position) / (2 * noise^2) - log(2pi * noise^2)

"""
Propose a new position for object `k` of `particle`. Returns `(new_position, log_accept_ratio)`.
The move is NOT applied here; the caller accepts it when `log(rand()) < log_accept_ratio`.

For `RandomWalk`, `log_accept_ratio` is the log Metropolis-Hastings ratio
    log [ Pr(X, S') q(S | S') / ( Pr(X, S) q(S' | S) ) ].
The proposal is symmetric and the prior is flat on the canvas, so this is the ratio of the
reading densities; a position off the canvas has prior probability zero (certain rejection).
"""
function propose_move(rule::RandomWalk, particle::Particle, k::Int,
                      readings::AbstractVector{Point}, scene_params::SceneParams)
    old_position = particle.positions[k]
    new_position = old_position + rule.move_size * Point(randn(), randn())
    on_canvas(new_position, scene_params) || return (old_position, -Inf)
    noise = scene_params.reading_noise
    log_accept_ratio = log_reading_density(readings[k], new_position, noise) -
                       log_reading_density(readings[k], old_position, noise)
    return (new_position, log_accept_ratio)
end

"Share of the distance to the resting point that is left after the object's n-th move."
share_left_after_move(rule::ShrinkByFactor, n::Int) = rule.factor
share_left_after_move(::ShrinkLikeAveraging, n::Int) = sqrt(n / (n + 1))

"Shrink moves are always accepted: the returned log_accept_ratio is 0 (ratio 1)."
function propose_move(rule::Union{ShrinkByFactor, ShrinkLikeAveraging}, particle::Particle, k::Int,
                      readings::AbstractVector{Point}, scene_params::SceneParams)
    resting_point = particle.resting_points[k]
    share_left = share_left_after_move(rule, particle.moves_made[k] + 1)
    new_position = resting_point + share_left * (particle.positions[k] - resting_point)
    return (new_position, 0.0)
end
