# The models to compare and the parameter values tried for each.
#
# A model is one choice of allocation rule x initial guess x update rule.
# A candidate is a model with one setting of its fitted simulation parameters; fitting a
# model means choosing among its candidates (the prediction's parameters are fitted on top).

# ---------- fixed for every model ----------
const N_PARTICLES = 10
const N_CYCLES = 5
const BASE_MOVES = 1
const RANDOM_WALK_MOVE_SIZE = 30.0      # px
const SHRINK_FACTOR = 0.9
const NEAR_DISTANCE = 45.0              # px, for the 6C initial guess

# ---------- values tried for the fitted parameters ----------
const READING_NOISE_GRID = (2.0, 3.0, 4.0, 6.0)               # px
const EXTRA_MOVES_GRID = (16, 32, 64, 128)                    # per cycle, per particle
const INITIAL_SPREAD_GRID = (30.0, 60.0, 100.0, 150.0, 220.0) # px          (6A, 6C)
const SPREAD_PER_PX_GRID = (0.25, 0.5, 1.0, 1.5)              # px per px   (6D)

"Every allocation rule with the settings tried for it: name => rules."
allocation_options() = [
    "uniform"                     => [Uniform()],
    "proximity to centre"         => [ProximityToCenter(temperature) for temperature in (15.0, 25.0, 40.0, 60.0)],
    "proximity to edge"           => [ProximityToEdge(temperature) for temperature in (25.0, 60.0, 120.0)],
    "task-directed, saves moves"  => [TaskDirected(temperature, false) for temperature in (0.5, 1.0, 2.0)],
    "task-directed, equal budget" => [TaskDirected(temperature, true) for temperature in (0.5, 1.0, 2.0)],
    "threat"                      => [Threat(temperature, floor_share) for temperature in (0.5, 1.0, 2.0) for floor_share in (0.02, 0.05, 0.2)],
]

"Every initial guess with the spreads tried for it: name => initial guesses."
initial_guess_options() = [
    "6A same spread"                => [SameSpread(spread) for spread in INITIAL_SPREAD_GRID],
    "6B anywhere on canvas"         => [AnywhereOnCanvas()],
    "6C near seen, far guessed"     => [NearSeenFarGuessed(spread, NEAR_DISTANCE) for spread in INITIAL_SPREAD_GRID],
    "6D spread grows with distance" => [SpreadGrowsWithDistance(spread_per_px) for spread_per_px in SPREAD_PER_PX_GRID],
]

"Every update rule (none has a fitted parameter): name => rule."
update_options() = [
    "random walk"           => RandomWalk(RANDOM_WALK_MOVE_SIZE),
    "shrink by factor"      => ShrinkByFactor(SHRINK_FACTOR),
    "shrink like averaging" => ShrinkLikeAveraging(),
]

"One model with one setting of its fitted simulation parameters; `label` lists that setting."
struct Candidate
    label::String
    model::PerceptionModel
    scene_params::SceneParams
end

fitted_parameters(guess::Union{SameSpread, NearSeenFarGuessed}) = "initial_spread=$(guess.spread)"
fitted_parameters(::AnywhereOnCanvas) = ""
fitted_parameters(guess::SpreadGrowsWithDistance) = "spread_per_px=$(guess.spread_per_px)"

"Every combination of the given rules, initial guesses, reading noises and extra moves."
function make_candidates(allocations, initial_guesses, update::UpdateRule;
                         reading_noises = READING_NOISE_GRID, extra_moves = EXTRA_MOVES_GRID,
                         n_particles::Int = N_PARTICLES)
    candidates = Candidate[]
    for allocation in allocations, guess in initial_guesses, noise in reading_noises, extra in extra_moves
        budget = MoveBudget(n_cycles = N_CYCLES, extra_moves = extra, base_moves = BASE_MOVES)
        label = join(filter(!isempty, ["reading_noise=$noise", "extra_moves=$extra",
                                       fitted_parameters(guess), fitted_parameters(allocation)]), " ")
        push!(candidates, Candidate(label, PerceptionModel(allocation, guess, update, n_particles, budget),
                                    SceneParams(reading_noise = noise)))
    end
    return candidates
end

"The candidates of the model named by its allocation rule, initial guess and update rule."
model_candidates(allocation_name::String, initial_guess_name::String, update_name::String; kwargs...) =
    make_candidates(Dict(allocation_options())[allocation_name], Dict(initial_guess_options())[initial_guess_name],
                    Dict(update_options())[update_name]; kwargs...)
