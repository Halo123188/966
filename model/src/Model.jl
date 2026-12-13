# Loads the whole model:  include("model/src/Model.jl")
#
# Index names used throughout:  k = an object in a scene,  t = a trial in the human data,
# sim = a simulated trial,  c = a candidate (one setting of a model's parameters).

using Gen
using StaticArrays
using LinearAlgebra
using Random
using Statistics

# the generative model
include("world/world_model.jl")
include("world/scenes.jl")

# the particle belief and what one move does
include("perception/particles.jl")
include("perception/task_relevance.jl")

# how the moves are divided among objects
include("allocation/allocation_rule.jl")
include("allocation/uniform.jl")
include("allocation/proximity.jl")
include("allocation/task_directed.jl")
include("allocation/threat.jl")

# the perception loop and simulated trials
include("perception/perceive.jl")
include("perception/simulate.jl")

# the human data
include("fitting/human_data.jl")

# from a simulated trial to the responses
include("prediction/judgment.jl")
include("prediction/particle_click.jl")
include("prediction/remember_click.jl")

# comparison with the human data
include("fitting/cross_validation.jl")
include("fitting/model_grid.jl")
include("fitting/evaluate.jl")
