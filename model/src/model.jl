# Loads every piece of the model in order.
include("world_model.jl")   # piece 1
include("scenes.jl")
include("perception.jl")    # piece 2
include("relevance.jl")     # piece 3
include("allocation.jl")    # piece 4
include("behavior.jl")      # piece 5
include("compare.jl")       # piece 6
