# Run once:  julia model/setup.jl
# Installs the two packages the model needs into this folder's own environment.
using Pkg
Pkg.activate(@__DIR__)
Pkg.add(["Gen", "StaticArrays"])
