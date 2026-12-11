# The scenes participants saw, read from data/layouts.csv (stimuli only, no responses).

struct Scene
    layout_id::String
    "Trial set 1-4 (0 for practice layouts)"
    set::Int
    phase::String
    "Index (1-3) of the target circle"
    target::Int
    target_type::String
    truth_clear::Bool
    "Centres of the three dashed circles"
    regions::Vector{S2V}
    "True centres of the objects"
    objects::Vector{S2V}
    "Designed role of each object: inside, boundary, companion or far"
    roles::Vector{String}
    "Which circle each object belongs to (0 = none)"
    circles::Vector{Int}
    "Companion distance tier in px (15, 30, 45), or 0"
    tiers::Vector{Int}
    colors::Vector{String}
end

target_center(s::Scene) = s.regions[s.target]

function load_scenes(path::AbstractString = joinpath(@__DIR__, "..", "data", "layouts.csv"))
    lines = readlines(path)
    header = split(lines[1], ',')
    col(name) = findfirst(==(name), header)
    scenes = Scene[]
    for line in lines[2:end]
        isempty(strip(line)) && continue
        f = split(line, ',')
        regions = [S2V(parse.(Float64, split(r, ':'))...) for r in split(f[col("regions")], '|')]
        objects = S2V[]; roles = String[]; circles = Int[]; tiers = Int[]; colors = String[]
        for o in split(f[col("objects")], '|')
            p = split(o, ':')            # x : y : role : circle : tier : colour
            push!(objects, S2V(parse(Float64, p[1]), parse(Float64, p[2])))
            push!(roles, String(p[3]))
            push!(circles, parse(Int, p[4]))
            push!(tiers, p[5] == "NA" ? 0 : parse(Int, p[5]))
            push!(colors, String(p[6]))
        end
        push!(scenes, Scene(String(f[col("layout_id")]), parse(Int, f[col("set")]),
                            String(f[col("phase")]), parse(Int, f[col("target")]),
                            String(f[col("target_type")]), f[col("truth_clear")] == "1",
                            regions, objects, roles, circles, tiers, colors))
    end
    return scenes
end
