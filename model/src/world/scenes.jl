# The scenes participants saw, read from data/scenes.csv (stimuli only, no responses).

struct Scene
    layout_id::String
    "Trial set 1-4 (0 for practice layouts)"
    set::Int
    phase::String
    "Index (1-3) of the circle the question is about"
    target_circle::Int
    "Designed condition of the target circle: inside-blocker, just-blocked, near-miss, clear-near"
    target_type::String
    "Correct answer: is the target circle clear?"
    truly_clear::Bool
    "Centres of the three dashed circles"
    circle_centers::Vector{Point}
    "True centres of the objects"
    objects::Vector{Point}
    "Designed role of each object: inside, boundary, companion or far"
    roles::Vector{String}
    "Which circle each object belongs to (0 = none)"
    home_circle::Vector{Int}
    "For a companion: its distance outside the circle in px (15, 30, 45); otherwise 0"
    companion_distance::Vector{Int}
    colors::Vector{String}
end

target_circle_center(scene::Scene) = scene.circle_centers[scene.target_circle]

const SCENES_PATH = joinpath(@__DIR__, "..", "..", "data", "scenes.csv")

function load_scenes(path::AbstractString = SCENES_PATH)
    lines = readlines(path)
    header = split(lines[1], ',')
    column(name) = findfirst(==(name), header)
    scenes = Scene[]
    for line in lines[2:end]
        isempty(strip(line)) && continue
        fields = split(line, ',')
        circle_centers = [Point(parse.(Float64, split(circle_text, ':'))...)
                          for circle_text in split(fields[column("regions")], '|')]
        objects = Point[]; roles = String[]; home_circle = Int[]
        companion_distance = Int[]; colors = String[]
        for object_text in split(fields[column("objects")], '|')
            parts = split(object_text, ':')            # x : y : role : circle : tier : colour
            push!(objects, Point(parse(Float64, parts[1]), parse(Float64, parts[2])))
            push!(roles, String(parts[3]))
            push!(home_circle, parse(Int, parts[4]))
            push!(companion_distance, parts[5] == "NA" ? 0 : parse(Int, parts[5]))
            push!(colors, String(parts[6]))
        end
        push!(scenes, Scene(String(fields[column("layout_id")]), parse(Int, fields[column("set")]),
                            String(fields[column("phase")]), parse(Int, fields[column("target")]),
                            String(fields[column("target_type")]), fields[column("truth_clear")] == "1",
                            circle_centers, objects, roles, home_circle, companion_distance, colors))
    end
    return scenes
end
