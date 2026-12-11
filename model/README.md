# Model: task-directed perception in clutter

Gen.jl model for the 9.66 final project, adapted from the lab-09 Adaptive Computation
teaching notebook (Belledonne et al.).

Setup (once): `julia model/setup.jl`
Tests: `julia --project=model model/test/test_world_model.jl`, then `test_perception.jl`

| Piece | File | Status |
|---|---|---|
| 1. World model: prior, likelihood, blocked/clear decision | `src/world_model.jl`, `src/scenes.jl` | written |
| 2. Particle belief, one MH move on one object, uniform baseline | `src/perception.jl` | written |
| 3. Task relevance | | to do |
| 4. Allocation rules: task-directed, proximity, uniform | | to do |
| 5. Link to behaviour: judgment, click, miss rate | | to do |
| 6. Comparison with human data, parameter fitting | | to do |

`data/layouts.csv` holds the 125 scenes shown in the experiment (stimuli only).
