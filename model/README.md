# Model: task-directed perception in clutter

Gen.jl model for the 9.66 final project, adapted from the lab-09 Adaptive Computation
teaching notebook (Belledonne et al.).

## Run

```
julia model/setup.jl                                               # once
julia --project=model model/test/test_world_model.jl               # piece 1
julia --project=model model/test/test_perception.jl                # piece 2
julia --project=model model/test/test_allocation.jl                # pieces 3-5
julia --project=model model/scripts/checkpoint.jl                  # accuracy vs. cost
julia --project=model model/scripts/compare_human.jl trials.csv    # model vs. people
julia --project=model model/scripts/fit.jl trials.csv              # parameter grid (slow)
```

`trials.csv` is the export of the experiment's Google Sheet. It is not kept in this
repository.

## Pieces

| Piece | File |
|---|---|
| 1. World model: prior, likelihood, blocked/clear decision | `src/world_model.jl`, `src/scenes.jl` |
| 2. Particle belief, one MH move on one object, uniform baseline | `src/perception.jl` |
| 3. Task relevance: decision impact x perceptual impact | `src/relevance.jl` |
| 4. Allocation rules: task-directed, proximity, uniform | `src/allocation.jl` |
| 5. Link to behaviour: judgment, click, miss rate | `src/behavior.jl` |
| 6. Comparison with human data, parameter grid | `src/compare.jl`, `scripts/` |

`data/layouts.csv` holds the 125 scenes shown in the experiment (stimuli only).

## Parameters

| Name | Where | Meaning |
|---|---|---|
| `obs_noise` | `WMParams` | noise of the visual reading of an object's position (px) |
| `nparticles` | `InferenceParams` | number of particles |
| `init_noise` | `InferenceParams` | spread of the belief about an object before any careful look (px) |
| `step` | `InferenceParams` | size of the shift proposed by one move (px) |
| `cycles`, `load`, `base_steps` | `BudgetParams` | processing cycles; extra moves per cycle to divide; moves every object gets per cycle |
| `tau` | `TaskDirected`, `Proximity` | importance temperature |
| `motor_noise`, `miss_radius` | `ResponseParams` | click noise (px); miss criterion (50 px) |

Defaults used by the scripts are in `scripts/defaults.jl`.
