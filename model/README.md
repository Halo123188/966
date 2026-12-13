# Model: task-directed perception and memory in clutter

A Gen.jl model of the Placement Check Task: participants judge whether a target circle is
clear or blocked, then click where one probed object was.

A particle belief is refined by a limited number of moves, and an allocation rule decides
which objects get them. The particles give the judgment; the click comes from whether the
probed object was remembered, which depends on the moves it received.

Adapted from the lab-09 Adaptive Computation notebook (Belledonne et al.).

## Use

```
julia --project=model -e 'using Pkg; Pkg.instantiate()'     # once (tested with Julia 1.12)
```

```julia
include("model/src/Model.jl")

data = load_human_data()
candidates = model_candidates("threat", "6A same spread", "shrink by factor")
result = evaluate_model(candidates, data)       # start Julia with -t auto
total_score(result["remember"])                 # held-out log-likelihood
```

## Code (`src/`)

| Folder | Contents |
|---|---|
| `world/` | the generative model and the scenes |
| `perception/` | particles, task relevance, the perception loop, simulated trials |
| `allocation/` | one file per allocation rule: uniform, proximity, task-directed, threat |
| `prediction/` | judgment; click from the particles (baseline) or from memory (remember) |
| `fitting/` | human data, the model grid, cross-validated evaluation |

## Remember prediction

An object that received *m* moves is remembered with probability 1 − exp(−*m*/τ) and then
clicked precisely. Otherwise the click goes to a place on a rough, colourless map of the
scene, or anywhere on the canvas. Its six parameters are fitted by maximum likelihood.

## Evaluation

The score is the held-out log-likelihood of the judgment plus the click, with 5-fold
cross-validation over scenes, averaged over 5 random splits. Parameter grids are in
`fitting/model_grid.jl`.

## Data

- `data/scenes.csv`: the 125 scenes shown in the experiment.
- `data/human_trials.csv`: one row per trial, with anonymous participant codes. Only
  main-phase trials from participants with all 33 trials and at least 22 correct judgments
  are used.
