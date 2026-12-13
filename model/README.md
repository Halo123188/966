# Model: task-directed perception and memory in clutter

A Gen.jl model of the Placement Check Task (the experiment page in this repository's root).
Participants see a scene of coloured objects and three dashed circles, judge whether the
target circle is clear or blocked, and then click where one probed object was.

The model perceives a scene with a particle belief that is refined by a limited number of
moves. An allocation rule decides which objects get the moves. The prediction step turns a
simulated trial into responses: the particles give the blocked / clear judgment, and the
click is predicted either from the particles directly or from whether the probed object was
remembered, which depends on the moves it received.

It is adapted from the lab-09 Adaptive Computation teaching notebook (Belledonne et al.).

## Install

Tested with Julia 1.12:

```
julia --project=model -e 'using Pkg; Pkg.instantiate()'
```

## Use

```julia
include("model/src/Model.jl")

data = load_human_data()                              # data/human_trials.csv + data/scenes.csv
candidates = model_candidates("threat", "6A same spread", "shrink by factor")
result = evaluate_model(candidates, data)             # cross-validated, both predictions
total_score(result["remember"])                       # held-out log-likelihood
```

Start Julia with `-t auto`: the candidates are scored in parallel. Every scene is simulated
with its own random seed, so the results do not depend on the number of threads.

## Code

`src/Model.jl` includes everything in order.

| Folder | File | What it holds |
|---|---|---|
| `world/` | `world_model.jl` | the generative model in Gen: uniform prior on positions, Gaussian readings, the blocked / clear decision |
| | `scenes.jl` | reads the scenes |
| `perception/` | `particles.jl` | the particle belief; initial guesses 6A–6D; update rules (random-walk MH, shrink by factor, shrink like averaging) |
| | `task_relevance.jl` | task relevance Δ_k (Belledonne et al., Eq. 1) |
| | `perceive.jl` | the perception loop: cycles of moves divided by an allocation rule |
| | `simulate.jl` | simulated trials of a scene (new readings each time) |
| `allocation/` | `allocation_rule.jl` | what every rule shares: the move budget, softmax |
| | `uniform.jl` | every object the same |
| | `proximity.jl` | objects near the target circle's centre / edge |
| | `task_directed.jl` | objects whose moves change the answer |
| | `threat.jl` | objects that overlap the target circle in many particles |
| `prediction/` | `judgment.jl` | P(answer clear) = share of particles in which the circle is clear |
| | `particle_click.jl` | baseline: the click is where a random particle puts the object |
| | `remember_click.jl` | the remember prediction (below) and its maximum-likelihood fit |
| `fitting/` | `human_data.jl` | reads the human trials and applies the inclusion criteria |
| | `cross_validation.jl` | folds by scene, paired differences with standard errors over scenes |
| | `model_grid.jl` | the rules, initial guesses and update rules, and the parameter grids |
| | `evaluate.jl` | scores a model: simulate every candidate, fit the prediction, cross-validate |

A new allocation rule is a new file in `allocation/` with a subtype of `AllocationRule` and a
`split_extra_moves` method, added to `Model.jl` and to `allocation_options()` in `model_grid.jl`.

## The remember prediction

- An object that received *m* moves is remembered with probability 1 − exp(−*m*/`tau`).
- A remembered object is clicked with Gaussian error (`remembered_click_sd`), with a category
  adjustment at the target circle's edge (`edge_category_weight`; Huttenlocher, Hedges &
  Duncan 1991).
- An object that is not remembered is guessed from a rough map of where objects were,
  without colours. With probability `map_guess_share` the click goes to one of the places on
  that map (sd `map_guess_sd`). Places near the target circle are more likely
  (`map_centre_preference`), and places remembered as another colour are less likely.
  Otherwise the click is anywhere on the canvas.

These six parameters are fitted by maximum likelihood (`fit_remember`).

## Fitting

A model is one allocation rule × one initial guess × one update rule. Its fitted simulation
parameters are chosen on a grid (`src/fitting/model_grid.jl`):

| Parameter | Values |
|---|---|
| `reading_noise` (px) | 2, 3, 4, 6 |
| `extra_moves` per cycle | 16, 32, 64, 128 |
| `initial_spread` (px; 6A, 6C) | 30, 60, 100, 150, 220 |
| `spread_per_px` (6D) | 0.25, 0.5, 1, 1.5 |
| rule temperature (and `floor` for threat) | see `allocation_options()` |

Fixed: 10 particles, 5 cycles, 1 base move per object per cycle, random-walk step 30 px,
shrink factor 0.9, "near" = 45 px for 6C.

Every candidate is simulated 60 times per scene. The score is the held-out log-likelihood of
the judgment plus the log density of the click. The scenes are split into 5 folds, and the
candidate and prediction parameters are chosen on the other 4 folds. This is averaged over 5
random splits. `evaluate_model(...; top_k = 30)` first fits every candidate once on all
trials and cross-validates only the best 30.

## Data

| File | Content |
|---|---|
| `data/scenes.csv` | the 125 scenes shown in the experiment: circles, objects, roles, colours (stimuli only) |
| `data/human_trials.csv` | one row per trial: the answer, the probed object, the click. Participants are anonymous codes. |

Only main-phase trials are used, from participants with all 33 trials and at least 22
correct judgments.
