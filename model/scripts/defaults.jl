# Starting parameters shared by the scripts. They are a first guess from a coarse search,
# not fitted values; `fit.jl` is the place to fit them.
const DEFAULT_WM = WMParams(obs_noise = 5.0)
const DEFAULT_INFERENCE = InferenceParams(nparticles = 10, init_noise = 160.0, step = 30.0)
const DEFAULT_BUDGET = BudgetParams(cycles = 5, load = 32, base_steps = 1)
const DEFAULT_RESPONSE = ResponseParams(motor_noise = 15.0, miss_radius = 50.0)
const DEFAULT_RULES = (TaskDirected(1.0), Proximity(60.0), Uniform())
