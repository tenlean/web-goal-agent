# 016: Comparing two local configurations with overlay files and fixed sampling

## Context

SPEC.md R7.5 asks for `eval --compare <config-a> <config-b>`, which runs
the suite under two configurations and reports success rates and the
outcome breakdown side by side. No Anthropic API key is available, so
both sides are local models served by Ollama (R9.6): qwen3:8b and
llama3.1:8b.

Three things make such a comparison misleading if left alone:

1. The two configurations differing in more than intended.
2. Chance: with the model's default temperature, a rerun of the same
   task can choose differently, so results move between runs for no
   reason to do with the configuration.
3. The machine: the M6 eval ran at about half M5's model speed with
   nothing else on the GPU, most likely because the GPU was throttling
   from heat (it had reached 87°C). A model run second, on a hot GPU,
   would look slower than it is.

## Decision

- **Overlay files.** Each side is a small TOML file merged onto
  `agent.toml`: its tables are merged key by key and its values win.
  `configs/qwen3-8b.toml` and `configs/llama3.1-8b.toml` set only the
  model and `think`. Llama 3.1 has no thinking mode, and Ollama rejects
  `think` for it, so `--model` alone couldn't switch to it.
- **Fixed sampling for every eval.** `[eval] temperature = 0.6` and
  `seed = 42` are applied to the local model for `eval` (and both sides
  of `--compare`). The seed fixes the random choices, so a rerun repeats
  without having to sample greedily, and 0.6 is the temperature both
  Qwen3 (in thinking mode) and Llama 3.1 publish as their default. `run`
  keeps the model's defaults. The settings are saved in each trace and
  printed in the report. Claude gets neither: current Claude models
  reject `temperature`, and the API has no seed.
- **The model is unloaded before each eval**, and the first model
  again between the halves of `--compare` (`[eval] unload_model`, on by
  default). Ollama keeps a cache of earlier prompts while a model is
  loaded, and a seed doesn't control what it reuses, so a rerun could
  start from a different state. Unloading (a request with
  `keep_alive=0`, as `ollama stop` does) is only sent if the model is
  loaded, so it never loads one just to unload it. Between the halves it
  also gives the second model the whole GPU.
- **How much of the model is on the GPU is recorded** after each task,
  from Ollama's `/api/ps`: `size_vram` against `size`. A model that
  doesn't fit runs partly on the CPU, which is slower and can give
  different results. Ollama reports bytes, not how many layers are
  offloaded, so the share is in bytes. The report flags tasks where any
  of the model was on the CPU, and `--compare` shows each side's share.
- **The GPU is recorded.** `eval` reads `nvidia-smi` before the first
  task and after the last: temperature, clock against its maximum,
  power, utilisation and active slowdown reasons. The report shows them
  with the model's output speed in tokens per second.
- **A cool-down between halves.** If the GPU is above
  `cooldown_above_c` (85°C) when the first half ends, `--compare` waits
  `cooldown_s` (10 minutes) before starting the second.
- **Runs one after the other**, into `runs/<time>-compare/<name>/`, each
  a normal eval folder with its own `results.json`, then
  `comparison.json` with both summaries and every task's outcomes. Both
  models are checked as available before the first half starts.

## Alternatives considered

- **Two full copies of `agent.toml`.** Simple, but the copies drift: a
  budget changed in one and not the other becomes part of "the model
  difference".
- **`--compare provider:model provider:model`.** Shorter to type, but a
  configuration is more than a model name (`think` here; context size or
  budgets elsewhere), and SPEC.md names config files.
- **Temperature 0 (greedy decoding).** The first choice, and the usual
  way to make a model repeatable. Qwen3's authors advise against it in
  thinking mode, and it showed: on the endless-list task, qwen3 at
  temperature 0 thought past the 300-second timeout at step 8 or 9 in
  both runs, while at its default sampling it finished in 347 s. The
  seed gives the same repeatability at the recommended temperature.
- **Leaving temperature at the model's default and running each side
  several times.** This measures the spread instead of hiding it, which
  is more honest about variance, but it multiplies a run that already
  takes the better part of an hour. The seed makes a single run largely
  repeatable; the cost is that it shows one sample of each model's
  behaviour, not its average.
- **Restarting Ollama between runs** clears everything, but needs
  control of the server, and stops every other program's models too.
  Ollama's API has no call that only clears the cache; unloading the
  one model is the narrowest way to do it.
- **Forcing every layer onto the GPU** (Ollama's `num_gpu` option)
  instead of recording the share. A model that doesn't fit would then
  fail to load or run out of memory, rather than run slowly. Recording
  the share keeps the run going and makes a mismatch visible.
- **Interleaving the two models task by task**, so heat affects both
  alike. Ollama would then swap two 5 GB models on an 8 GB GPU for every
  task, which costs more time than the cool-down.

## Consequences

- **The sites are served on a fixed port** (`[eval] port = 8765`). The
  page URL is part of every prompt, so a random port made every run's
  prompts different. With a fixed seed alone, a rerun of six tasks
  changed one outcome and every step's token count. With the fixed port
  too, two of three tasks rerun repeated token for token, at temperature
  0 and at 0.6 alike, and every rerun ended the same way. The remaining
  drift (a step's thinking of a different length, once a different
  path) most likely comes from Ollama and the GPU, which don't promise
  bit-identical results.
- So a rerun is largely, not exactly, repeatable, and only on the same
  machine and Ollama version.
- Unloading stops the model for every client of the Ollama server, so
  an eval must not run while another project is using the same model.
  `unload_model = false` turns it off for a shared server.
- The prompt cache still carries over from one task to the next within
  an eval. Tasks always run in the same order, so a rerun meets the same
  cache at every task.
- The published comparison was run before unloading and the GPU share
  were added, so it records neither.
- A comparison of 25 tasks on two 8B models takes about half an hour on
  an RTX 2070 Super, most of it qwen3 thinking, so it is a deliberate
  run, not part of CI. CI covers
  the comparison with fake models.
