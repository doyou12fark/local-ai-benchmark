# local-ai-benchmark
A lightweight open-source benchmarking tool for local AI models running on Ollama. Measures inference speed, response latency and token generation performance.


## Quick start

Tested on Windows with Python 3.14.7. Copy or clone this project into a folder you can write to. Open PowerShell there. Python's standard library supplies all dependencies. You can recreate the environment after moving the folder.

```powershell
python -m venv --without-pip .venv
.\.venv\Scripts\python.exe cli.py --help
.\.venv\Scripts\python.exe -B -m unittest
```

The tests simulate Ollama and need no models. For real measurements, start a trusted local [Ollama](https://ollama.com/download) installation with a model already installed. Check discovery first.

```powershell
.\.venv\Scripts\python.exe cli.py --list
```

Replace `alpha` below with an exact name from the list, including its tag. Both commands below generate responses. Running all models can take considerable time and memory.

```powershell
.\.venv\Scripts\python.exe cli.py --model alpha
.\.venv\Scripts\python.exe cli.py --all --warmups 1 --runs 3 --csv benchmark.csv --json benchmark.json
```

Discovery uses [installed model tags](https://docs.ollama.com/api/tags). The client connects to `http://127.0.0.1:11434` by default. Set `--endpoint http://127.0.0.1:11435` for another port. Only HTTP loopback addresses are accepted. The client maps localhost to 127.0.0.1 and disables proxies and redirects. It filters known cloud tags and checks [model metadata](https://docs.ollama.com/api/show) before generation. These checks depend on the server reporting accurate information. Disable [cloud access](https://docs.ollama.com/cloud) on the server for local-only use.

## Compare models in your browser

After checking the model list, run this command to generate a new comparison.
It sends the same prompt to each local model. Open the resulting file in a browser.

~~~powershell
.\.venv\Scripts\python.exe cli.py --all --max-tokens 512 --html benchmark.html
~~~

The HTML report works offline and contains model names and summary measurements.
Use a new filename each time. Add --csv and --json with distinct filenames for raw results.

Models rank by median generation tokens per second, highest first. Equal unrounded
speeds share a rank. Missing runs, an output limit hit or any run without visible
text disqualify a model from ranking. Valid measurements still appear. Speed alone
cannot tell you whether the answer is correct.

Reasoning can consume the output allowance before an answer appears. First ignores
thinking fields and whitespace-only chunks. If the report shows no visible text
and an output limit hit, try a shorter prompt or a larger --max-tokens value within
the model's context window. The tool never retries or increases limits automatically.

## Reading the results

Synthetic example from the offline tests

```text
Model   Runs   Gen t/s   Prompt t/s   First ms   Elapsed ms   Load ms   Total ms
alpha   3/3     24.000       24.000     80.000      900.000     4.000    800.000
```

Each row shows valid runs over requested runs and medians rounded to three decimal places. The client runs models sequentially in name order. Each gets one discarded warm-up and three measured runs by default. Use the same hardware, model versions, cache conditions and workload for comparisons. Set `--warmups 0` to include initial loading if the model is unloaded.

- Every request uses the same prompt, temperature 0, seed 42 and output cap (128 tokens by default). Use `--prompt "Explain gravity"` and `--max-tokens 256` to change the workload. Output that reaches the limit is flagged.
- Generation and prompt rates use the [Ollama generation metrics](https://docs.ollama.com/api/generate). Divide eval_count by eval_duration in seconds for generation. Divide prompt_eval_count by prompt_eval_duration in seconds for prompt processing.
- First measures time to the first nonempty response text, ignoring thinking and empty chunks. It shows n/a if any valid sample lacks content. Elapsed measures through the final stream record. Both use a monotonic client clock. Load and Total come separately from the server.

Choose new filenames in existing directories. CSV and JSON contain each valid measured run with unrounded rates, integer counts and nanosecond timings. Missing values use empty CSV fields or JSON null. Each file is read back and checked. Reports include model names but omit prompts and responses. Keep sensitive text out of shell history and review custom report paths before sharing files.

If discovery fails, check that Ollama is running on the selected port and has local models. Increase `--timeout` for slow connections (default 120 seconds per socket operation). Failed warm-ups skip that model. Invalid measurements, including missing required server metrics or zero rate denominators, are reported on stderr and excluded. Exit codes are 0 for success, 1 for failures including partial results, 2 for invalid arguments and 130 for interruption.
