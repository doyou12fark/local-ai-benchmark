"""Compare locally installed Ollama models with a repeatable workload."""

import argparse
import statistics
import sys
from pathlib import Path

from export import save
from reporting import describe, save_html, summary
from metrics import BenchmarkError, Sample
from ollama_client import DEFAULT_ENDPOINT, Ollama, endpoint


def bounded(low, high):
    def parse(value):
        try:
            number = int(value)
            if low <= number <= high:
                return number
        except ValueError:
            pass
        raise argparse.ArgumentTypeError(f"choose an integer from {low} to {high}")
    return parse


def arguments(argv):
    parser = argparse.ArgumentParser(
        description="Benchmark local Ollama models. Start with --list to see exact names.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter, allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--list", action="store_true", help="list installed models without generating")
    mode.add_argument("--model", help="one exact name including its tag")
    mode.add_argument("--all", action="store_true", help="benchmark each local model sequentially")
    parser.add_argument("--endpoint", default=DEFAULT_ENDPOINT, help="loopback HTTP address")
    parser.add_argument("--prompt", default="Explain why leaves change color in autumn.",
                        help="same input for every request")
    parser.add_argument("--warmups", type=bounded(0, 20), default=1, help="discarded runs per model")
    parser.add_argument("--runs", type=bounded(1, 100), default=3, help="measured runs per model")
    parser.add_argument("--max-tokens", type=bounded(1, 8192), default=128, help="generation limit")
    parser.add_argument("--timeout", type=bounded(1, 3600), default=120, help="socket timeout in seconds")
    for kind in ("csv", "json", "html"):
        parser.add_argument("--" + kind, type=Path, metavar="FILE", help=f"new {kind.upper()} report")
    args = parser.parse_args(argv)
    try:
        args.endpoint = endpoint(args.endpoint)
    except ValueError as exc:
        parser.error(str(exc))
    if not args.prompt.strip() or (args.model is not None and not args.model.strip()):
        parser.error("model and prompt must not be blank")
    paths = [p for p in (args.csv, args.json, args.html) if p is not None]
    if args.list and paths:
        parser.error("use --model or --all to export measurements")
    if len(set(p.absolute() for p in paths)) != len(paths):
        parser.error("choose distinct report paths")
    for path in paths:
        if path.exists() or not path.parent.is_dir():
            parser.error(f"choose a new file in an existing directory: {path}")
    return args


def report(samples, runs):
    print(f"{'Model':<26} {'Runs':>7} {'Gen t/s':>10} {'Prompt t/s':>12} "
          f"{'First ms':>11} {'Elapsed ms':>12} {'Load ms':>10} {'Total ms':>10}")

    def median(rows, key, scale=1):
        values = [getattr(row, key) for row in rows]
        if None in values:
            return "n/a"
        return f"{statistics.median(values) / scale:.3f}"

    for name in dict.fromkeys(row.model for row in samples):
        rows = [row for row in samples if row.model == name]
        times = [median(rows, key, 1_000_000) for key in
                 ("first_content_ns", "elapsed_ns", "load_duration", "total_duration")]
        print(f"{name:<26} {len(rows):>3}/{runs:<3} {median(rows, 'generation_tps'):>10} "
              f"{median(rows, 'prompt_tps'):>12} {times[0]:>11} {times[1]:>12} "
              f"{times[2]:>10} {times[3]:>10}")
    print("Medians of valid measured runs. Warm-ups excluded.")
    limited = sum(s.truncated for s in samples)
    if limited:
        print(f"Output limit reached in {limited} measured run(s).")


def main(argv=None):
    args = arguments(argv)
    client = Ollama(args.endpoint, args.timeout)
    try:
        names = client.models()
        if args.list:
            print("\n".join(names))
            return 0
        if args.model:
            if args.model not in names:
                raise BenchmarkError("Unknown local model. Use --list and copy the exact name.")
            names = [args.model]
    except BenchmarkError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    samples = []
    failed = False
    for name in names:
        try:
            client.verify_local(name)
            for _ in range(args.warmups):
                client.generate(name, args.prompt, args.max_tokens)
        except BenchmarkError as exc:
            print(f"{name}: preflight or warm-up failed: {exc}", file=sys.stderr)
            failed = True
            continue
        for run in range(1, args.runs + 1):
            try:
                metrics = client.generate(name, args.prompt, args.max_tokens)
                samples.append(Sample(name, run, args.warmups, args.runs, args.max_tokens, **metrics))
            except BenchmarkError as exc:
                print(f"{name}, run {run}: {exc}", file=sys.stderr)
                failed = True

    if samples:
        report(samples, args.runs)
        rows = summary(samples, names, args.runs)
        print("Generation speed ranking (complete runs with visible text only)")
        for line in describe(rows):
            print(line)
        if args.html is not None:
            try:
                save_html(args.html, rows, samples[0])
                print(f"Verified HTML report in {args.html}")
            except BenchmarkError as exc:
                print(f"Error: {exc}", file=sys.stderr)
                failed = True
        for kind in ("csv", "json"):
            path = getattr(args, kind)
            if path is not None:
                try:
                    save(path, kind, samples)
                    print(f"Verified {len(samples)} records in {path}")
                except BenchmarkError as exc:
                    print(f"Error: {exc}", file=sys.stderr)
                    failed = True
    return int(failed or not samples)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("Benchmark interrupted.", file=sys.stderr)
        sys.exit(130)
