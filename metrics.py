"""Validate native Ollama measurements and keep client timing separate."""

from dataclasses import dataclass


class BenchmarkError(Exception):
    """A request or measurement failed without producing a usable sample."""


def _integer(data, name, *, positive=False):
    value = data.get(name)
    if type(value) is not int or not (int(positive) <= value < 2**63):
        raise BenchmarkError(f"Missing or invalid {name}")
    return value


def rate(count, duration_ns):
    """Tokens per second, with no intermediate rounding."""
    return count * 1_000_000_000 / duration_ns


@dataclass(frozen=True)
class Sample:
    model: str
    run: int
    warmups: int
    repeats: int
    max_tokens: int
    first_content_ns: int | None
    elapsed_ns: int
    load_duration: int
    total_duration: int
    eval_count: int
    eval_duration: int
    prompt_eval_count: int
    prompt_eval_duration: int
    generation_tps: float | None
    prompt_tps: float | None
    truncated: bool


def measure(data, first_ns, elapsed_ns):
    """Return validated fields for one completed generation."""
    if elapsed_ns < 0 or (first_ns is not None and not 0 <= first_ns <= elapsed_ns):
        raise BenchmarkError("Invalid monotonic clock interval")
    result = dict(first_content_ns=first_ns, elapsed_ns=elapsed_ns,
                  load_duration=_integer(data, "load_duration"),
                  total_duration=_integer(data, "total_duration", positive=True),
                  truncated=data.get("done_reason") == "length")
    for prefix, field in (("", "generation_tps"), ("prompt_", "prompt_tps")):
        count = _integer(data, prefix + "eval_count")
        duration = _integer(data, prefix + "eval_duration", positive=True)
        result[prefix + "eval_count"] = count
        result[prefix + "eval_duration"] = duration
        result[field] = rate(count, duration)
    return result
