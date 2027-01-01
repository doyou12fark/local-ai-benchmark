"""Round-trip checked export of measured samples, never prompts or responses."""

import csv
import json
from dataclasses import asdict, fields

from metrics import BenchmarkError, Sample


COLUMNS = [f.name for f in fields(Sample)]


def _parse(column, value):
    if value == "":
        return None
    if column == "model":
        return value
    if column == "truncated":
        if value not in ("True", "False"):
            raise ValueError("invalid boolean")
        return value == "True"
    return float(value) if column.endswith("_tps") else int(value)


def read_records(stream, kind):
    if kind == "json":
        return json.load(stream)
    reader = csv.DictReader(stream)
    if reader.fieldnames != COLUMNS:
        raise ValueError("unexpected CSV header")
    return [{key: _parse(key, row[key]) for key in COLUMNS} for row in reader]


def save(path, kind, samples):
    rows = [asdict(sample) for sample in samples]
    try:
        with path.open("x+", encoding="utf-8", newline="") as stream:
            if kind == "json":
                json.dump(rows, stream, allow_nan=False, indent=2, ensure_ascii=False)
                stream.write("\n")
            else:
                writer = csv.DictWriter(stream, fieldnames=COLUMNS)
                writer.writeheader()
                writer.writerows(rows)
            stream.flush()
            stream.seek(0)
            restored = read_records(stream, kind)
            if restored != rows or any(type(a[k]) is not type(b[k])
                                       for a, b in zip(rows, restored) for k in COLUMNS):
                raise ValueError("round-trip mismatch")
    except FileExistsError as exc:
        raise BenchmarkError(f"Refusing to overwrite {path}") from exc
    except (ValueError, csv.Error, OSError) as exc:
        raise BenchmarkError(f"Could not write and verify {path}: {exc}") from exc
