"""File input/output helpers: CSV and JSON."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from mlkit.exceptions import EmptyInputError, InvalidInputError


def load_csv(path: str | Path) -> list[dict[str, str]]:
    """Read a CSV file into a list of dicts, keyed by header row.

    Every value is returned as a string. Type coercion is the caller's job
    (see mlkit.preprocessing for helpers).

    Args:
        path: Path to the CSV file.

    Returns:
        One dict per data row, mapping header name to cell value.

    Raises:
        FileNotFoundError: if path does not exist.
        EmptyInputError: if the file has no header row.
        InvalidInputError: if any row has a different number of cells
            than the header. The message names the 1-based line number.
    """
    p = Path(path)

    if not p.exists():
        raise FileNotFoundError(f"CSV file not found: {p}")

    with p.open(newline="", encoding="utf-8") as fh:
        reader = csv.reader(fh)

        try:
            header = next(reader)
        except StopIteration:
            raise EmptyInputError(f"{p} is empty: no header row.") from None

        if not header:
            raise EmptyInputError(f"{p} has a blank header row.")

        n_cols = len(header)
        rows: list[dict[str, str]] = []

        # reader.line_num is the physical line number, 1-based, header included.
        for cells in reader:
            if len(cells) != n_cols:
                raise InvalidInputError(
                    f"{p} line {reader.line_num}: expected {n_cols} cells, got {len(cells)}."
                )
            rows.append(dict(zip(header, cells, strict=True)))

    return rows


def save_json(obj: Any, path: str | Path, *, indent: int = 2) -> None:
    """Write obj to path as UTF-8 JSON.

    Args:
        obj: Any JSON-serialisable object.
        path: Destination path. Parent directories are created if missing.
        indent: Indentation level. Pass None for compact output.

    Raises:
        InvalidInputError: if obj is not JSON-serialisable.
    """
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)

    try:
        text = json.dumps(obj, indent=indent, ensure_ascii=False)
    except (TypeError, ValueError) as exc:
        raise InvalidInputError(f"object is not JSON-serialisable: {exc}") from exc

    p.write_text(text + "\n", encoding="utf-8")


def load_json(path: str | Path) -> Any:
    """Read JSON from path.

    Raises:
        FileNotFoundError: if path does not exist.
        InvalidInputError: if the file is not valid JSON.
    """
    p = Path(path)

    if not p.exists():
        raise FileNotFoundError(f"JSON file not found: {p}")

    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise InvalidInputError(f"{p} is not valid JSON: {exc.msg} at line {exc.lineno}") from exc
