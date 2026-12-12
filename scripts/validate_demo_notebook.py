#!/usr/bin/env python
"""Execute and validate the Assignment 3 demo notebook."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import shutil
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import nbformat
from nbclient import NotebookClient
from nbformat import NotebookNode

try:
    import fcntl
except ImportError:
    fcntl = None


PROJECT_ROOT = Path(__file__).resolve().parent.parent
NOTEBOOK_PATH = PROJECT_ROOT / "demo.ipynb"
VALIDATION_DIR = PROJECT_ROOT / "outputs" / "notebook_validation"
EXECUTED_PATH = VALIDATION_DIR / "demo_executed.ipynb"
MANIFEST_PATH = VALIDATION_DIR / "execution_manifest.json"
LOCK_PATH = VALIDATION_DIR / "validation.lock"
DEMO_OUTPUT = PROJECT_ROOT / "outputs" / "demo_notebook"


@contextmanager
def validation_lock() -> Any:
    """Serialize validation and make concurrent invocations safe."""
    VALIDATION_DIR.mkdir(parents=True, exist_ok=True)
    with LOCK_PATH.open("w", encoding="utf-8") as lock_file:
        if fcntl is not None:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            if fcntl is not None:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


def atomic_write_notebook(notebook: NotebookNode, destination: Path) -> None:
    """Write a notebook atomically so readers never observe partial JSON."""
    temporary = destination.with_name(f".{destination.name}.{os.getpid()}.tmp")
    nbformat.write(notebook, str(temporary))
    os.replace(temporary, destination)


def atomic_write_text(content: str, destination: Path) -> None:
    """Write UTF-8 text atomically."""
    temporary = destination.with_name(f".{destination.name}.{os.getpid()}.tmp")
    temporary.write_text(content, encoding="utf-8")
    os.replace(temporary, destination)


def source_hash(notebook: NotebookNode) -> str:
    """Return a stable hash of cell sources, independent of stored outputs."""
    payload = {
        "cells": [
            {"cell_type": cell.cell_type, "source": cell.source}
            for cell in notebook.cells
        ]
    }
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def clear_outputs(notebook: NotebookNode) -> None:
    """Remove stale execution results before a clean-kernel run."""
    for cell in notebook.cells:
        if cell.cell_type == "code":
            cell.execution_count = None
            cell.outputs = []


def inspect_outputs(notebook: NotebookNode) -> dict[str, Any]:
    """Collect execution, error, stream, and image statistics."""
    executed_code_cells = 0
    image_outputs = 0
    errors: list[str] = []
    stderr_outputs: list[str] = []
    stream_outputs = 0

    for cell_number, cell in enumerate(notebook.cells, start=1):
        if cell.cell_type != "code":
            continue
        if cell.execution_count is not None:
            executed_code_cells += 1
        for output in cell.get("outputs", []):
            output_type = output.get("output_type")
            if output_type in {"display_data", "execute_result"}:
                data = output.get("data", {})
                if "image/png" in data or "image/jpeg" in data:
                    image_outputs += 1
            elif output_type == "stream":
                stream_outputs += 1
                text = output.get("text", "")
                if output.get("name") == "stderr":
                    stderr_outputs.append(f"cell {cell_number}: {text}")
                if "Traceback" in text:
                    errors.append(f"cell {cell_number}: traceback in stream")
            elif output_type == "error":
                errors.append(
                    f"cell {cell_number}: {output.get('ename')}: "
                    f"{output.get('evalue')}"
                )

    return {
        "executed_code_cells": executed_code_cells,
        "image_outputs": image_outputs,
        "stream_outputs": stream_outputs,
        "errors": errors,
        "stderr_outputs": stderr_outputs,
    }


def execute_notebook(notebook: NotebookNode) -> NotebookNode:
    """Execute every code cell in a fresh Python kernel."""
    executed = copy.deepcopy(notebook)
    clear_outputs(executed)
    client = NotebookClient(
        executed,
        timeout=1_200,
        kernel_name="python3",
        resources={"metadata": {"path": str(PROJECT_ROOT)}},
        allow_errors=False,
    )
    client.execute()
    nbformat.validate(executed)
    return executed


def load_cached_execution(expected_hash: str) -> NotebookNode | None:
    """Load an executed notebook when it matches the current source hash."""
    if not EXECUTED_PATH.is_file() or not MANIFEST_PATH.is_file():
        return None
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    if manifest.get("source_hash") != expected_hash:
        return None
    try:
        return nbformat.read(EXECUTED_PATH, as_version=4)
    except (OSError, ValueError):
        return None


def run_validation(
    *,
    check_images: bool,
    check_errors: bool,
) -> tuple[str, dict[str, Any]]:
    """Run or reuse a clean-kernel execution and evaluate output invariants."""
    if not NOTEBOOK_PATH.is_file():
        raise FileNotFoundError(f"notebook not found: {NOTEBOOK_PATH}")
    notebook = nbformat.read(str(NOTEBOOK_PATH), as_version=4)
    nbformat.validate(notebook)
    current_hash = source_hash(notebook)

    executed = load_cached_execution(current_hash)
    reused = executed is not None
    if executed is None:
        VALIDATION_DIR.mkdir(parents=True, exist_ok=True)
        if DEMO_OUTPUT.exists():
            shutil.rmtree(DEMO_OUTPUT)
        executed = execute_notebook(notebook)
        atomic_write_notebook(executed, EXECUTED_PATH)
        atomic_write_notebook(notebook, VALIDATION_DIR / "demo_source.ipynb")

    atomic_write_notebook(executed, NOTEBOOK_PATH)

    statistics = inspect_outputs(executed)
    manifest = {
        "source_hash": current_hash,
        "reused_cached_execution": reused,
        **statistics,
        "executed_notebook": str(EXECUTED_PATH.relative_to(PROJECT_ROOT)),
    }
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(json.dumps(manifest, indent=2), MANIFEST_PATH)

    if statistics["errors"]:
        raise AssertionError(f"notebook execution errors: {statistics['errors']}")
    if check_errors and statistics["stderr_outputs"]:
        raise AssertionError(
            f"notebook wrote to stderr: {statistics['stderr_outputs']}"
        )
    if check_images and statistics["image_outputs"] < 6:
        raise AssertionError(
            "notebook rendered too few images: "
            f"{statistics['image_outputs']} < 6"
        )

    if check_images:
        message = (
            "notebook-images-ok "
            f"images={statistics['image_outputs']} "
            f"executed_cells={statistics['executed_code_cells']}"
        )
    elif check_errors:
        message = (
            "notebook-errors-ok "
            f"executed_cells={statistics['executed_code_cells']}"
        )
    else:
        message = (
            "notebook-execution-ok "
            f"executed_cells={statistics['executed_code_cells']} "
            f"images={statistics['image_outputs']}"
        )
    return message, statistics


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check-images",
        action="store_true",
        help="Require at least six rendered image outputs.",
    )
    parser.add_argument(
        "--check-errors",
        action="store_true",
        help="Require no error or stderr outputs.",
    )
    args = parser.parse_args()

    with validation_lock():
        message, _ = run_validation(
            check_images=args.check_images,
            check_errors=args.check_errors,
        )
    print(message)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
