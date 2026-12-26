"""Builds the C++ files in cpp/ and lends their functions to Python."""

from __future__ import annotations

import ctypes
import os
import shutil
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

from . import settings


def _compilers() -> list[str]:
    found = [shutil.which(name) for name in (os.environ.get("CXX"), "g++", "clang++", "c++") if name]
    found += [str(p) for p in Path("C:/msys64").glob("*/bin/g++.exe")] if sys.platform == "win32" else []
    return [path for path in dict.fromkeys(found) if path]


@lru_cache
def library(name: str) -> ctypes.CDLL:
    """The compiled cpp/<name>.cpp, built with the first compiler whose result this Python can load."""
    source = settings.ROOT / "cpp" / f"{name}.cpp"
    built = settings.ARTIFACTS / f"{name}{'.dll' if sys.platform == 'win32' else '.so'}"
    if built.exists() and built.stat().st_mtime >= source.stat().st_mtime:
        return ctypes.CDLL(str(built))
    built.parent.mkdir(parents=True, exist_ok=True)
    extra = ["-static"] if sys.platform == "win32" else ["-fPIC"]
    # several workers may build at the same time, so each writes a file of its own
    mine = built.with_name(f"{name}-{os.getpid()}{built.suffix}")
    said = "no C++ compiler was found"
    for compiler in _compilers():
        env = {**os.environ, "PATH": f"{Path(compiler).parent}{os.pathsep}{os.environ.get('PATH', '')}"}
        command = [
            compiler,
            "-std=c++17",
            "-O3",
            "-march=native",
            "-fopenmp",
            "-ffast-math",
            "-Wall",
            "-Wextra",
            "-shared",
        ]
        done = subprocess.run([*command, *extra, str(source), "-o", str(mine)], capture_output=True, text=True, env=env)
        if done.returncode != 0:
            said = done.stderr or f"{compiler} stopped with code {done.returncode}"
            continue
        if not _loads(mine):  # built for another kind of processor (32-bit, for example): try the next compiler
            said = f"{compiler} builds for another kind of processor"
            continue
        try:
            mine.replace(built)
        except PermissionError:  # another worker was faster, and its file is already in use
            mine.unlink(missing_ok=True)
        return ctypes.CDLL(str(built))
    mine.unlink(missing_ok=True)
    raise RuntimeError(f"cpp/{name}.cpp could not be built: {said}")


def _loads(path: Path) -> bool:
    """Tried in a Python of its own, because Windows keeps a loaded library locked."""
    return (
        subprocess.run(
            [sys.executable, "-c", "import ctypes, sys; ctypes.CDLL(sys.argv[1])", str(path)], capture_output=True
        ).returncode
        == 0
    )
