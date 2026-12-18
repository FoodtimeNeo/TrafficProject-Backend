"""Helper script to build the MSVC C++20 yolobase_native extension."""

from __future__ import annotations

import shutil
import subprocess
import sys
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NATIVE_DIR = ROOT / "native"
BUILD_DIR = NATIVE_DIR / "build"


def find_cmake() -> str:
    """Find CMake even when it is only installed with Visual Studio."""
    configured = os.environ.get("CMAKE_COMMAND")
    candidates = [configured] if configured else []
    which = shutil.which("cmake")
    if which:
        candidates.append(which)
    program_files = os.environ.get("ProgramFiles", r"C:\Program Files")
    candidates.extend(
        [
            str(
                Path(program_files)
                / "Microsoft Visual Studio"
                / "2022"
                / edition
                / "Common7"
                / "IDE"
                / "CommonExtensions"
                / "Microsoft"
                / "CMake"
                / "CMake"
                / "bin"
                / "cmake.exe"
            )
            for edition in ("Community", "Professional", "Enterprise", "BuildTools")
        ]
    )
    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            return str(Path(candidate))
    raise FileNotFoundError(
        "CMake was not found. Install CMake or the Visual Studio CMake component, "
        "or set CMAKE_COMMAND to cmake.exe."
    )


def find_ninja() -> str | None:
    """Find Ninja bundled with Visual Studio or available on PATH."""
    candidates = []
    which = shutil.which("ninja")
    if which:
        candidates.append(which)
    program_files = os.environ.get("ProgramFiles", r"C:\Program Files")
    for edition in ("Community", "Professional", "Enterprise", "BuildTools"):
        candidates.append(
            str(
                Path(program_files)
                / "Microsoft Visual Studio"
                / "2022"
                / edition
                / "Common7"
                / "IDE"
                / "CommonExtensions"
                / "Microsoft"
                / "CMake"
                / "Ninja"
                / "ninja.exe"
            )
        )
    return next((str(Path(p)) for p in candidates if Path(p).is_file()), None)


def find_vcvars() -> str | None:
    """Find the Visual Studio x64 developer environment script."""
    program_files = os.environ.get("ProgramFiles", r"C:\Program Files")
    for edition in ("Community", "Professional", "Enterprise", "BuildTools"):
        candidate = (
            Path(program_files)
            / "Microsoft Visual Studio"
            / "2022"
            / edition
            / "VC"
            / "Auxiliary"
            / "Build"
            / "vcvars64.bat"
        )
        if candidate.is_file():
            return str(candidate)
    return None


def run_command(command: list[str], vcvars: str | None = None) -> int:
    """Run a command, optionally after loading the MSVC x64 environment."""
    if vcvars is None:
        return subprocess.run(command, check=False).returncode
    # Import the developer environment first, then launch the process through
    # Python. This avoids cmd.exe's nested-quote handling for paths containing
    # spaces while preserving the MSVC/UCRT variables for CMake and Ninja.
    env_result = subprocess.run(
        f'cmd.exe /d /c call "{vcvars}" >nul && set',
        check=False,
        capture_output=True,
        text=True,
    )
    if env_result.returncode != 0:
        print(env_result.stderr, file=sys.stderr)
        return env_result.returncode
    env = os.environ.copy()
    for line in env_result.stdout.splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            # Windows environment names are case-insensitive. Replace the
            # existing spelling instead of creating both PATH and Path, which
            # can make CreateProcess select the stale entry.
            existing = next((item for item in env if item.lower() == key.lower()), key)
            env[existing] = value
    return subprocess.run(command, check=False, env=env).returncode


def main() -> int:
    if "--clean" in sys.argv and BUILD_DIR.exists():
        shutil.rmtree(BUILD_DIR)

    cmake = find_cmake()
    generator = os.environ.get("CMAKE_GENERATOR")
    ninja = find_ninja()
    vcvars = find_vcvars()
    if sys.platform == "win32" and generator is None:
        # The Visual Studio installation may contain the compiler but lack a
        # registered VS instance. Ninja works with the same MSVC toolchain.
        generator = "Ninja" if ninja and vcvars else "Visual Studio 17 2022"
    if BUILD_DIR.exists() and not (BUILD_DIR / "CMakeCache.txt").exists():
        shutil.rmtree(BUILD_DIR)
    if BUILD_DIR.exists() and generator:
        cache = BUILD_DIR / "CMakeCache.txt"
        if cache.exists() and f"CMAKE_GENERATOR:INTERNAL={generator}" not in cache.read_text(errors="ignore"):
            shutil.rmtree(BUILD_DIR)
    cfg_cmd = [
        cmake,
        "-S", str(NATIVE_DIR),
        "-B", str(BUILD_DIR),
        f"-DPython_EXECUTABLE={sys.executable}",
    ]
    if generator:
        cfg_cmd.extend(["-G", generator])
    if generator == "Ninja" and ninja:
        cfg_cmd.append(f"-DCMAKE_MAKE_PROGRAM={ninja}")
        cfg_cmd.append("-DCMAKE_BUILD_TYPE=Release")
    elif generator == "Visual Studio 17 2022":
        cfg_cmd.append("-A")
        cfg_cmd.append("x64")

    print("Running:", " ".join(cfg_cmd))
    result = run_command(cfg_cmd, vcvars if generator == "Ninja" else None)
    if result != 0:
        return result

    build_cmd = [cmake, "--build", str(BUILD_DIR), "--config", "Release"]
    print("Running:", " ".join(build_cmd))
    return run_command(build_cmd, vcvars if generator == "Ninja" else None)


if __name__ == "__main__":
    raise SystemExit(main())
