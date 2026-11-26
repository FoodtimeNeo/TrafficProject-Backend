"""Helper script to build the MSVC C++20 yolobase_native extension."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NATIVE_DIR = ROOT / "native"
BUILD_DIR = NATIVE_DIR / "build"


def main() -> int:
    if "--clean" in sys.argv and BUILD_DIR.exists():
        shutil.rmtree(BUILD_DIR)

    cfg_cmd = [
        "cmake",
        "-S", str(NATIVE_DIR),
        "-B", str(BUILD_DIR),
        f"-DPython_EXECUTABLE={sys.executable}",
    ]
    if sys.platform == "win32":
        cfg_cmd.extend(["-G", "Visual Studio 17 2022", "-A", "x64"])

    print("Running:", " ".join(cfg_cmd))
    r = subprocess.run(cfg_cmd, check=False)
    if r.returncode != 0:
        return r.returncode

    build_cmd = ["cmake", "--build", str(BUILD_DIR), "--config", "Release"]
    print("Running:", " ".join(build_cmd))
    r = subprocess.run(build_cmd, check=False)
    return r.returncode


if __name__ == "__main__":
    raise SystemExit(main())
