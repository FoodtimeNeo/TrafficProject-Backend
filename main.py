"""YoLoEx server entrypoint."""

from __future__ import annotations

import argparse
import logging
import os

import uvicorn

from yolobase.api import create_app
from yolobase.config import load_config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)


def _resolve_config_path() -> str | None:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--config", default=None)
    args, _ = parser.parse_known_args()
    return args.config or os.environ.get("YOLOEX_CONFIG") or None


cfg = load_config(_resolve_config_path())
app = create_app(cfg)


if __name__ == "__main__":
    uvicorn.run(app, host=cfg.server.host, port=cfg.server.port, log_level="info")
