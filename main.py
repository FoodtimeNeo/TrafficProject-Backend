"""YoLoEx server entrypoint."""

from __future__ import annotations

import logging

import uvicorn

from yolobase.api import create_app
from yolobase.config import load_config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)

cfg = load_config()
app = create_app(cfg)


if __name__ == "__main__":
    uvicorn.run(app, host=cfg.server.host, port=cfg.server.port, log_level="info")
