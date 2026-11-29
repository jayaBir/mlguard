"""Run one local Uvicorn worker with MLGuard serving settings."""

import argparse
from pathlib import Path

import uvicorn

from mlguard.serving.app import create_app
from mlguard.serving.config import load_settings


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    settings = load_settings(parser.parse_args().config)
    uvicorn.run(
        create_app(settings),
        host=settings.host,
        port=settings.port,
        workers=1,
        access_log=False,
        proxy_headers=False,
    )


if __name__ == "__main__":
    main()
