"""Command-line entry point for the baseline training pipeline."""

import argparse
import logging
from pathlib import Path

from mlguard.config import ConfigError, load_config
from mlguard.governance.commands import add_commands, execute
from mlguard.logging_utils import configure_logging
from mlguard.pipeline import PipelineError, run_training

LOGGER = logging.getLogger("mlguard.cli")


def main(argv: list[str] | None = None) -> int:
    """Run the requested command and return a shell-compatible exit code."""
    parser = argparse.ArgumentParser(prog="mlguard", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train", help="Train and evaluate the baseline model")
    train.add_argument(
        "--config", type=Path, required=True, help="Path to the training YAML"
    )
    from mlguard.drift import commands as drift_commands

    add_commands(commands)
    drift_commands.add_commands(commands)
    args = parser.parse_args(argv)
    if args.command in drift_commands.COMMANDS:
        return drift_commands.run(args)
    if args.command != "train":
        with configure_logging():
            return execute(args)

    try:
        config = load_config(args.config)
    except ConfigError as exc:
        with configure_logging():
            LOGGER.error(
                "Failed to load configuration: %s", exc, extra={"stage": "config"}
            )
        return 1

    with configure_logging(config.logging_level):
        LOGGER.info("Loaded configuration %s", args.config, extra={"stage": "config"})
        try:
            result = run_training(config)
        except PipelineError:
            return 1
    print(result.artifact_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
