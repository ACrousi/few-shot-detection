"""Run text-guided object detection and DINOv3 gallery recognition."""

import argparse
import os
from pathlib import Path
import sys

from dinov3_cases.platforms import MODEL_PROFILES, deployment_configs
from dinov3_cases.runtime import CASES_DIR


def main():
    parser = argparse.ArgumentParser(
        description="Run text-guided detection and DINOv3 recognition."
    )
    if any(arg == "--mode" or arg.startswith("--mode=") for arg in sys.argv[1:]):
        parser.error('--mode has been removed; select APP_PLATFORM or ROS platform_config')
    parser.add_argument("--profile", choices=MODEL_PROFILES, help="Model selection (Intel: efficient only)")
    args, extra_args = parser.parse_known_args()
    workspace = Path(__file__).resolve().parent
    config = workspace / "config" / "dinov3_cases.yaml"
    try:
        _, override = deployment_configs(args.profile)
    except ValueError as error:
        parser.error(str(error))
    if extra_args[:1] == ["--ros-args"]:
        extra_args = extra_args[1:]
    if override:
        extra_args = ["-p", f"platform_config:={override}", *extra_args]
    os.execv(
        sys.executable,
        [
            sys.executable,
            "-u",
            "-m",
            "dinov3_cases.ros.node",
            "--ros-args",
            "--params-file",
            str(config),
            "-p",
            f"cases_dir:={CASES_DIR}",
            *extra_args,
        ],
    )


if __name__ == "__main__":
    main()
