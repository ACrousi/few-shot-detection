import argparse
import json
from pathlib import Path


def main():
    from dinov3_cases.platforms import MODEL_PROFILES, deployment_configs
    from dinov3_cases.runtime import PROJECT
    parser = argparse.ArgumentParser(description="Single-image few-shot detection (no ROS required)")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--profile", choices=MODEL_PROFILES, help="Model selection (Intel: efficient only)")
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--prompt", help="Override the configured SAM3 prompt")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    from few_shot_detection.standalone import open_pipeline, read_settings
    from dinov3_cases.recognition.settings import validate_settings
    from PIL import Image, ImageOps
    try:
        default, override = deployment_configs(args.profile)
    except ValueError as error:
        parser.error(str(error))
    settings = read_settings(args.config or default)
    if args.profile:
        settings["platform_config"] = PROJECT / override
    if args.prompt is not None:
        settings["prompt"] = validate_settings(args.prompt, settings["box_threshold"], settings["recognition_threshold"], 0)
    with Image.open(args.image) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    with open_pipeline(settings) as pipeline:
        result = {"runtime": pipeline.config["pipeline"], "image": str(args.image.resolve()),
                  "platform": pipeline.config["platform"], "size": list(image.size), "detections": pipeline.infer(image)}
    payload = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload + "\n")
    print(payload)


if __name__ == "__main__":
    main()
