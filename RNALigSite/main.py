import argparse
from pathlib import Path

import torch

from config import Config


def main():
    parser = argparse.ArgumentParser(
        description="RNALigSite: interaction and binding-site prediction on random splits."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    train_parser = commands.add_parser("train", help="Train all 13 LSE candidates.")
    eval_parser = commands.add_parser("evaluate", help="Select and evaluate an ensemble.")

    for command_parser, default_workers in [(train_parser, 8), (eval_parser, 0)]:
        command_parser.add_argument("--dataset", required=True, choices=("robin", "biosensor"))
        command_parser.add_argument(
            "--supervision", choices=("weak", "supervised"), default="weak",
            help="Site supervision protocol (default: weak).",
        )
        command_parser.add_argument("--data-dir", type=Path, default=Path("data/dataset"))
        command_parser.add_argument("--features-dir", type=Path, default=Path("data/features"))
        command_parser.add_argument(
            "--run-dir", type=Path,
            help="Default: runs/<dataset>_random, with a _supervised suffix for supervised runs.",
        )
        command_parser.add_argument("--device", default="auto", help="auto, cpu, cuda or cuda:N")
        command_parser.add_argument("--workers", type=int, default=default_workers)

    eval_parser.add_argument("--checkpoint-dir", type=Path, help="Read candidates from this directory.")

    args = parser.parse_args()
    if args.workers < 0:
        parser.error("--workers must be non-negative")
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        device = torch.device(device)
    except RuntimeError as exc:
        parser.error(str(exc))
    if device.type not in {"cpu", "cuda"}:
        parser.error("--device must be cpu, cuda or cuda:N")
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Use --device cpu or install a CUDA-enabled PyTorch build.")
    if device.type == "cuda" and device.index is not None and device.index >= torch.cuda.device_count():
        parser.error(f"CUDA device {device.index} is not visible.")

    suffix = "_supervised" if args.supervision == "supervised" else ""
    cfg = Config(
        dataset=args.dataset,
        data_dir=args.data_dir,
        features_dir=args.features_dir,
        run_dir=args.run_dir or Path("runs") / f"{args.dataset}_random{suffix}",
        device=device,
        num_workers=args.workers,
        supervision=args.supervision,
    )
    for path in (cfg.struct_h5_path, cfg.struct_3d_h5_path):
        if not path.is_file():
            parser.error(f"Missing feature file: {path}")

    try:
        if args.command == "train":
            from train import train

            train(cfg)
        else:
            from evaluate import evaluate

            evaluate(cfg, args.checkpoint_dir or cfg.checkpoint_dir)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
