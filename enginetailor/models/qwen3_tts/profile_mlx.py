"""Instrument actual MLX phase boundaries; this is not a benchmark or gate."""
from .mlx.runtime import build_parser, run


def main():
    parser = build_parser()
    parser.set_defaults(profile=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
