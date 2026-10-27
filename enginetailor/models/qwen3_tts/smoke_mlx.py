"""CPU-only syntax and public-entry checks; never hardware qualification."""
import ast
from pathlib import Path


def main():
    root = Path(__file__).parent
    paths = list((root / "mlx").glob("*.py")) + [root / name for name in (
        "run_mlx.py", "bench_mlx.py", "profile_mlx.py", "gate_mlx.py", "smoke_mlx.py")]
    for path in paths:
        tree = ast.parse(path.read_text(), filename=str(path))
        for node in ast.walk(tree):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""] if isinstance(node, ast.ImportFrom) else []
            if any(name.split(".")[0] == "torch" for name in names):
                raise RuntimeError(f"Direct Torch dependency in MLX execution closure: {path}")
    print(f"MLX CPU structure check completed for {len(paths)} files; no hardware or audio qualification")


if __name__ == "__main__":
    main()
