import subprocess
import sys
from pathlib import Path


def run(script: Path) -> None:
    print(f"Running {script}")
    subprocess.run([sys.executable, str(script)], check=True)


def main() -> None:
    script_dir = Path(__file__).resolve().parent
    run(script_dir / "build_figure2_radar_profiles.py")
    run(script_dir / "build_figure4_spearman_heatmaps.py")


if __name__ == "__main__":
    main()
