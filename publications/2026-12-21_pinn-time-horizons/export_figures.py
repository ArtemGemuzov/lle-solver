"""Из корня: .venv/Scripts/python publications/2026-12-21_pinn-time-horizons/export_figures.py"""

import base64
import json
from pathlib import Path

DIRECTORY = Path(__file__).resolve().parent
EXPERIMENTS = DIRECTORY.parent.parent / "experiments"

# Номера ячеек и выходов отсчитываются с нуля.
FIGURES = {
    "06_pinn-rad-sampling": {
        "rad-density": (13, 0),
        "rad-t5": (20, 0),
        "rad-horizons": (28, 0),
    },
    "07_pinn-spatial-harmonics": {
        "harmonics-error": (4, 0),
    },
    "08_pasquazi-validation": {
        "pasquazi-dynamics": (7, 1),
        "pasquazi-sign": (15, 1),
        "pasquazi-supermodes": (21, 0),
    },
    "09_pinn-error-dynamics": {
        "error-peaks": (6, 1),
        "error-phase": (4, 0),
        "error-ab": (20, 0),
        "error-hard": (24, 0),
    },
    "10_pinn-time-transfer": {
        "transfer-t7": (13, 2),
        "transfer-forecast": (33, 3),
        "transfer-slices": (36, 1),
    },
    "11_pinn-pulse-parameters": {
        "parameters-projections": (9, 0),
        "parameters-maps": (9, 1),
        "parameters-checkpoints": (12, 0),
    },
    "12_pinn-training-strategies": {
        "strategies-error": (3, 2),
        "strategies-profiles": (3, 3),
        "strategies-training": (6, 1),
    },
    "13_pinn-multisoliton": {
        "two-first-dynamics": (5, 0),
        "two-short-horizons": (11, 0),
        "two-profiles": (13, 2),
    },
}


def main() -> None:
    output_dir = DIRECTORY / "figures"
    output_dir.mkdir(exist_ok=True)
    for experiment, figures in FIGURES.items():
        notebook = EXPERIMENTS / experiment / f"{experiment.split('_', 1)[1]}.ipynb"
        cells = json.loads(notebook.read_text(encoding="utf-8"))["cells"]
        for name, (cell_index, output_index) in figures.items():
            try:
                encoded = cells[cell_index]["outputs"][output_index]["data"][
                    "image/png"
                ]
            except (IndexError, KeyError) as error:
                raise ValueError(
                    f"Missing PNG for {name} in {notebook.name}"
                ) from error
            image = base64.b64decode("".join(encoded), validate=True)
            (output_dir / f"{name}.png").write_bytes(image)


if __name__ == "__main__":
    main()
