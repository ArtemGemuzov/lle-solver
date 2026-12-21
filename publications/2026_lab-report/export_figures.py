"""Из корня: .venv/Scripts/python publications/2026_lab-report/export_figures.py"""

import base64
import json
import shutil
import subprocess
import sys
from pathlib import Path

DIRECTORY = Path(__file__).resolve().parent
EXPERIMENTS = DIRECTORY.parent.parent / "experiments"

# Номера ячеек и выходов отсчитываются с нуля.
FIGURES = {
    "06_pinn-rad-sampling/pinn-rad-sampling.ipynb": {"f4": (13, 0)},
    "09_pinn-error-dynamics/pinn-error-dynamics.ipynb": {"f11": (6, 1)},
    "10_pinn-time-transfer/pinn-time-transfer.ipynb": {"f21": (36, 1), "f22": (33, 3)},
    "11_pinn-pulse-parameters/pinn-pulse-parameters.ipynb": {"f36": (9, 1)},
    "12_pinn-training-strategies/pinn-training-strategies.ipynb": {
        "f24": (3, 2),
        "f25": (3, 3),
    },
    "13_pinn-multisoliton/pinn-multisoliton.ipynb": {"f28": (11, 0), "f30": (13, 2)},
}


def main() -> None:
    presentation = DIRECTORY.parent / "2026-11-25_skoltech"
    outcome_map = presentation / "figures" / "outcomes.pdf"
    if not outcome_map.is_file():
        raise FileNotFoundError(
            f"Missing {outcome_map}. Generate it with the first two code cells "
            f"in {presentation / 'figures.ipynb'} using the local experiment 01 runs."
        )

    output_dir = DIRECTORY / "figures"
    output_dir.mkdir(exist_ok=True)
    for relative_path, figures in FIGURES.items():
        notebook = EXPERIMENTS / relative_path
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

    shutil.copyfile(outcome_map, output_dir / outcome_map.name)
    subprocess.run([sys.executable, str(DIRECTORY / "spectrum.py")], check=True)


if __name__ == "__main__":
    main()
