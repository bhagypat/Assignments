"""Finds the project folders, so the scripts work wherever the project is saved.

Expected layout:   <project>/data/   (the 3 original CSV files)
                   <project>/code/   (the scripts, with this 'common' folder inside)
Generated files go to <project>/data/processed/.
"""
from pathlib import Path

CSV = "Hospitality_Tourism.csv"


def data_dir():
    """Folder holding the three original CSV files."""
    here = Path(__file__).resolve()                       # .../code/common/paths.py
    search = [here.parents[2] / "data", here.parents[1] / "data", Path.cwd() / "data", Path.cwd().parent / "data"]
    for folder in search:
        if (folder / CSV).exists():
            return folder
    raise FileNotFoundError(
        f"Could not find {CSV}. Looked in:\n  " + "\n  ".join(str(f) for f in search)
        + "\nPut the three Domain 15 CSV files in a folder called 'data' at the top of the project.")


def processed_dir():
    """Folder for files our scripts generate (created if missing)."""
    folder = data_dir() / "processed"
    folder.mkdir(exist_ok=True)
    return folder
