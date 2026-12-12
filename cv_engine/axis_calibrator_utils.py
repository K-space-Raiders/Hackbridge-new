"""Helper utilities for font discovery in BuiltinChartOCR."""

from pathlib import Path
import matplotlib


def find_font_path() -> str:
    mpl_font = Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSans.ttf"
    if mpl_font.exists():
        return str(mpl_font)
    for candidate in [
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/SFNS.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]:
        if Path(candidate).exists():
            return candidate
    raise FileNotFoundError("Could not locate a TrueType font for BuiltinChartOCR.")
