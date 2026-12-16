"""Compare CV and VLM prediction files for a single line chart."""

import argparse
import json
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

from vlm_engine.scoring import read_tolerances

from .align import verify


def _write_report(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as temp:
        temp_path = Path(temp.name)
        try:
            temp.write(text)
            temp.close()
            temp_path.replace(path)
        finally:
            temp_path.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cv", type=Path, required=True, help="CV prediction JSON")
    parser.add_argument("--vlm", type=Path, required=True, help="VLM prediction JSON")
    parser.add_argument("--sample-id", help="ID shared by the two predictions")
    parser.add_argument("--calibration", type=Path, help="Optional tick file for scoring tolerances")
    parser.add_argument("--output", type=Path, help="Write JSON here (default: stdout)")
    args = parser.parse_args()
    paths = [p.resolve() for p in (args.cv, args.vlm, args.calibration, args.output) if p]
    if len(paths) != len(set(paths)):
        parser.error("predictions, calibration and output must have distinct paths")
    try:
        cv = json.loads(args.cv.read_text(encoding="utf-8"))
        vlm = json.loads(args.vlm.read_text(encoding="utf-8"))
        tolerances = read_tolerances(args.calibration) if args.calibration else None
        report = verify(cv, vlm, sample_id=args.sample_id, tolerances=tolerances)
        text = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
        if args.output:
            _write_report(args.output, text + "\n")
        else:
            print(text)
    except (OSError, ValueError, OverflowError) as exc:
        print(f"Verification failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
