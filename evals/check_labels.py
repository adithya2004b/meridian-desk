"""Validate every gold label against the OrderRequest schema."""
import sys
from pathlib import Path

from pydantic import ValidationError

from desk.schema import OrderRequest

LABELS = Path("evals/labels")
EMAILS = Path("data/emails")


def main() -> int:
    files = sorted(LABELS.glob("email_*.json"))
    errors = 0
    for f in files:
        if not (EMAILS / f.with_suffix(".txt").name).exists():
            print(f"{f.name}: no matching email in {EMAILS}")
            errors += 1
            continue
        try:
            OrderRequest.model_validate_json(f.read_text(encoding="utf-8"))
        except ValidationError as exc:
            print(f"{f.name}: INVALID\n{exc}\n")
            errors += 1
    print(f"{len(files)} label files, {errors} with errors")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
