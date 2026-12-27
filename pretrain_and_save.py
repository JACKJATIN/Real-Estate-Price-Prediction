"""Build the Delhi model artifact and print a held-out evaluation report."""

import json

from real_estate.modeling import train_and_save


if __name__ == "__main__":
    report = train_and_save()
    print(json.dumps(report, indent=2))
