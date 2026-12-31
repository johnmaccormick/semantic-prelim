"""Load and display data from an item metadata CSV file."""

import csv
from pathlib import Path


def main() -> None:
    csv_path = Path(__file__).parent / "item_metadata" / "items-10.csv"

    with csv_path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            obj = row["object"]
            size = row["size"]
            color = row["color"]
            shape = row["shape"]
            material = row["material"]

            print(
                f"The {obj} is {size}, {color}, {shape}, and made of {material}.")


if __name__ == "__main__":
    main()
