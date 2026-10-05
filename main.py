import sys
from pathlib import Path

from config import DATA_DIR
from src.pipeline import (
    process_single_file,
    process_all_participants,
)


if __name__ == "__main__":

    # No argument process everyone
    if len(sys.argv) == 1:

        process_all_participants()

    # One argument process one participant
    elif len(sys.argv) == 2:

        participant_id = sys.argv[1]

        input_file = (
            DATA_DIR / f"{participant_id}.txt"
        )

        if not input_file.exists():

            print(
                f"Participant file not found: "
                f"{input_file}"
            )

        else:

            process_single_file(input_file)

    else:

        print("Usage:")
        print("  python main.py")
        print("  python main.py 03")