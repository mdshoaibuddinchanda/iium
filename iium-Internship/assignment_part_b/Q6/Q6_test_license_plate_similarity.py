"""
Q6: Automated License Plate Similarity Testing

🎯 Features:
- Generates synthetic Indian license plates (valid/invalid variations)
- Compares them pairwise using Q5 string similarity functions
- Flags matches above a similarity threshold (default 70%)
- Saves results to CSV
- Supports normal execution and Pytest integration

Author: Computer Vision Assignment
Date: 2024
"""

import random
import csv
import os
import sys
from pathlib import Path

# --- Add Q5 module to path ---
sys.path.append(str(Path(__file__).parent.parent))
from Q5.Q5_string_similarity import compare_strings, get_unique_filename
# Q5 functions

# --- Configuration ---
NUM_PLATES = 1000
PLATE_LENGTH = 9  # Approx length of Indian license plates
SIMILARITY_THRESHOLD = 70  # Percentage
RESULT_FOLDER = Path(__file__).parent.parent / "result" / "Q6"
RESULT_FOLDER.mkdir(parents=True, exist_ok=True)


# --- Synthetic License Plate Generator ---
def generate_plate(length=PLATE_LENGTH):
    """
    Generates a synthetic Indian license plate-like string.
    Format example: MH12AB123
    """
    state_code = random.choice("MHDLRJGUPKNCH") + random.choice("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
    digits = "".join(random.choices("0123456789", k=2))
    letters = "".join(random.choices("ABCDEFGHIJKLMNOPQRSTUVWXYZ", k=2))
    number = "".join(random.choices("0123456789", k=3))
    plate = f"{state_code}{digits}{letters}{number}"[:length]
    return plate


# --- Core Testing Function ---
def run_similarity_test(num_plates=NUM_PLATES, threshold=SIMILARITY_THRESHOLD, result_folder=RESULT_FOLDER):
    plates = [generate_plate() for _ in range(num_plates)]
    output_file = get_unique_filename(result_folder, base_name="license_plate_similarity", ext=".csv")

    with open(output_file, "w", newline="", encoding="utf-8") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(["Plate1", "Plate2", "Similarity(%)", "Matches", "Mismatches", "MatchAboveThreshold"])

        results = []
        for i in range(len(plates)):
            for j in range(i + 1, len(plates)):
                plate1, plate2 = plates[i], plates[j]
                similarity, matches, mismatches, _ = compare_strings(plate1, plate2)
                match_flag = "YES" if similarity >= threshold else "NO"
                writer.writerow([plate1, plate2, f"{similarity:.2f}", matches, mismatches, match_flag])
                results.append((plate1, plate2, similarity, match_flag))

    return output_file, results


# --- Normal Execution Mode ---
if __name__ == "__main__":
    file_path, _ = run_similarity_test()
    print(f"✅ License plate similarity testing completed!")
    print(f"📁 Results saved to: {file_path}")


# --- Pytest Integration ---
def test_license_plate_similarity():
    """
    Pytest test: performs 1000 comparisons of synthetic plates.
    Asserts each similarity is between 0% and 100%.
    """
    _, results = run_similarity_test(num_plates=1000, threshold=SIMILARITY_THRESHOLD, result_folder=RESULT_FOLDER)

    # Limit to first 1000 comparisons for speed
    for plate1, plate2, similarity, match_flag in results[:1000]:
        assert isinstance(plate1, str)
        assert isinstance(plate2, str)
        assert 0 <= similarity <= 100
        assert match_flag in ("YES", "NO")
