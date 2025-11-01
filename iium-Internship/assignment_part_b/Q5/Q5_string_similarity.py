"""
Q5: Advanced String Similarity Analysis System

🎯 What this program does:
This program compares two text strings to determine how similar they are.
Uses Needleman-Wunsch sequence alignment for optimal matching.
Generates detailed reports and handles assignment-folder structure.

Author: Computer Vision Assignment
Date: 2024
"""

import os  # For file and directory operations

# ========================================
# NEEDLEMAN-WUNSCH SEQUENCE ALIGNMENT ALGORITHM
# ========================================

def needleman_wunsch(str1: str, str2: str, match_score=1, mismatch_penalty=-1, gap_penalty=-1):
    m, n = len(str1), len(str2)
    score = [[0] * (n + 1) for _ in range(m + 1)]

    # Initialize first row and column
    for i in range(m + 1):
        score[i][0] = i * gap_penalty
    for j in range(n + 1):
        score[0][j] = j * gap_penalty

    # Fill scoring matrix
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            match = score[i - 1][j - 1] + (match_score if str1[i - 1] == str2[j - 1] else mismatch_penalty)
            delete = score[i - 1][j] + gap_penalty
            insert = score[i][j - 1] + gap_penalty
            score[i][j] = max(match, delete, insert)

    # Traceback to build aligned strings
    aligned1, aligned2 = "", ""
    i, j = m, n
    while i > 0 and j > 0:
        current = score[i][j]
        match_here = score[i - 1][j - 1] + (match_score if str1[i - 1] == str2[j - 1] else mismatch_penalty)
        if current == match_here:
            aligned1 = str1[i - 1] + aligned1
            aligned2 = str2[j - 1] + aligned2
            i -= 1
            j -= 1
        elif current == score[i - 1][j] + gap_penalty:
            aligned1 = str1[i - 1] + aligned1
            aligned2 = "-" + aligned2
            i -= 1
        else:
            aligned1 = "-" + aligned1
            aligned2 = str2[j - 1] + aligned2
            j -= 1
    while i > 0:
        aligned1 = str1[i - 1] + aligned1
        aligned2 = "-" + aligned2
        i -= 1
    while j > 0:
        aligned1 = "-" + aligned1
        aligned2 = str2[j - 1] + aligned2
        j -= 1

    return aligned1, aligned2


# ========================================
# STRING COMPARISON AND ANALYSIS
# ========================================

def compare_strings(str1: str, str2: str, use_alignment=True):
    if use_alignment:
        str1, str2 = needleman_wunsch(str1, str2)
    else:
        max_len = max(len(str1), len(str2))
        str1 = str1.ljust(max_len, '-')
        str2 = str2.ljust(max_len, '-')

    matches = 0
    comparison_lines = []
    for i in range(len(str1)):
        c1, c2 = str1[i], str2[i]
        status = "✓ MATCH" if c1 == c2 else "✗ MISMATCH"
        if c1 == c2:
            matches += 1
        comparison_lines.append(f"Position {i+1:2d}: '{c1}' vs '{c2}' → {status}")

    total_positions = len(str1)
    mismatches = total_positions - matches
    similarity_percentage = (matches / total_positions) * 100

    return similarity_percentage, matches, mismatches, comparison_lines


# ========================================
# UNIQUE FILENAME GENERATOR
# ========================================

def get_unique_filename(folder: str, base_name: str = "Q5_report", ext: str = ".txt") -> str:
    filename = os.path.join(folder, base_name + ext)
    counter = 1
    while os.path.exists(filename):
        filename = os.path.join(folder, f"{base_name}_{counter}{ext}")
        counter += 1
    return filename


# ========================================
# MAIN PROGRAM
# ========================================

def main():
    print("="*60)
    print("🔤 STRING SIMILARITY ANALYSIS SYSTEM")
    print("="*60)

    # Step 1: Output folder relative to assignment folder
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))  # assignment_part_b folder
    result_path = os.path.join(BASE_DIR, "..", "result", "Q5")
    os.makedirs(result_path, exist_ok=True)

    # Step 2: Get user input
    while True:
        str1 = input("Enter first string (6–10 chars): ").strip()
        if 6 <= len(str1) <= 10:
            break
        print("Invalid input. Length must be 6–10 characters.")
    while True:
        str2 = input("Enter second string (6–10 chars): ").strip()
        if 6 <= len(str2) <= 10:
            break
        print("Invalid input. Length must be 6–10 characters.")

    # Step 3: Compare strings
    similarity, matches, mismatches, details = compare_strings(str1, str2, use_alignment=True)

    # Step 4: Save detailed report
    output_file = get_unique_filename(result_path)
    with open(output_file, "w", encoding="utf-8") as f:
        f.write("STRING SIMILARITY ANALYSIS REPORT\n")
        f.write("="*50 + "\n\n")
        f.write(f"String 1: '{str1}'\n")
        f.write(f"String 2: '{str2}'\n\n")
        f.write(f"Total Matches: {matches}\n")
        f.write(f"Total Mismatches: {mismatches}\n")
        f.write(f"Similarity Percentage: {similarity:.2f}%\n\n")
        f.write("DETAILED COMPARISON:\n")
        for line in details:
            f.write(line + "\n")
        f.write("\nAlgorithm: Needleman-Wunsch Global Sequence Alignment\n")
        f.write("Scoring: Match=+1, Mismatch=-1, Gap=-1\n")

    # Step 5: Display results
    print(f"\nSimilarity: {similarity:.2f}%")
    print(f"Matches: {matches} | Mismatches: {mismatches}")
    print(f"Report saved at: {output_file}")


# ENTRY POINT
if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nProgram interrupted by user.")
