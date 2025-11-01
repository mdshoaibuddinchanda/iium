# Q5: Advanced String Similarity Analysis

## 🎯 Overview
Implements the Needleman-Wunsch global sequence alignment algorithm for precise string similarity analysis. Originally developed for bioinformatics, this algorithm provides optimal character-by-character comparison with gap handling.

## 🧬 Algorithm Background

### Needleman-Wunsch Algorithm
- **Origin**: Bioinformatics sequence alignment (1970)
- **Type**: Dynamic programming approach
- **Purpose**: Find optimal global alignment between two sequences
- **Applications**: DNA/protein analysis, text comparison, spell checking

### Scoring System
```python
match_score = +1      # Identical characters
mismatch_penalty = -1 # Different characters  
gap_penalty = -1      # Missing characters (insertions/deletions)
```

## 🔬 Technical Implementation

### Core Algorithm
1. **Matrix Initialization**: Create scoring matrix with gap penalties
2. **Matrix Filling**: Dynamic programming to find optimal scores
3. **Traceback**: Reconstruct optimal alignment path
4. **Similarity Calculation**: Convert alignment score to percentage

### Example Alignment
```
Input Strings:
String 1: "6798564"
String 2: "1245458"

Optimal Alignment:
6798564
1245458

Detailed Comparison:
Position 1: '6' vs '1' → ✗ MISMATCH
Position 2: '7' vs '2' → ✗ MISMATCH  
Position 3: '9' vs '4' → ✗ MISMATCH
Position 4: '8' vs '5' → ✗ MISMATCH
Position 5: '5' vs '4' → ✗ MISMATCH
Position 6: '6' vs '5' → ✗ MISMATCH
Position 7: '4' vs '8' → ✗ MISMATCH

Result: 0% similarity (0 matches, 7 mismatches)
```

## 📊 Features

### Analysis Capabilities
- ✅ **Global Alignment**: Considers entire string length
- ✅ **Gap Handling**: Manages insertions and deletions
- ✅ **Detailed Reports**: Position-by-position comparison
- ✅ **Percentage Scoring**: Intuitive similarity metrics
- ✅ **File Output**: Persistent result storage

### Report Generation
```
STRING SIMILARITY ANALYSIS REPORT
==================================================

String 1: '6798564'
String 2: '1245458'

Total Matches: 0
Total Mismatches: 7
Similarity Percentage: 0.00%

DETAILED COMPARISON:
Position 1: '6' vs '1' → ✗ MISMATCH
Position 2: '7' vs '2' → ✗ MISMATCH
...

Algorithm: Needleman-Wunsch Global Sequence Alignment
Scoring: Match=+1, Mismatch=-1, Gap=-1
```

## 🎮 Usage

### Interactive Mode
```bash
python Q5_string_similarity.py
```

**Input Requirements**:
- String length: 6-10 characters
- Any alphanumeric characters supported
- Case-sensitive comparison

### Automatic Features
- **Unique Filenames**: Prevents report overwrites
- **Result Storage**: Saved to `result/Q5/` folder
- **Progress Feedback**: Real-time similarity calculation

## 📈 Applications

### Real-world Use Cases
- **License Plate Matching**: Vehicle identification systems
- **DNA Sequence Analysis**: Genetic research applications
- **Spell Checking**: Text correction algorithms
- **Data Deduplication**: Database cleanup operations
- **Plagiarism Detection**: Academic integrity systems

### Algorithm Advantages
- **Optimal Results**: Guaranteed best alignment
- **Gap Tolerance**: Handles missing characters
- **Symmetric**: Same result regardless of input order
- **Mathematically Sound**: Based on dynamic programming

## 🔬 Technical Validation

### Test Cases
```python
# Perfect Match
compare_strings("HELLO", "HELLO")  # 100% similarity

# Partial Match  
compare_strings("HELLO", "HALLO")  # 80% similarity (4/5 matches)

# No Match
compare_strings("ABCDE", "FGHIJ")  # 0% similarity

# Different Lengths
compare_strings("ABC", "ABCDE")    # Handles gaps appropriately
```

### Performance Characteristics
- **Time Complexity**: O(m × n) where m, n are string lengths
- **Space Complexity**: O(m × n) for scoring matrix
- **Accuracy**: 100% optimal alignment guaranteed

## 📁 Output Structure
```
result/Q5/
├── Q5_report_1.txt    # First comparison
├── Q5_report_2.txt    # Second comparison
├── Q5_report_3.txt    # Third comparison
└── ...                # Subsequent reports
```

## 🚀 Advanced Features
- **Batch Processing**: Multiple string comparisons
- **Custom Scoring**: Adjustable match/mismatch penalties
- **Export Formats**: Text reports with detailed breakdowns
- **Educational Value**: Clear algorithm demonstration