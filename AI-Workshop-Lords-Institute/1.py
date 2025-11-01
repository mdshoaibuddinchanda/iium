from docx import Document
import pandas as pd

# Path to your docx file
doc_path = "Internship__Malaysian_trip A.Y 2025-2026 -CUTE -Final.docx"

# Load the document
doc = Document(doc_path)

# Extract table data
data = []
for table in doc.tables:
    for row in table.rows:
        cells = [cell.text.strip() for cell in row.cells]
        if any(cells):  # skip empty rows
            data.append(cells)

# Convert to dataframe
df = pd.DataFrame(data, columns=["SNO", "Name", "Passport", "Roll"])

# Remove header row and keep only numeric roll numbers
df = df[df["Roll"].str.isnumeric()]

# Define branch codes
branch_map = {
    "748": "CSM",
    "729": "AIML",
    "733": "CSE",
    "737": "IT",
    "750": "CSD",
    "751": "LSA"   # adjust if LSA uses another code
}

# Extract year & branch
df["Year"] = df["Roll"].str[4:6]  # e.g., 22, 23, 24, 25
df["BranchCode"] = df["Roll"].str[6:9]
df["Branch"] = df["BranchCode"].map(branch_map)

# Map year to names
year_map = {"22": "4th Year", "23": "3rd Year", "24": "2nd Year", "25": "1st Year"}
df["YearName"] = df["Year"].map(year_map)

# Filter known branches only
df = df[df["Branch"].notnull()]

# Define branch order
branch_order = ["CSM", "AIML", "CSE", "IT", "CSD", "LSA"]
df["BranchSort"] = df["Branch"].apply(lambda x: branch_order.index(x) if x in branch_order else 99)

# Sort by branch → year → roll number
df_sorted = df.sort_values(by=["BranchSort", "Year", "Roll"])

# Save to Excel with Passport included
output_path = "Sorted_Internship_Student_List_With_Passport.xlsx"
df_sorted[["Name", "Passport", "Roll", "Branch", "YearName"]].to_excel(output_path, index=False)

print("✅ File saved as:", output_path)
