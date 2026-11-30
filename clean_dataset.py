from pathlib import Path
import re

# =========================================================
# PATHS
# =========================================================

ROOT = Path(__file__).resolve().parent

input_file = ROOT / "data/ooad_clean.txt"
output_file = ROOT / "data/ooad_clean_v2.txt"


# =========================================================
# LOAD ORIGINAL DATA
# =========================================================

text = input_file.read_text(
    encoding="utf-8",
    errors="ignore"
)

print("Original characters:", len(text))


# =========================================================
# KEEP ACTUAL BOOK CONTENT
# =========================================================

# Start from Chapter 1
start_marker = "Introduction"

start = text.find(start_marker)

if start != -1:
    text = text[start:]


# =========================================================
# REMOVE COMMON TEXTBOOK NOISE
# =========================================================

# Remove standalone page numbers
text = re.sub(
    r"(?m)^\s*\d+\s*$",
    "",
    text
)

# Remove repeated chapter page headings
text = re.sub(
    r"(?m)^Chapter \d+\s*/.*$",
    "",
    text
)

# Remove figure labels
text = re.sub(
    r"(?m)^Figure\s+\d+\.\d+.*$",
    "",
    text
)

# Remove URLs
text = re.sub(
    r"https?://\S+|www\.\S+",
    "",
    text
)

# Remove ISBN lines
text = re.sub(
    r"(?im)^.*ISBN.*$",
    "",
    text
)

# Remove excessive blank lines
text = re.sub(
    r"\n\s*\n+",
    "\n\n",
    text
)

# Fix words broken across lines:
# "object-\noriented" -> "object-oriented"
text = re.sub(
    r"-\s*\n\s*",
    "-",
    text
)

# Join ordinary wrapped lines
text = re.sub(
    r"(?<![.!?:])\n(?=[a-z])",
    " ",
    text
)


# =========================================================
# SAVE CLEANED VERSION
# =========================================================

text = text.strip()

output_file.write_text(
    text,
    encoding="utf-8"
)

print("Cleaned characters:", len(text))
print("\nSaved:")
print(output_file)