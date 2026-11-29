import re

input_path = "data/ooad_corpus.txt"
output_path = "data/ooad_clean.txt"

with open(input_path, "r", encoding="utf-8") as file:
    text = file.read()

# Fix common PDF extraction artifacts
replacements = {
    "ï¬�": "fi",
    "ï¬‚": "fl",
    "â€œ": '"',
    "â€": '"',
    "â€™": "'",
    "â€“": "-",
    "â€”": "-"
}

for wrong, correct in replacements.items():
    text = text.replace(wrong, correct)

# Remove excessive spaces/tabs
text = re.sub(r"[ \t]+", " ", text)

# Remove too many blank lines
text = re.sub(r"\n{3,}", "\n\n", text)

with open(output_path, "w", encoding="utf-8") as file:
    file.write(text)

print("Cleaning complete!")
print(f"Characters in cleaned corpus: {len(text):,}")