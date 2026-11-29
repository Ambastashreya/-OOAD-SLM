import fitz

pdf_path = "data/ooad_book.pdf"
output_path = "data/ooad_corpus.txt"

pdf = fitz.open(pdf_path)

print(f"Total pages: {len(pdf)}")

with open(output_path, "w", encoding="utf-8") as output_file:
    for page_number, page in enumerate(pdf):
        text = page.get_text()
        output_file.write(text + "\n")

        print(f"Processed page {page_number + 1}/{len(pdf)}")

pdf.close()

print("Text extraction complete!")