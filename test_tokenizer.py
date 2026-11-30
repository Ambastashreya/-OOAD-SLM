from tokenizers import Tokenizer

tokenizer = Tokenizer.from_file("data/tokenizer.json")

text = "Inheritance allows classes to share attributes."

encoded = tokenizer.encode(text)

print("Original:", text)
print("Tokens:", encoded.tokens)
print("Token IDs:", encoded.ids)

decoded = tokenizer.decode(encoded.ids)
print("Decoded:", decoded)