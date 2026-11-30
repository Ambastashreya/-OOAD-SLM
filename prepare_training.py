import torch
from tokenizers import Tokenizer

# Load our tokenizer
tokenizer = Tokenizer.from_file("data/tokenizer.json")

# Load cleaned OOAD book
with open("data/ooad_clean_v2.txt", "r", encoding="utf-8") as file:
    text = file.read()

# Convert entire book into token IDs
encoded = tokenizer.encode(text)
token_ids = encoded.ids

print("Total tokens:", len(token_ids))

# Convert IDs into a PyTorch tensor
data = torch.tensor(token_ids, dtype=torch.long)

# 90% training, 10% validation
split = int(0.9 * len(data))

train_data = data[:split]
val_data = data[split:]

# Save them
torch.save(train_data, "data/train_data.pt")
torch.save(val_data, "data/val_data.pt")

print("Training tokens:", len(train_data))
print("Validation tokens:", len(val_data))
print("Training data prepared!")