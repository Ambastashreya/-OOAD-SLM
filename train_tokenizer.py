from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import Whitespace

# Create an empty BPE tokenizer
tokenizer = Tokenizer(BPE(unk_token="[UNK]"))

# First split text around whitespace
tokenizer.pre_tokenizer = Whitespace()

# Tokens that have special meaning
trainer = BpeTrainer(
    vocab_size=8000,
    special_tokens=["[UNK]", "[PAD]", "[BOS]", "[EOS]"]
)

# Learn vocabulary from OUR OOAD book
tokenizer.train(
    files=["data/ooad_clean_v2.txt"],
    trainer=trainer
)

# Save trained tokenizer
tokenizer.save("data/tokenizer.json")

print("Tokenizer training complete!")
print("Vocabulary size:", tokenizer.get_vocab_size())