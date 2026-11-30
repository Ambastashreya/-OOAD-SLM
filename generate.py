from pathlib import Path

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from model.gpt import OOADGPT


# =========================================================
# SETUP
# =========================================================

ROOT = Path(__file__).resolve().parent
device = "cuda" if torch.cuda.is_available() else "cpu"

print("Device:", device)


# =========================================================
# LOAD TOKENIZER
# =========================================================

tokenizer = Tokenizer.from_file(
    str(ROOT / "data/tokenizer.json")
)


# =========================================================
# LOAD TRAINED MODEL
# =========================================================

model = OOADGPT(
    vocab_size=8000,
    embedding_dim=128,
    max_seq_len=128,
    num_heads=4,
    num_layers=4
).to(device)

model.load_state_dict(
    torch.load(
        ROOT / "model/best_ooad_gpt.pt",
        map_location=device
    )
)

model.eval()

print("Best trained model loaded!")


# =========================================================
# GENERATE TEXT
# =========================================================

def generate(
    prompt,
    max_new_tokens=50,
    temperature=0.7,
    top_k=40
):

    token_ids = tokenizer.encode(prompt).ids

    x = torch.tensor(
        [token_ids],
        dtype=torch.long,
        device=device
    )

    with torch.no_grad():

        for _ in range(max_new_tokens):

            x_input = x[:, -128:]

            logits = model(x_input)

            # Get prediction for next token
            next_token_logits = logits[:, -1, :]

            # Control randomness
            next_token_logits = (
                next_token_logits / temperature
            )

            # Keep only Top-K predictions
            values, indices = torch.topk(
                next_token_logits,
                top_k
            )

            probabilities = F.softmax(
                values,
                dim=-1
            )

            # Sample from Top-K
            selected = torch.multinomial(
                probabilities,
                num_samples=1
            )

            next_token = indices.gather(
                -1,
                selected
            )

            # Add predicted token
            x = torch.cat(
                [x, next_token],
                dim=1
            )

    return tokenizer.decode(x[0].tolist())


# =========================================================
# INTERACTIVE TESTING
# =========================================================

while True:

    prompt = input(
        "\nEnter OOAD prompt (or 'exit'): "
    )

    if prompt.lower() == "exit":
        break

    print("\nGenerated text:")
    print(generate(prompt))