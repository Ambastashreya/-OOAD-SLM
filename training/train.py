import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

# =========================================================
# PROJECT PATH
# =========================================================

ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT))

from model.gpt import OOADGPT


# =========================================================
# CONFIGURATION
# =========================================================

BATCH_SIZE = 16
SEQ_LEN = 128
LEARNING_RATE = 3e-4

TRAINING_STEPS = 5000
EVAL_INTERVAL = 250
CHECKPOINT_INTERVAL = 1000

device = "cuda" if torch.cuda.is_available() else "cpu"

print("=" * 55)
print("OOAD SMALL LANGUAGE MODEL TRAINING")
print("=" * 55)

print("Device:", device)

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))


# =========================================================
# LOAD DATA
# =========================================================

train_data = torch.load(
    ROOT / "data/train_data.pt"
)

val_data = torch.load(
    ROOT / "data/val_data.pt"
)

print("Training tokens:", len(train_data))
print("Validation tokens:", len(val_data))


# =========================================================
# CREATE BATCH
# =========================================================

def get_batch(data):

    starts = torch.randint(
        0,
        len(data) - SEQ_LEN - 1,
        (BATCH_SIZE,)
    )

    x = torch.stack([
        data[i:i + SEQ_LEN]
        for i in starts
    ])

    y = torch.stack([
        data[i + 1:i + SEQ_LEN + 1]
        for i in starts
    ])

    return x.to(device), y.to(device)


# =========================================================
# CREATE OUR SLM
# =========================================================

model = OOADGPT(
    vocab_size=8000,
    embedding_dim=128,
    max_seq_len=SEQ_LEN,
    num_heads=4,
    num_layers=4
).to(device)

parameter_count = sum(
    p.numel()
    for p in model.parameters()
)

print(f"Model parameters: {parameter_count:,}")


# =========================================================
# OPTIMIZER
# =========================================================

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE
)


# =========================================================
# VALIDATION
# =========================================================

def calculate_validation_loss():

    model.eval()

    with torch.no_grad():

        x, y = get_batch(val_data)

        logits = model(x)

        loss = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            y.reshape(-1)
        )

    return loss.item()


# =========================================================
# TRAINING
# =========================================================

best_val_loss = float("inf")

start_time = time.time()

print("\nTraining started...\n")


for step in range(1, TRAINING_STEPS + 1):

    model.train()

    x, y = get_batch(train_data)

    # Forward pass
    logits = model(x)

    # Next-token prediction loss
    loss = F.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        y.reshape(-1)
    )

    # Clear old gradients
    optimizer.zero_grad()

    # Backpropagation
    loss.backward()

    # Update model weights
    optimizer.step()


    # =====================================================
    # EVALUATION
    # =====================================================

    if step % EVAL_INTERVAL == 0:

        val_loss = calculate_validation_loss()

        elapsed = time.time() - start_time

        seconds_per_step = elapsed / step

        remaining_steps = TRAINING_STEPS - step

        eta_seconds = seconds_per_step * remaining_steps

        eta_minutes = eta_seconds / 60

        print(
            f"Step {step:4d}/{TRAINING_STEPS} | "
            f"Train Loss: {loss.item():.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"ETA: {eta_minutes:.1f} min"
        )


        # =================================================
        # SAVE BEST MODEL
        # =================================================

        if val_loss < best_val_loss:

            best_val_loss = val_loss

            torch.save(
                model.state_dict(),
                ROOT / "model/best_ooad_gpt.pt"
            )

            print(
                f"  -> Best model saved "
                f"(Val Loss: {best_val_loss:.4f})"
            )


    # =====================================================
    # PERIODIC CHECKPOINT
    # =====================================================

    if step % CHECKPOINT_INTERVAL == 0:

        checkpoint_path = (
            ROOT /
            f"model/checkpoint_{step}.pt"
        )

        torch.save(
            {
                "step": step,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "train_loss": loss.item()
            },
            checkpoint_path
        )

        print(
            f"  -> Checkpoint saved: "
            f"checkpoint_{step}.pt"
        )


# =========================================================
# SAVE FINAL MODEL
# =========================================================

torch.save(
    model.state_dict(),
    ROOT / "model/final_ooad_gpt.pt"
)

total_time = (
    time.time() - start_time
) / 60

print("\n" + "=" * 55)
print("TRAINING COMPLETE")
print("=" * 55)

print(f"Total training time: {total_time:.1f} minutes")
print(f"Best validation loss: {best_val_loss:.4f}")

print("\nSaved:")
print("model/best_ooad_gpt.pt")
print("model/final_ooad_gpt.pt")
print("checkpoints at every 1000 steps")