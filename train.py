import os
import argparse
import torch
import torch.optim as optim
from torch import nn
from tqdm import tqdm
from transformers import set_seed
from datasets import load_dataset

from dataset import get_dataloaders
from model import build_model


def parse_args():
    parser = argparse.ArgumentParser(description="Train Llama for Pokemon pixel generation")
    parser.add_argument("--epochs",       type=int,   default=100,  help="Number of training epochs")
    parser.add_argument("--lr",           type=float, default=5e-4, help="Learning rate")
    parser.add_argument("--batch_size",   type=int,   default=16,   help="Batch size")
    parser.add_argument("--weight_decay", type=float, default=0.1,  help="Weight decay for AdamW")
    parser.add_argument("--save_dir",     type=str,   default="checkpoints", help="Directory to save checkpoints")
    parser.add_argument("--seed",         type=int,   default=0,    help="Random seed")
    return parser.parse_args()


def save_model(model, optimizer, epoch, loss, save_dir, filename="best_model.pth"):
    save_path = os.path.join(save_dir, filename)
    torch.save({
        'epoch': epoch + 1,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': loss,
    }, save_path)
    print(f"Model saved at {save_path} (Loss: {loss:.4f}, Epoch: {epoch + 1})")


def main():
    args = parse_args()
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    print("Loading dataset...")
    pokemon_dataset = load_dataset("lca0503/ml2025-hw4-pokemon")
    colormap = list(load_dataset("lca0503/ml2025-hw4-colormap")["train"]["color"])
    num_classes = len(colormap)
    print(f"Number of classes: {num_classes}")

    train_dataloader, dev_dataloader, _ = get_dataloaders(pokemon_dataset, args.batch_size)

    model, config = build_model(num_classes=num_classes)
    model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    os.makedirs(args.save_dir, exist_ok=True)
    best_loss = float('inf')

    for epoch in range(args.epochs):
        model.train()
        epoch_loss = 0
        for input_ids, labels in tqdm(train_dataloader, desc=f"Epoch {epoch+1}/{args.epochs} [Train]"):
            input_ids, labels = input_ids.to(device), labels.to(device)
            outputs = model(input_ids=input_ids).logits.view(-1, config.vocab_size)
            labels  = labels.view(-1)
            loss = criterion(outputs, labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()

        avg_epoch_loss = epoch_loss / len(train_dataloader)
        print(f"Epoch {epoch+1}/{args.epochs} | Loss: {avg_epoch_loss:.4f}")

        model.eval()
        total_accuracy = 0
        num_batches = 0
        with torch.no_grad():
            for inputs, labels in tqdm(dev_dataloader, desc=f"Epoch {epoch+1}/{args.epochs} [Eval]"):
                inputs, labels = inputs.to(device), labels.to(device)
                attention_mask = torch.ones_like(inputs)
                generated_outputs = model.generate(inputs, attention_mask=attention_mask, max_length=400)
                generated_outputs = generated_outputs[:, -160:]
                accuracy = (generated_outputs == labels).float().mean().item()
                total_accuracy += accuracy
                num_batches += 1

        avg_accuracy = total_accuracy / num_batches
        print(f"Epoch {epoch+1}/{args.epochs} | Reconstruction Accuracy: {avg_accuracy:.4f}")

        if avg_epoch_loss < best_loss:
            best_loss = avg_epoch_loss
            save_model(model, optimizer, epoch, best_loss, args.save_dir)


if __name__ == "__main__":
    main()