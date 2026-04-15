import os
import argparse
import torch
from tqdm import tqdm
from transformers import set_seed
from datasets import load_dataset

from dataset import get_dataloaders
from model import build_model


def parse_args():
    parser = argparse.ArgumentParser(description="Inference for Pokemon pixel generation")
    parser.add_argument("--checkpoint",  type=str, default="checkpoints/best_model.pth", help="Path to model checkpoint")
    parser.add_argument("--output_file", type=str, default="reconstructed_results.txt",  help="Output file path")
    parser.add_argument("--batch_size",  type=int, default=16,   help="Batch size")
    parser.add_argument("--seed",        type=int, default=0,    help="Random seed")
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    print("Loading dataset...")
    pokemon_dataset = load_dataset("lca0503/ml2025-hw4-pokemon")
    colormap = list(load_dataset("lca0503/ml2025-hw4-colormap")["train"]["color"])
    num_classes = len(colormap)

    _, _, test_dataloader = get_dataloaders(pokemon_dataset, args.batch_size)

    model, config = build_model(num_classes=num_classes)
    checkpoint = torch.load(args.checkpoint, weights_only=True, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    print(f"Loaded checkpoint from {args.checkpoint} (Epoch: {checkpoint['epoch']}, Loss: {checkpoint['loss']:.4f})")

    results = []
    with torch.no_grad():
        for inputs in tqdm(test_dataloader, desc="Generating outputs"):
            inputs = inputs.to(device)
            attention_mask = torch.ones_like(inputs)
            generated_outputs = model.generate(inputs, attention_mask=attention_mask, max_length=400)
            batch_results = generated_outputs.cpu().numpy().tolist()
            results.extend(batch_results)

    with open(args.output_file, "w") as f:
        for seq in results:
            f.write(" ".join(map(str, seq)) + "\n")

    print(f"Reconstructed results saved to {args.output_file} ({len(results)} sequences)")


if __name__ == "__main__":
    main()