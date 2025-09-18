# LCM Model Training Script

"""
train_lcm.py

Train the Large Concept Model (LCM) hybrid summarizer on legal document-summary pairs.
"""
import argparse
from generative_summarizer import train_lcm

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the LCM hybrid summarizer.")
    parser.add_argument("--data", required=True, help="Path to training data (.jsonl)")
    parser.add_argument("--out", default="optimized_lcm.pt", help="Output model file")
    parser.add_argument("--epochs", type=int, default=50, help="Number of training epochs")
    args = parser.parse_args()
    train_lcm(args.data, args.out, epochs=args.epochs)
    print(f"Training complete. Model saved to {args.out}")
