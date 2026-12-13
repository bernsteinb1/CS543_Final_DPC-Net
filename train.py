import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from dataset import KittiCorrections
from equations import compute_covariance
from loss import SE3Loss
from network import DPCNet


def run_epoch(model, loader, covariance, optimizer=None):
    training = optimizer is not None
    model.train(training)
    criterion = SE3Loss()
    total = 0.0
    device = covariance.device
    with torch.set_grad_enabled(training):
        for start, end, target in loader:
            if training:
                optimizer.zero_grad(set_to_none=True)
            output = model(start.to(device), end.to(device))
            # Keep the Lie group calculations in double precision for small rotations.
            loss = criterion(output.double(), target.to(device), covariance)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite SE(3) loss")
            if training:
                loss.backward()
                optimizer.step()
            total += loss.item() * len(target)
    return total / len(loader.dataset)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("data/kitti/dataset"))
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/best.pt"))
    args = parser.parse_args()

    # First KITTI split in the paper, reserving sequence 00 for testing.
    # second param is number of frame separations allowed
    train = KittiCorrections(args.root, ["05", "06", "07", "08", "09", "10"], [3, 4, 5])
    val = KittiCorrections(args.root, ["02"], [4])
    options = dict(batch_size=args.batch_size, num_workers=args.workers)
    train_loader = DataLoader(train, shuffle=True, **options)
    val_loader = DataLoader(val, **options)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    covariance = compute_covariance(train.targets).to(device)
    #ensures positive definite covariance matrix
    torch.linalg.cholesky(covariance)
    model = DPCNet().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    best = float("inf")
    print(f"{device} | {len(train)} training pairs | {len(val)} validation pairs", flush=True)
    for epoch in range(1, args.epochs + 1):
        training = run_epoch(model, train_loader, covariance, optimizer)
        validation = run_epoch(model, val_loader, covariance)
        print(f"Epoch {epoch} | train {training:.6g} | validation {validation:.6g}", flush=True)
        if validation < best:
            best = validation
            torch.save(dict(model=model.state_dict(), covariance=covariance,
                            epoch=epoch, validation_loss=best), args.checkpoint)


if __name__ == "__main__":
    main()
