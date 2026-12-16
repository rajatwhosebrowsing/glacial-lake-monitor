import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def load_patches(archive, size):
    images, masks, names, seen = [], [], [], set()
    with ZipFile(archive) as dataset:
        # Subsequent blocks in this archive contain transformed copies.
        for number in range(1, 83):
            name = f"image_{number}.png"
            with Image.open(dataset.open(f"glacial-lake-dataset/images/{name}")) as image:
                pixels = np.asarray(image.convert("RGB"))
                variants = [np.rot90(pixels, turns) for turns in range(4)]
                signature = min(hashlib.sha256(array.tobytes()).digest()
                                for variant in variants for array in (variant, variant[:, ::-1]))
                if signature in seen:
                    continue
                seen.add(signature)
                images.append(np.asarray(image.resize((size, size), Image.Resampling.BILINEAR)))
            with Image.open(dataset.open(f"glacial-lake-dataset/masks/{name}")) as mask:
                mask = mask.convert("L").resize((size, size), Image.Resampling.NEAREST)
                masks.append(np.asarray(mask) >= 128)
            names.append(name)
    x = torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).float().div_(255)
    y = torch.from_numpy(np.stack(masks)).unsqueeze(1).float()
    return x, y, names


def conv_block(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1), nn.BatchNorm2d(out_channels), nn.ReLU(),
        nn.Conv2d(out_channels, out_channels, 3, padding=1), nn.BatchNorm2d(out_channels), nn.ReLU(),
    )


class UNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.encode1 = conv_block(3, 16)
        self.encode2 = conv_block(16, 32)
        self.center = conv_block(32, 64)
        self.pool = nn.MaxPool2d(2)
        self.up2 = nn.ConvTranspose2d(64, 32, 2, stride=2)
        self.decode2 = conv_block(64, 32)
        self.up1 = nn.ConvTranspose2d(32, 16, 2, stride=2)
        self.decode1 = conv_block(32, 16)
        self.out = nn.Conv2d(16, 1, 1)

    def forward(self, x):
        first = self.encode1(x)
        second = self.encode2(self.pool(first))
        center = self.center(self.pool(second))
        second_up = self.decode2(torch.cat((self.up2(center), second), dim=1))
        return self.out(self.decode1(torch.cat((self.up1(second_up), first), dim=1)))


def evaluate(model, images, masks, device):
    model.eval()
    with torch.inference_mode():
        predictions = torch.cat([model(batch.to(device)).cpu() >= 0 for batch in images.split(4)])
    truth = masks.bool()
    intersection = int((predictions & truth).sum())
    union = int((predictions | truth).sum())
    combined = int(predictions.sum() + truth.sum())
    return {"iou": intersection / max(union, 1), "dice": 2 * intersection / max(combined, 1)}, predictions


def main():
    parser = argparse.ArgumentParser(description="Train a U-Net on the Kaggle glacial lake archive.")
    parser.add_argument("--archive", type=Path, default=Path("archive.zip"))
    parser.add_argument("--output", type=Path, default=Path("runs/baseline"))
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--size", type=int, default=128)
    args = parser.parse_args()
    if args.epochs < 1 or args.size < 16 or args.size % 4:
        parser.error("epochs must be positive and size must be a multiple of four, at least 16")
    args.output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    images, masks, names = load_patches(args.archive, args.size)
    order = torch.randperm(len(names))
    split_size = max(1, round(len(names) * 0.15))
    validation, test, training = order[:split_size], order[split_size:2 * split_size], order[2 * split_size:]
    batches = DataLoader(TensorDataset(images[training], masks[training]), batch_size=8, shuffle=True)
    model = UNet().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    best_iou = -1.0
    history = []
    print(f"{device}: {len(training)} train, {len(validation)} validation, {len(test)} test", flush=True)
    for epoch in range(1, args.epochs + 1):
        model.train()
        for patch, mask in batches:
            turns = int(torch.randint(4, (1,)))
            patch = patch.rot90(turns, (-2, -1)).to(device)
            mask = mask.rot90(turns, (-2, -1)).to(device)
            optimizer.zero_grad()
            logits = model(patch)
            probabilities = logits.sigmoid()
            dice_loss = 1 - (2 * (probabilities * mask).sum() + 1) / (probabilities.sum() + mask.sum() + 1)
            loss = nn.functional.binary_cross_entropy_with_logits(logits, mask) + dice_loss
            loss.backward()
            optimizer.step()
        scores, _ = evaluate(model, images[validation], masks[validation], device)
        history.append({"epoch": epoch, **scores})
        print(f"Epoch {epoch}: validation IoU {scores['iou']:.3f}", flush=True)
        if scores["iou"] > best_iou:
            best_iou = scores["iou"]
            torch.save({"state_dict": model.state_dict(), "size": args.size, "epoch": epoch},
                       args.output / "best_unet.pt")

    checkpoint = torch.load(args.output / "best_unet.pt", map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["state_dict"])
    scores, predictions = evaluate(model, images[test], masks[test], device)
    splits = {key: [names[i] for i in indices]
              for key, indices in (("training", training), ("validation", validation), ("test", test))}
    report = {"image_size": args.size, "selected_epoch": checkpoint["epoch"], "splits": splits,
              "validation_history": history, "test": scores}
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    preview = Image.new("RGB", (args.size * 3, args.size * min(6, len(test))))
    for row, index in enumerate(test[:6]):
        patch = images[index].permute(1, 2, 0).mul(255).round().byte().numpy()
        preview.paste(Image.fromarray(patch), (0, row * args.size))
        for column, mask in enumerate((masks[index], predictions[row]), start=1):
            preview.paste(Image.fromarray(mask[0].byte().mul(255).numpy()), (column * args.size, row * args.size))
    preview.save(args.output / "test_preview.png")
    print(f"Held-out test: IoU {scores['iou']:.3f}, Dice {scores['dice']:.3f}", flush=True)


if __name__ == "__main__":
    main()
