from pathlib import Path

import cv2
import torch
from torch.utils.data import Dataset


def compose(motions, gap):
    """Compose consecutive i -> i+1 transforms in trajectory order."""
    count = len(motions) - gap + 1
    if gap < 1 or count < 1:
        raise ValueError(f"Invalid frame gap {gap} for {len(motions)} motions")
    result = motions[:count]
    for offset in range(1, gap):
        result = result @ motions[offset:offset + count]
    return result


class KittiCorrections(Dataset):
    def __init__(self, root, sequences, gaps, processed="processed"):
        self.samples = []
        targets = []
        for seq in sequences:
            folder = Path(root) / "sequences" / seq
            for camera in ("image_2", "image_3"):
                first = folder / camera / "000000.png"
                if not first.is_file():
                    raise FileNotFoundError(f"Missing KITTI color image {first}")
            truth, estimate = [
                torch.load(Path(processed) / f"{seq}_{name}_rel.pt",
                           map_location="cpu", weights_only=True).double()
                for name in ("true", "predicted")
            ]
            if truth.shape != estimate.shape:
                raise ValueError(f"Mismatched trajectories for sequence {seq}")
            for gap in gaps:
                # Corrections themselves cannot be multiplied across frames.
                target = compose(truth, gap) @ torch.linalg.inv(compose(estimate, gap))
                targets.append(target)
                self.samples.extend((folder, i, i + gap) for i in range(len(target)))
        self.targets = torch.cat(targets)

    def __len__(self):
        return len(self.samples)

    @staticmethod
    def stereo(folder, frame):
        images = []
        for camera in ("image_2", "image_3"):
            path = folder / camera / f"{frame:06d}.png"
            image = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if image is None:
                raise FileNotFoundError(f"Cannot read {path}")
            image = cv2.resize(image, (400, 120), interpolation=cv2.INTER_AREA)
            images.append(torch.from_numpy(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)))
        return torch.cat(images, dim=2).permute(2, 0, 1).float().div_(255)

    def __getitem__(self, index):
        folder, start, end = self.samples[index]
        return self.stereo(folder, start), self.stereo(folder, end), self.targets[index]
