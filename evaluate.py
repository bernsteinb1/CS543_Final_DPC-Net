"""DPC-Net equations 30–32. Run from the repository root."""
import argparse
import csv
from pathlib import Path

import torch
from torch.linalg import inv

from lie_algebra import se3_log
from equations import estimator_correction


def integrate(motions):
    """KITTI camera-to-world poses, anchored at frame zero."""
    poses = [torch.eye(4, dtype=motions.dtype, device=motions.device)]
    for motion in motions:
        poses.append(poses[-1] @ motion)
    return torch.stack(poses)


def errors(truth, estimate):
    # Shared error term for equations 30, 31, and 32 
    xi = se3_log(inv(estimate) @ truth)
    return torch.stack((xi[:, :3].norm(dim=1), xi[:, 3:].norm(dim=1).rad2deg()), dim=1)


def metrics(truth, estimate, stride=1):
    """Score estimates spaced stride frames apart using full-resolution path lengths. Stride parameter is not included in the original paper but may be necessary because of no pose graph relaxation."""
    full_truth = truth
    truth = full_truth[::stride]
    if truth.shape != estimate.shape or len(truth) < 2:
        raise ValueError("Expected matching trajectories with at least two poses")
    # Frame zero is the shared identity anchor.
    ate = errors(truth[1:], estimate[1:])
    steps = full_truth[:, :3, 3].diff(dim=0).norm(dim=1)
    distance = torch.cat((steps.new_zeros(1), steps.cumsum(0)))[::stride].contiguous()
    segments = []
    # follows bounds of paper
    for length in range(100, 801, 100):
        # First frame reaching the requested ground-truth travel distance.
        end = torch.searchsorted(distance, distance + length)
        start = torch.where(end < len(distance))[0]
        if not len(start):
            break
        gt, pred = [inv(p[start]) @ p[end[start]] for p in (truth, estimate)]
        trans, rot = errors(gt, pred).mean(0) / length
        segments.append((length, len(start), 100 * trans.item(), rot.item()))
    #return m-ate, c-ate, segment error list
    return ate.mean(0), ate.cumsum(0), segments


def direct_poses(vo_poses, predictions):
    """Apply Eq. 4 to consecutive keyframe motions, then chain them."""
    motions = inv(vo_poses[:-1]) @ vo_poses[1:]
    if predictions.shape != (len(motions), 6):
        raise ValueError("Expected one six-vector per complete window")
    return integrate(estimator_correction(predictions, motions))


@torch.no_grad()
def predict(args):
    from torch.utils.data import DataLoader, Subset
    from dataset import KittiCorrections
    from network import DPCNet

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DPCNet()
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    dataset = KittiCorrections
    if args.original:
        import numpy as np
        from PIL import Image

        config = checkpoint["train_config"]
        transforms = config["img_transforms"]
        mean = torch.tensor(transforms["mean"] * 2)[:, None, None]
        std = torch.tensor(transforms["std"] * 2)[:, None, None]

        class OriginalKitti(KittiCorrections):
            @staticmethod
            def stereo(folder, frame):
                images = []
                for camera in ("image_2", "image_3"):
                    with Image.open(folder / camera / f"{frame:06d}.png") as image:
                        # PIL takes (width, height). The final convolution needs width 400.
                        rgb = image.convert("RGB").resize(config["img_dims"], Image.Resampling.BILINEAR)
                        images.append(torch.from_numpy(np.array(rgb)))
                stereo = torch.cat(images, dim=2).permute(2, 0, 1).float() / 255
                return (stereo - mean) / std

        dataset = OriginalKitti
        model.load_state_dict({k.replace("concat_net.", "cnn_out."): v
                               for k, v in checkpoint["state_dict"].items()})
    else:
        model.load_state_dict(checkpoint["model"])
    del checkpoint
    model.to(device).eval()
    data = dataset(args.root, [args.seq], [args.gap])
    windows = Subset(data, range(0, len(data), args.gap))
    return torch.cat([model(a.to(device), b.to(device)).cpu().double()
                      for a, b, _ in DataLoader(windows, batch_size=args.batch_size)])


def report(folder, name, truth, poses, stride=1):
    mean, cumulative, segments = metrics(truth, poses, stride)
    print(f"{name} m-ATE {mean[0]:.2f} m, {mean[1]:.2f} deg | "
          f"final c-ATE {cumulative[-1, 0]:.2f} m, {cumulative[-1, 1]:.2f} deg")
    if segments:
        mean_translation = sum(s[2] for s in segments) / len(segments)
        mean_rotation = sum(s[3] for s in segments) / len(segments)
        print(f"{name} Mean Segment Error: "
              f"{mean_translation:.2f}% translation, "
              f"{mean_rotation * 1000:.2f} millideg/m rotation")
    with (folder / f"{name}_cate.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["frame", "translation_m", "rotation_deg"])
        #start at index 1 because frame 0 was excluded when computing ATE
        writer.writerows((i * stride, *row) for i, row in enumerate(cumulative.tolist(), 1))
    with (folder / f"{name}_segments.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["length_m", "count", "translation_percent", "rotation_deg_per_m"])
        writer.writerows(segments)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seq", default="00")
    parser.add_argument("--root", type=Path, default=Path("data/kitti/dataset"))
    parser.add_argument("--checkpoint", type=Path, help="Also evaluate DPC-Net")
    parser.add_argument("--original", action="store_true", help="Use original DPC-Net checkpoint and preprocessing")
    # validation and testing both use frame separations of 4
    parser.add_argument("--gap", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=64)
    # directory where evaluation results are saved
    parser.add_argument("--output", type=Path, default=Path("evaluation"))
    args = parser.parse_args()
    if args.original and not args.checkpoint:
        parser.error("--original requires --checkpoint")
    if args.gap < 1:
        parser.error("--gap must be positive")
    folder = args.output / args.seq
    folder.mkdir(parents=True, exist_ok=True)
    true, vo = [torch.load(f"processed/{args.seq}_{kind}_rel.pt",
                           map_location="cpu", weights_only=True).double()
                for kind in ("true", "predicted")]
    truth = integrate(true)
    keyframes = integrate(vo)[::args.gap]
    if not args.original:
        report(folder, f"vo_direct_gap{args.gap}", truth, keyframes, args.gap)
    if args.checkpoint:
        corrected = direct_poses(keyframes, predict(args))
        name = "original" if args.original else "dpc"
        report(folder, f"{name}_direct_gap{args.gap}", truth, corrected, args.gap)


if __name__ == "__main__":
    main()
