# CS543_Final_DPC-Net

## Train DPC-Net on KITTI corrections

From the repository root, install the dependencies and extract the KITTI
odometry color archive. The expected paths include
`data/kitti/dataset/sequences/05/image_2/000000.png` and the corresponding
`image_3` file. Supply both cameras for sequences 02 and 05 through 10.

```bash
python -m pip install -r requirements.txt
unzip -n ~/Downloads/data_odometry_color.zip -d data/kitti
python train.py --batch-size 64 --lr 1e-5 --epochs 30
```

Use `--root /path/to/dataset` if the directory containing `sequences` is elsewhere.
The trainer selects CUDA when available and otherwise runs on CPU. The full
network is large, so a GPU is recommended. The best validation checkpoint
is saved to `checkpoints/best.pt`.

The loader uses the existing `processed/*_true_rel.pt` and
`processed/*_predicted_rel.pt` files. Run `python process_dataset.py` only
to regenerate them from the text trajectories. As in that script, motion
index i is assumed to connect frames i and i+1. The last ground-truth
frame has no corresponding estimate and is omitted.

Following [DPC-Net section IV-A](https://arxiv.org/pdf/1709.03128#page=4),
training uses sequences 05–10 with gaps 3, 4 and 5. Validation uses 02
at gap 4 and 00 is reserved for testing. Each input stacks left and right
RGB in [0, 1] at 400 × 120 pixels. For each interval, compose ground truth
and estimated motions separately, then compute truth times inverse estimate.
The SE(3) loss uses covariance estimated only from training targets.

# Evaluate DPC-Net to Determine m-ATE, c-ATE, and Segment Error

Standard Usage: python evaluate.py --checkpoint checkpoints/best.pt

## Generate evaluation figures

Use the same two-digit `--seq` value for evaluation and plotting. Both scripts
default to `00`. For example, to evaluate and plot sequence `02`, run

```bash
python evaluate.py --seq 02 --checkpoint checkpoints/02_val_best.pt
python graphing/evaluation.py --seq 02
```

The graphing script reads the gap-4 CSVs in `evaluation/02/` and includes
the original DPC-Net curves when its CSVs are present. It saves
`sequence_02_cate` and `sequence_02_segments` in `graphing/graphs/` as PNG,
PDF, and SVG files. Figures for other sequences are preserved.
