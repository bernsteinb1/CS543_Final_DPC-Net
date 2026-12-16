import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

def main():
    og_results = None
    our_results = None
    
    fig, ax = plt.subplots(1, 3, figsize=(12, 4), layout='constrained')
    
    with open("og_training_results.txt") as f:
        lines = f.readlines()
        val = filter(lambda x: x.startswith("Validation completed"), lines)
        og_val_losses = list(map(lambda x: float(x.strip().split(" ")[-1]), val))
        
        train_indexes = filter(lambda i: lines[i].startswith("Epoch:") and i != len(lines) - 1 and not lines[i + 1].startswith("Epoch:"), range(len(lines)))
        og_train_losses = list(map(lambda i: float(lines[i].split(" ")[-1].strip(")\t\n")), train_indexes))
        og_results = og_val_losses, og_train_losses
        
    with open("02_val_results.txt") as f1, open("05_val_results.txt") as f2, open("06_val_results.txt") as f3:
        lines = f1.readlines() + f2.readlines() + f3.readlines()
        our_val_losses = list(map(lambda x: float(x.split(" ")[-1].strip()), lines))
        our_train_losses = list(map(lambda x: float(x.split(" ")[4].strip()), lines))
        our_results = our_val_losses, our_train_losses
    
    # plt.xlabel("Epoch")
    # plt.ylabel("Loss")
    # plt.title("Training and Validation Loss vs. Epoch")

    
    og_x_axis = list(range(1, 26))
    our_x_axis = list(range(1, 31))
    
    sets = ['02', '05', '06']
    
    for i in range(3):
        ax[i].set_title(f"Validated on Sequence {sets[i]}")
        ax[i].set_xlabel("Epoch")
        ax[i].set_ylabel("Loss")
        ax[i].plot(og_x_axis, og_results[0][i * 25: (i + 1) * 25], color='C0')
        ax[i].plot(og_x_axis, og_results[1][i * 25: (i + 1) * 25], linestyle='--', color='C0')
        ax[i].plot(our_x_axis, our_results[0][i * 30: (i + 1) * 30], color='C1')
        ax[i].plot(our_x_axis, our_results[1][i * 30: (i + 1) * 30], linestyle='--', color='C1')
        
    fig.suptitle("Loss vs. Epoch for network training")
    custom_handles = [
        Line2D([0], [0], color="C0", lw=2, label="Original DPC-Net"),
        Line2D([0], [0], color="C1", lw=2, label="Our DPC-Net"),
        Line2D([0], [0], color="gray", lw=2, label="Training Loss", linestyle='--'),
        Line2D([0], [0], color="gray", lw=2, label="Validation Loss", linestyle='-')
    ]

    fig.legend(custom_handles, ['Original DPC-Net', 'Our DPC-Net', 'Training Loss', 'Validation Loss'], loc='outside lower center', ncols=2, frameon=False)
        
    # plt.plot(og_x_axis, og_results[0][:25], color='C0')
    # plt.plot(og_x_axis, og_results[1][:25], linestyle='--', color='C0')
    # plt.plot(our_x_axis, our_results[0], color='C1')
    # plt.plot(our_x_axis, our_results[1], linestyle='--', color='C1')
    
    plt.savefig('graphing/graphs/train_v_val.png')
    plt.show()


if __name__ == '__main__':
    main()