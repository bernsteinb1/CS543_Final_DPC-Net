import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

def main():
    og_results = None
    our_results = None
    
    with open("og_training_results.txt") as f:
        lines = f.readlines()
        val = filter(lambda x: x.startswith("Validation completed"), lines)
        og_val_losses = list(map(lambda x: float(x.strip().split(" ")[-1]), val))
        
        train_indexes = filter(lambda i: lines[i].startswith("Epoch:") and i != len(lines) - 1 and not lines[i + 1].startswith("Epoch:"), range(len(lines)))
        og_train_losses = list(map(lambda i: float(lines[i].split(" ")[-1].strip(")\t\n")), train_indexes))
        og_results = og_val_losses, og_train_losses
        
    with open("train_results.txt") as f:
        lines = f.readlines()
        our_val_losses = list(map(lambda x: float(x.split(" ")[-1].strip()), lines))
        our_train_losses = list(map(lambda x: float(x.split(" ")[4].strip()), lines))
        our_results = our_val_losses, our_train_losses
    
    model_handles = [
        Line2D([], [], color="C0", lw=2, label="Original DPC-Net"),
        Line2D([], [], color="C1", lw=2, label="Our DPC-Net"),
    ]
    split_handles = [
        Line2D([], [], color="gray", ls="-",  lw=2, label="Validation"),
        Line2D([], [], color="gray", ls="--", lw=2, label="Training"),
    ]
    
    leg1 = plt.legend(handles=model_handles, title="Model",
                 loc="upper right", frameon=False)
    plt.gca().add_artist(leg1)  # keep the first legend when adding the second
    plt.legend(handles=split_handles, title="Split",
            loc="center right", frameon=False)
    
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training and Validation Loss vs. Epoch")

    
    og_x_axis = list(range(1, 26))
    our_x_axis = list(range(1, 31))
        
    plt.plot(og_x_axis, og_results[0][:25], color='C0')
    plt.plot(og_x_axis, og_results[1][:25], linestyle='--', color='C0')
    plt.plot(our_x_axis, our_results[0], color='C1')
    plt.plot(our_x_axis, our_results[1], linestyle='--', color='C1')
    
    plt.savefig('graphing/graphs/train_v_val.svg')
    plt.show()


if __name__ == '__main__':
    main()