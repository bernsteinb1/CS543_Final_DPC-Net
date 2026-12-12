from lie_algebra import se3_log, se3_exp
import torch
from torch.linalg import inv as inv

def pose_graph_optimize(poses: torch.Tensor, corr, num_iter=50):
    """Performs pose graph relaxation

    Args:
        poses (torch.Tensor): Nx4x4 tensor of odometry poses to optimize. Here, N is delta p + 1
        corr (_type_): 4x4 tensor representing target correction for start transform to end transform
    """
    vo_transforms = poses[:-1] @ inv(poses[1:])
    c_transform = corr @ poses[0] @ inv(poses[-1])
    
    # Create an delta p x 6 tensor of corrections in Lie algebra
    corrections = torch.zeros((poses.shape[0] - 1, 6), dtype=poses.dtype, device=poses.device, requires_grad=True)
    def current_poses():
        return torch.cat([poses[0:1], se3_exp(corrections) @ poses[1:]])
    
    optimizer = torch.optim.LBFGS(
        [corrections],
        max_iter=num_iter,
        line_search_fn="strong_wolfe"
    )
    
    def closure():
        optimizer.zero_grad()
        O_v = v_cost(current_poses(), vo_transforms)
        O_c = corr_cost(current_poses()[0:1], current_poses()[-1:], c_transform)
        cost = O_v + O_c
        cost.backward()
        return cost

    optimizer.step(closure)
    return current_poses().detach()
    
def v_cost(T, odom):
    """Sums cost over each estimated transform

    Args:
        T (_type_): Optimized poses
        odom (_type_): Poses from original odometry

    Returns:
        _type_: Cost term for intermediate steps
    """
    errors = pose_error(T[:-1], T[1:], odom)
    return torch.sum(errors * errors) # TODO add covariance term

def corr_cost(start, end, target_T):
    """Computes the single pose correction

    Args:
        s (_type_): Optimized start pose as 1x4x4 tensor
        e (_type_): Optimized end pose as 1x4x4 tensor
        c (_type_): Correction predicted by CNN

    Returns:
        _type_: Cost term for correction
    """
    error = pose_error(start, end, target_T)
    return torch.sum(error * error) # TODO add covariance term
        

def pose_error(T_1, T_2, odom):
    """Computes pose error given the estimated motion between two poses and the poses themselves

    Args:
        T_1 (_type_): Nx4x4 tensor containing the starting poses
        T_2 (_type_): Nx4x4 tensor containing the finishing poses
        odom (_type_): Nx4x4 tensor containing the odometry estimates

    Returns:
        _type_: Nx6 tensor containing se3 lie algebra that is used for error
    """
    return se3_log(odom @ T_2 @ inv(T_1))


