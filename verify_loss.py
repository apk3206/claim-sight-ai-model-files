import numpy as np
import torch
import torch.nn as nn

def verify_sigmoid_bce_loss():
    print("==================================================")
    print("MATHEMATICAL VERIFICATION OF SIGMOID & BCE LOSS")
    print("==================================================")
    
    # Raw logit output from a model layer
    logits_np = np.array([2.5, -1.2, 0.0, 3.8], dtype=np.float32)
    # Ground truth binary targets (0 or 1)
    targets_np = np.array([1.0, 0.0, 1.0, 0.0], dtype=np.float32)
    
    # 1. Manual Math Implementation
    # Sigmoid: sigma(z) = 1 / (1 + exp(-z))
    probabilities_manual = 1.0 / (1.0 + np.exp(-logits_np))
    
    # BCE Loss per item: - [y * log(p) + (1-y) * log(1-p)]
    eps = 1e-7  # Numerical stability clip
    p_clipped = np.clip(probabilities_manual, eps, 1.0 - eps)
    bce_loss_manual = - (targets_np * np.log(p_clipped) + (1 - targets_np) * np.log(1.0 - p_clipped))
    mean_loss_manual = np.mean(bce_loss_manual)
    
    # Gradient w.r.t logits z: dL/dz = p - y
    grad_manual = probabilities_manual - targets_np
    
    # 2. PyTorch Standard Implementation
    logits_tensor = torch.tensor(logits_np, requires_grad=True)
    targets_tensor = torch.tensor(targets_np)
    
    bce_criterion = nn.BCEWithLogitsLoss()
    pytorch_loss = bce_criterion(logits_tensor, targets_tensor)
    pytorch_loss.backward()
    grad_pytorch = logits_tensor.grad.numpy()
    
    print("\nLogits (z):             ", logits_np)
    print("Targets (y):            ", targets_np)
    print("Sigmoid Probabilities (p):", probabilities_manual)
    print("\n--- Loss Verification ---")
    print(f"Manual BCE Mean Loss:    {mean_loss_manual:.6f}")
    print(f"PyTorch BCE Mean Loss:   {pytorch_loss.item():.6f}")
    print(f"Loss Match Difference:   {abs(mean_loss_manual - pytorch_loss.item()):.8f}")
    
    print("\n--- Gradient (dL/dz = p - y) Verification ---")
    print("Manual Gradient (p - y):", grad_manual / len(logits_np))
    print("PyTorch Backprop Grad:  ", grad_pytorch)
    print("Gradient Match:         ", np.allclose(grad_manual / len(logits_np), grad_pytorch))
    print("==================================================\n")

if __name__ == "__main__":
    verify_sigmoid_bce_loss()
