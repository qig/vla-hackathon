#!/usr/bin/env python3
"""
Test VLA Model - Load trained model and test predictions

NOTE: For closed-loop simulation with visualization, use simulate_vla.py instead:
    python3 simulate_vla.py --goal-x 800 --goal-y 300
"""

import torch
import numpy as np
from train_vla import VLANetwork


def load_model(checkpoint_path='vla_model_best.pth', device='cpu'):
    """Load trained model from checkpoint"""
    model = VLANetwork(state_dim=5, action_dim=3, hidden_dim=128)
    try:
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    except TypeError:
        checkpoint = torch.load(checkpoint_path, map_location=device)
    except Exception:
        # Legacy checkpoints may include pickled numpy objects; allow unsafe load as fallback.
        try:
            checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        except TypeError:
            checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()

    print(f"Loaded model from {checkpoint_path}")
    print(f"Training epoch: {checkpoint['epoch']}")
    print(f"Validation loss: {checkpoint['val_loss']:.6f}")

    if all(k in checkpoint for k in ['state_mean', 'state_std', 'action_mean', 'action_std']):
        model.norm_stats = {
            'state_mean': torch.as_tensor(checkpoint['state_mean'], dtype=torch.float32),
            'state_std': torch.as_tensor(checkpoint['state_std'], dtype=torch.float32),
            'action_mean': torch.as_tensor(checkpoint['action_mean'], dtype=torch.float32),
            'action_std': torch.as_tensor(checkpoint['action_std'], dtype=torch.float32),
        }
        print("Normalization: enabled (loaded from checkpoint)")
    else:
        model.norm_stats = None
        print("Normalization: not found in checkpoint (using raw inputs/outputs)")

    return model


def predict_action(model, state, device='cpu'):
    """
    Predict action for a given state

    Args:
        model: Trained VLANetwork
        state: numpy array [q1, q2, q3, goalX, goalY]
        device: torch device

    Returns:
        action: numpy array [dq1, dq2, dq3]
    """
    model.eval()
    with torch.no_grad():
        state_tensor = torch.from_numpy(state).float()
        stats = getattr(model, 'norm_stats', None)
        if stats is not None:
            state_tensor = (state_tensor - stats['state_mean']) / stats['state_std']
        state_tensor = state_tensor.unsqueeze(0).to(device)
        action_tensor = model(state_tensor).cpu()[0]
        if stats is not None:
            action_tensor = action_tensor * stats['action_std'] + stats['action_mean']
        action = action_tensor.numpy()
    return action


def test_interactive():
    """Interactive testing mode"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = load_model(device=device)

    print("\n" + "="*60)
    print("Interactive VLA Testing")
    print("="*60)
    print("\nInput format: q1 q2 q3 goalX goalY")
    print("Example: -1.5 0.2 0.1 500 300")
    print("Type 'quit' to exit\n")

    while True:
        try:
            user_input = input("Enter state (or 'quit'): ").strip()

            if user_input.lower() == 'quit':
                break

            # Parse input
            values = [float(x) for x in user_input.split()]

            if len(values) != 5:
                print("Error: Expected 5 values [q1, q2, q3, goalX, goalY]")
                continue

            state = np.array(values, dtype=np.float32)

            # Predict action
            action = predict_action(model, state, device)

            print(f"\nState: {state}")
            print(f"Predicted action (dq1, dq2, dq3): {action}")
            print(f"New angles would be: [{state[0]+action[0]:.4f}, {state[1]+action[1]:.4f}, {state[2]+action[2]:.4f}]")
            print()

        except ValueError as e:
            print(f"Error parsing input: {e}")
        except KeyboardInterrupt:
            print("\nExiting...")
            break


def test_example_scenarios():
    """Test on example scenarios"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = load_model(device=device)

    print("\n" + "="*60)
    print("Testing Example Scenarios")
    print("="*60)

    # Example scenarios
    scenarios = [
        {
            'name': 'Arm pointing up, goal to the right',
            'state': np.array([-1.57, 0.1, 0.1, 800.0, 400.0], dtype=np.float32)
        },
        {
            'name': 'Arm extended right, goal above',
            'state': np.array([-0.5, 0.5, 0.5, 640.0, 200.0], dtype=np.float32)
        },
        {
            'name': 'Arm at neutral, goal far left',
            'state': np.array([-1.2, 0.3, 0.3, 200.0, 400.0], dtype=np.float32)
        }
    ]

    for scenario in scenarios:
        print(f"\nScenario: {scenario['name']}")
        state = scenario['state']
        action = predict_action(model, state, device)

        print(f"  Current angles: q1={state[0]:.3f}, q2={state[1]:.3f}, q3={state[2]:.3f}")
        print(f"  Goal position: ({state[3]:.1f}, {state[4]:.1f})")
        print(f"  Predicted action: dq1={action[0]:.4f}, dq2={action[1]:.4f}, dq3={action[2]:.4f}")
        print(f"  Next angles: q1={state[0]+action[0]:.3f}, q2={state[1]+action[1]:.3f}, q3={state[2]+action[2]:.3f}")


def main():
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == '--interactive':
        test_interactive()
    else:
        test_example_scenarios()
        print("\n" + "="*60)
        print("To run in interactive mode: python test_vla.py --interactive")
        print("="*60)


if __name__ == '__main__':
    main()
