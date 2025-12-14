#!/usr/bin/env python3
"""
Simple VLA Training Script for 3-Link Robotic Arm
Trains a neural network to predict actions (joint angle deltas) from states (current angles + goal position)
"""

import os
import glob
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split


def save_training_curves(train_losses, val_losses, out_path='training_curves.png'):
    """
    Save training curves to an image file.

    Uses a non-interactive backend so this is safe to call from a background thread
    (e.g., when training is triggered via server.py).
    """
    import matplotlib
    matplotlib.use('Agg', force=True)
    import matplotlib.pyplot as plt

    plt.figure(figsize=(10, 5))
    plt.plot(train_losses, label='Train Loss')
    plt.plot(val_losses, label='Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('MSE Loss')
    plt.title('VLA Training Progress')
    plt.legend()
    plt.grid(True)
    plt.savefig(out_path)
    plt.close()


class NormalizedDataset(Dataset):
    """Applies per-dimension normalization to a base (state, action) dataset."""

    def __init__(self, base_dataset, state_mean, state_std, action_mean, action_std):
        self.base = base_dataset
        self.state_mean = torch.as_tensor(state_mean, dtype=torch.float32)
        self.state_std = torch.as_tensor(state_std, dtype=torch.float32)
        self.action_mean = torch.as_tensor(action_mean, dtype=torch.float32)
        self.action_std = torch.as_tensor(action_std, dtype=torch.float32)

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        state, action = self.base[idx]
        state = (state - self.state_mean) / self.state_std
        action = (action - self.action_mean) / self.action_std
        return state, action


def compute_norm_stats(states_np, actions_np, eps=1e-6):
    """Compute mean/std for normalization from numpy arrays."""
    state_mean = states_np.mean(axis=0)
    state_std = states_np.std(axis=0) + eps
    action_mean = actions_np.mean(axis=0)
    action_std = actions_np.std(axis=0) + eps
    return state_mean.astype(np.float32), state_std.astype(np.float32), action_mean.astype(np.float32), action_std.astype(np.float32)


class ReachDataset(Dataset):
    """Dataset for Reach task trajectories"""

    def __init__(self, csv_files):
        """
        Load and process CSV files

        State: [q1, q2, q3, goalX, goalY] (5 dimensions)
        Action: [dq1, dq2, dq3] (3 dimensions)

        Only successful trajectories are used (final_status == "success")
        """
        self.states = []
        self.actions = []
        successful_count = 0
        failed_count = 0

        for csv_file in csv_files:
            df = pd.read_csv(csv_file)

            if len(df) == 0:
                continue

            # Check if trajectory is successful by looking at final_status in last row
            final_status = df.iloc[-1].get('final_status', '')
            if pd.isna(final_status):
                final_status = ''

            # Only use successful trajectories
            if final_status != 'success':
                failed_count += 1
                continue

            successful_count += 1

            # Extract state: [q1, q2, q3, goalX, goalY]
            states = df[['q1', 'q2', 'q3', 'goalX', 'goalY']].values

            # Extract action: [dq1, dq2, dq3]
            actions = df[['dq1', 'dq2', 'dq3']].values

            self.states.extend(states)
            self.actions.extend(actions)

        self.states = np.array(self.states, dtype=np.float32)
        self.actions = np.array(self.actions, dtype=np.float32)

        print(f"Loaded {len(self.states)} state-action pairs from {successful_count} successful trajectories")
        print(f"Skipped {failed_count} failed trajectories")
        print(f"State shape: {self.states.shape}, Action shape: {self.actions.shape}")

    def __len__(self):
        return len(self.states)

    def __getitem__(self, idx):
        return torch.from_numpy(self.states[idx]), torch.from_numpy(self.actions[idx])


class VLANetwork(nn.Module):
    """Simple feedforward network for action prediction"""

    def __init__(self, state_dim=5, action_dim=3, hidden_dim=128):
        super(VLANetwork, self).__init__()

        self.network = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim)
        )

    def forward(self, state):
        return self.network(state)


def load_data(data_dir='data', task_prefix='Reach'):
    """Load all CSV files for a specific task"""
    pattern = os.path.join(data_dir, f'{task_prefix}_*.csv')
    csv_files = glob.glob(pattern)

    if len(csv_files) == 0:
        raise FileNotFoundError(f"No CSV files found matching {pattern}")

    print(f"Found {len(csv_files)} CSV files")
    return csv_files


def train_epoch(model, dataloader, optimizer, criterion, device):
    """Train for one epoch"""
    model.train()
    total_loss = 0.0

    for states, actions in dataloader:
        states, actions = states.to(device), actions.to(device)

        # Forward pass
        predicted_actions = model(states)
        loss = criterion(predicted_actions, actions)

        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(dataloader)


def evaluate(model, dataloader, criterion, device):
    """Evaluate the model"""
    model.eval()
    total_loss = 0.0

    with torch.no_grad():
        for states, actions in dataloader:
            states, actions = states.to(device), actions.to(device)
            predicted_actions = model(states)
            loss = criterion(predicted_actions, actions)
            total_loss += loss.item()

    return total_loss / len(dataloader)


def train_model(data_dir='data', task_prefix='Reach', num_epochs=100, callback=None, normalize=True):
    """
    Train the VLA model. Can be called programmatically.

    Args:
        data_dir: Directory containing CSV files
        task_prefix: Prefix for CSV files (e.g., 'Reach')
        num_epochs: Number of training epochs
        callback: Optional callback function(epoch, train_loss, val_loss) for progress updates

    Returns:
        dict with training results
    """
    # Hyperparameters
    BATCH_SIZE = 64
    LEARNING_RATE = 0.001
    HIDDEN_DIM = 128
    TRAIN_SPLIT = 0.8

    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Load data
    try:
        csv_files = load_data(data_dir=data_dir, task_prefix=task_prefix)
    except FileNotFoundError as e:
        return {'success': False, 'error': str(e)}

    if len(csv_files) < 2:
        return {'success': False, 'error': f'Need at least 2 trajectory files, found {len(csv_files)}'}

    # Split into train and validation
    train_files, val_files = train_test_split(csv_files, train_size=TRAIN_SPLIT, random_state=42)

    print(f"\nTrain files: {len(train_files)}, Val files: {len(val_files)}")

    # Create datasets
    train_base = ReachDataset(train_files)
    val_base = ReachDataset(val_files)

    if len(train_base) == 0:
        return {'success': False, 'error': 'No valid training data found'}

    norm_stats = None
    if normalize:
        state_mean, state_std, action_mean, action_std = compute_norm_stats(train_base.states, train_base.actions)
        norm_stats = {
            # Store as plain Python lists so checkpoints can be loaded with
            # PyTorch's safer `weights_only=True` default (PyTorch 2.6+).
            'state_mean': state_mean.tolist(),
            'state_std': state_std.tolist(),
            'action_mean': action_mean.tolist(),
            'action_std': action_std.tolist(),
        }
        train_dataset = NormalizedDataset(train_base, state_mean, state_std, action_mean, action_std)
        val_dataset = NormalizedDataset(val_base, state_mean, state_std, action_mean, action_std)
        print("\nNormalization enabled (computed from training split):")
        print(f"  state_mean={state_mean}, state_std={state_std}")
        print(f"  action_mean={action_mean}, action_std={action_std}")
    else:
        train_dataset = train_base
        val_dataset = val_base

    # Create dataloaders
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

    # Create model
    model = VLANetwork(state_dim=5, action_dim=3, hidden_dim=HIDDEN_DIM).to(device)
    print(f"\nModel architecture:\n{model}")
    print(f"\nTotal parameters: {sum(p.numel() for p in model.parameters())}")

    # Loss and optimizer
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # Training loop
    train_losses = []
    val_losses = []
    best_val_loss = float('inf')

    print("\nStarting training...")
    for epoch in range(num_epochs):
        train_loss = train_epoch(model, train_loader, optimizer, criterion, device)
        val_loss = evaluate(model, val_loader, criterion, device)

        train_losses.append(train_loss)
        val_losses.append(val_loss)

        if callback:
            callback(epoch + 1, num_epochs, train_loss, val_loss)

        if (epoch + 1) % 10 == 0:
            print(f"Epoch [{epoch+1}/{num_epochs}] Train Loss: {train_loss:.6f}, Val Loss: {val_loss:.6f}")

        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            ckpt = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'train_loss': train_loss,
                'val_loss': val_loss,
            }
            if norm_stats:
                ckpt.update(norm_stats)
            torch.save(ckpt, 'vla_model_best.pth')

    print(f"\nTraining complete! Best validation loss: {best_val_loss:.6f}")

    # Save final model
    final_ckpt = {
        'epoch': num_epochs,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'train_loss': train_losses[-1],
        'val_loss': val_losses[-1],
    }
    if norm_stats:
        final_ckpt.update(norm_stats)
    torch.save(final_ckpt, 'vla_model_final.pth')

    # Plot training curves
    save_training_curves(train_losses, val_losses, out_path='training_curves.png')
    print("Training curves saved to training_curves.png")

    return {
        'success': True,
        'num_files': len(csv_files),
        'num_samples': len(train_dataset) + len(val_dataset),
        'best_val_loss': best_val_loss,
        'final_train_loss': train_losses[-1],
        'final_val_loss': val_losses[-1]
    }


def main():
    result = train_model()
    if result['success']:
        print(f"\nTraining successful!")
        print(f"  Files used: {result['num_files']}")
        print(f"  Samples: {result['num_samples']}")
        print(f"  Best val loss: {result['best_val_loss']:.6f}")
    else:
        print(f"\nTraining failed: {result['error']}")


if __name__ == '__main__':
    main()
