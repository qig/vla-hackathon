# VLA Training for 3-Link Robotic Arm

Simple behavioral cloning approach to train a neural network to control a 3-link robotic arm.

## Quick Start

### 1. Collect Training Data

```bash
# Start server
python3 server.py

# Open browser (in another terminal)
open index.html

# Collect data:
# - Press '1' for Reach task
# - Move mouse to control arm
# - Complete 10-20 successful trajectories
# - Data saves to data/Reach_*.csv
```

### 2. Train Model

```bash
# Install dependencies
pip install -r requirements.txt

# Train
python3 train_vla.py
```

**Expected output:**
```
Found 15 CSV files
Train files: 12, Val files: 3
Loaded 8432 state-action pairs from 12 trajectories
Loaded 2108 state-action pairs from 3 trajectories

Model architecture:
VLANetwork(...)

Total parameters: 50051

Starting training...
Epoch [10/100] Train Loss: 0.000234, Val Loss: 0.000256
Epoch [20/100] Train Loss: 0.000089, Val Loss: 0.000102
...
Training complete! Best validation loss: 0.000078
```

### 3. Test Model

```bash
# Closed-loop simulation with random goal
python3 simulate_vla.py

# Specify goal (automatically validates if reachable)
python3 simulate_vla.py --goal-x 800 --goal-y 300

# Try random starting position
python3 simulate_vla.py --random-start
```

**Important - Workspace Constraints:**
- Arm base at (640, 650) pixels
- Total reach: 300 pixels (sum of link lengths)
- Goals must satisfy: `sqrt((x-640)² + (y-650)²) ≤ 300`
- **Unreachable goals automatically replaced** with random reachable goal

**Output:**
- `vla_simulation.gif` - Animated visualization of arm reaching goal
- `vla_trajectory.png` - Static plot showing trajectory and distance over time

## How It Works

### Behavioral Cloning Approach

This uses **imitation learning** (not reinforcement learning):
- Learn directly from human demonstrations
- No reward function needed
- Fast and stable training
- Works well if demonstrations are good quality

### State → Action Mapping

**Input (State):** 5D vector
- `q1, q2, q3`: Current joint angles in radians
- `goalX, goalY`: Goal position in pixels

**Output (Action):** 3D vector
- `dq1, dq2, dq3`: Joint angle deltas in radians

### Training Process

1. **Load data** from all `Reach_*.csv` files
2. **Filter** to only successful trajectories (outcome="success")
3. **Extract** state-action pairs frame-by-frame
4. **Split** into train/val at trajectory level (80/20)
5. **Train** neural network with MSE loss
6. **Save** best model based on validation loss

### Closed-Loop Execution

The policy runs in a loop (like in data collection):
```
1. Observe current state [q1, q2, q3, goalX, goalY]
2. Predict action [dq1, dq2, dq3] using neural network
3. Apply action: q_new = q_old + dq
4. Check if goal reached (distance < 15 pixels)
5. If not, repeat from step 1
```

This tests whether the policy **generalizes** to new situations.

### Model Architecture

```
Input (5) → Dense(128) → ReLU → Dense(128) → ReLU → Dense(128) → ReLU → Output (3)
```

- Total parameters: ~50k
- Loss: Mean Squared Error (MSE)
- Optimizer: Adam (lr=0.001)
- Training: 100 epochs with early stopping

## Files Generated

- `vla_model_best.pth` - Best model (lowest validation loss)
- `vla_model_final.pth` - Final model after all epochs
- `training_curves.png` - Loss plot

## Tips for Better Training

1. **Collect diverse data**: Vary goal positions across the workspace
2. **More data = better**: Aim for 20+ successful trajectories
3. **Consistent behavior**: Try to use similar strategies for reaching goals
4. **Check validation loss**: If val loss >> train loss, collect more data
5. **Monitor predictions**: Use `test_vla.py --interactive` to verify learned behavior

## Troubleshooting

**No CSV files found:**
- Make sure you've collected data first
- Check that files are in `data/Reach_*.csv` format

**Poor performance:**
- Collect more diverse trajectories
- Check if demonstrations are consistent
- Try increasing hidden layer size (edit HIDDEN_DIM in train_vla.py)

**Training loss not decreasing:**
- Learning rate might be too low/high (edit LEARNING_RATE)
- Check if data is loading correctly (print shapes)
