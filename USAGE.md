# Complete Usage Guide

## End-to-End Workflow

### Step 1: Collect Training Data

```bash
# Terminal 1: Start server
python3 server.py

# Terminal 2 / Browser: Open demo
open index.html
```

**In the browser:**
1. Press `1` to activate Reach task
2. Move your mouse to control the arm
3. Try to touch the red dot within 15 seconds
4. Data auto-saves when you succeed or fail
5. Repeat 15-20 times to get diverse trajectories

**Tips for good data:**
- Vary goal positions (move around the workspace)
- Be smooth and consistent in your movements
- Complete the task successfully (failed attempts are filtered out)
- Try different starting positions by refreshing the page

### Step 2: Analyze Your Data (Optional)

```bash
python3 visualize_data.py
```

This shows:
- How many trajectories you collected
- Distribution of goal positions
- Joint angle ranges
- Action magnitudes
- Sample trajectory plot

### Step 3: Train the VLA Model

```bash
pip install -r requirements.txt  # First time only
python3 train_vla.py
```

**What happens:**
- Loads all `Reach_*.csv` files from `data/` directory
- Filters to successful trajectories only
- Splits into 80% train / 20% validation
- Trains for 100 epochs (takes 1-5 minutes depending on data size)
- Saves best model to `vla_model_best.pth`
- Generates `training_curves.png`

**Expected output:**
```
Found 18 CSV files
Train files: 14, Val files: 4
Loaded 12453 state-action pairs from 14 trajectories
...
Epoch [100/100] Train Loss: 0.000052, Val Loss: 0.000068
Training complete! Best validation loss: 0.000065
```

### Step 4: Test the Policy

```bash
# Run with random reachable goal (recommended)
python3 simulate_vla.py
```

**What happens:**
1. Loads trained model
2. Generates random goal within reachable workspace (300px from base)
3. Starts arm at default position (-90°, 0.1rad, 0.1rad)
4. Runs policy in a loop:
   - Observe state
   - Predict action
   - Apply action
   - Check if goal reached
5. Creates animation `vla_simulation.gif`
6. Creates trajectory plot `vla_trajectory.png`

**Try different scenarios:**
```bash
# Random goal (automatically guaranteed reachable)
python3 simulate_vla.py

# Specify goal (validates reachability)
python3 simulate_vla.py --goal-x 800 --goal-y 400

# Random starting configuration
python3 simulate_vla.py --random-start

# Skip animation for faster testing
python3 simulate_vla.py --no-animation
```

**⚠️ Important - Reachable Workspace:**
- Base: (640, 650) pixels
- Max reach: 300 pixels (link lengths: 100+100+100)
- Valid goals: distance from base ≤ 300 pixels
- **Unreachable goals are automatically rejected** - simulator generates random reachable goal instead

## Troubleshooting

### "No CSV files found"
- You haven't collected data yet
- Make sure files are in `data/Reach_*.csv`
- Run data collection first (Step 1)

### Policy doesn't reach the goal
**Possible causes:**
1. **Not enough data** - Collect more trajectories (20+ recommended)
2. **Goal out of distribution** - Try goals similar to your training data
3. **Inconsistent demonstrations** - Your control strategy varies too much
4. **Poor coverage** - Goals in training data don't cover workspace well

**Solutions:**
- Collect more diverse data
- Check `data_analysis.png` to see goal distribution
- Use `--random-start` to test generalization
- Re-train after collecting better data

### Training loss very high (>0.01)
- Data might be corrupt or in wrong format
- Check that CSV files have correct columns
- Verify data with `visualize_data.py`

### Model reaches goal but takes weird path
- This is normal! BC learns to imitate, not optimize
- If you want optimal paths, need RL (more complex)
- Collect demonstrations with smoother, more direct paths

## Understanding the Results

### Training Curves (`training_curves.png`)
- **Good:** Both curves decrease and converge
- **Overfitting:** Train loss << Val loss (collect more data)
- **Underfitting:** Both losses plateau high (increase model size)

### Trajectory Plot (`vla_trajectory.png`)
- **Left:** Shows arm's path from start to goal
- **Right:** Distance to goal over time (should decrease)
- **Success:** Distance reaches below 15px threshold (red line)

### Animation (`vla_simulation.gif`)
- Watch how smoothly the arm moves
- Should look similar to your demonstrations
- Jittery motion = need more/better data or different hyperparameters

## Advanced: Improving Performance

### Collect Better Data
```bash
# Focus on specific regions
# Use consistent control strategies
# Smooth movements
# Cover the full workspace uniformly
```

### Tune Hyperparameters
Edit `train_vla.py`:
```python
LEARNING_RATE = 0.001  # Try 0.0001 if overfitting
HIDDEN_DIM = 128       # Try 256 for more capacity
NUM_EPOCHS = 100       # Try 200 for more training
```

### Data Augmentation (Advanced)
Add noise to training data for better generalization:
- Small random perturbations to states
- Slight variations in actions
- Mirror/flip trajectories

## Next Steps

### For Research/Development:
1. **Try PickPlace task** - More complex, needs grasping logic
2. **Add vision input** - Replace goalX/goalY with image observations
3. **Implement RL** - Use PPO or SAC for optimal policies
4. **Multi-task learning** - Train single model on both Reach and PickPlace
5. **Real robot transfer** - Deploy trained policy on physical arm

### For Production:
1. **Collect 100+ trajectories** for robust policy
2. **Test extensively** with `simulate_vla.py`
3. **Monitor success rate** across different goals
4. **Version control** your models and data
5. **A/B test** different training strategies
