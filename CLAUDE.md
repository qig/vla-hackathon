# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is a crowdsourcing platform for collecting Vision-Language-Action (VLA) training data through robotic arm teleoperation simulations. The system allows users to control simulated robotic arms via mouse or hand tracking, completing various tasks while recording state-action trajectories for machine learning model training.

## Architecture

### Core Components

**Main Simulation Engine** (`script.js`)
- Fixed 3-link robotic arm with inverse kinematics solver
- Two task types: `ReachTask` (move tip to goal) and `PickAndPlaceTask` (pick ball, place in bucket)
- Real-time data recording at display refresh rate (~60fps) with CSV export
- Timer-based task completion (15 seconds per task)
- Automatic data saving to local server or fallback to browser download
- **Separate CSV files per task type** (`Reach_timestamp.csv`, `PickPlace_timestamp.csv`)
- **Recording stops immediately** when success/fail condition is met (not during the post-task delay)

**Teleoperation Interface** (`src/teleop/TeleopInterface.js`)
- MediaPipe hand tracking integration for 2-link arm control
- 10Hz data logging for VLA training
- Mirror-corrected coordinate mapping (index finger tip → target position)
- Real-time visualization with robot arm kinematics overlay

**Data Collection Server** (`server.py`)
- Simple HTTP server on port 8000
- Handles POST requests to `/save` endpoint for CSV data storage
- Automatic file naming with counter to prevent overwrites
- Saves data to `data/` directory with optional subfolders

### Data Flow

1. User controls arm via mouse (main demo) or hand tracking (teleop interface)
2. Robot state (joint angles) and actions (angle deltas) computed via IK solver
3. DataRecorder captures frames at ~60fps with: timestamp, task type, instruction, joint angles (q1, q2, q3), command position, goal position, action deltas (dq1, dq2, dq3), outcome (empty for regular frames)
4. **Recording stops immediately** when task success/fail condition is triggered
5. **Single outcome row added** with "success" or "fail" flag in outcome column
6. CSV auto-saves to server with task-specific filename or downloads to browser
7. After brief visual delay (1-2s), recorder resets and new task begins

## Commands

### Running the Data Collection

**1. Start the data collection server:**
```bash
python3 server.py
```
Server runs on http://localhost:8000 and serves files while accepting data uploads.

**2. Open the main demo:**
```bash
open index.html
# or navigate browser to file:///path/to/index.html
```

**3. Collect training data:**
- Press `1` for Reach task
- Move mouse to control arm and reach red dots
- Data auto-saves to `data/Reach_[timestamp].csv`
- Collect at least 10-20 successful trajectories for training

### Training the VLA Model

**1. Install Python dependencies:**
```bash
pip install -r requirements.txt
```

**2. Train the model:**
```bash
python3 train_vla.py
```
This will:
- Load all `Reach_*.csv` files from `data/` directory
- Split into 80% train / 20% validation
- Train a 3-layer neural network to predict actions from states
- Save best model to `vla_model_best.pth`
- Generate training curve plot in `training_curves.png`

**3. Test the trained model:**
```bash
# Single-step predictions (for debugging)
python3 test_vla.py

# Closed-loop simulation with random reachable goal
python3 simulate_vla.py

# Specify goal position (automatically validates reachability)
python3 simulate_vla.py --goal-x 800 --goal-y 300

# Random starting position
python3 simulate_vla.py --random-start

# Skip animation for faster testing
python3 simulate_vla.py --no-animation
```

**Workspace constraints:**
- Base position: (640, 650) pixels
- Total arm reach: 300 pixels (100 + 100 + 100)
- Valid goals: L2 distance from base ≤ 300 pixels
- **Unreachable goals automatically rejected** - random reachable goal generated instead

**Model I/O:**
- Input (state): `[q1, q2, q3, goalX, goalY]` - 5 dimensions
- Output (action): `[dq1, dq2, dq3]` - 3 dimensions
- Architecture: 5 → 128 → 128 → 128 → 3 (fully connected)

**Closed-Loop Control:**
- Policy runs iteratively: observe state → predict action → apply action → repeat
- Terminates when end effector within 15 pixels of goal or max steps reached
- Generates animated GIF (`vla_simulation.gif`) and trajectory plot (`vla_trajectory.png`)

### Development Workflow

**Test the main simulation:**
- Open `index.html` in browser (works offline)
- Press `1` for Reach task, `2` for Pick-and-Place task
- Press `R` to reset current task
- Click "Download CSV" to manually export data
- Data auto-saves on task success/timeout if server is running

**Test hand tracking interface:**
- Ensure `src/teleop/TeleopInterface.js` is properly linked in HTML
- Requires camera permissions and HTTPS (or localhost)
- MediaPipe hands library loaded from CDN

## VLA Training Approach

The VLA (Vision-Language-Action) model uses **Behavioral Cloning** - learning to imitate expert demonstrations.

### Behavioral Cloning vs Reinforcement Learning

**Current Approach: Behavioral Cloning (BC)**
- Supervised learning from human demonstrations
- Pros: Simple, data-efficient, stable training
- Cons: Limited to demonstrated behaviors, can drift in closed-loop
- Works well when: Demonstrations are consistent and cover the state space

**Alternative: Reinforcement Learning (RL)**
- Learn by trial-and-error with reward signals
- Pros: Can discover optimal strategies, handles distribution shift
- Cons: Requires many samples, unstable training, needs reward engineering
- Use when: BC fails in closed-loop or you need superhuman performance

**For this task:** BC is sufficient if you collect diverse, high-quality demonstrations. The closed-loop simulation tests whether the policy generalizes beyond training distribution.

### Training Pipeline

1. **Data Collection**: Human teleoperation creates expert trajectories (state-action pairs)
2. **Supervised Learning**: Neural network learns mapping from states to actions
3. **Closed-Loop Inference**: Policy runs iteratively to reach goals

### State Representation

- `q1, q2, q3`: Current joint angles (radians) - robot proprioception
- `goalX, goalY`: Target position (pixels) - visual/spatial goal

### Action Representation

- `dq1, dq2, dq3`: Joint angle deltas (radians) - motor commands

### Loss Function

Mean Squared Error (MSE) between predicted and demonstrated actions:
```
loss = MSE(predicted_action, demonstrated_action)
```

### Model Architecture

Simple feedforward network (no recurrence needed for this task):
- Input layer: 5 units (state)
- Hidden layers: 3 × 128 units with ReLU activation
- Output layer: 3 units (action)

### Training Strategy

- **Only successful trajectories** are used (filter by outcome="success")
- **Frame-by-frame learning** - each timestep is independent training sample
- **80/20 train-validation split** at trajectory level (not frame level)
- Adam optimizer with learning rate 0.001
- Early stopping based on validation loss

## Key Implementation Details

### Inverse Kinematics

**3-Link Arm (Main Demo):**
- Uses iterative Jacobian transpose method (FABRIK-style)
- Joint limits enforced: Base [-180°, 0°], Joint1/2 [0°, 150°]
- Angular velocity clamping at 5°/frame to prevent flipping
- See `RobotArm.solveIK()` in script.js:30-96

**2-Link Arm (Teleop):**
- Analytical solution using law of cosines
- Elbow-up configuration preferred
- Workspace clamping to prevent singularities
- See `solveIK()` in TeleopInterface.js:62-84

### Task System

Tasks inherit from base `Task` class with methods:
- `update(mouseX, mouseY, dt)` - Process frame logic, check success/fail conditions, trigger CSV export
- `draw(ctx)` - Render task elements
- `getInstruction()` - Return user-facing text
- `getState()` - Return state vector for ML training
- `getAction()` - Return action deltas for ML training
- `reset()` - Initialize new task instance

**Critical task implementation details:**
- When `success` or `failed` flag is set to true, immediately call:
  1. `recorder.recordOutcome("success")` or `recorder.recordOutcome("fail")` - adds final outcome row
  2. `recorder.downloadCSV(taskType)` - saves CSV with task-specific name
  3. `recorder.reset()` - clears data for next task
- Use task-specific strings: `"Reach"` for ReachTask, `"PickPlace"` for PickAndPlaceTask
- Set timeout for visual feedback delay (1-2s) separately from data recording
- The recorder checks `task.success` and `task.failed` flags to stop recording regular frames

### Data Format

**CSV columns (main demo):**
`timestamp, taskType, instruction, q1, q2, q3, commandX, commandY, goalX, goalY, dq1, dq2, dq3, final_status`

**CSV structure:**
- All rows: Regular frame data with `final_status` empty
- Last row only: `final_status` set to "success" or "fail"
- Training uses only successful trajectories (filters by `final_status == "success"` in last row)

**JSON format (teleop interface):**
```json
{
  "metadata": { "exportedAt": "ISO-8601", "frameCount": N, "samplingRate": "10Hz" },
  "frames": [
    {
      "timestamp": ms,
      "state": [joint1_rad, joint2_rad],
      "action": [delta1_rad, delta2_rad],
      "target": [normalized_x, normalized_y],
      "instruction": "string"
    }
  ]
}
```

## File Structure

**Data Collection:**
- `index.html` - Main simulation UI
- `script.js` - Core simulation engine with robot arm, tasks, and data recording
- `style.css` - Minimal UI styling
- `server.py` - Data collection server with CORS support
- `src/teleop/TeleopInterface.js` - Hand tracking teleoperation interface
- `data/` - Collected training data (CSV files)

**VLA Training:**
- `train_vla.py` - Main training script for VLA model
- `test_vla.py` - Single-step prediction testing
- `simulate_vla.py` - Closed-loop simulation with visualization
- `visualize_data.py` - Data analysis and visualization tool
- `requirements.txt` - Python dependencies for training
- `README_TRAINING.md` - Training guide
- `vla_model_best.pth` - Saved best model checkpoint (generated)
- `vla_model_final.pth` - Final model checkpoint (generated)
- `training_curves.png` - Training/validation loss plot (generated)
- `vla_simulation.gif` - Animated policy execution (generated)
- `vla_trajectory.png` - Trajectory visualization (generated)

## Notes

- Arm type is fixed to 3-link in current version (2-link code removed per commit df5b82e)
- Ground collision detection prevents arm from going below canvas baseline
- Tasks auto-reset after success (1-1.5s delay) or timeout (2s delay)
- **Data recording stops immediately on success/fail**, before the visual feedback delay
- **CSV files are named by task type**: `Reach_[timestamp].csv` and `PickPlace_[timestamp].csv`
- Recording rate is tied to `requestAnimationFrame` (~60fps on most displays)
- Server implements basic path sanitization to prevent directory traversal attacks
- MediaPipe hand tracking requires external CDN (jsdelivr.net)
