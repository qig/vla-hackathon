#!/usr/bin/env python3
"""
VLA Closed-Loop Simulation
Run the trained policy in a loop to reach targets, with visualization
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from train_vla import VLANetwork


class RobotArm3Link:
    """3-Link robotic arm simulator matching the JavaScript version"""

    def __init__(self, base_x=640, base_y=650, link_lengths=[100, 100, 100]):
        self.base_x = base_x
        self.base_y = base_y
        self.links = link_lengths
        self.total_reach = sum(link_lengths)  # Maximum reachable distance

        # Initialize to starting position (matching script.js)
        self.angles = np.array([-np.pi/2, 0.1, 0.1], dtype=np.float32)

        # Joint limits (matching script.js)
        self.limits = [
            (-np.pi, 0),           # Base: -180° to 0°
            (0, 150 * np.pi / 180), # Joint 1: 0° to 150°
            (0, 150 * np.pi / 180)  # Joint 2: 0° to 150°
        ]

    def is_goal_reachable(self, goal_x, goal_y):
        """Check if goal is within reachable workspace"""
        distance = np.hypot(goal_x - self.base_x, goal_y - self.base_y)
        return distance <= self.total_reach

    def generate_random_goal(self, margin=0.95):
        """
        Generate a random reachable goal position

        Args:
            margin: Use only margin * total_reach to ensure goal is comfortably reachable
        """
        # Match data-collection ReachTask sampling, but restrict goals to the right side.
        # Canvas bounds match the rendering in animate_episode(): 1280x720 with ground at y=720-50.
        ground_y = 720 - 50
        min_x = self.base_x + 50
        max_x = 1280 - 100
        min_y = 50
        max_y = ground_y - 100

        reach_limit = self.total_reach * margin

        goal_x, goal_y = float(self.base_x), float(self.base_y)
        for _ in range(100):
            goal_x = np.random.uniform(min_x, max_x)
            goal_y = np.random.uniform(min_y, max_y)
            dist = np.hypot(goal_x - self.base_x, goal_y - self.base_y)
            if dist < reach_limit:
                break

        # Clamp for safety (in case parameters change).
        goal_x = float(np.clip(goal_x, min_x, 1280 - 50))
        goal_y = float(np.clip(goal_y, min_y, max_y))
        return goal_x, goal_y

    def get_state(self, goal_x, goal_y):
        """Get current state vector"""
        return np.array([
            self.angles[0],
            self.angles[1],
            self.angles[2],
            goal_x,
            goal_y
        ], dtype=np.float32)

    def step(self, action):
        """Apply action (angle deltas) to update state"""
        # Update angles
        self.angles += action

        # Enforce joint limits
        for i in range(len(self.angles)):
            # Normalize to [-π, π]
            while self.angles[i] > np.pi:
                self.angles[i] -= 2 * np.pi
            while self.angles[i] < -np.pi:
                self.angles[i] += 2 * np.pi

            # Clamp to limits
            self.angles[i] = np.clip(self.angles[i],
                                     self.limits[i][0],
                                     self.limits[i][1])

    def get_joint_positions(self):
        """Get positions of all joints for visualization"""
        positions = [(self.base_x, self.base_y)]

        x, y = self.base_x, self.base_y
        angle_sum = 0

        for i in range(len(self.links)):
            angle_sum += self.angles[i]
            x += self.links[i] * np.cos(angle_sum)
            y += self.links[i] * np.sin(angle_sum)
            positions.append((x, y))

        return positions

    def get_end_effector_pos(self):
        """Get end effector position"""
        positions = self.get_joint_positions()
        return positions[-1]

    def reset(self, random_start=False):
        """Reset arm to initial configuration"""
        if random_start:
            # Random valid starting angles
            self.angles[0] = np.random.uniform(self.limits[0][0], self.limits[0][1])
            self.angles[1] = np.random.uniform(self.limits[1][0], self.limits[1][1])
            self.angles[2] = np.random.uniform(self.limits[2][0], self.limits[2][1])
        else:
            self.angles = np.array([-np.pi/2, 0.1, 0.1], dtype=np.float32)


def run_episode(model, robot, goal_x, goal_y, max_steps=300, threshold=15.0, device='cpu', norm_stats=None):
    """
    Run one episode: robot tries to reach goal using trained policy

    Returns:
        trajectory: list of (joint_positions, end_effector_pos) tuples
        success: whether goal was reached
        steps: number of steps taken
    """
    model.eval()
    trajectory = []

    for step in range(max_steps):
        # Get current state
        state = robot.get_state(goal_x, goal_y)

        # Record current position
        joint_positions = robot.get_joint_positions()
        end_effector = robot.get_end_effector_pos()
        trajectory.append((joint_positions, end_effector))

        # Check if goal reached
        distance = np.hypot(end_effector[0] - goal_x, end_effector[1] - goal_y)
        if distance < threshold:
            return trajectory, True, step + 1

        # Predict action using policy
        with torch.no_grad():
            state_tensor = torch.from_numpy(state).float().unsqueeze(0).to(device)
            if norm_stats is not None:
                state_tensor = (state_tensor - norm_stats['state_mean']) / norm_stats['state_std']
            action_tensor = model(state_tensor).cpu()[0]
            if norm_stats is not None:
                action_tensor = action_tensor * norm_stats['action_std'] + norm_stats['action_mean']
            action = action_tensor.numpy()

        # Apply action
        robot.step(action)

    # Failed to reach goal
    return trajectory, False, max_steps


def animate_episode(trajectory, goal_x, goal_y, success, steps, save_path='vla_simulation.gif'):
    """Create animation of the episode matching browser rendering style"""

    fig, ax = plt.subplots(figsize=(12.8, 7.2))  # Match 1280x720 aspect ratio

    # Colors matching script.js
    BG_COLOR = '#222222'
    GROUND_COLOR = '#444444'
    ARM_COLOR = '#ffffff'
    JOINT_COLOR = '#ff5722'  # Orange joints
    END_EFFECTOR_COLOR = '#00bcd4'  # Cyan end effector
    GOAL_COLOR = 'red'
    TRAIL_COLOR = '#00bcd4'

    # Set up plot with dark theme matching browser
    fig.patch.set_facecolor(BG_COLOR)
    ax.set_facecolor(BG_COLOR)
    ax.set_xlim(0, 1280)
    ax.set_ylim(0, 720)
    ax.set_aspect('equal')
    ax.invert_yaxis()  # Match canvas coordinates
    ax.set_xlabel('X (pixels)', color='white')
    ax.set_ylabel('Y (pixels)', color='white')
    ax.tick_params(colors='white')
    for spine in ax.spines.values():
        spine.set_color('white')

    # Draw ground line (matching script.js: groundY = canvas.height - 50)
    ground_y = 720 - 50
    ax.axhline(y=ground_y, color=GROUND_COLOR, linewidth=50, solid_capstyle='butt')
    ax.fill_between([0, 1280], [ground_y, ground_y], [720, 720], color=GROUND_COLOR)

    # Draw workspace boundary
    base_x, base_y = trajectory[0][0][0]
    max_reach = 300  # Sum of link lengths
    circle = plt.Circle((base_x, base_y), max_reach, fill=False,
                        color='cyan', linestyle='--', alpha=0.3, linewidth=2)
    ax.add_patch(circle)

    # Draw goal (red circle, radius 10 - matching script.js)
    goal_circle = plt.Circle((goal_x, goal_y), 10, color=GOAL_COLOR, alpha=0.9)
    ax.add_patch(goal_circle)

    # Initialize arm - single line for all segments (white, thick)
    arm_line, = ax.plot([], [], '-', linewidth=5, color=ARM_COLOR,
                        solid_capstyle='round', solid_joinstyle='round')

    # Joint markers (orange circles, radius 6)
    joint_markers, = ax.plot([], [], 'o', markersize=12, color=JOINT_COLOR,
                             markeredgecolor=JOINT_COLOR)

    # End effector marker (cyan circle, radius 6)
    end_effector_marker, = ax.plot([], [], 'o', markersize=12, color=END_EFFECTOR_COLOR,
                                    markeredgecolor=END_EFFECTOR_COLOR)

    # End effector trail
    trail_x, trail_y = [], []
    trail_line, = ax.plot([], [], '-', alpha=0.4, linewidth=1.5, color=TRAIL_COLOR)

    # Text annotations with white color
    title_text = ax.text(0.5, 1.02, '', transform=ax.transAxes,
                         ha='center', fontsize=14, weight='bold', color='white')
    step_text = ax.text(0.02, 0.98, '', transform=ax.transAxes,
                       ha='left', va='top', fontsize=11, family='monospace',
                       color='white', bbox=dict(boxstyle='round', facecolor=BG_COLOR, alpha=0.8))

    def init():
        arm_line.set_data([], [])
        joint_markers.set_data([], [])
        end_effector_marker.set_data([], [])
        trail_line.set_data([], [])
        return [arm_line, joint_markers, end_effector_marker, trail_line, title_text, step_text, goal_circle]

    def update(frame):
        if frame >= len(trajectory):
            frame = len(trajectory) - 1

        joint_positions, end_effector = trajectory[frame]

        # Update arm line (all segments as one line)
        x_data = [pos[0] for pos in joint_positions]
        y_data = [pos[1] for pos in joint_positions]
        arm_line.set_data(x_data, y_data)

        # Update joint markers (all joints except end effector)
        joint_markers.set_data(x_data[:-1], y_data[:-1])

        # Update end effector marker
        end_effector_marker.set_data([end_effector[0]], [end_effector[1]])

        # Update goal color (green when reached)
        distance = np.hypot(end_effector[0] - goal_x, end_effector[1] - goal_y)
        if distance < 15:
            goal_circle.set_color('#00ff00')  # Green when reached
        else:
            goal_circle.set_color(GOAL_COLOR)

        # Update trail
        trail_x.append(end_effector[0])
        trail_y.append(end_effector[1])
        trail_line.set_data(trail_x, trail_y)

        # Update text
        status = "SUCCESS" if success and frame == len(trajectory) - 1 else "Running"
        title_text.set_text(f'VLA Policy Execution - {status}')
        step_text.set_text(f'Step: {frame}/{len(trajectory)}\n'
                          f'Distance to goal: {distance:.1f}px\n'
                          f'End effector: ({end_effector[0]:.1f}, {end_effector[1]:.1f})')

        return [arm_line, joint_markers, end_effector_marker, trail_line, title_text, step_text, goal_circle]

    anim = animation.FuncAnimation(fig, update, init_func=init,
                                   frames=len(trajectory), interval=50,
                                   blit=True, repeat=True)

    # Save animation
    print(f"Saving animation to {save_path}...")
    anim.save(save_path, writer='pillow', fps=20)
    print(f"Animation saved!")

    plt.close()


def plot_static_visualization(trajectory, goal_x, goal_y, success, steps):
    """Create static plot showing the full trajectory matching browser rendering style"""

    # Colors matching script.js
    BG_COLOR = '#222222'
    GROUND_COLOR = '#444444'
    ARM_COLOR = '#ffffff'
    JOINT_COLOR = '#ff5722'  # Orange joints
    END_EFFECTOR_COLOR = '#00bcd4'  # Cyan end effector
    GOAL_COLOR = '#00ff00' if success else 'red'
    TRAIL_COLOR = '#00bcd4'

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    fig.patch.set_facecolor(BG_COLOR)

    # Left plot: Trajectory with browser-style rendering
    ax1.set_facecolor(BG_COLOR)
    ax1.set_xlim(0, 1280)
    ax1.set_ylim(0, 720)
    ax1.set_aspect('equal')
    ax1.invert_yaxis()
    ax1.set_xlabel('X (pixels)', color='white')
    ax1.set_ylabel('Y (pixels)', color='white')
    ax1.set_title(f'Trajectory - {"Success" if success else "Failed"} ({steps} steps)',
                  color='white', fontsize=14, weight='bold')
    ax1.tick_params(colors='white')
    for spine in ax1.spines.values():
        spine.set_color('white')

    # Draw ground (matching script.js)
    ground_y = 720 - 50
    ax1.fill_between([0, 1280], [ground_y, ground_y], [720, 720], color=GROUND_COLOR)

    # Draw workspace
    base_x, base_y = trajectory[0][0][0]
    circle = plt.Circle((base_x, base_y), 300, fill=False,
                        color='cyan', linestyle='--', alpha=0.3, linewidth=2)
    ax1.add_patch(circle)

    # Draw goal (matching script.js style)
    goal_circle = plt.Circle((goal_x, goal_y), 10, color=GOAL_COLOR, alpha=0.9)
    ax1.add_patch(goal_circle)

    # Draw trajectory trail (cyan like end effector)
    end_effector_trajectory = [pos[1] for pos in trajectory]
    traj_x = [pos[0] for pos in end_effector_trajectory]
    traj_y = [pos[1] for pos in end_effector_trajectory]
    ax1.plot(traj_x, traj_y, '-', alpha=0.5, linewidth=2, color=TRAIL_COLOR, label='End effector path')

    # Draw start and end positions
    ax1.plot(traj_x[0], traj_y[0], 'o', markersize=12, color='#00ff00',
             markeredgecolor='white', markeredgewidth=1, label='Start')
    ax1.plot(traj_x[-1], traj_y[-1], '^', markersize=12, color=END_EFFECTOR_COLOR,
             markeredgecolor='white', markeredgewidth=1, label='End')

    # Draw final arm configuration (matching script.js style)
    final_joints = trajectory[-1][0]

    # Draw arm segments (white)
    arm_x = [pos[0] for pos in final_joints]
    arm_y = [pos[1] for pos in final_joints]
    ax1.plot(arm_x, arm_y, '-', linewidth=5, color=ARM_COLOR,
             solid_capstyle='round', solid_joinstyle='round')

    # Draw joints (orange)
    ax1.plot(arm_x[:-1], arm_y[:-1], 'o', markersize=12, color=JOINT_COLOR)

    # Draw end effector (cyan)
    ax1.plot(arm_x[-1], arm_y[-1], 'o', markersize=12, color=END_EFFECTOR_COLOR)

    ax1.legend(facecolor=BG_COLOR, edgecolor='white', labelcolor='white', loc='upper left')

    # Right plot: Distance over time (matching dark theme)
    ax2.set_facecolor(BG_COLOR)
    distances = [np.hypot(pos[1][0] - goal_x, pos[1][1] - goal_y)
                 for pos in trajectory]
    ax2.plot(distances, linewidth=2, color=TRAIL_COLOR)
    ax2.axhline(y=15, color='#00ff00', linestyle='--', linewidth=2, label='Success threshold')
    ax2.set_xlabel('Step', color='white')
    ax2.set_ylabel('Distance to Goal (pixels)', color='white')
    ax2.set_title('Distance to Goal Over Time', color='white', fontsize=14, weight='bold')
    ax2.tick_params(colors='white')
    ax2.grid(True, alpha=0.2, color='white')
    for spine in ax2.spines.values():
        spine.set_color('white')
    ax2.legend(facecolor=BG_COLOR, edgecolor='white', labelcolor='white')

    plt.tight_layout()
    plt.savefig('vla_trajectory.png', dpi=150, facecolor=BG_COLOR, edgecolor='none')
    print("Saved trajectory plot to vla_trajectory.png")
    plt.show()


def main():
    import argparse

    parser = argparse.ArgumentParser(description='Simulate VLA policy')
    parser.add_argument('--model', default='vla_model_best.pth', help='Model checkpoint path')
    parser.add_argument('--goal-x', type=float, default=None, help='Goal X position (default: random)')
    parser.add_argument('--goal-y', type=float, default=None, help='Goal Y position (default: random)')
    parser.add_argument('--random-start', action='store_true', help='Random starting configuration')
    parser.add_argument('--max-steps', type=int, default=300, help='Maximum steps per episode')
    parser.add_argument('--no-animation', action='store_true', help='Skip animation (faster)')
    args = parser.parse_args()

    # Load model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = VLANetwork(state_dim=5, action_dim=3, hidden_dim=128)

    try:
        try:
            checkpoint = torch.load(args.model, map_location=device, weights_only=True)
        except TypeError:
            checkpoint = torch.load(args.model, map_location=device)
        except Exception:
            # Legacy checkpoints may include pickled numpy objects; allow unsafe load as fallback.
            try:
                checkpoint = torch.load(args.model, map_location=device, weights_only=False)
            except TypeError:
                checkpoint = torch.load(args.model, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.to(device)
        print(f"Loaded model from {args.model}")
        print(f"Validation loss: {checkpoint.get('val_loss', 'N/A')}")
        norm_stats = None
        if all(k in checkpoint for k in ['state_mean', 'state_std', 'action_mean', 'action_std']):
            norm_stats = {
                'state_mean': torch.as_tensor(checkpoint['state_mean'], dtype=torch.float32).unsqueeze(0).to(device),
                'state_std': torch.as_tensor(checkpoint['state_std'], dtype=torch.float32).unsqueeze(0).to(device),
                'action_mean': torch.as_tensor(checkpoint['action_mean'], dtype=torch.float32).to('cpu'),
                'action_std': torch.as_tensor(checkpoint['action_std'], dtype=torch.float32).to('cpu'),
            }
            print("Normalization: enabled (loaded from checkpoint)")
        else:
            print("Normalization: not found in checkpoint (using raw inputs/outputs)")
    except FileNotFoundError:
        print(f"Error: Model file '{args.model}' not found!")
        print("Train a model first using: python3 train_vla.py")
        return

    # Create robot
    robot = RobotArm3Link()
    robot.reset(random_start=args.random_start)

    # Generate or validate goal
    if args.goal_x is None or args.goal_y is None:
        # Generate random reachable goal
        goal_x, goal_y = robot.generate_random_goal()
        print(f"\nGenerated random goal: ({goal_x:.1f}, {goal_y:.1f})")
    else:
        goal_x, goal_y = args.goal_x, args.goal_y

        # Validate goal is reachable
        if not robot.is_goal_reachable(goal_x, goal_y):
            distance = np.hypot(goal_x - robot.base_x, goal_y - robot.base_y)
            print(f"\n❌ ERROR: Goal is unreachable!")
            print(f"  Requested goal: ({goal_x:.1f}, {goal_y:.1f})")
            print(f"  Distance from base: {distance:.1f} pixels")
            print(f"  Maximum reach: {robot.total_reach:.1f} pixels")
            print(f"  Goal is {distance - robot.total_reach:.1f} pixels beyond reach")
            print(f"\nGenerating random reachable goal instead...")
            goal_x, goal_y = robot.generate_random_goal()
            print(f"New goal: ({goal_x:.1f}, {goal_y:.1f})")
        else:
            distance = np.hypot(goal_x - robot.base_x, goal_y - robot.base_y)
            print(f"\n✓ Goal is reachable (distance: {distance:.1f} / {robot.total_reach:.1f} pixels)")

    print(f"\nRunning episode:")
    print(f"  Goal: ({goal_x:.1f}, {goal_y:.1f})")
    print(f"  Starting angles: {robot.angles}")
    print(f"  Max steps: {args.max_steps}")

    # Run episode
    trajectory, success, steps = run_episode(
        model, robot, goal_x, goal_y,
        max_steps=args.max_steps, device=device, norm_stats=norm_stats
    )

    print(f"\nResult: {'SUCCESS' if success else 'FAILED'}")
    print(f"Steps taken: {steps}")

    final_pos = trajectory[-1][1]
    final_distance = np.hypot(final_pos[0] - goal_x, final_pos[1] - goal_y)
    print(f"Final distance to goal: {final_distance:.2f} pixels")

    # Visualize
    plot_static_visualization(trajectory, goal_x, goal_y, success, steps)

    if not args.no_animation:
        animate_episode(trajectory, goal_x, goal_y, success, steps)

    print("\nDone!")


if __name__ == '__main__':
    main()
