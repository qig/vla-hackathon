#!/usr/bin/env python3
"""
Visualize the reachable workspace of the 3-link robotic arm
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches


def visualize_workspace():
    """Show the reachable workspace and collected goal positions"""

    # Arm configuration
    base_x, base_y = 640, 650
    link_lengths = [100, 100, 100]
    total_reach = sum(link_lengths)

    # Create figure
    fig, ax = plt.subplots(figsize=(12, 10))

    # Set canvas size
    ax.set_xlim(0, 1280)
    ax.set_ylim(0, 720)
    ax.set_aspect('equal')
    ax.invert_yaxis()
    ax.grid(True, alpha=0.3)
    ax.set_xlabel('X (pixels)', fontsize=12)
    ax.set_ylabel('Y (pixels)', fontsize=12)
    ax.set_title('3-Link Robotic Arm - Reachable Workspace', fontsize=14, weight='bold')

    # Draw ground
    ground = patches.Rectangle((0, 670), 1280, 50, linewidth=0,
                               edgecolor='none', facecolor='gray', alpha=0.3)
    ax.add_patch(ground)

    # Draw base
    base_circle = plt.Circle((base_x, base_y), 15, color='darkblue', zorder=5)
    ax.add_patch(base_circle)
    ax.text(base_x, base_y + 30, 'Base\n(640, 650)', ha='center', fontsize=10, weight='bold')

    # Draw maximum reachable workspace (full circle)
    max_workspace = plt.Circle((base_x, base_y), total_reach,
                               fill=False, color='red', linestyle='--',
                               linewidth=2, label=f'Max reach ({total_reach}px)')
    ax.add_patch(max_workspace)

    # Draw realistic workspace (upper semicircle, accounting for ground and joint limits)
    # Joint limits restrict to upper hemisphere mostly
    theta = np.linspace(np.pi, 0, 100)  # Upper semicircle
    workspace_x = base_x + total_reach * np.cos(theta)
    workspace_y = base_y + total_reach * np.sin(theta)
    ax.fill(workspace_x, workspace_y, alpha=0.2, color='green',
            label='Typical workspace')
    ax.plot(workspace_x, workspace_y, 'g-', linewidth=2)

    # Draw recommended testing zone (95% of max reach)
    safe_reach = total_reach * 0.95
    safe_theta = np.linspace(np.pi, 0, 100)
    safe_x = base_x + safe_reach * np.cos(safe_theta)
    safe_y = base_y + safe_reach * np.sin(safe_theta)
    ax.plot(safe_x, safe_y, 'b--', linewidth=1.5, alpha=0.7,
            label=f'Recommended zone ({safe_reach:.0f}px)')

    # Try to load and plot collected goals from data
    try:
        import glob
        import pandas as pd

        csv_files = glob.glob('data/Reach_*.csv')
        if csv_files:
            goal_xs, goal_ys = [], []
            for csv_file in csv_files[:10]:  # Sample first 10 files
                df = pd.read_csv(csv_file)
                if len(df) > 0:
                    goal_xs.append(df['goalX'].iloc[0])
                    goal_ys.append(df['goalY'].iloc[0])

            if goal_xs:
                ax.scatter(goal_xs, goal_ys, c='orange', s=100, alpha=0.7,
                          edgecolors='black', linewidth=1.5,
                          label=f'Collected goals (n={len(goal_xs)})', zorder=4)
    except:
        pass

    # Add distance markers
    for radius in [100, 200, 300]:
        circle = plt.Circle((base_x, base_y), radius, fill=False,
                           color='gray', linestyle=':', linewidth=1, alpha=0.5)
        ax.add_patch(circle)
        ax.text(base_x + radius, base_y, f'{radius}px',
               fontsize=8, color='gray', ha='left', va='center')

    # Add example valid goals
    examples = [
        (800, 400, 'Example 1'),
        (500, 450, 'Example 2'),
        (740, 400, 'Example 3'),
    ]
    for ex_x, ex_y, label in examples:
        dist = np.hypot(ex_x - base_x, ex_y - base_y)
        if dist <= total_reach:
            ax.plot(ex_x, ex_y, 'r*', markersize=15, zorder=4)
            ax.text(ex_x + 20, ex_y, f'{label}\n({ex_x},{ex_y})',
                   fontsize=8, ha='left')

    # Add legend
    ax.legend(loc='upper right', fontsize=10)

    # Add info text
    info_text = f"""
Workspace Info:
• Base position: ({base_x}, {base_y})
• Link lengths: {link_lengths}
• Total reach: {total_reach} pixels
• Valid goals: L2 distance ≤ {total_reach}

Formula: sqrt((x-{base_x})² + (y-{base_y})²) ≤ {total_reach}
    """
    ax.text(0.02, 0.98, info_text.strip(), transform=ax.transAxes,
           fontsize=9, verticalalignment='top', family='monospace',
           bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    plt.tight_layout()
    plt.savefig('workspace_visualization.png', dpi=150)
    print("Saved workspace visualization to workspace_visualization.png")
    plt.show()


if __name__ == '__main__':
    visualize_workspace()
