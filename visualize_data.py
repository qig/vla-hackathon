#!/usr/bin/env python3
"""
Visualize collected training data
"""

import glob
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


def load_all_reach_data(data_dir='data'):
    """Load all Reach CSV files"""
    pattern = f'{data_dir}/Reach_*.csv'
    csv_files = glob.glob(pattern)

    if len(csv_files) == 0:
        print(f"No CSV files found in {data_dir}")
        return None

    all_data = []
    success_count = 0
    fail_count = 0

    for csv_file in csv_files:
        df = pd.read_csv(csv_file)

        # Check outcome
        if len(df) > 0:
            # Check if last row has outcome
            last_row = df.iloc[-1]
            outcome = last_row.get('outcome', last_row.get('success', ''))

            if outcome == 'success' or outcome == 1:
                success_count += 1
            elif outcome == 'fail' or outcome == 0:
                fail_count += 1

            all_data.append(df)

    print(f"Loaded {len(csv_files)} trajectories: {success_count} success, {fail_count} fail")
    return all_data, success_count, fail_count


def plot_trajectory_analysis(all_data):
    """Plot various statistics about the collected data"""

    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    fig.suptitle('Reach Task Data Analysis', fontsize=16)

    # 1. Trajectory lengths
    lengths = [len(df) for df in all_data]
    axes[0, 0].hist(lengths, bins=20, edgecolor='black')
    axes[0, 0].set_xlabel('Trajectory Length (frames)')
    axes[0, 0].set_ylabel('Count')
    axes[0, 0].set_title('Trajectory Lengths')
    axes[0, 0].grid(True, alpha=0.3)

    # 2. Goal positions (scatter)
    all_goals_x = []
    all_goals_y = []
    for df in all_data:
        if len(df) > 0:
            all_goals_x.append(df['goalX'].iloc[0])
            all_goals_y.append(df['goalY'].iloc[0])

    axes[0, 1].scatter(all_goals_x, all_goals_y, alpha=0.6, s=100)
    axes[0, 1].set_xlabel('Goal X (pixels)')
    axes[0, 1].set_ylabel('Goal Y (pixels)')
    axes[0, 1].set_title('Goal Position Distribution')
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].invert_yaxis()  # Match canvas coordinates

    # 3. Joint angle distributions
    all_q1 = []
    all_q2 = []
    all_q3 = []
    for df in all_data:
        all_q1.extend(df['q1'].values)
        all_q2.extend(df['q2'].values)
        all_q3.extend(df['q3'].values)

    axes[0, 2].hist(all_q1, bins=30, alpha=0.5, label='q1', edgecolor='black')
    axes[0, 2].hist(all_q2, bins=30, alpha=0.5, label='q2', edgecolor='black')
    axes[0, 2].hist(all_q3, bins=30, alpha=0.5, label='q3', edgecolor='black')
    axes[0, 2].set_xlabel('Angle (radians)')
    axes[0, 2].set_ylabel('Count')
    axes[0, 2].set_title('Joint Angle Distributions')
    axes[0, 2].legend()
    axes[0, 2].grid(True, alpha=0.3)

    # 4. Action magnitude distributions
    all_dq1 = []
    all_dq2 = []
    all_dq3 = []
    for df in all_data:
        all_dq1.extend(np.abs(df['dq1'].values))
        all_dq2.extend(np.abs(df['dq2'].values))
        all_dq3.extend(np.abs(df['dq3'].values))

    axes[1, 0].hist(all_dq1, bins=30, alpha=0.5, label='|dq1|', edgecolor='black')
    axes[1, 0].hist(all_dq2, bins=30, alpha=0.5, label='|dq2|', edgecolor='black')
    axes[1, 0].hist(all_dq3, bins=30, alpha=0.5, label='|dq3|', edgecolor='black')
    axes[1, 0].set_xlabel('Action Magnitude (radians)')
    axes[1, 0].set_ylabel('Count')
    axes[1, 0].set_title('Action Magnitude Distributions')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].set_xlim(0, 0.1)  # Focus on typical range

    # 5. Sample trajectory (first successful one)
    sample_traj = None
    for df in all_data:
        if len(df) > 0:
            last_row = df.iloc[-1]
            outcome = last_row.get('outcome', last_row.get('success', ''))
            if outcome == 'success' or outcome == 1:
                sample_traj = df
                break

    if sample_traj is not None:
        axes[1, 1].plot(sample_traj['q1'], label='q1', linewidth=2)
        axes[1, 1].plot(sample_traj['q2'], label='q2', linewidth=2)
        axes[1, 1].plot(sample_traj['q3'], label='q3', linewidth=2)
        axes[1, 1].set_xlabel('Frame')
        axes[1, 1].set_ylabel('Angle (radians)')
        axes[1, 1].set_title('Sample Trajectory (Joint Angles)')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)

    # 6. Data statistics table
    axes[1, 2].axis('off')
    stats_text = f"""
    Data Statistics:

    Trajectories: {len(all_data)}
    Total Frames: {sum(lengths)}
    Avg Length: {np.mean(lengths):.1f} frames
    Min Length: {np.min(lengths)} frames
    Max Length: {np.max(lengths)} frames

    Joint Angles (rad):
    q1: [{np.min(all_q1):.3f}, {np.max(all_q1):.3f}]
    q2: [{np.min(all_q2):.3f}, {np.max(all_q2):.3f}]
    q3: [{np.min(all_q3):.3f}, {np.max(all_q3):.3f}]

    Actions (rad):
    dq1: [{np.min(all_dq1):.4f}, {np.max(all_dq1):.4f}]
    dq2: [{np.min(all_dq2):.4f}, {np.max(all_dq2):.4f}]
    dq3: [{np.min(all_dq3):.4f}, {np.max(all_dq3):.4f}]
    """
    axes[1, 2].text(0.1, 0.5, stats_text, fontsize=10, family='monospace',
                    verticalalignment='center')

    plt.tight_layout()
    plt.savefig('data_analysis.png', dpi=150)
    print("Saved visualization to data_analysis.png")
    plt.show()


def main():
    result = load_all_reach_data()

    if result is None:
        print("No data found. Collect some data first!")
        return

    all_data, success_count, fail_count = result

    if len(all_data) == 0:
        print("No trajectories found!")
        return

    print(f"\nGenerating visualizations...")
    plot_trajectory_analysis(all_data)


if __name__ == '__main__':
    main()
