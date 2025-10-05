"""
robot_viz.py

Visualizes a 6-axis industrial robot arm.

Author: Luigi Ferraioli
© 2025 Luigi Ferraioli - All rights reserved.
"""

import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
from src.six_axis_robot import SixAxisRobot


class RobotViz:
    """
    Visualizes a robotic arm in 3D space using Matplotlib.

    This class provides methods to render the robot's joints, links, and coordinate frames,
    including capabilities to display joint names and orientations. It supports
    customized drawing of the robot's components, such as coordinate crosses and transformed cubes.

    Attributes:
        ax (matplotlib.axes._subplots.Axes3DSubplot): The 3D axes used for plotting.
        robot (Robot): The robot instance containing joint and link information.

    Methods:
        _draw_rotated_cube(center, rotation_matrix, size=0.05, color='red'):
            Draws a cube at a specified position and orientation.

        draw_coordinate_cross(center, rotation_matrix, size=0.1):
            Draws a coordinate cross (X, Y, Z axes) at a given position and orientation.

        render_robot():
            Renders the robot with joints, links, and annotations in the 3D plot.
    """

    def __init__(self, robot: SixAxisRobot, ax=None):
        """
        Initializes the RobotViz with a given robot model.

        Args:
            robot (SixAxisRobot): The robot to visualize.
            ax (matplotlib.axes._subplots.Axes3DSubplot, optional):
                Optional existing 3D axis to draw into.
        """
        if ax is None:
            fig = plt.figure(figsize=(8, 8))
            self.ax = fig.add_subplot(111, projection='3d')
            self.fig = fig
        else:
            self.ax = ax
            self.fig = ax.figure
        self.robot = robot

    def _draw_coordinate_frame(self, center, rotation_matrix, size=0.05):
        """
        Draws a 3D coordinate frame (axes) at given center with orientation.

        Args:
            center (np.ndarray): The center position (3D).
            rotation_matrix (np.ndarray): 3x3 rotation matrix.
            size (float): Length of each axis line.
        """
        origin = center
        x_axis = rotation_matrix[:, 0] * size
        y_axis = rotation_matrix[:, 1] * size
        z_axis = rotation_matrix[:, 2] * size

        # X axis in red
        self.ax.plot([origin[0], origin[0] + x_axis[0]],
                     [origin[1], origin[1] + x_axis[1]],
                     [origin[2], origin[2] + x_axis[2]], color='red', linewidth=3)

        # Y axis in green
        self.ax.plot([origin[0], origin[0] + y_axis[0]],
                     [origin[1], origin[1] + y_axis[1]],
                     [origin[2], origin[2] + y_axis[2]], color='green', linewidth=3)

        # Z axis in blue
        self.ax.plot([origin[0], origin[0] + z_axis[0]],
                     [origin[1], origin[1] + z_axis[1]],
                     [origin[2], origin[2] + z_axis[2]], color='blue', linewidth=3)

    def update_robot(self):
        """
        Clears and redraws the robot in its current joint configuration,
        optimiert mit automatischer Achsenskalierung und besserer Visualisierung.
        """
        self.ax.clear()

        # Berechne Transformationen und Positionen aller Gelenke
        transformations = self.robot.forward_kinematics()
        positions = [T[:3, 3] for T in transformations]
        xs, ys, zs = zip(*positions)

        self.ax.plot(xs, ys, zs, marker='o', linestyle='-',
                     color='blue', linewidth=5, markersize=12)

        for i, pos in enumerate(positions[:-1]):
            self.ax.text(pos[0], pos[1], pos[2],
                         f"{self.robot.joints[i].name}", fontsize=9, fontweight='bold',  color='red')

        T_ee = transformations[-1]
        end_pos = T_ee[:3, 3]
        R_ee = T_ee[:3, :3]
        self._draw_coordinate_frame(end_pos, R_ee, size=0.05)

        # Achsenlimits automatisch basierend auf Positionen + Padding
        padding = 0.2
        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)

        self.ax.set_xlim(min_x - padding, max_x + padding)
        self.ax.set_ylim(min_y - padding, max_y + padding)
        self.ax.set_zlim(0, 1)

        # Titel, Labels, Grid und Box Aspect
        self.ax.set_title(f"Robot: {self.robot.name}",
                          fontsize=14, fontweight='bold')
        self.ax.set_xlabel('X (m)', fontsize=12)
        self.ax.set_ylabel('Y (m)', fontsize=12)
        self.ax.set_zlabel('Z (m)', fontsize=12)
        self.ax.grid(True, linestyle='--', alpha=0.5)
        self.ax.set_box_aspect([1, 1, 1])
        self.ax.view_init(elev=30, azim=45)

    def show(self):
        """
        Opens a standalone matplotlib window with the current robot pose.
        Only used for standalone testing or debugging.
        """
        self.update_robot()
        plt.show()
