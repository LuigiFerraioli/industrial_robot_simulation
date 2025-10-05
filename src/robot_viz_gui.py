"""
robot_viz_gui.py

Graphical user interface for robot visualization and interaction (PyQt6).

Author: Luigi Ferraioli
© 2025 Luigi Ferraioli - All rights reserved.
"""

import numpy as np

from PyQt6.QtWidgets import (
    QApplication, QWidget, QVBoxLayout, QHBoxLayout, QSlider,
    QLabel, QPushButton, QFormLayout, QDialog, QDialogButtonBox, QLineEdit, QMessageBox, QLabel, QVBoxLayout, QGroupBox, QFrame, QGraphicsDropShadowEffect, QTextEdit
)
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import QIcon, QFont, QColor
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from src.six_axis_robot import SixAxisRobot
from src.robot_viz import RobotViz


class TargetPoseDialog(QDialog):
    """
    Dialog window for entering a target pose (position and orientation)
    for the robot's end-effector.

    Fields:
        - x (m): X position in meters
        - y (m): Y position in meters
        - z (m): Z position in meters
        - roll (°): Rotation around X axis in degrees
        - pitch (°): Rotation around Y axis in degrees
        - yaw (°): Rotation around Z axis in degrees

    Returns:
        A list of floats [x, y, z, roll, pitch, yaw] if inputs are valid,
        or None if input parsing fails.
    """

    def __init__(self):
        """
        Initializes the dialog with labeled input fields for target
        position and orientation, and OK/Cancel buttons.
        """
        super().__init__()
        print("Super")
        self.setWindowTitle("Set Target Pose")
        self.layout = QFormLayout(self)
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.Dialog
            | Qt.WindowType.WindowStaysOnTopHint
        )
        self.fields = {}
        for label in ['x (m)', 'y (m)', 'z (m)', 'roll (°)', 'pitch (°)', 'yaw (°)']:
            line_edit = QLineEdit()
            self.fields[label] = line_edit
            self.layout.addRow(label, line_edit)

        self.buttons = QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        self.button_box = QDialogButtonBox(self.buttons)
        self.layout.addWidget(self.button_box)
        self.button_box.accepted.connect(self.accept)
        self.button_box.rejected.connect(self.reject)

        # Schatteneffekt hinzufügen
        shadow = QGraphicsDropShadowEffect(self)
        shadow.setBlurRadius(15)
        # schwarzer Schatten, 160 alpha (transparent)
        shadow.setColor(QColor(0, 0, 0, 160))
        shadow.setOffset(5, 5)
        self.setGraphicsEffect(shadow)

        # Optional: Rahmen und Hintergrundfarbe
        self.setStyleSheet("""
            QDialog {
                background-color: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #ffffff, stop:1 #e6e6e6);
                border: 2px solid #444444;
                border-radius: 12px;
                padding: 15px;
                color: #333333;
                font-family: "Segoe UI", Tahoma, Geneva, Verdana, sans-serif;
                font-size: 14px;
            }
        """)

    def set_values(self, pose):
        """
        Sets the input fields with the current pose values.

        Args:
            pose (list or tuple): [x, y, z, roll, pitch, yaw]
        """
        labels = ['x (m)', 'y (m)', 'z (m)', 'roll (°)',
                  'pitch (°)', 'yaw (°)']
        for label, value in zip(labels, pose):
            self.fields[label].setText(f"{value:.2f}")

    def get_values(self):
        """
        Validates and returns the entered values as floats.

        Returns:
            list[float] | None: A list [x, y, z, roll, pitch, yaw] if all values
            are valid floats and the (x, y, z) vector is within 0.9m.
            Shows a warning and returns None otherwise.
        """
        values = []
        for label, field in self.fields.items():
            text = field.text().strip()
            if not text:
                QMessageBox.warning(self, "Input Error",
                                    f"Field '{label}' is empty.")
                return None
            try:
                value = float(text)
                values.append(value)
            except ValueError:
                QMessageBox.warning(self, "Input Error",
                                    f"Field '{label}' must be a valid number.")
                return None

        # Prüfe, ob die Länge von (x, y, z) <= 0.9 ist
        x, y, z = values[0:3]
        length = (x**2 + y**2 + z**2)**0.5
        max_length = 0.9
        if length > max_length:
            QMessageBox.warning(
                self,
                "Position Limit Exceeded",
                f"The total position vector length is {length:.3f} m, which exceeds the maximum of {max_length:.1f} m.\n"
                f"Please reduce x, y, or z accordingly."
            )
            return None

        return values


class RobotVizGui(QWidget):
    """
    GUI window for visualizing and interacting with the 6-axis robot.

    Attributes:
        robot (SixAxisRobot): The robot model instance.
        viz (RobotViz): Visualization handler for the robot.
    """

    def __init__(self):
        """
        Initializes the GUI window, sets up the robot and visualization,
        and prepares the user interface.
        """
        super().__init__()
        self.setWindowTitle("6-Axis Robot GUI")
        self.setWindowIcon(QIcon("image/LogoIcon.png"))

        self.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint, True)
        self.robot = SixAxisRobot()
        self.viz = RobotViz(self.robot)

        self._init_ui()
        self.update_gui()
        self.center_on_screen()

    def center_on_screen(self):
        """
        Centers the application window on the primary screen
        and maximizes the window.
        """
        screen = QApplication.primaryScreen()
        screen_geometry = screen.availableGeometry()
        frame_geometry = self.frameGeometry()
        frame_geometry.moveCenter(screen_geometry.center())
        self.move(frame_geometry.topLeft())
        self.showMaximized()

    def keyPressEvent(self, event):
        """
        Handles key press events.

        Args:
            event (QKeyEvent): The key event.

        Closes the window if the Escape key is pressed.
        """
        if event.key() == Qt.Key.Key_Escape:
            self.close()

    def _init_ui(self):
        main_layout = QHBoxLayout(self)
        self.canvas = FigureCanvas(self.viz.fig)
        main_layout.addWidget(self.canvas, stretch=3)
        control_layout = QVBoxLayout()
        main_layout.addLayout(control_layout, stretch=1)

        slider_title = QLabel("Joint Sliders")
        slider_title.setFont(QFont("Arial", 12, QFont.Weight.Bold))
        slider_title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        control_layout.addWidget(slider_title)

        # Define Slider
        self.sliders = []
        self.slider_value_labels = []

        for i, joint in enumerate(self.robot.joints):
            label = QLabel(
                f"{joint.name} ({joint.min_angle}° to {joint.max_angle}°)")
            control_layout.addWidget(label)

            # Values for slider
            slider_layout = QHBoxLayout()
            slider = QSlider(Qt.Orientation.Horizontal)
            slider.setMinimum(int(joint.min_angle))
            slider.setMaximum(int(joint.max_angle))
            slider.setValue(int(joint.current_angle))
            slider.setSingleStep(1)
            slider.valueChanged.connect(
                lambda val, idx=i: self.slider_changed(idx, val))
            slider_layout.addWidget(slider)
            value_label = QLabel(str(int(joint.current_angle)))
            value_label.setFixedWidth(30)
            slider_layout.addWidget(value_label)
            control_layout.addLayout(slider_layout)
            self.sliders.append(slider)
            self.slider_value_labels.append(value_label)

        # Joint Pose
        control_layout.addSpacing(40)
        joint_pose_title = QLabel("Joint Poses")
        joint_pose_title.setFont(QFont("Arial", 12, QFont.Weight.Bold))
        joint_pose_title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        control_layout.addWidget(joint_pose_title)
        control_layout.addSpacing(10)

        joint_pose_group = QGroupBox()
        joint_pose_layout = QVBoxLayout()
        self.joint_pose_labels = []
        num_joints = len(self.robot.get_joints())
        for i in range(num_joints):
            label = QLabel(
                f"Joint {i} Pose:\n"
                f"Position: x=0.000, y=0.000, z=0.000\n"
                f"Orientation: roll=0.00°, pitch=0.00°, yaw=0.00°"
            )
            label.setFont(QFont("Courier New"))
            label.setWordWrap(True)
            label.setMinimumWidth(220)
            joint_pose_layout.addWidget(label)

            if i < num_joints - 1:
                line = QFrame()
                line.setFrameShape(QFrame.Shape.HLine)
                line.setFrameShadow(QFrame.Shadow.Sunken)
                joint_pose_layout.addWidget(line)

            self.joint_pose_labels.append(label)

        self.end_effector_label = QLabel(
            "End-Effector Pose:\n"
            "  Position: x=0.000, y=0.000, z=0.000\n"
            "  Orientation: roll=0.00°, pitch=0.00°, yaw=0.00°"
        )
        self.end_effector_label.setFont(QFont("Courier New"))
        self.end_effector_label.setWordWrap(True)
        self.end_effector_label.setMinimumWidth(220)
        joint_pose_layout.addSpacing(10)
        joint_pose_layout.addWidget(self.end_effector_label)
        joint_pose_group.setLayout(joint_pose_layout)
        control_layout.addWidget(joint_pose_group)

        # Buttons
        control_layout.addSpacing(40)
        self.home_button = QPushButton("Home Position")
        self.home_button.clicked.connect(self.set_home_position)
        control_layout.addWidget(self.home_button)

        self.target_button = QPushButton("Move to Target Pose")
        self.target_button.clicked.connect(self.set_target_position)
        control_layout.addWidget(self.target_button)

        # Status display for last movement
        self.status_label = QLabel("Last Movement Info:")
        self.status_text = QTextEdit()
        self.status_text.setReadOnly(True)
        self.status_text.setFixedHeight(120)

        control_layout.addWidget(self.status_label)
        control_layout.addWidget(self.status_text)
        control_layout.addStretch()

    def update_gui(self):
        """
        Updates the entire GUI to reflect the robot's current state.

        This includes:
        - Redrawing the robot visualization on the canvas.
        - Updating the joint pose labels with current positions and orientations.
        - Updating the end-effector pose label.

        Should be called after any changes to the robot's joint angles or configuration.
        """
        self.update_plot()
        self.update_all_joints_display()

    def slider_changed(self, index, value):
        """
        Called when a joint slider value changes.

        Args:
            index (int): Index of the joint whose slider changed.
            value (int): New slider value representing the joint angle in degrees.

        Updates the robot's joint angle, updates the displayed slider value,
        redraws the robot visualization, and updates the end-effector pose display.
        """
        self.robot.set_joint_angle(index, value)
        self.slider_value_labels[index].setText(
            str(value))
        self.update_gui()

    def update_plot(self):
        """
        Updates the robot visualization plot.

        Calls the RobotViz update method to redraw the robot in its current
        joint configuration, then refreshes the matplotlib canvas.
        """
        self.viz.update_robot()
        self.canvas.draw_idle()

    def update_all_joints_display(self):
        """
        Updates the text labels for all robot joint poses, including the end-effector.

        Retrieves pose data (position and orientation) from the robot and updates 
        each corresponding joint label in the GUI. The end-effector pose is shown last.
        """
        joint_poses = self.robot.get_all_joint_poses()

        for i, (label, pose) in enumerate(zip(self.joint_pose_labels, joint_poses)):
            x, y, z, roll, pitch, yaw = pose
            text = (
                f"Joint {i}:\n"
                f"  Position: x={self._format_value(x, 4)}, y={self._format_value(y, 4)}, z={self._format_value(z, 4)}\n"
                f"  Orientation: roll={self._format_value(roll, 1)}°, "
                f"pitch={self._format_value(pitch, 1)}°, yaw={self._format_value(yaw, 1)}°"
            )
            label.setText(text)

        if len(joint_poses) > len(self.joint_pose_labels):
            x, y, z, roll, pitch, yaw = joint_poses[len(
                self.joint_pose_labels)]
            self.end_effector_label.setText(
                f"End-Effector Pose:\n"
                f"  Position: x={self._format_value(x, 4)}, y={self._format_value(y, 4)}, z={self._format_value(z, 4)}\n"
                f"  Orientation: roll={self._format_value(roll, 1)}°, "
                f"pitch={self._format_value(pitch, 1)}°, yaw={self._format_value(yaw, 1)}°"
            )

    def set_home_position(self):
        """
        Resets the robot to its home position by computing the inverse kinematics
        for the home pose and updating the joint angles and GUI accordingly.

        Steps:
            1. Reset joint angles to default home values.
            2. Compute the home pose using forward kinematics.
            3. Solve inverse kinematics for the home pose.
            4. If a solution is found, update joint angles and sliders.
            5. Refresh the GUI to reflect changes.

        If the inverse kinematics solver fails, prints an error message.
        """
        current_angles = [joint.current_angle for joint in self.robot.joints]
        current_pose = self.robot.kinematics.forward_kinematics()[-1]
        target_pose = self.robot._initial_transform

        ik_angles = self.robot.kinematics.inverse_kinematics(target_pose)

        if ik_angles is not None:
            self.smooth_transition_to_pose(
                current_angles=current_angles, target_angles=ik_angles, target_transform=target_pose)
        else:
            print("Inverse kinematics for the home position could not be solved.")

    def set_target_position(self):
        """
        Opens a dialog to enter a target pose for the end-effector.

        If the user confirms valid input, extracts the target position (x, y, z)
        and orientation (roll, pitch, yaw) values, constructs a transformation matrix,
        and uses inverse kinematics to compute the required joint angles.

        If successful, performs a smooth joint angle transition and updates the GUI.
        """
        dialog = TargetPoseDialog()
        current_pose = self.robot.get_end_effector_pose()
        current_angles = [joint.current_angle for joint in self.robot.joints]
        dialog.set_values(current_pose)

        if dialog.exec() == QDialog.DialogCode.Accepted:
            values = dialog.get_values()
            if values:
                x, y, z, roll, pitch, yaw = values

                target_transform = self.robot.kinematics.pose_from_position_rpy(
                    x, y, z, roll, pitch, yaw)
                joint_angles = self.robot.kinematics.inverse_kinematics(
                    target_transform)

                if joint_angles is not None:
                    print("Inverse kinematics succeeded.\n")
                    self.smooth_transition_to_pose(
                        current_angles, target_angles=joint_angles, target_transform=target_transform)
                else:
                    print("Inverse kinematics failed. Target pose may be unreachable.")
            else:
                print("Invalid input. Please enter valid numbers.")

    def set_target_sequence_position(self, value_list):
        """
        Executes a sequence of target poses given as a list of [x, y, z, roll, pitch, yaw].

        Args:
            value_list (list[list[float]]): List of poses, where each pose is a list of 6 floats.
        """
        for idx, values in enumerate(value_list):
            if not values or len(values) != 6:
                print(f"Skipping invalid pose at index {idx}: {values}")
                continue

            x, y, z, roll, pitch, yaw = values
            current_angles = [
                joint.current_angle for joint in self.robot.joints]

            target_transform = self.robot.kinematics.pose_from_position_rpy(
                x, y, z, roll, pitch, yaw
            )

            joint_angles = self.robot.kinematics.inverse_kinematics(
                target_transform)

            if joint_angles is not None:
                print(f"[{idx}] Inverse kinematics succeeded.")
                self.smooth_transition_to_pose(
                    current_angles,
                    target_angles=joint_angles,
                    target_transform=target_transform
                )
            else:
                print(
                    f"[{idx}] Inverse kinematics failed. Pose may be unreachable: {values}")

    def _format_value(self, value, decimals=4):
        """
        Formats a float value to a fixed number of decimal places, avoiding negative zero.

        If the value is very close to zero (within 10^(-decimals)), it is treated as 0.0 
        to prevent displaying values like -0.0000.

        Args:
            value (float): The number to format.
            decimals (int): Number of decimal places to round to (default is 4).

        Returns:
            str: Formatted string representation of the value with the given precision.
        """
        if abs(value) < 10**(-decimals):
            value = 0.0
        return f"{value:.{decimals}f}"

    def smooth_transition_to_pose(self, current_angles, target_angles, target_transform, duration=2.0, steps=100):
        """
        Starts a smooth transition to the target joint angles using cosine interpolation.
        Uses QTimer for non-blocking animation.

        Args:
            current_angles (list[float]): Current joint angles [deg].
            target_angles (list[float]): Desired joint angles [deg].
            duration (float): Total movement time in seconds.
            steps (int): Number of interpolation frames.
        """
        self._step = 0
        self._steps = steps
        self._dt = duration / steps
        self._current_angles = current_angles
        self._target_angles = target_angles

        def update_step():
            t = self._step / self._steps
            alpha = 0.5 * (1 - np.cos(np.pi * t))

            interpolated = [
                (1 - alpha) * curr + alpha * target
                for curr, target in zip(self._current_angles, self._target_angles)
            ]

            for i, angle in enumerate(interpolated):
                self.robot.joints[i].current_angle = angle
                self.sliders[i].setValue(int(angle))

            self.update_gui()

            self._step += 1
            if self._step > self._steps:
                self._timer.stop()
                current_transform = self.robot.kinematics.forward_kinematics(
                )[-1]
                self.update_movement_status(
                    current_transform, target_transform)

        self._timer = QTimer()
        self._timer.timeout.connect(update_step)
        self._timer.start(int(self._dt * 1000))

    def update_movement_status(self, current_pose, target_pose):
        """
        Updates the GUI text field with current vs target pose and error metrics.

        Args:
            current_pose (np.ndarray): Current end-effector pose (4x4 matrix).
            target_pose (np.ndarray): Target end-effector pose (4x4 matrix).
        """
        trans_error, rot_error = self.robot.kinematics.compute_pose_error(
            current_pose, target_pose)

        text = (
            "Target Pose:\n"
            + str(np.round(target_pose[:3, 3], 4)) + "\n"
            + "Current Pose:\n"
            + str(np.round(current_pose[:3, 3], 4)) + "\n"
            + f"Translation Error: {trans_error:.4f} m\n"
            + f"Rotation Error: {rot_error:.2f}°"
        )
        self.status_text.setText(text)
