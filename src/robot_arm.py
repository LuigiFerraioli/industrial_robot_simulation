"""
robot_arm_interface.py

Interface definition for a generic robot arm model.

Author: Luigi Ferraioli
© 2025 Luigi Ferraioli - All rights reserved.
"""

from abc import ABC, abstractmethod
from typing import Optional, Tuple, List


class Joint:
    """
    Represents a single revolute or prismatic joint of a robot arm.

    Attributes:
        name (str): Identifier of the joint.
        min_angle (float): Minimum angle limit (degrees or radians).
        max_angle (float): Maximum angle limit.
        current_angle (float): Current joint angle.
        axis (Tuple[float, float, float]): Axis of motion (e.g., (1, 0, 0) for X-axis).
    """

    def __init__(self, name: str, min_angle: float, max_angle: float, current_angle: float, axis: Tuple[float, float, float]):
        self.name = name
        self.min_angle = min_angle
        self.max_angle = max_angle
        self.current_angle = current_angle
        self.axis = axis

    def __repr__(self):
        return f"<Joint {self.name}: {self.current_angle}°>"


class Link:
    """
    Represents a physical link between two joints of the robot.

    Attributes:
        name (str): Name of the link.
        length (float): Length of the link in meters.
        pose (Tuple[float, float, float]): Position (x, y, z) in space or relative pose.
    """

    def __init__(self, name: str, length: float, pos: Tuple[float, float, float]):
        self.name = name
        self.length = length
        self.position = pos

    def __repr__(self):
        return f"<Link {self.name}: {self.length}m>"


class IRobotArm(ABC):
    """
    Abstract base class for a robot arm structure.

    Attributes:
        name (str): Robot name or identifier.
        weight (float): Total weight of the robot in kg.
        joints (List[Joint]): List of robot joints.
        links (List[Link]): List of robot links.
        total_length (float): Computed total length of the arm when extended.
    """

    def __init__(self, name: str, weight: float, joints: List[Joint], links: List[Link]):
        self.name = name
        self.weight = weight
        self.joints = joints
        self.links = links
        self.total_length = sum(link.length for link in links)

    def get_joints(self):
        """
        Returns the list of joints.

        Returns:
            list: List of Joint objects.
        """
        return self.joints

    def get_links(self):
        """
        Returns the list of links.

        Returns:
            list: List of Link objects.
        """
        return self.links

    @abstractmethod
    def get_end_effector_position(self) -> Tuple[float, float, float]:
        """
        Returns the end-effector's 3D position (x, y, z).
        """
        pass

    @abstractmethod
    def get_end_effector_orientation(self) -> Tuple[float, float, float]:
        """
        Returns the end-effector's orientation as (roll, pitch, yaw) in degrees.
        """
        pass

    @abstractmethod
    def get_end_effector_pose(self) -> Tuple[float, float, float, float, float, float]:
        """
        Returns the end-effector's position (x, y, z) and orientation (roll, pitch, yaw).
        """
        pass

    @abstractmethod
    def get_joint_position(self, index: int) -> Tuple[float, float, float]:
        """
        Returns the 3D position (x, y, z) of the specified joint by index.
        """
        pass

    @abstractmethod
    def get_joint_orientation(self, index: int) -> Tuple[float, float, float]:
        """
        Returns the orientation (roll, pitch, yaw) in degrees of the specified joint by index.
        """
        pass

    @abstractmethod
    def get_joint_pose(self, index: int) -> Tuple[float, float, float, float, float, float]:
        """
        Returns the pose (x, y, z, roll, pitch, yaw) of the specified joint by index.
        """
        pass

    @abstractmethod
    def get_all_joint_poses(self) -> List[Tuple[float, float, float, float, float, float]]:
        """
        Returns a list of poses (x, y, z, roll, pitch, yaw) for all joints including the end-effector.
        """
        pass

    @abstractmethod
    def forward_kinematics(self) -> List[Tuple[float, float, float]]:
        """
        Compute the forward kinematics of the robot.

        Returns:
            List[Tuple[float, float, float]]: Poses of all joints/links.
        """
        pass

    @abstractmethod
    def reset(self) -> None:
        """
        Reset all joint states to the robot's default (home) configuration.
        """
        pass

    @abstractmethod
    def set_joint_angle(self, index: int, angle: float) -> None:
        """
        Set the angle of a specific joint.

        Args:
            index (int): Index of the joint (0-based).
            angle (float): Desired angle in degrees.
        """
        pass

    @abstractmethod
    def get_joint_angle(self, index: int) -> float:
        """
        Get the current angle of a specific joint.

        Args:
            index (int): Index of the joint (0-based).

        Returns:
            float: Current angle in degrees.
        """
        pass

    @abstractmethod
    def get_joint_limits(self, index: int) -> Tuple[float, float]:
        """
        Get the minimum and maximum angle limits of a specific joint.

        Args:
            index (int): Index of the joint (0-based).

        Returns:
            Tuple[float, float]: (min_angle, max_angle) in degrees.
        """
        pass

    @abstractmethod
    def get_link_length(self, index: int) -> float:
        """
        Get the length of a specific link.

        Args:
            index (int): Index of the link (0-based).

        Returns:
            float: Length of the link in meters.
        """
        pass

    @abstractmethod
    def move_to_pose(self, x: float, y: float, z: float) -> None:
        """
        Move the end effector to a desired position (forward planning or IK required).

        Args:
            x (float): X coordinate in meters.
            y (float): Y coordinate in meters.
            z (float): Z coordinate in meters.
        """
        pass

    @abstractmethod
    def workspace_limits(self) -> Optional[Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]]]:
        """
        Returns workspace boundaries as ((xmin, xmax), (ymin, ymax), (zmin, zmax)) or None.
        """
        pass

    @abstractmethod
    def is_within_workspace(self, x: float, y: float, z: float) -> bool:
        """
        Checks if a target position is inside the allowed workspace.

        Args:
            x, y, z (float): Target coordinates.

        Returns:
            bool: True if inside workspace limits.
        """
        pass
