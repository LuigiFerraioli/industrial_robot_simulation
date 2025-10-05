"""
six_axis_robot.py

Concrete implementation of a 6-axis industrial robot arm based on the IRobotArm interface.

Author: Luigi Ferraioli
© 2025 Luigi Ferraioli - All rights reserved.
"""
import numpy as np
from src.robot_arm import IRobotArm, Joint, Link
from src.robot_kinematics import SixAxisKinematics


class SixAxisRobot(IRobotArm):
    """
    Represents a simplified 6-axis industrial robot arm.

    Attributes:
        name (str): Robot name.
        weight (float): Total weight in kg.
        joints (List[Joint]): List of six joints with defined limits and axes.
        links (List[Link]): List of links forming the robot structure.
        total_length (float): Total length of all links combined.
    """

    def __init__(self, name: str = "MyRobot", weight: float = 45.0):
        """
        Initializes the robot with six joints and seven links (including base and end-effector).

        Args:
            name (str): Name of the robot.
            weight (float): Total weight of the robot.
        """
        self.joints = [
            Joint("Joint1", -180, 180, 0, (0, 0, 1)),
            Joint("Joint2", -180, 0, -90, (0, 1, 0)),
            Joint("Joint3", -135, 135, 135, (0, 1, 0)),
            Joint("Joint4", -180, 180, -45.0, (0, 1, 0)),
            Joint("Joint5", -180, 180, 90.0, (1, 0, 0)),
            Joint("Joint6", -180, 180, 0.0, (1, 0, 0)),
        ]
        self._initial_angles = [joint.current_angle for joint in self.joints]

        self.links = [
            Link("Base", 0.1, (0.0, 0.0, 0.0)),
            Link("Link1", 0.4, (0.0, 0.0, 0.1)),
            Link("Link2", 0.4, (0.0, 0.0, 0.5)),
            Link("Link3", 0.1, (0.0, 0.0, 0.9)),
            Link("Link4", 0.1, (0.0, 0.0, 1.0)),
            Link("Link5", 0.05, (0.0, 0.0, 1.05)),
            Link("EndEffector", 0.2, (0.0, 0.0, 1.25))
        ]

        super().__init__(name, weight, self.joints, self.links)
        self.kinematics = SixAxisKinematics(self.joints, self.links)
        self._initial_transform = self.kinematics.forward_kinematics()[-1]

    def get_joints(self):
        return self.joints

    def get_links(self):
        return self.links

    def forward_kinematics(self):
        return self.kinematics.forward_kinematics()

    def get_joint_position(self, index: int):
        poses = self.forward_kinematics()
        pose_matrix = poses[index]
        position = (pose_matrix[0, 3], pose_matrix[1, 3], pose_matrix[2, 3])
        return position

    def get_joint_orientation(self, index: int):
        poses = self.forward_kinematics()
        pose_matrix = poses[index]
        R = pose_matrix[:3, :3]

        sy = np.sqrt(R[0, 0]**2 + R[1, 0]**2)
        singular = sy < 1e-6

        if not singular:
            roll = np.arctan2(R[2, 1], R[2, 2])
            pitch = np.arctan2(-R[2, 0], sy)
            yaw = np.arctan2(R[1, 0], R[0, 0])
        else:
            roll = np.arctan2(-R[1, 2], R[1, 1])
            pitch = np.arctan2(-R[2, 0], sy)
            yaw = 0.0

        return tuple(np.degrees([roll, pitch, yaw]))

    def get_joint_pose(self, index: int):
        position = self.get_joint_position(index)
        orientation = self.get_joint_orientation(index)
        return (*position, *orientation)

    def get_all_joint_poses(self):
        poses = self.forward_kinematics()
        joint_poses = []

        for pose_matrix in poses:
            x, y, z = pose_matrix[0, 3], pose_matrix[1, 3], pose_matrix[2, 3]
            R = pose_matrix[:3, :3]
            sy = np.sqrt(R[0, 0]**2 + R[1, 0]**2)
            singular = sy < 1e-6

            if not singular:
                roll = np.arctan2(R[2, 1], R[2, 2])
                pitch = np.arctan2(-R[2, 0], sy)
                yaw = np.arctan2(R[1, 0], R[0, 0])
            else:
                roll = np.arctan2(-R[1, 2], R[1, 1])
                pitch = np.arctan2(-R[2, 0], sy)
                yaw = 0.0

            roll_deg, pitch_deg, yaw_deg = np.degrees([roll, pitch, yaw])
            joint_poses.append((x, y, z, roll_deg, pitch_deg, yaw_deg))

        return joint_poses

    def get_end_effector_position(self):
        return self.get_joint_position(-1)

    def get_end_effector_orientation(self):
        return self.get_joint_orientation(-1)

    def get_end_effector_pose(self):
        return self.get_joint_pose(-1)

    def reset(self):
        for joint, init_angle in zip(self.joints, self._initial_angles):
            joint.current_angle = init_angle

    def set_joint_angle(self, index: int, angle: float) -> None:
        if 0 <= index < len(self.joints):
            joint = self.joints[index]
            clamped_angle = max(joint.min_angle, min(angle, joint.max_angle))
            joint.current_angle = clamped_angle
        else:
            raise IndexError("Invalid joint index")

    def get_joint_angle(self, index: int) -> float:
        if 0 <= index < len(self.joints):
            return self.joints[index].current_angle
        raise IndexError("Invalid joint index")

    def get_joint_limits(self, index: int) -> tuple[float, float]:
        if 0 <= index < len(self.joints):
            joint = self.joints[index]
            return (joint.min_angle, joint.max_angle)
        raise IndexError("Invalid joint index")

    def get_link_length(self, index: int) -> float:
        if 0 <= index < len(self.links):
            return self.links[index].length
        raise IndexError("Invalid link index")

    def move_to_pose(self, x: float, y: float, z: float) -> None:
        raise NotImplementedError()

    def workspace_limits(self):
        start_index = next(i for i, link in enumerate(
            self.links) if link.name == "Link1")

        total_length = sum(link.length for link in self.links[start_index:])

        return total_length

    def is_within_workspace(self, x: float, y: float, z: float) -> bool:
        raise NotImplementedError()
