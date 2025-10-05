"""
kinematics.py

Concrete implementation of forward kinematics for a 6-axis industrial robot arm 
using Denavit-Hartenberg parameters.

Author: Luigi Ferraioli
© 2025 Luigi Ferraioli - All rights reserved.
"""


import numpy as np
from math import radians
from scipy.optimize import minimize, NonlinearConstraint
from scipy.spatial.transform import Rotation as R


class SixAxisKinematics:
    """
    Class for computing forward kinematics of a 6-axis industrial robot arm 
    using Denavit-Hartenberg parameters.

    Attributes:
        joints (list): List of joint objects, each with a 'current_angle' attribute in degrees.
    """

    def __init__(self, joints, links):
        """
        Initialize the kinematics module with joints and links.

        Args:
            joints (List[Joint]): Robot joints including current angles and axes.
            links (List[Link]): Robot links including geometry and pose.
        """
        self.joints = joints
        self.links = links

    def dh_transform(self, alpha, a, d, theta):
        """
        Compute the Denavit-Hartenberg transformation matrix.

        This method calculates the homogeneous transformation matrix that represents
        the rotation and translation from one coordinate frame to the next in the
        robot's kinematic chain based on the DH parameters.

        Args:
            alpha (float): Twist angle between z-axes of two links (in radians).
            a (float): Link length along the x-axis.
            d (float): Link offset along the z-axis.
            theta (float): Joint angle around the z-axis (in radians).

        Returns:
            np.ndarray: A 4x4 numpy array representing the homogeneous transformation matrix.
        """
        ca = np.cos(alpha)
        sa = np.sin(alpha)
        ct = np.cos(theta)
        st = np.sin(theta)

        return np.array([
            [ct, -st * ca,  st * sa, a * ct],
            [st,  ct * ca, -ct * sa, a * st],
            [0,       sa,      ca,      d],
            [0,        0,       0,      1]
        ])

    def get_dh_params(self):
        """
        Retrieve the Denavit-Hartenberg parameters for each joint based on current joint angles.

        The parameters are returned as a list of tuples where each tuple corresponds
        to (alpha, a, d, theta) for a joint. Joint angles are converted from degrees to radians.

        Returns:
            list of tuple: List containing DH parameters (alpha, a, d, theta) for all joints.
        """
        return [
            # Joint1 – Z-Rotation (Base)
            (-np.pi/2, 0, self.links[0].length,
             radians(self.joints[0].current_angle)),

            # Joint2 – Y
            (0, self.links[1].length, 0, radians(
                self.joints[1].current_angle)),

            # Joint3 – Y
            (0, self.links[2].length, 0, radians(
                self.joints[2].current_angle)),

            # Joint4 – Pitch (Y)
            (-np.pi/2, 0, self.links[3].length,
             radians(self.joints[3].current_angle)),

            # Joint5 – Pitch (X)
            (+np.pi/2, 0, self.links[4].length,
             radians(self.joints[4].current_angle)),

            # Joint6 – Roll (Z)
            (0, 0, self.links[5].length, radians(
                self.joints[5].current_angle)),
        ]

    def forward_kinematics(self):
        """
        Compute the forward kinematics of the robot arm.

        Applies the DH transformations sequentially to calculate the position of
        each joint and the end-effector in 3D space relative to the base coordinate frame.

        Returns:
            list of tuple: List of (x, y, z) tuples representing positions of
            the base and each joint in the kinematic chain.
        """
        transform = np.eye(4)
        transformations = [transform.copy()]

        for alpha, a, d, theta in self.get_dh_params():
            ct = np.cos(theta)
            st = np.sin(theta)
            ca = np.cos(alpha)
            sa = np.sin(alpha)

            dh_transform = np.array([
                [ct, -st*ca, st*sa, a*ct],
                [st, ct*ca, -ct*sa, a*st],
                [0, sa, ca, d],
                [0, 0, 0, 1]
            ])

            transform = transform @ dh_transform
            transformations.append(transform.copy())

        return transformations

    def inverse_kinematics(self, target_pose, max_iter=1000, tol=1e-7, with_limits=True, joint_z_lim=0.1):
        """
        Numerically solves the inverse kinematics problem using optimization.

        Args:
            target_pose (np.ndarray): 4x4 homogeneous transformation matrix representing the desired end-effector pose.
            max_iter (int): Maximum number of iterations for the optimizer.
            tol (float): Convergence tolerance for the optimizer.
            with_limits (bool): If True, joint angles are constrained within their respective limits.
            joint_z_min (float): Minimum allowable z-position for the end-effector to enforce a workspace constraint.

        Returns:
            np.ndarray | None: Array of joint angles achieving the target pose within tolerance, 
                            or None if no valid solution is found.
        """
        def cost(joint_angles):
            for i, angle in enumerate(joint_angles):
                self.joints[i].current_angle = angle
            transform_end = self.forward_kinematics()[-1]
            pos_error = np.linalg.norm(
                transform_end[:3, 3] - target_pose[:3, 3])
            rot_current = R.from_matrix(transform_end[:3, :3])
            rot_target = R.from_matrix(target_pose[:3, :3])
            rot_diff = rot_target.inv() * rot_current
            rot_error = rot_diff.magnitude()
            return 1.0 * pos_error + 0.1 * rot_error

        def constraint_z_min(joint_angles):
            for i, angle in enumerate(joint_angles):
                self.joints[i].current_angle = angle
            transform_end = self.forward_kinematics()[-1]
            return transform_end[2, 3]

        # Define NonlinearConstraint: z >= joint_z_lim
        cons = NonlinearConstraint(constraint_z_min, joint_z_lim, np.inf)

        initial_angles = [joint.current_angle for joint in self.joints]

        if with_limits:
            bounds = [(joint.min_angle, joint.max_angle)
                      for joint in self.joints]
        else:
            bounds = None

        # Optimizer with constraints
        result = minimize(cost, initial_angles, method='SLSQP',
                          bounds=bounds, constraints=[cons], options={'maxiter': max_iter, 'ftol': tol})

        if result.success:
            if with_limits:
                angles = np.clip(result.x,
                                 [j.min_angle for j in self.joints],
                                 [j.max_angle for j in self.joints])
            else:
                angles = result.x
            return angles
        else:
            print("Inverse kinematics failed:", result.message)
            return None

    def pose_from_position_rpy(self, x, y, z, roll_deg, pitch_deg, yaw_deg):
        """
        Create a 4x4 homogeneous transformation matrix from position and orientation in RPY (degrees).

        Args:
            x, y, z (float): Position coordinates.
            roll_deg, pitch_deg, yaw_deg (float): Orientation in degrees.

        Returns:
            np.ndarray: 4x4 homogeneous transformation matrix.
        """
        r = R.from_euler('xyz', [roll_deg, pitch_deg, yaw_deg], degrees=True)
        transformation = np.eye(4)
        transformation[:3, :3] = r.as_matrix()
        transformation[:3, 3] = [x, y, z]
        return transformation

    def compute_pose_error(self, current_pose: np.ndarray, target_pose: np.ndarray):
        """
        Computes the translation and rotation error between the current and target poses.

        Args:
            current_pose (np.ndarray): 4x4 homogeneous transformation matrix representing the current pose.
            target_pose (np.ndarray): 4x4 homogeneous transformation matrix representing the target pose.

        Returns:
            trans_error (float): Euclidean distance between the translation components (in meters).
            rot_error (float): Angular difference between the rotation components (in degrees).
        """
        p_current = current_pose[:3, 3]
        p_target = target_pose[:3, 3]
        trans_error = np.linalg.norm(p_current - p_target)
        r_current = current_pose[:3, :3]
        r_target = target_pose[:3, :3]
        r_error = r_target.T @ r_current

        rotvec = R.from_matrix(r_error).as_rotvec()
        rot_error = np.linalg.norm(rotvec) * 180 / np.pi

        return trans_error, rot_error
