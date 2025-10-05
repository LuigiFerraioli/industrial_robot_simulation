"""
test_robot_kinematics.py

Unit tests for the SixAxisKinematics class using dummy joint and link models,
and for the SixAxisRobot class with real robot parameters.

Author: Luigi Ferraioli
© 2025 Luigi Ferraioli - All rights reserved.
"""

import numpy as np
import pytest
from src.robot_kinematics import SixAxisKinematics
from scipy.spatial.transform import Rotation as R
from src.six_axis_robot import SixAxisRobot


class DummyJoint:
    """
    Dummy class simulating a robot joint for testing purposes.

    Attributes:
        current_angle (float): Current joint angle in degrees.
        min_angle (float): Minimum allowed joint angle in degrees.
        max_angle (float): Maximum allowed joint angle in degrees.
    """

    def __init__(self, angle, min_angle=-180, max_angle=180):
        """
        Initialize a DummyJoint with a specified angle and optional limits.

        Args:
            angle (float): Initial joint angle in degrees.
            min_angle (float, optional): Minimum joint angle limit. Defaults to -180.
            max_angle (float, optional): Maximum joint angle limit. Defaults to 180.
        """
        self.current_angle = angle
        self.min_angle = min_angle
        self.max_angle = max_angle


class DummyLink:
    """
    Dummy class simulating a robot link for testing purposes.

    Attributes:
        length (float): Length of the link in meters.
    """

    def __init__(self, length):
        """
        Initialize a DummyLink with a specified length.

        Args:
            length (float): Length of the link in meters.
        """
        self.length = length


@pytest.fixture
def simple_robot():
    """
    Provides a simple SixAxisKinematics instance with dummy joints and links.

    Returns:
        SixAxisKinematics: Robot with 6 joints at 0° and 6 links of 0.1m length.
    """
    joints = [DummyJoint(0) for _ in range(6)]
    links = [DummyLink(0.1) for _ in range(6)]
    return SixAxisKinematics(joints, links)


@pytest.fixture
def robot():
    """
    Provides a real SixAxisRobot instance with predefined joints and links.
    """
    return SixAxisRobot()


def test_pose_from_position_rpy(simple_robot):
    """
    Verify that pose_from_position_rpy returns a 4x4 homogeneous transform
    with correct translation components.
    """
    pose = simple_robot.pose_from_position_rpy(1, 2, 3, 0, 0, 90)
    assert pose.shape == (4, 4), f"Expected pose shape (4,4), got {pose.shape}"
    np.testing.assert_almost_equal(
        pose[0, 3], 1, err_msg="Incorrect X translation")
    np.testing.assert_almost_equal(
        pose[1, 3], 2, err_msg="Incorrect Y translation")
    np.testing.assert_almost_equal(
        pose[2, 3], 3, err_msg="Incorrect Z translation")


def test_forward_kinematics_output_shape(simple_robot):
    """
    Check forward kinematics returns 7 transformation matrices (base + 6 joints),
    each of size 4x4.
    """
    transforms = simple_robot.forward_kinematics()
    assert isinstance(
        transforms, list), "Expected a list from forward_kinematics"
    assert len(
        transforms) == 7, f"Expected 7 transforms, got {len(transforms)}"
    for idx, T in enumerate(transforms):
        assert T.shape == (4, 4), f"Transform at index {idx} is not 4x4"


def test_inverse_kinematics(simple_robot):
    """
    Test that inverse kinematics returns a valid joint angle solution for the
    current end-effector pose and that forward kinematics reproduces the target
    pose within a small position error.

    Ensures the target pose respects the minimum z-limit if necessary.

    Asserts:
        - IK returns a non-None solution of correct joint angle length.
        - Joint angles respect their individual limits.
        - Forward kinematics from IK angles matches the target pose position closely.
    """
    target_pose = simple_robot.forward_kinematics()[-1].copy()
    if target_pose[2, 3] < 0.1:
        target_pose[2, 3] = 0.1  # ensure initial target respects z-limit

    result_angles = simple_robot.inverse_kinematics(target_pose)
    assert result_angles is not None, "IK returned None"
    assert len(
        result_angles) == 6, f"IK returned {len(result_angles)} joint angles, expected 6"

    for angle, joint in zip(result_angles, simple_robot.joints):
        assert joint.min_angle <= angle <= joint.max_angle, \
            f"IK angle {angle} outside limits [{joint.min_angle}, {joint.max_angle}]"

    for i, angle in enumerate(result_angles):
        simple_robot.joints[i].current_angle = angle
    fk_pose = simple_robot.forward_kinematics()[-1]

    pos_error = np.linalg.norm(fk_pose[:3, 3] - target_pose[:3, 3])
    assert pos_error < 1e-3, f"FK position error too large: {pos_error}"


def test_inverse_kinematics_with_z_limit(simple_robot):
    """
    Test inverse kinematics with a constraint that the end-effector's z-position
    must be greater or equal to 0.1.

    The target pose is deliberately set below the z-limit to verify the IK solver
    respects this constraint by returning a solution that satisfies the z-limit.

    Asserts:
        - IK returns a non-None solution when limits are enabled.
        - The resulting FK pose respects the minimum z-position limit.
        - The FK position error relative to the target pose is within an expected tolerance,
          accounting for the z-limit enforcement.
    """
    target_pose = simple_robot.forward_kinematics()[-1].copy()
    target_pose[2, 3] = 0.0  # deliberately below limit

    result_angles = simple_robot.inverse_kinematics(
        target_pose, with_limits=True)
    assert result_angles is not None, "IK returned None despite with_limits=True"

    for i, angle in enumerate(result_angles):
        simple_robot.joints[i].current_angle = angle
    fk_pose = simple_robot.forward_kinematics()[-1]

    eps = 1e-6
    assert fk_pose[2, 3] >= 0.1 - \
        eps, f"End-effector z-position {fk_pose[2, 3]} violates minimum z=0.1 limit"

    pos_error = np.linalg.norm(fk_pose[:3, 3] - target_pose[:3, 3])
    assert pos_error < 0.11, f"FK position error too large: {pos_error}"


def test_initial_joint_angles(robot):
    """
    Check that SixAxisRobot initializes with correct default joint angles.
    """
    expected_angles = [0, -90, 135, -45.0, 90.0, 0.0]
    actual_angles = [joint.current_angle for joint in robot.joints]
    assert actual_angles == expected_angles, "Initial joint angles do not match expected values"


def test_inverse_kinematics_identity(robot):
    """
    For SixAxisRobot, check inverse kinematics at initial pose returns valid angles,
    and forward kinematics reproduces target pose within tolerance.
    """
    target_pose = robot.forward_kinematics()[-1]

    result_angles = robot.kinematics.inverse_kinematics(target_pose)
    assert result_angles is not None, "IK returned None"
    assert len(
        result_angles) == 6, f"IK returned {len(result_angles)} joint angles, expected 6"

    for i, angle in enumerate(result_angles):
        robot.joints[i].current_angle = angle

    fk_pose = robot.forward_kinematics()[-1]
    pos_err = np.linalg.norm(fk_pose[:3, 3] - target_pose[:3, 3])
    assert pos_err < 1e-3, f"FK position error too large: {pos_err}"


def test_compute_pose_error_zero(robot):
    """
    Check that pose error between identical poses is zero for both translation and rotation.
    """
    identity = np.eye(4)
    trans_err, rot_err = robot.kinematics.compute_pose_error(
        identity, identity)
    assert trans_err == pytest.approx(
        0.0, abs=1e-8), f"Translation error expected 0.0, got {trans_err}"
    assert rot_err == pytest.approx(
        0.0, abs=1e-8), f"Rotation error expected 0.0, got {rot_err}"


def test_compute_pose_error_translation_only(robot):
    """
    Check that translation error is correctly computed when only translation differs,
    and rotation error remains zero.
    """
    current = np.eye(4)
    target = np.eye(4)
    target[:3, 3] = np.array([0.3, 0.4, 0.0])
    expected_trans = 0.5  # sqrt(0.3^2 + 0.4^2)

    trans_err, rot_err = robot.kinematics.compute_pose_error(current, target)
    assert trans_err == pytest.approx(
        expected_trans, abs=1e-8), f"Translation error expected {expected_trans}, got {trans_err}"
    assert rot_err == pytest.approx(
        0.0, abs=1e-8), f"Rotation error expected 0.0, got {rot_err}"


def test_compute_pose_error_rotation_only(robot):
    """
    Check that rotation error is correctly computed when only rotation differs,
    and translation error remains zero.
    """
    current = np.eye(4)
    rot_90z = R.from_euler('z', 90, degrees=True).as_matrix()
    target = np.eye(4)
    target[:3, :3] = rot_90z

    trans_err, rot_err = robot.kinematics.compute_pose_error(current, target)
    assert trans_err == pytest.approx(
        0.0, abs=1e-8), f"Translation error expected 0.0, got {trans_err}"
    assert rot_err == pytest.approx(
        90.0, abs=1e-3), f"Rotation error expected 90.0, got {rot_err}"


def test_compute_pose_error_combined(robot):
    """
    Check that translation and rotation errors are both correctly computed when
    poses differ in both translation and rotation.
    """
    current = np.eye(4)
    rot_45z = R.from_euler('z', 45, degrees=True).as_matrix()
    target = np.eye(4)
    target[:3, 3] = np.array([0.1, 0.0, 0.0])
    target[:3, :3] = rot_45z

    trans_err, rot_err = robot.kinematics.compute_pose_error(current, target)
    assert trans_err == pytest.approx(
        0.1, abs=1e-8), f"Translation error expected 0.1, got {trans_err}"
    assert rot_err == pytest.approx(
        45.0, abs=1e-3), f"Rotation error expected 45.0, got {rot_err}"
