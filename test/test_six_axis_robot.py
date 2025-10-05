"""
test_six_axis_robot.py

Tests for six_axis_robot.py

Author: Luigi Ferraioli
© 2025 Luigi Ferraioli - All rights reserved.
"""

import pytest
from src.six_axis_robot import SixAxisRobot, Link


def test_initial_joint_angles():
    """
    Test that robot initializes with the correct default joint angles.
    """
    robot = SixAxisRobot()
    expected_angles = [0, -90, 135, -45.0, 90.0, 0.0]
    actual_angles = [joint.current_angle for joint in robot.joints]
    assert actual_angles == expected_angles, f"Expected initial joint angles {expected_angles}, but got {actual_angles}"


def test_set_joint_angle_valid():
    """
    Test setting a valid joint angle within the allowed range.
    """
    robot = SixAxisRobot()
    robot.set_joint_angle(0, 45)
    actual_angle = robot.joints[0].current_angle
    assert actual_angle == 45, f"Expected joint 0 angle to be 45, but got {actual_angle}"


def test_set_joint_angle_invalid_index():
    """
    Test setting a joint angle using an invalid joint index.
    """
    robot = SixAxisRobot()
    with pytest.raises(IndexError, match=".*joint index.*"):
        robot.set_joint_angle(10, 30)


def test_set_joint_angle_three_value_boundary_analysis():
    """
    Perform a three-value boundary analysis on the set_joint_angle method.

    Tests that:
    - Angles below the minimum limit are clamped to the minimum.
    - Angles exactly at the minimum limit are accepted.
    - Angles within the allowed range are accepted.
    - Angles exactly at the maximum limit are accepted.
    - Angles above the maximum limit are clamped to the maximum.
    """
    robot = SixAxisRobot()
    joint = robot.joints[0]

    # Below minimum boundary: angle less than min_angle
    below_min = joint.min_angle - 5
    robot.set_joint_angle(0, below_min)
    assert robot.get_joint_angle(0) == joint.min_angle, \
        f"Angle below min ({below_min}) should clamp to min_angle ({joint.min_angle})"

    # At minimum boundary: exactly min_angle
    at_min = joint.min_angle
    robot.set_joint_angle(0, at_min)
    assert robot.get_joint_angle(0) == at_min, \
        f"Angle at min ({at_min}) should be accepted as is"

    # Within bounds: mid value between min and max
    mid = (joint.min_angle + joint.max_angle) / 2
    robot.set_joint_angle(0, mid)
    assert robot.get_joint_angle(0) == mid, \
        f"Angle within range ({mid}) should be accepted as is"

    # At maximum boundary: exactly max_angle
    at_max = joint.max_angle
    robot.set_joint_angle(0, at_max)
    assert robot.get_joint_angle(0) == at_max, \
        f"Angle at max ({at_max}) should be accepted as is"

    # Above maximum boundary: angle greater than max_angle
    above_max = joint.max_angle + 5
    robot.set_joint_angle(0, above_max)
    assert robot.get_joint_angle(0) == joint.max_angle, \
        f"Angle above max ({above_max}) should clamp to max_angle ({joint.max_angle})"


def test_get_joint_angle():
    """
    Test that get_joint_angle returns the correct current angle for each joint.

    The test sets known angles for joints and verifies that the getter returns the expected values.
    """
    robot = SixAxisRobot()

    test_angles = [10, -45, 90, 0, 45, -30]
    for i, angle in enumerate(test_angles):
        robot.set_joint_angle(i, angle)

    for i, expected_angle in enumerate(test_angles):
        actual_angle = robot.get_joint_angle(i)
        assert actual_angle == expected_angle, f"Joint {i} angle expected {expected_angle}, got {actual_angle}"


def test_get_joint_limits_valid():
    """
    Test that get_joint_limits returns a tuple of (min_angle, max_angle) for a valid joint index,
    where both are numbers and min_angle <= max_angle.
    """
    robot = SixAxisRobot()
    min_angle, max_angle = robot.get_joint_limits(0)
    assert isinstance(min_angle, (int, float)), "Min angle should be a number"
    assert isinstance(max_angle, (int, float)), "Max angle should be a number"
    assert min_angle <= max_angle, "Min angle should be less or equal max angle"


def test_get_joint_limits_invalid_index():
    """
    Test that get_joint_limits raises IndexError for invalid joint indices.
    """
    robot = SixAxisRobot()
    with pytest.raises(IndexError, match="Invalid joint index"):
        robot.get_joint_limits(-1)
    with pytest.raises(IndexError, match="Invalid joint index"):
        robot.get_joint_limits(100)


def test_get_link_length_valid():
    """
    Test that get_link_length returns a positive number for a valid link index.
    """
    robot = SixAxisRobot()
    length = robot.get_link_length(0)
    assert isinstance(length, (int, float)), "Link length should be a number"
    assert length > 0, "Link length should be positive"


def test_get_link_length_invalid_index():
    """
    Test that get_link_length raises IndexError for invalid link indices.
    """
    robot = SixAxisRobot()
    with pytest.raises(IndexError, match="Invalid link index"):
        robot.get_link_length(-1)
    with pytest.raises(IndexError, match="Invalid link index"):
        robot.get_link_length(100)


def test_reset_sets_initial_angles():
    """
    Test that the reset method restores all initial joint angles.
    """
    robot = SixAxisRobot()
    robot.set_joint_angle(0, 45)
    robot.reset()
    reset_angle = robot.joints[0].current_angle
    assert reset_angle == 0, f"Expected joint 0 angle to reset to 0, but got {reset_angle}"


def test_forward_kinematics_returns_list():
    """
    Test that forward_kinematics returns a list of joint/link poses.
    """
    robot = SixAxisRobot()
    poses = robot.forward_kinematics()
    assert isinstance(
        poses, list), f"Expected forward_kinematics to return a list, but got {type(poses)}"
    assert len(poses) >= len(
        robot.joints), f"Expected at least {len(robot.joints)} poses, but got {len(poses)}"


def test_get_joint_position():
    """
    Tests that get_joint_position returns a 3D position (x, y, z) as a tuple or list.
    """
    robot = SixAxisRobot()
    pos = robot.get_joint_position(0)
    assert isinstance(pos, (tuple, list)
                      ), "Joint position should be tuple or list"
    assert len(pos) == 3, "Joint position must have 3 elements (x, y, z)"


def test_get_joint_orientation():
    """
    Tests that get_joint_orientation returns an orientation (roll, pitch, yaw) as a tuple or list.
    """
    robot = SixAxisRobot()
    ori = robot.get_joint_orientation(0)
    assert isinstance(ori, (tuple, list)
                      ), "Joint orientation should be tuple or list"
    assert len(
        ori) == 3, "Joint orientation must have 3 elements (roll, pitch, yaw)"


def test_get_joint_pose():
    """
    Tests that get_joint_pose returns a pose with position and orientation (6 values).
    """
    robot = SixAxisRobot()
    pose = robot.get_joint_pose(0)
    assert isinstance(pose, (tuple, list)
                      ), "Joint pose should be tuple or list"
    assert len(
        pose) == 6, "Joint pose must have 6 elements (x, y, z, roll, pitch, yaw)"


def test_get_all_joint_poses():
    """
    Tests that get_all_joint_poses returns a list of poses for all joints.
    Each pose should contain 6 values.
    """
    robot = SixAxisRobot()
    all_poses = robot.get_all_joint_poses()
    assert isinstance(all_poses, list), "All joint poses should be a list"
    assert len(all_poses) >= 1, "There should be at least one joint pose"
    for pose in all_poses:
        assert isinstance(pose, (tuple, list)
                          ), "Each joint pose should be tuple or list"
        assert len(pose) == 6, "Each joint pose must have 6 elements"


def test_get_end_effector_position():
    """
    Tests that get_end_effector_position returns a 3D position (x, y, z) as a tuple or list.
    """
    robot = SixAxisRobot()
    pos = robot.get_end_effector_position()
    assert isinstance(pos, (tuple, list)
                      ), "End effector position should be tuple or list"
    assert len(pos) == 3, "End effector position must have 3 elements (x, y, z)"


def test_get_end_effector_orientation():
    """
    Tests that get_end_effector_orientation returns an orientation (roll, pitch, yaw) as a tuple or list.
    """
    robot = SixAxisRobot()
    ori = robot.get_end_effector_orientation()
    assert isinstance(ori, (tuple, list)
                      ), "End effector orientation should be tuple or list"
    assert len(
        ori) == 3, "End effector orientation must have 3 elements (roll, pitch, yaw)"


def test_get_end_effector_pose():
    """
    Tests that get_end_effector_pose returns a pose with position and orientation (6 values).
    """
    robot = SixAxisRobot()
    pose = robot.get_end_effector_pose()
    assert isinstance(pose, (tuple, list)
                      ), "End effector pose should be tuple or list"
    assert len(
        pose) == 6, "End effector pose must have 6 elements (x, y, z, roll, pitch, yaw)"


def test_move_to_pose_not_implemented():
    """
    Test that move_to_pose raises NotImplementedError as expected.
    """
    robot = SixAxisRobot()
    with pytest.raises(NotImplementedError):
        robot.move_to_pose(0.1, 0.1, 0.2)


def test_get_end_effector_position_expected_position():
    """
    Test that get_end_effector_position returns expected position for given joint angles.
    """
    robot = SixAxisRobot()
    angles = [0, 0, 0, -90, 0, 0]
    for i, angle in enumerate(angles):
        robot.set_joint_angle(i, angle)

    ee_pose = robot.get_end_effector_position()
    expected_pose = [0.9, 0.15, 0.1]
    for actual, expected in zip(ee_pose, expected_pose):
        assert abs(
            actual - expected) < 1e-3, f"Expected coordinate {expected}, but got {actual}"


def test_workspace_limits_sum_links_from_link1():
    robot = SixAxisRobot()
    robot.links = [
        Link("Base", 0.1, (0, 0, 0)),
        Link("Link1", 0.4, (0, 0, 0.1)),
        Link("Link2", 0.4, (0, 0, 0.5)),
        Link("Link3", 0.1, (0, 0, 0.9)),
        Link("Link4", 0.1, (0, 0, 1.0)),
    ]
    expected_length = 1.0

    result = robot.workspace_limits()
    assert abs(
        result - expected_length) < 1e-6, f"Expected {expected_length}, got {result}"


def test_is_within_workspace_not_implemented():
    """
    Test that is_within_workspace raises NotImplementedError.
    """
    robot = SixAxisRobot()
    with pytest.raises(NotImplementedError):
        robot.is_within_workspace(0, 0, 0)
