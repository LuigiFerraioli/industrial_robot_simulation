# 🤖 Industrial Robot Simulation

### Task

Coding challenge - Simple robot 6 Axis control with frontend

Deadline:
You will have 7 days to complete the challenge.

Background:

You are tasked with programming the control of a stationary 6-axis robot arm. The robot arm has six joints that can rotate and move to perform various tasks. Your goal is to create a Python program that can generate and execute basic movement commands for the robot arm that you send to it.

Further you want to visualise and control the (virtual) robot in a simple frontend that displays the current position and joint states. There shall be a small control pad that allows you to move the robot arm.

<br>

## 📦 How to install the project

```bash
git clone https://github.com/LuigiFerraioli/industrial_robot_simulation.git
```

## 🚀 How to Start RobotModel

### On Ubuntu or Windows (host environment)

If you're running the application directly on an Ubuntu system, you can start the main application using Python:

```bash
python -m src.main
```
>Hint: Make sure all dependencies are installed (e.g., via pip install -r requirements.txt) before running.

<br>

<details open>
  <summary>Robot Manual</summary>
  <br />
  
  ### Slider Control:

  <p>
    Each joint is controlled via a slider that allows movement within its specified joint limits. The direction of motion (roll, pitch, or yaw) depends on the specific joint configuration.
  </p>

  <img src="image/slider_control.gif" alt="Slider Control" width="1000" />
  <br />
  <br />
  
  <p>
    Pressing the <strong>Home Position</strong> button will move the robot back to its initial position. Once the position is reached, a message displays the absolute translational and rotational error. A small error is normal due to joint limitations and the accuracy of the inverse kinematics solver, which depends on the iteration depth.
  </p>

  <img src="image/home_position.gif" alt="Home Position" width="1000" />
  <br />
  <br />

  <p>
    Clicking the <strong>Move to Target Position</strong> button opens a dialog window where you can enter a target pose in terms of X, Y, Z, roll, pitch, and yaw (in degrees). After confirming (green checkmark), the robot will attempt to move to the desired pose. Once reached, it will report the absolute translational and rotational error. Minor deviations are expected due to joint limits and inverse kinematics precision.
  </p>

  <blockquote>
    <strong>Hint:</strong> The maximum reachable distance is 1.25 meters. You will receive a notification if the entered target position exceeds this range.
    <br />
  </blockquote>
  <br>
  <img src="image/move_to_target.gif" alt="Move to Target" width="1000" />

</details>