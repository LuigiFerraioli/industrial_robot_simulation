import sys
from PyQt6.QtWidgets import QApplication
from src.robot_viz_gui import RobotVizGui


def main():
    app = QApplication(sys.argv)
    gui = RobotVizGui()
    gui.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
