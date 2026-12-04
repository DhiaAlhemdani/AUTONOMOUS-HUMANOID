"""Simulation-only hold-to-move control logic, independent of ROS and Tk."""


class HoldControl:
    # Forward-moving turns: pure in-place turns have not been qualified.
    DIRECTIONS = {'forward': (1, 0), 'backward': (-1, 0),
                  'left': (1, 1), 'right': (1, -1)}

    def __init__(self):
        self.active = None

    def press(self, direction, connected):
        if direction not in self.DIRECTIONS:
            raise ValueError('Unknown direction')
        if not connected:
            self.active = None
            return False
        self.active = direction
        return True

    def stop(self):
        self.active = None

    def command(self, speed, yaw, connected):
        if not connected:
            self.stop()
        if self.active is None:
            return None
        forward, turn = self.DIRECTIONS[self.active]
        # Fixed limits stay within the policy's supported command ranges.
        speed = max(0., min(float(speed), .5))
        yaw = max(0., min(float(yaw), .2))
        return (forward * speed, 0., turn * yaw)
