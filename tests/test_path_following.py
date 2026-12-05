import math
from robotics.path_following import RegulatedPurePursuit


def free_space(x, y):
    """Represent an environment without obstacles."""
    return False


def obstacle_ahead(x, y):
    """Represent a circular inflated obstacle on the path."""
    return math.hypot(x - 0.6, y) <= 0.2


controller = RegulatedPurePursuit()

# straight-line motion
controller.set_path([(0, 0), (1, 0), (2, 0)])
v, omega = controller.compute_command((0, 0, 0), free_space)

assert v > 0
assert abs(omega) < 1e-6
print(f"Straight: v={v:.3f}, omega={omega:.3f}")

# left turn
controller.set_path([(0, 0), (1, 0), (1, 1)])
v, omega = controller.compute_command((0.8, 0, 0), free_space)

assert omega > 0
print(f"Left turn: v={v:.3f}, omega={omega:.3f}")

# right turn
controller.set_path([(0, 0), (1, 0), (1, -1)])
v, omega = controller.compute_command((0.8, 0, 0), free_space)

assert omega < 0
print(f"Right turn: v={v:.3f}, omega={omega:.3f}")

# rotate in place when facing away from the path
controller.set_path([(0, 0), (1, 0), (2, 0)])
v, omega = controller.compute_command((0, 0, math.pi), free_space)

assert v == 0
assert abs(omega) > 0
assert controller.status == "rotating"
print(f"Rotate: v={v:.3f}, omega={omega:.3f}")

# stop when the goal is reached
controller.set_path([(0, 0), (1, 0), (2, 0)])
v, omega = controller.compute_command((2, 0, 0), free_space)

assert v == 0 and omega == 0
assert controller.status == "goal_reached"
print("Goal reached: stopped")

# predict a collision and reduce speed
controller.set_path([(0, 0), (1, 0), (2, 0)])
v, omega = controller.compute_command((0, 0, 0), obstacle_ahead)

assert v < controller.max_speed
assert controller.collision_free((0, 0, 0), v, omega, obstacle_ahead)
print(f"Obstacle ahead: v={v:.3f}, status={controller.status}")

# speed decreases for tighter curvature
straight_speed = controller.regulate_speed(0.0, 2.0)
turn_speed = controller.regulate_speed(3.0, 2.0)

assert turn_speed < straight_speed
print(f"Speed regulation: {straight_speed:.3f} -> {turn_speed:.3f}")

print("\nAll RPP tests passed!")
