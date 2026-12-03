import numpy as np

def scan_to_points(ranges, angle_min, angle_increment, range_min, range_max):
    # convert lidar distance measurements into a numpy array
    ranges = np.asarray(ranges, dtype=float)

    # calculate the angle corresponding to each laser measurement
    angles = angle_min + np.arange(len(ranges)) * angle_increment

    # keep only finite distances within the lidar's valid measurement range
    valid = np.isfinite(ranges) & (ranges >= range_min) & (ranges <= range_max)

    # remove invalid measurements and their corresponding angles
    distances = ranges[valid]
    angles = angles[valid]

    # convert polar coordinates into Cartesian
    x = distances * np.cos(angles)
    y = distances * np.sin(angles)

    # return an N x 2 array of obstacle points in the lidar's coordinate frame
    return np.column_stack((x, y))
