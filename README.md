# Vision-Guided Autonomous Warehouse Robot

This project investigates autonomous mapping, navigation, and multi-object tracking in a simulated warehouse using ROS 2, Gazebo, and a TurtleBot 4 Lite equipped with a 2D LiDAR and an RGB-D camera. I implemented a custom SLAM and navigation stack, as well as LiDAR-only, RGB-D, and LiDAR-RGB-D multi-object tracking pipelines to evaluate the strengths and limitations of each sensing modality. All perception methods are classical and do not require training an object detector.

The current perception benchmark uses a stationary robot and moving pedestrians and forklifts. Autonomous exploration has been demonstrated using custom SLAM. Complete SLAM Toolbox-based mapping, AMCL navigation evaluation, and perception while the robot navigates are ongoing work. TODO

## Demonstrations

| LiDAR | RGB-D | LiDAR + depth |
|:---:|:---:|:---:|
| ![LiDAR tracking](results/dense_warehouse/lidar/lidar_tracking.gif) | ![RGB-D tracking](results/dense_warehouse/camera/depth_tracking.gif) | ![Fusion tracking](results/dense_warehouse/fusion/fusion_tracking.gif) |

*Dense warehouse scenario with four pedestrians and a forklift. The fused tracker uses a shared set of identities in map coordinates; the camera visualization displays IDs for associated depth detections.*

TODO: Add autonomous warehouse navigation and moving-robot perception demonstration.

## Mapping, localization, and navigation

- Probabilistic occupancy grid mapping using LiDAR ray tracing and log-odds updates to estimate the probability that each grid cell is occupied.
- Custom SLAM that uses wheel odometry to predict the robot's pose and correlative scan matching against a likelihood field to correct accumulated localization errors.
- Autonomous frontier exploration through detection and clustering of boundaries between known and unexplored space, Dijkstra-based selection of reachable goals, and automatic recovery and replanning when navigation fails.
- A* path planning with obstacle inflation to account for the robot's physical dimensions and proximity-based traversal costs to encourage obstacle clearance.
- Regulated Pure Pursuit for path following, adjusting the robot's speed based on path curvature, proximity to obstacles, and distance to the goal, with predictive collision checking.
- Integration of established ROS 2 algorithms, including SLAM Toolbox for mapping and Nav2's Adaptive Monte Carlo Localization (AMCL) for localization within a known map.

## Multi-object tracking

| Method | Detection | Association and tracking |
|---|---|---|
| LiDAR | Removal of static background points using the occupancy map, DBSCAN clustering of remaining points, and cluster refinement using existing tracks | Constant-velocity Kalman filters for position and velocity estimation, with Hungarian assignment to associate detections with existing tracks based on spatial and statistical distance constraints |
| RGB-D | Foreground detection using median background depth, projection of foreground pixels into 3D space, and DBSCAN clustering of 3D points | Kalman filtering with data association based on motion and HSV color histograms, and appearance-based re-identification to recover lost object identities |
| LiDAR + Depth | Combination of LiDAR and depth detections in a common map coordinate frame | Shared Kalman filters updated asynchronously by either sensor, with sensor-specific measurement uncertainties and data association that accounts for differences in observed object dimensions |

Track-guided cluster refinement improves LiDAR detection by using previously confirmed tracks to separate clusters containing multiple objects and merge fragmented clusters belonging to the same object. The RGB-D detector instead clusters points in 3D space, allowing it to detect visible portions of objects above the LiDAR scanning plane. However, spatially close objects, such as pedestrians walking side by side, can be merged into a single cluster.

The fusion method combines geometric observations from both sensors without relying on RGB appearance features. By maintaining a shared set of tracks, either sensor can update an object's estimated position and velocity while preserving its identity, even when the object is occluded from one sensor or moves outside the camera's field of view.
## Experimental results

Seven recorded scenarios (1,400 common evaluation frames and 3,600 ground-truth object-frame instances) were used to compare the finalized tracking pipelines. Ground truth was reserved for evaluation. All values in the following table are pooled across scenarios and taken from `results/aggregate_metrics.csv`.

| Metric | LiDAR | RGB-D | LiDAR + depth |
|---|---:|---:|---:|
| Precision (%) | **100.00** | 99.24 | 99.43 |
| Recall (%) | 94.25 | 90.22 | **96.78** |
| F1 (%) | 97.04 | 94.51 | **98.09** |
| IDF1 (%) | **97.04** | 93.26 | 96.99 |
| MOTA (%) | 94.25 | 89.50 | **96.14** |
| Position RMSE (m) | 0.335 | **0.271** | 0.301 |
| ID switches | **0** | 1 | 3 |
| Track fragmentations | **0** | 38 | 4 |
| Either-sensor-supported recall (%) | 98.26 | 92.69 | **99.36** |

Fusion reduces missed object-frame observations from 207 with LiDAR and 352 with RGB-D to 116. Its benefits are particularly pronounced in the forklift occlusion scenario, where recall increases from 50.0% for LiDAR to 72.5% for fusion, and in the pedestrian proximity scenario, where recall increases from 49.5% for RGB-D to 100% for fusion. LiDAR alone remains the most precise and has no identity switches in this benchmark, while RGB-D has the lowest pooled position error. These results illustrate that increased coverage through fusion does not necessarily improve every tracking metric.

![Tracking recall across scenarios](results/plots/recall_by_scenario.png)
![Position RMSE across scenarios](results/plots/position_rmse_m_by_scenario.png)

Scenarios: original warehouse, pedestrian crossing, identical pedestrian crossing, pedestrian proximity, forklift occlusion, camera coverage, and dense warehouse. Position errors are measured against simulator model origins, not visible surface centers; large objects can consequently exhibit greater error. See the technical paper for the evaluation protocol, development experiments, and limitations.

## Repository structure

```text
robotics/       Reusable mapping, planning, detection, and tracking algorithms
scripts/        ROS 2 mapping, exploration, undocking, and map snapshots
experiments/    Mapping, localization, navigation, perception, and diagnostics
configs/        Sensor, tracking, and object-scenario parameters
launch/         Headless warehouse simulation
maps/           Provided warehouse reference map
results/        Final benchmark metrics and visualizations
data/processed/ Recorded sensor data and historical experiments (local)
tests/          Algorithm tests
```

## Running the project

The simulation was developed using Ubuntu 24.04, ROS 2 Jazzy, Gazebo Harmonic, and TurtleBot 4 simulation packages. Headless Gazebo is used to reduce computational overhead. The offline perception code uses Python, NumPy, SciPy, scikit-learn, OpenCV, pandas, Matplotlib and Pillow. A complete clean-install dependency manifest and setup procedure are pending verification.

From the repository root on the ROS 2 machine:

```bash
source /opt/ros/jazzy/setup.bash
export PYTHONPATH="$PWD:$PYTHONPATH"
ros2 launch ./launch/headless_warehouse.launch.py
```

To launch SLAM Toolbox separately for mapping (do not run competing map-to-odom transform publishers):

```bash
source /opt/ros/jazzy/setup.bash
ros2 launch slam_toolbox online_async_launch.py use_sim_time:=true
```

The final perception benchmark can be regenerated offline from the original recordings:

```bash
python3 -m experiments.perception.run_final_perception
```

This script uses the configurations in `configs/` and writes finalized evaluation outputs to `results/`. The original sensor recordings must be present under `data/processed/perception/object_motion_test/`; they are not included in the source-code archive. Historical ablation outputs are not the final benchmark.

## Future work

- Complete autonomous mapping using SLAM Toolbox and evaluate map quality against the warehouse reference.
- Validate AMCL-based navigation across several destinations.
- Replace the frozen stationary-camera background with an ego-motion-aware foreground model and evaluate tracking while the robot moves.
- Investigate extent-aware or shape-aware measurements to reduce large-object center bias, and improve identity recovery under forklift occlusion.
- Evaluate online computational performance and repeat experiments across independent recordings and physical hardware.

## Technical paper

See the accompanying technical paper for algorithm derivations, implementation choices, development experiments, final benchmark results, and limitations.

<!-- TODO: Link the published technical paper here. -->
