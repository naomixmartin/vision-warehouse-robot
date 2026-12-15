# Vision-Guided Autonomous Warehouse Robot

Autonomous mapping, navigation, and multisensor object tracking in a simulated warehouse using ROS 2, Gazebo, and a TurtleBot 4 Lite equipped with a 2D LiDAR and an RGB-D camera.

This project investigates how geometric computer vision, probabilistic robotics, and multisensor fusion can enable autonomous navigation and environmental perception in dynamic indoor environments. The system integrates custom mapping, localization, planning, and tracking algorithms with established ROS 2 SLAM and localization frameworks.

| Stationary robot: LiDAR + RGB-D fusion | Moving robot: RGB-D-assisted LiDAR tracking |
|:---:|:---:|
| ![Multisensor fusion](results/dense_warehouse/fusion/fusion_tracking.gif) | ![Moving robot tracking](results/navigation/rgbd_assisted_tracking.gif) |

*Left: Multisensor object tracking in a dense warehouse scenario with four pedestrians and a forklift. Right: Geometrically generated bounding boxes and persistent object identities during autonomous navigation.*

## Mapping, localization, and autonomous exploration

The robot autonomously explores an initially unknown warehouse, constructs an occupancy map from LiDAR observations, and plans collision-free paths toward unexplored regions without manual intervention.

### Methods


- **Mapping and localization:** A custom probabilistic occupancy grid uses LiDAR ray tracing and Bayesian log-odds updates to estimate cell occupancy. Correlative scan matching corrects wheel odometry predictions by searching for the robot pose that best aligns incoming LiDAR observations with previously mapped obstacles. SLAM Toolbox is additionally integrated for long-duration exploration, enabling pose-graph optimization, loop closure, and historical map reconstruction.

- **Frontier exploration:** Boundaries between known free space and unexplored regions are detected and grouped into spatially connected clusters. Frontier goals are prioritized according to cluster size and traversal cost, balancing potential information gain against navigation effort. A coarse-to-fine exploration strategy initially prioritizes larger unexplored regions before investigating smaller residual frontiers.

- **Path planning:** A custom A* algorithm plans collision-free paths through the occupancy grid. Obstacle inflation accounts for the robot's physical dimensions, while proximity-based traversal costs encourage obstacle clearance. Unknown space remains traversable during exploration but incurs a higher traversal cost than known free space.

- **Motion control:** A custom Regulated Pure Pursuit controller adjusts linear and angular velocities based on path curvature, obstacle proximity, and distance to the goal. Predictive collision checking and live LiDAR observations support safe navigation, while automatic replanning and recovery address changing map conditions and navigation failures.

The core occupancy mapping, frontier exploration, path planning, and motion control algorithms are implemented in Python/NumPy, with SciPy supporting spatial searches and distance transforms.

### Localization validation

Wheel odometry provides an initial motion estimate but accumulates position and orientation errors over time. Controlled localization experiments compare raw wheel odometry against the custom correlative scan matching implementation using simulator ground truth.

| Metric | Custom SLAM improvement over wheel odometry |
| --- | ---: |
| Position RMSE reduction | **83.9%** |
| Heading RMSE reduction | **92.8%** |

Although the custom SLAM implementation improves local pose estimation, residual localization drift can accumulate over extended trajectories and distort the occupancy map. SLAM Toolbox addresses this limitation through joint optimization of historical robot poses and reconstruction of the occupancy map using corrected scan positions.

### Autonomous warehouse exploration

The complete exploration pipeline integrates SLAM Toolbox with the custom frontier selection, path planning, and motion control algorithms. Exploration proceeds autonomously, with periodic map and pose-graph checkpointing to support long-duration experiments and recovery across simulation sessions.

The generated occupancy map is evaluated against the simulator-derived warehouse reference map. A rigid 2D transformation is estimated using timestamp-matched SLAM and ground-truth robot trajectories through singular value decomposition, accounting for differences between the SLAM and simulator coordinate frames without directly optimizing map overlap.

| Metric | Result |
| --- | ---: |
| Ground-truth free area | 1,280.06 m² |
| Mapped free area | 1,263.76 m² |
| Free-space coverage | **98.03%** |
| Free-space IoU | **0.9735** |
| Known-space coverage | 98.59% |
| Obstacle F1 within 10 cm | 84.87% |
| Mean mapped obstacle boundary distance | 0.0483 m |

<p align="center">
  <img src="results/exploration/toolbox_05/map_comparison.png" width="850" alt="Aligned autonomous occupancy map and simulator ground truth">
</p>

*Comparison of the autonomously generated occupancy map and simulator ground truth following rigid coordinate-frame alignment.*

The generated map captures approximately **98% of the warehouse's free space**, with strong agreement across the warehouse perimeter, shelving structures, and interior passages. The mean distance from mapped obstacle boundaries to their nearest ground-truth boundaries is approximately one occupancy grid cell.

Free-space IoU is used as the primary map similarity metric because the map is intended for autonomous navigation. Exact occupied-cell overlap is more sensitive to differences in map resolution, obstacle thickness, and enclosed regions that cannot be observed by LiDAR. Distance-based obstacle metrics complement free-space IoU by characterizing geometric mapping accuracy.


## Multi-object detection and tracking

The perception pipeline detects and tracks moving pedestrians and forklifts using LiDAR and RGB-D observations. Initial experiments are conducted with a stationary robot to evaluate the complementary strengths and limitations of each sensing modality independently of robot motion and localization errors. Three sensing configurations are evaluated: LiDAR-only, RGB-D-only, and multisensor fusion.
All perception methods are classical and do not require training an object detector.

### Methods

- **LiDAR detection:** Static background points are removed using the occupancy map, leaving observations associated with potential dynamic objects. DBSCAN groups the remaining points into object candidates. Motion-guided cluster refinement separates merged detections and combines fragmented clusters using previously confirmed object tracks.

- **RGB-D detection:** Foreground pixels are identified through median background depth subtraction and projected into 3D coordinates using the camera intrinsics. DBSCAN clusters the reconstructed foreground points, followed by geometric filtering to reject invalid object candidates. The resulting 3D observations capture visible portions of objects above the LiDAR scanning plane.

- **Multi-object tracking:** Constant-velocity Kalman filters estimate object positions and velocities. Hungarian assignment associates detections with existing tracks using spatial and statistical distance constraints. The RGB-D tracker additionally uses HSV color histograms for appearance-based association and re-identification.

- **Multisensor fusion:** LiDAR and RGB-D detections are transformed into a common map coordinate frame and asynchronously associated with a shared set of Kalman filters. Sensor-specific measurement uncertainties and differences in observed object dimensions are incorporated into the association process. Either sensor can update an object's estimated state while preserving its identity.

The core perception algorithms are implemented using Python, NumPy, SciPy, scikit-learn, and OpenCV.

### Tracking performance across warehouse scenarios

Seven recorded scenarios comprising 1,400 common evaluation frames and 3,600 ground-truth object-frame instances are used to compare the finalized tracking pipelines. Simulator ground truth is reserved for evaluation.

| Metric | LiDAR | RGB-D | LiDAR + RGB-D | Description |
| --- | ---: | ---: | ---: | --- |
| Precision (%) | **100.00** | 99.24 | 99.43 | Proportion of detections that are correct|
| Recall (%) | 94.25 | 90.22 | **96.78** | Proportion of ground-truth observations detected|
| F1 (%) | 97.04 | 94.51 | **98.09** | Harmonic mean of precision and recall|
| IDF1 (%) | **97.04** | 93.26 | 96.99 | Accuracy and consistency of identity assignments |
| MOTA (%) | 94.25 | 89.50 | **96.14** | Tracking accuracy accounting for missed detections, false positives, and ID switches |
| Position RMSE (m) | 0.335 | **0.271** | 0.301 | Error between estimated and ground-truth object positions |
| ID switches | **0** | 1 | 3 | Number of changes in assigned object identities|
| Track fragmentations | **0** | 38 | 4 | Number of tracking interruptions followed by recovery|
| Either-sensor-supported recall (%) | 98.26 | 92.69 | **99.36** | Recall restricted to observations supported by at least one sensor|
| Missed detections | 207 | 352 | **116** | Number of unmatched ground-truth object-frame instances|


Multisensor fusion achieves the highest detection F1 and MOTA, reducing missed detections by approximately **44.0% relative to LiDAR and 67.0% relative to RGB-D**. LiDAR alone remains the most precise and exhibits no identity switches or track fragmentations in this benchmark, while RGB-D achieves the lowest position RMSE.

<p align="center">
  <img src="results/plots/recall_by_scenario.png" width="850" alt="Tracking recall across seven warehouse scenarios">
</p>

*Detection recall across warehouse scenarios with varying object densities, occlusions, appearance similarities, and sensor coverage.*

### Occlusion and spatial ambiguity

The complementary sensing geometries are particularly beneficial when objects become occluded from one sensor or move in close proximity to one another.

| Scenario | LiDAR recall | RGB-D recall | Fused recall |
| --- | ---: | ---: | ---: |
| Forklift occlusion | 50.0% | — | **72.5%** |
| Pedestrian proximity | — | 49.5% | **100.0%** |

<p align="center">
  <img src="results/forklift_occlusion/fusion/fusion_tracking.gif" width="100%" alt="Multisensor tracking under forklift occlusion">
</p>

<p align="center">
  <img src="results/pedestrian_proximity/fusion/fusion_tracking.gif" width="100%" alt="Multisensor tracking of pedestrians in close proximity">
</p>
*Multisensor tracking under forklift occlusion (left) and close pedestrian proximity (right).*

In the forklift occlusion scenario, RGB-D observations provide complementary information when pedestrians are obscured at the LiDAR scanning height. In the pedestrian proximity scenario, LiDAR observations and track-guided cluster refinement help distinguish pedestrians whose depth point clouds may otherwise form a single cluster.

These findings illustrate that multisensor fusion improves environmental coverage and detection completeness, but does not necessarily outperform individual sensors on every localization or identity preservation metric.

[Final benchmark results](results/) · [Aggregate tracking metrics](results/aggregate_metrics.csv)

## Integrated autonomous navigation and perception

The mapping, navigation, and perception components are integrated to enable autonomous navigation through the warehouse while simultaneously detecting and tracking moving objects. Unlike the stationary perception benchmarks, this experiment requires the robot to compensate for its own motion while maintaining consistent object trajectories in map coordinates.

### Methods

- **Localization:** Adaptive Monte Carlo Localization (AMCL) estimates the robot's pose within a known occupancy map, using wheel odometry for motion prediction and LiDAR observations for measurement updates.

- **Ego-motion compensation:** Sensor observations are transformed into a common map coordinate frame using timestamp-associated robot poses and sensor extrinsics. This allows the tracker to distinguish environmental object motion from changes in sensor viewpoint caused by robot motion.

- **Dynamic obstacle handling:** Live LiDAR observations identify obstacles not represented in the static occupancy map and inform collision checking and path replanning.

- **Moving-robot perception:** LiDAR-based geometric detection and tracking are supplemented by RGB-D appearance observations to support object association and identity preservation during changes in viewpoint.

### Autonomous navigation demonstration

<p align="center">
  <img src="results/navigation/navigation_tracking.gif" width="900" alt="Autonomous warehouse navigation with simultaneous multi-object tracking">
</p>

*Integrated autonomous navigation and perception demonstration. The robot follows a planned trajectory through a dynamic warehouse while localizing itself, monitoring obstacle clearance, and maintaining object tracks.*

The integrated experiment demonstrates successful goal-directed navigation while tracking moving pedestrians and a forklift.

| Metric | Result |
| --- | ---: |
| Navigation outcome | **Goal reached** |
| Simulated navigation duration | 43.0 s |
| AMCL position RMSE | **0.0277 m** |
| AMCL heading RMSE | **0.477°** |
| Ground-truth goal position error | 0.0896 m |
| Minimum recorded LiDAR obstacle distance | 0.468 m |
| Dynamic obstacle updates | 72 |
| Bumper collisions | **0** |

AMCL substantially reduces localization error relative to wheel odometry during the same navigation experiment.

| Localization metric | Wheel odometry | AMCL |
| --- | ---: | ---: |
| Position RMSE (m) | 0.5536 | **0.0277** |
| Heading RMSE (°) | 11.613 | **0.477** |

The robot successfully reaches its destination while maintaining localization accuracy and monitoring dynamic obstacles throughout the trajectory.

The moving-robot demonstration uses RGB-D-assisted LiDAR tracking rather than the asynchronous geometric fusion configuration evaluated in the stationary benchmarks. Its results demonstrate integrated system functionality and are not directly comparable to the stationary tracking scores.

## Limitations

- The system is evaluated in simulation; performance under real sensor noise, wheel slip, reflective surfaces, and hardware constraints remains unverified.
- Custom sequential scan matching reduces local localization error but does not perform historical pose-graph optimization.
- Stationary perception results are based on seven recorded scenarios. Additional independent recordings and moving-robot benchmarks are needed to establish generalization and online tracking performance.

## Reproduce the results

The simulation uses Ubuntu 24.04, ROS 2 Jazzy, Gazebo Harmonic, and TurtleBot 4 simulation packages. Headless Gazebo is used to reduce computational overhead.

Offline experiments use Python, NumPy, SciPy, scikit-learn, OpenCV, pandas, Matplotlib, and Pillow.

### Autonomous exploration

Launch the warehouse simulation:

```bash
source /opt/ros/jazzy/setup.bash
ros2 launch ./launch/headless_warehouse.launch.py
```

In a separate terminal, undock the robot and launch SLAM Toolbox:

```bash
source /opt/ros/jazzy/setup.bash
python3 -m scripts.ros_undock
ros2 launch slam_toolbox online_async_launch.py use_sim_time:=true slam_params_file:="$PWD/configs/slam_toolbox.yaml"
```

Run autonomous exploration in another terminal:

```bash
source /opt/ros/jazzy/setup.bash
python3 -m scripts.ros_explore_toolbox --speed 0.15 --timeout 0 --checkpoint-interval 300 --output results/exploration/warehouse
```

The exploration pipeline periodically saves occupancy maps, coverage measurements, robot trajectories, and serialized SLAM pose graphs.

### Occupancy map evaluation

```bash
python3 -m experiments.mapping.evaluate_map \
    --map results/exploration/warehouse/map.yaml \
    --ground-truth maps/warehouse.yaml \
    --trajectory results/exploration/warehouse/trajectory.csv \
    --ground-truth-trajectory results/exploration/warehouse/ground_truth_raw.csv
```

The evaluation estimates the coordinate-frame transformation from the recorded trajectories and saves the aligned map similarity metrics and transformation parameters to JSON.

### Perception benchmarks

The final stationary perception benchmark can be regenerated offline:

```bash
python3 -m experiments.perception.run_final_perception
```

The original sensor recordings must be present under `data/processed/perception/object_motion_test/`. These recordings are not included in the repository.

Final numerical results and visualizations are organized under [`results/`](results/). Reusable algorithms are maintained in `robotics/`, ROS 2 operational scripts in `scripts/`, and supporting validation and ablation experiments in `experiments/`.

## Technical paper

The accompanying technical paper provides additional algorithm derivations, implementation details, development experiments, and evaluation protocols.

<!-- Add technical paper link here. -->