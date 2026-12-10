
import os
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    IncludeLaunchDescription,
    SetEnvironmentVariable,
)
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch.actions import GroupAction
from launch_ros.actions import SetParametersFromFile


def generate_launch_description():
    """
    Launch the TurtleBot 4 warehouse simulation without the Gazebo GUI.
    Preserve the official robot spawning, sensor bridges, and ROS nodes.
    """
    # locate installed gazebo and turtlebot packages
    tb_bringup = get_package_share_directory("turtlebot4_gz_bringup")
    tb_description = get_package_share_directory("turtlebot4_description")
    create_bringup = get_package_share_directory("irobot_create_gz_bringup")
    create_description = get_package_share_directory("irobot_create_description")
    ros_gz_sim = get_package_share_directory("ros_gz_sim")

    # configure gazebo resource paths used by the official simulator
    resource_paths = [
        os.path.join(tb_bringup, "worlds"),
        os.path.join(create_bringup, "worlds"),
        str(Path(tb_description).parent.resolve()),
        str(Path(create_description).parent.resolve()),
    ]

    set_resource_path = SetEnvironmentVariable(
        name="GZ_SIM_RESOURCE_PATH",
        value=":".join(resource_paths)
    )

    # use the existing turtlebot warehouse world
    world_file = os.path.join(tb_bringup, "worlds", "warehouse.sdf")

    # launch gazebo in server-only mode with simulation running
    gazebo = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(ros_gz_sim, "launch", "gz_sim.launch.py")
        ),
        launch_arguments={
            "gz_args": f"-s -r -v 4 {world_file}"
        }.items()
    )

    # bridge gazebo simulation time to ros 2
    clock_bridge = Node(
        package="ros_gz_bridge",
        executable="parameter_bridge",
        name="clock_bridge",
        output="screen",
        arguments=[
            "/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock"
        ]
    )

    # reuse the official turtlebot spawning and sensor integration
    robot_spawn = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(
                tb_bringup, "launch", "turtlebot4_spawn.launch.py"
            )
        ),
        launch_arguments={
            "model": LaunchConfiguration("model"),
            "use_sim_time": "true",
            "namespace": "",
            "rviz": "false",
            "x": "0.0",
            "y": "0.0",
            "z": "0.0",
            "yaw": "0.0",
            "slam": "false",
            "localization": "false",
            "nav2": "false",
        }.items()
    )

    # load simulation-specific controller parameters
    config_file = str(Path(__file__).resolve().parents[1] / "configs" / "motion_control_sim.yaml")

    robot_group = GroupAction([
        SetParametersFromFile(config_file),
        robot_spawn,
    ], scoped=False)

    return LaunchDescription([
        DeclareLaunchArgument(
            "model",
            default_value="lite",
            choices=["standard", "lite"]
        ),
        set_resource_path,
        gazebo,
        clock_bridge,
        robot_group,
    ])
