from launch import LaunchDescription
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory

import os

def generate_launch_description():
    pkg_share = get_package_share_directory("ransac_localizer")
    map_file_name = "map.csv"
    map_file_path = os.path.join(pkg_share, 'map', map_file_name)
    localizer = Node(
        package="ransac_localizer",
        executable="ransac_localizer_node",
        name="ransac_localizer",
        parameters=[
            {"map": map_file_path},
            {"ransac_iter": 500},
            {"ransac_threshold": 0.05},
            {"ransac_points_num": 100},
            {"ransac_max_trans": 0.5},
            {"ransac_max_rot": 0.3},

            {"dbscan_eps": 0.2},
            {"dbscan_min_points": 20},

            {"ransac_line_threshold": 0.8},
            {"ransac_line_iter": 100},

            {"use_sim_time": True}   # gazeboでシミュレーションをする場合必要
            ],
        output="screen"
    )

    rviz_config = os.path.join(pkg_share, 'rviz', 'rviz.rviz')
    rviz = Node(
        namespace='rviz2',
        package='rviz2',
        executable='rviz2',
        arguments=['-d',rviz_config]
    )

    return LaunchDescription([
        localizer,
        rviz
    ])