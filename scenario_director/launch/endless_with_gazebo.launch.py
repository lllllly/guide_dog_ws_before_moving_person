#!/usr/bin/env python3

"""Launch Gazebo Classic (gazebo_ros) and endless scenario director together."""

from launch import LaunchDescription
from launch.conditions import IfCondition
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, TimerAction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import Command, FindExecutable, LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def generate_launch_description() -> LaunchDescription:
    world = LaunchConfiguration('world')
    gui = LaunchConfiguration('gui')
    server = LaunchConfiguration('server')
    verbose = LaunchConfiguration('verbose')
    director_delay = LaunchConfiguration('director_delay')

    spawn_service = LaunchConfiguration('spawn_service')
    delete_service = LaunchConfiguration('delete_service')
    odom_topic = LaunchConfiguration('odom_topic')
    model_root = LaunchConfiguration('model_root')
    bootstrap_tiles = LaunchConfiguration('bootstrap_tiles')
    use_sim_time = LaunchConfiguration('use_sim_time')

    spawn_robot = LaunchConfiguration('spawn_robot')
    robot_entity = LaunchConfiguration('robot_entity')
    robot_model_file = LaunchConfiguration('robot_model_file')
    robot_x = LaunchConfiguration('robot_x')
    robot_y = LaunchConfiguration('robot_y')
    robot_z = LaunchConfiguration('robot_z')
    robot_yaw = LaunchConfiguration('robot_yaw')
    robot_spawn_delay = LaunchConfiguration('robot_spawn_delay')

    gazebo_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            PathJoinSubstitution(
                [FindPackageShare('gazebo_ros'), 'launch', 'gazebo.launch.py']
            )
        ),
        launch_arguments={
            'world': world,
            'gui': gui,
            'server': server,
            'verbose': verbose,
        }.items(),
    )

    robot_description = ParameterValue(
        Command([
            FindExecutable(name='xacro'),
            ' ',
            robot_model_file,
        ]),
        value_type=str,
    )

    robot_state_publisher_node = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        output='screen',
        parameters=[
            {
                'use_sim_time': use_sim_time,
                'robot_description': robot_description,
            }
        ],
        condition=IfCondition(spawn_robot),
    )

    spawn_robot_node = Node(
        package='gazebo_ros',
        executable='spawn_entity.py',
        output='screen',
        arguments=[
            '-entity', robot_entity,
            '-topic', 'robot_description',
            '-x', robot_x,
            '-y', robot_y,
            '-z', robot_z,
            '-Y', robot_yaw,
        ],
        condition=IfCondition(spawn_robot),
    )

    delayed_spawn_robot_node = TimerAction(
        period=robot_spawn_delay,
        actions=[spawn_robot_node],
    )

    director_node = Node(
        package='scenario_director',
        executable='endless_scenario_director',
        output='screen',
        parameters=[
            {
                'odom_topic': odom_topic,
                'spawn_service': spawn_service,
                'delete_service': delete_service,
                'model_root': model_root,
                'bootstrap_tiles': bootstrap_tiles,
            }
        ],
    )

    delayed_director_node = TimerAction(
        period=director_delay,
        actions=[director_node],
    )

    smoother_node = Node(
        package='guide_dog_controller',
        executable='velocity_smoother',
        output='screen',
        parameters=[
            {
                'max_linear_accel': 1.0,
                'max_linear_decel': 2.0,
                'max_angular_accel': 2.0,
                'max_angular_decel': 4.0,
                'max_linear_speed': 0.5,
                'max_angular_speed': 1.0,
                'update_rate': 50.0,
            }
        ],
    )

    return LaunchDescription([
        DeclareLaunchArgument(
            'world',
            default_value=PathJoinSubstitution(
                [FindPackageShare('gazebo_ros'), 'worlds', 'empty.world']
            ),
            description='Gazebo Classic world file path.',
        ),
        DeclareLaunchArgument(
            'gui',
            default_value='true',
            description='Set false to run headless.',
        ),
        DeclareLaunchArgument(
            'server',
            default_value='true',
            description='Set false to skip gzserver.',
        ),
        DeclareLaunchArgument(
            'verbose',
            default_value='false',
            description='Set true for verbose Gazebo log.',
        ),
        DeclareLaunchArgument(
            'use_sim_time',
            default_value='true',
            description='Use simulation clock.',
        ),
        DeclareLaunchArgument(
            'director_delay',
            default_value='4.0',
            description='Delay (seconds) before starting EndlessDirector node.',
        ),
        DeclareLaunchArgument(
            'odom_topic',
            default_value='/odom',
            description='Odometry topic for director node.',
        ),
        DeclareLaunchArgument(
            'spawn_service',
            default_value='/spawn_entity',
            description='Spawn service name used by gazebo_ros_factory.',
        ),
        DeclareLaunchArgument(
            'delete_service',
            default_value='/delete_entity',
            description='Delete service name used by gazebo_ros_factory.',
        ),
        DeclareLaunchArgument(
            'model_root',
            default_value='~/guide_dog_ws/src/scenario_director/scenario_director/models',
            description='Folder containing tile/obstacle SDF files.',
        ),
        DeclareLaunchArgument(
            'bootstrap_tiles',
            default_value='5',
            description='Initial straight tiles to spawn before /odom arrives.',
        ),
        DeclareLaunchArgument(
            'spawn_robot',
            default_value='true',
            description='Whether to spawn sam_bot into Gazebo.',
        ),
        DeclareLaunchArgument(
            'robot_entity',
            default_value='sam_bot',
            description='Entity name of spawned robot.',
        ),
        DeclareLaunchArgument(
            'robot_model_file',
            default_value=PathJoinSubstitution(
                [
                    FindPackageShare('sam_bot_description'),
                    'src',
                    'description',
                    'sam_bot_description.urdf',
                ]
            ),
            description='Path to robot xacro/urdf file for spawning.',
        ),
        DeclareLaunchArgument(
            'robot_x',
            default_value='5.0',
            description='Initial robot x position.',
        ),
        DeclareLaunchArgument(
            'robot_y',
            default_value='0.0',
            description='Initial robot y position.',
        ),
        DeclareLaunchArgument(
            'robot_z',
            default_value='0.15',
            description='Initial robot z position.',
        ),
        DeclareLaunchArgument(
            'robot_yaw',
            default_value='0.0',
            description='Initial robot yaw (radian).',
        ),
        DeclareLaunchArgument(
            'robot_spawn_delay',
            default_value='2.0',
            description='Delay (seconds) before calling spawn_entity.py.',
        ),
        gazebo_launch,
        robot_state_publisher_node,
        delayed_spawn_robot_node,
        delayed_director_node,
        smoother_node,
    ])
