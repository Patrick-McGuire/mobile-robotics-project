import glob
import json
import os
import random
import shutil
import subprocess
import sys

from ament_index_python.packages import get_package_prefix, get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, OpaqueFunction, Shutdown
from launch_ros.actions import Node

from marsh_bringup import marsh_gen


def _gpu_env(gpu):
    if gpu.lower() == 'none':
        return {}
    prefs = 'NVIDIA,Intel' if gpu.lower() == 'auto' else gpu
    env = {'MARSH_GPU': prefs}
    src = os.path.join(get_package_share_directory('marsh_bringup'), 'egl_pick_device.c')
    cache = os.path.join(os.environ.get('XDG_CACHE_HOME', os.path.expanduser('~/.cache')), 'marsh_bringup')
    lib = os.path.join(cache, 'libegl_pick_device.so')
    try:
        if not os.path.exists(lib) or os.path.getmtime(src) > os.path.getmtime(lib):
            os.makedirs(cache, exist_ok=True)
            subprocess.run(['gcc', '-shared', '-fPIC', '-O2', '-o', lib, src, '-ldl', '-lEGL'], check=True, capture_output=True)
        env['LD_PRELOAD'] = lib + (':' + os.environ['LD_PRELOAD'] if os.environ.get('LD_PRELOAD') else '')
    except Exception as e:
        print(f'[marsh.launch] GPU shim not built ({e}); using the default renderer choice', file=sys.stderr)
    if 'nvidia' in prefs.lower() and shutil.which('nvidia-smi') and glob.glob('/usr/lib*/**/libGLX_nvidia.so*', recursive=True):
        env.update({'__NV_PRIME_RENDER_OFFLOAD': '1', '__GLX_VENDOR_LIBRARY_NAME': 'nvidia'})
    return env


def _setup(context):
    arg = lambda name: context.launch_configurations[name]
    seed = arg('seed')
    seed = int(seed) if seed not in ('', 'random') else random.randint(1, 999999)
    ws = os.path.dirname(os.path.dirname(get_package_prefix('marsh_bringup')))
    out = os.path.join(os.environ.get('MARSH_GENERATED', os.path.join(ws, 'generated')), f'marsh_{seed}')
    params = os.path.join(out, 'params.json')
    if not os.path.exists(params) or json.load(open(params)).get('generator_version') != marsh_gen.GEN_VERSION:
        print(f'[marsh.launch] generating marsh seed {seed} -> {out}')
        marsh_gen.main(['--seed', str(seed), '--out', out])
    sp = json.load(open(params))['spawn']

    shares = [os.path.dirname(get_package_share_directory(p)) for p in ('blueboat_core', 'blueboat_sim', 'wr2_sim')]
    env = {'GZ_SIM_RESOURCE_PATH': os.pathsep.join(filter(None, [os.environ.get('GZ_SIM_RESOURCE_PATH')] + shares)),
           'GZ_SIM_SYSTEM_PLUGIN_PATH': os.pathsep.join(filter(None, [os.environ.get('GZ_SIM_SYSTEM_PLUGIN_PATH'), os.environ.get('LD_LIBRARY_PATH')]))}
    env.update(_gpu_env(arg('gpu')))
    actions = [ExecuteProcess(cmd=['gz', 'sim', os.path.join(out, 'marsh.world'), '-r'] + arg('gz_extra').split(),
                              additional_env=env, output='screen', on_exit=Shutdown())]

    b, d = sp['boat'], sp['drone']
    actions.append(Node(package='marsh_bringup', executable='spawn', output='screen',
                        arguments=['boat', '--x', str(b['x']), '--y', str(b['y']), '--z', str(b['z']), '--yaw', str(b['yaw'])]))
    bridge = ['/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock',
              '/model/blueboat/odometry_with_covariance@nav_msgs/msg/Odometry[gz.msgs.OdometryWithCovariance',
              '/model/blueboat/joint/blueboat/thruster_port_joint/cmd_thrust@std_msgs/msg/Float64]gz.msgs.Double',
              '/model/blueboat/joint/blueboat/thruster_stbd_joint/cmd_thrust@std_msgs/msg/Float64]gz.msgs.Double',
              '/blueboat/imu@sensor_msgs/msg/Imu[gz.msgs.IMU',
              '/blueboat/lidar@sensor_msgs/msg/LaserScan[gz.msgs.LaserScan',
              '/blueboat/lidar/points@sensor_msgs/msg/PointCloud2[gz.msgs.PointCloudPacked']
    remap = [('/model/blueboat/odometry_with_covariance', '/blueboat/gazebo/odometry'),
             ('/model/blueboat/joint/blueboat/thruster_port_joint/cmd_thrust', '/blueboat/gazebo/thrusters/thruster_port'),
             ('/model/blueboat/joint/blueboat/thruster_stbd_joint/cmd_thrust', '/blueboat/gazebo/thrusters/thruster_stbd'),
             ('/blueboat/imu', '/blueboat/sensors/primary_imu_data')]
    if arg('drone').lower() == 'true':
        actions.append(Node(package='marsh_bringup', executable='spawn', output='screen',
                            arguments=['drone', '--x', str(d['x']), '--y', str(d['y']), '--z', str(d['z']),
                                       '--cam-w', arg('cam_w'), '--cam-h', arg('cam_h'), '--cam-hz', arg('cam_hz')]))
        bridge += ['/drone/cmd_vel@geometry_msgs/msg/Twist]gz.msgs.Twist', '/drone/odom@nav_msgs/msg/Odometry[gz.msgs.Odometry',
                   '/drone/camera/image_raw@sensor_msgs/msg/Image[gz.msgs.Image',
                   '/drone/camera/image_raw/camera_info@sensor_msgs/msg/CameraInfo[gz.msgs.CameraInfo']
    actions.append(Node(package='ros_gz_bridge', executable='parameter_bridge', arguments=bridge, remappings=remap, output='screen'))

    actions.append(Node(package='marsh_bringup', executable='NoisyGPS', output='screen',
                        parameters=[{'robot_name': 'blueboat', 'sigma': 1.6}]))
    graph_path = os.path.join(get_package_share_directory('marsh_bringup'), 'skeleton_graph_denser.npz')
    actions.append(Node(package='marsh_bringup', executable='localizer', output='screen',
                    parameters=[{'graph': graph_path}]))
    actions.append(Node(package='marsh_bringup', executable='traversal_planner', output='screen'))
    actions.append(Node(package='marsh_bringup', executable='channel_follow', output='screen', parameters=[{
        'robot_name': 'blueboat',
        'cruise': 0.3,
        'k_head': 2.2,
        'k_near': 0.6,
        'k_damp': 0.6,
        'k_route': 1.6,
        'steer_smoothing': 0.1,
        'min_side': 0.9,
        'alpha': 0.35,
        'bank_height': 0.05,
        'slow_dist': 4.5,
        'stop_dist': 0.8,
        'max_turn': 1.0,
    }]))
    actions.append(Node(package='marsh_bringup', executable='boat_teleop', output='screen',
                        parameters=[{'robot_name': 'blueboat'}]))
    return actions


def generate_launch_description():
    args = [('seed', 'random', 'integer seed, or "random"'), ('drone', 'true', 'spawn the drone'),
            ('gz_extra', '', 'extra gz sim args, e.g. -s for headless'), ('gpu', 'auto', 'auto = NVIDIA then Intel; a GPU name; or none'),
            ('cam_w', '640', 'drone camera width'), ('cam_h', '480', 'drone camera height'),
            ('cam_hz', '5', 'drone camera rate; the camera renders the whole scene, so this is the main speed knob')]
    return LaunchDescription([DeclareLaunchArgument(n, default_value=v, description=h) for n, v, h in args] + [OpaqueFunction(function=_setup)])
