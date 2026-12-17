from glob import glob

from setuptools import setup

package_name = 'marsh_bringup'
setup(
    name=package_name, version='0.0.1', packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml', 'resource/egl_pick_device.c']),
        ('share/' + package_name + '/launch', glob('launch/*')),
        ('share/' + package_name + '/models/quadcopter', glob('models/quadcopter/*')),
        ('share/' + package_name, ['package.xml', 'resource/egl_pick_device.c', 'marsh_bringup/skeleton_graph_denser.npz']),
    ],
    install_requires=['setuptools'], zip_safe=True,
    entry_points={'console_scripts': [
        'marsh_gen = marsh_bringup.marsh_gen:main',
        'spawn = marsh_bringup.spawn:main',
        'boat_teleop = marsh_bringup.boat_teleop:main',
        'channel_follow = marsh_bringup.channel_follow:main',
        'NoisyGPS = marsh_bringup.NoisyGPS:main',
        'localizer = marsh_bringup.localizer:main',
        'traversal_planner = marsh_bringup.traversal_planner:main'

    ]},
)
