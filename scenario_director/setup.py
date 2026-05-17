import os
from glob import glob

from setuptools import find_packages, setup

package_name = 'scenario_director'
here = os.path.abspath(os.path.dirname(__file__))
launch_files = [
    os.path.join('launch', os.path.basename(path))
    for path in glob(os.path.join(here, 'launch', '*.launch.py'))
]

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'),
         launch_files),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='ly',
    maintainer_email='ly@todo.todo',
    description='TODO: Package description',
    license='TODO: License declaration',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'endless_scenario_director = scenario_director.endless_scenario_director:main',
            'endless_director = scenario_director.endless_scenario_director:main',
            'keyboard_teleop = scenario_director.keyboard_teleop:main',
        ],
    },
)
