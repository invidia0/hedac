from glob import glob

from setuptools import find_packages, setup


package_name = "hedac_ros2"


setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        (
            "share/ament_index/resource_index/packages",
            [f"resource/{package_name}"],
        ),
        (f"share/{package_name}", ["package.xml"]),
        (f"share/{package_name}/launch", glob("launch/*.py")),
        (f"share/{package_name}/config", glob("config/*.yaml")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="mmantovani",
    maintainer_email="mmantovani@local",
    description="ROS 2 bridge package for HEDAC PX4 SITL integration.",
    license="MIT",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "hedac_px4_node = scripts.hedac_px4_node:main",
            "hedac_matplotlib_visualizer = scripts.hedac_matplotlib_visualizer:main",
        ],
    },
)
