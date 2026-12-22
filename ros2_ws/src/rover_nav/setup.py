from glob import glob
import os
from setuptools import setup

package_name = "rover_nav"

setup(
    name=package_name,
    version="1.0.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{package_name}"]),
        (f"share/{package_name}", ["package.xml"]),
        (os.path.join("share", package_name, "launch"), glob("launch/*.launch.py")),
        (os.path.join("share", package_name, "config"), glob("config/*.yaml")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Mohsin Khan",
    maintainer_email="mohsinkhan@users.noreply.github.com",
    description="ROS2 Nav2 autonomy, safety guard, and agentic mission bridge.",
    license="MIT",
    entry_points={
        "console_scripts": [
            "safety_guard_node = rover_nav.safety_guard_node:main",
            "agent_supervisor_node = rover_nav.agent_supervisor_node:main",
        ],
    },
)
