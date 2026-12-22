FROM ros:jazzy-ros-base

ENV DEBIAN_FRONTEND=noninteractive
WORKDIR /workspace

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3-pip \
    python3-pil \
    ros-jazzy-xacro \
    ros-jazzy-robot-state-publisher \
    ros-jazzy-nav2-bringup \
    ros-jazzy-slam-toolbox \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml /workspace/
COPY cad /workspace/cad
COPY src /workspace/src
COPY ros2_ws /workspace/ros2_ws
COPY scripts /workspace/scripts
COPY tests /workspace/tests

RUN pip3 install --no-cache-dir --break-system-packages -e . \
    && python3 cad/build_cad.py \
    && /bin/bash -c "source /opt/ros/jazzy/setup.bash && cd /workspace/ros2_ws && colcon build --symlink-install"

CMD ["/bin/bash", "-c", "source /opt/ros/jazzy/setup.bash && source /workspace/ros2_ws/install/setup.bash && ros2 launch rover_nav autonomy_stack.launch.py"]
