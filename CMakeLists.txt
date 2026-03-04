cmake_minimum_required(VERSION 3.5)
project(hedac_ros2)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

# Find dependencies
find_package(ament_cmake REQUIRED)
find_package(ament_cmake_python REQUIRED)
find_package(px4_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(visualization_msgs REQUIRED)

# C++ things -------------------------------

# Python things -------------------------------
ament_python_install_package(${PROJECT_NAME})

install(PROGRAMS
  scripts/hedac_px4_node.py
  DESTINATION lib/${PROJECT_NAME}
  RENAME hedac_px4_node
)

install(PROGRAMS
  scripts/hedac_goal_density_publisher.py
  DESTINATION lib/${PROJECT_NAME}
  RENAME hedac_goal_density_publisher
)

install(PROGRAMS
  scripts/hedac_matplotlib_visualizer.py
  DESTINATION lib/${PROJECT_NAME}
  RENAME hedac_matplotlib_visualizer
)

install(PROGRAMS
  scripts/gp_server.py
  DESTINATION lib/${PROJECT_NAME}
  RENAME gp_server
)

install(PROGRAMS
  scripts/vtol_rviz_visualizer.py
  DESTINATION lib/${PROJECT_NAME}
  RENAME vtol_rviz_visualizer
)

install(DIRECTORY
  launch
  config
  DESTINATION share/${PROJECT_NAME}
)


ament_package()
