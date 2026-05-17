#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
ROS 2 Humble + Gazebo 的无尽程序化场景导演节点.

核心能力：
1. 维护道路最前端 current_tail_pose（x, y, yaw）
2. 根据机器人 /odom 在前方动态铺设地形板块
3. 生成“宽主路 + 中央黄色盲道”双层道路
4. 将 90 度转弯作为道路随机事件，并保留盲道障碍事件
5. 严格回收机器人后方实体，异步调用 /delete_entity 清理

说明：
- 本实现假设每个 tile 的“入口朝向”为局部 +X 方向。
- 直道长度默认 10m，可通过参数覆盖。
- 转弯 tile 采用“等弧长近似”：默认也走过 10m 弧长，再由角度推导位移.
"""

from __future__ import annotations

import math
import os
import random
from typing import Dict, List, Optional, Tuple

import rclpy
from gazebo_msgs.srv import DeleteEntity, SpawnEntity
from nav_msgs.msg import Odometry
from rclpy.node import Node


def normalize_angle(angle: float) -> float:
    """将角度归一化到 [-pi, pi]，避免航向角无限累积."""
    while angle > math.pi:
        angle -= 2.0 * math.pi
    while angle < -math.pi:
        angle += 2.0 * math.pi
    return angle


def yaw_to_quaternion(yaw: float) -> Tuple[float, float, float, float]:
    """只绕 Z 轴旋转时，欧拉角 yaw 转四元数."""
    half = yaw * 0.5
    return 0.0, 0.0, math.sin(half), math.cos(half)


def quaternion_to_yaw(x: float, y: float, z: float, w: float) -> float:
    """四元数转平面 yaw（只取 Z 轴朝向）."""
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    return math.atan2(siny_cosp, cosy_cosp)


def local_to_world(base_x: float, base_y: float, base_yaw: float,
                   local_x: float, local_y: float) -> Tuple[float, float]:
    """
    局部坐标 -> 世界坐标.

    数学逻辑：
    1) 先在局部坐标下给出点 (local_x, local_y)
    2) 用 base_yaw 对该点做平面旋转
    3) 再平移到 base_x/base_y

    旋转矩阵：
        [cos -sin] [lx]
        [sin  cos] [ly]
    """
    c = math.cos(base_yaw)
    s = math.sin(base_yaw)
    world_x = base_x + c * local_x - s * local_y
    world_y = base_y + s * local_x + c * local_y
    return world_x, world_y


def compose_pose(base_pose: List[float],
                 delta_local: Tuple[float, float, float]) -> List[float]:
    """
    位姿复合：将“局部增量位姿”叠加到“世界位姿”.

    base_pose = [x, y, yaw]
    delta_local = (dx_local, dy_local, dyaw)

    数学逻辑：
    - dx_local/dy_local 是在“当前路段局部坐标系”里定义的位移。
    - 先用 base_yaw 将该位移旋转到世界系，再做平移。
    - 航向角直接相加后归一化。
    """
    bx, by, byaw = base_pose
    dx_local, dy_local, dyaw = delta_local
    nx, ny = local_to_world(bx, by, byaw, dx_local, dy_local)
    nyaw = normalize_angle(byaw + dyaw)
    return [nx, ny, nyaw]


class EndlessDirectorNode(Node):
    """无尽场景导演节点."""

    def __init__(self) -> None:
        super().__init__('endless_scenario_director')

        # ---------------------------
        # 参数区（可按项目需要在 launch 覆盖）
        # ---------------------------
        self.declare_parameter('odom_topic', '/odom')
        self.declare_parameter('spawn_service', '/spawn_entity')
        self.declare_parameter('delete_service', '/delete_entity')
        self.declare_parameter('reference_frame', 'world')

        self.declare_parameter('trigger_distance', 15.0)          # 距道路尽头 < 15m 时继续铺路
        self.declare_parameter('cleanup_behind_distance', 10.0)   # 机器人后方 > 10m 回收
        self.declare_parameter('tile_length', 10.0)               # 直道长度（米）

        self.declare_parameter('event_probability', 0.60)         # 直道触发事件概率
        self.declare_parameter('turn_event_ratio', 0.30)          # 触发事件中，道路90度转弯事件占比
        self.declare_parameter('max_tiles_per_tick', 2)           # 单次检查最多补几块路
        self.declare_parameter('max_pending_requests', 64)        # 异步请求总上限
        self.declare_parameter('bootstrap_tiles', 5)              # 无 odom 时先铺几块用于可视化

        self.declare_parameter('generation_period_sec', 0.20)
        self.declare_parameter('gc_period_sec', 1.0)
        self.declare_parameter('service_probe_period_sec', 1.0)

        self.declare_parameter('tile_z', 0.0)
        self.declare_parameter('obstacle_z', 0.0)
        self.declare_parameter('wide_road_width', 4.0)            # 主路宽度（fallback 模型生效）
        self.declare_parameter('blind_lane_width', 0.8)           # 盲道宽度（fallback 模型生效）
        self.declare_parameter('road_thickness', 0.12)            # 主路厚度（fallback 模型生效）
        self.declare_parameter('blind_lane_thickness', 0.04)      # 盲道厚度（fallback 模型生效）

        self.declare_parameter(
            'model_root',
            '~/guide_dog_ws/src/scenario_director/models'
        )

        self.odom_topic = str(self.get_parameter('odom_topic').value)
        self.reference_frame = str(self.get_parameter('reference_frame').value)
        self.trigger_distance = float(self.get_parameter('trigger_distance').value)
        self.cleanup_behind_distance = float(
            self.get_parameter('cleanup_behind_distance').value
        )
        self.tile_length = float(self.get_parameter('tile_length').value)
        self.event_probability = float(self.get_parameter('event_probability').value)
        self.turn_event_ratio = float(self.get_parameter('turn_event_ratio').value)
        self.max_tiles_per_tick = int(self.get_parameter('max_tiles_per_tick').value)
        self.max_pending_requests = int(
            self.get_parameter('max_pending_requests').value
        )
        self.bootstrap_tiles = int(self.get_parameter('bootstrap_tiles').value)

        self.generation_period_sec = float(
            self.get_parameter('generation_period_sec').value
        )
        self.gc_period_sec = float(self.get_parameter('gc_period_sec').value)
        self.service_probe_period_sec = float(
            self.get_parameter('service_probe_period_sec').value
        )

        self.tile_z = float(self.get_parameter('tile_z').value)
        self.obstacle_z = float(self.get_parameter('obstacle_z').value)
        self.wide_road_width = float(self.get_parameter('wide_road_width').value)
        self.blind_lane_width = float(self.get_parameter('blind_lane_width').value)
        self.road_thickness = float(self.get_parameter('road_thickness').value)
        self.blind_lane_thickness = float(
            self.get_parameter('blind_lane_thickness').value
        )
        self.model_root = os.path.expanduser(
            str(self.get_parameter('model_root').value)
        )

        # ---------------------------
        # 状态变量
        # ---------------------------
        self.current_tail_pose: List[float] = [0.0, 0.0, 0.0]

        self.robot_x = 0.0
        self.robot_y = 0.0
        self.robot_yaw = 0.0
        self.have_odom = False

        # 要求中的实体表：name/x/y/type，同时扩展 yaw 与 forward 向量，便于调试。
        self.active_entities: List[Dict[str, object]] = []

        self.pending_spawns: Dict[str, Dict[str, object]] = {}
        self.pending_deletes: Dict[str, bool] = {}

        self.model_xml_cache: Dict[str, str] = {}
        self.missing_model_warned: set[str] = set()
        self.entity_seq = 0
        self.services_ready = False
        self._last_service_state = False
        self._bootstrap_done = False
        self.pending_turn_tile: Optional[str] = None

        # ---------------------------
        # 模型与 tile 库定义
        # ---------------------------
        # 这里的 key 是“逻辑类型”，value 是 SDF 文件名（位于 model_root 下）
        self.model_file_map = {
            'straight_path': 'straight_path.sdf',
            'turn_90_left': 'turn_90_left.sdf',
            'turn_90_right': 'turn_90_right.sdf',
            'turn_30_left': 'turn_30_left.sdf',
            'turn_30_right': 'turn_30_right.sdf',
            'bike': 'bike.sdf',
            'pedestrian': 'pedestrian.sdf',
        }

        # 转角（弧度）
        a90 = math.radians(90.0)
        a30 = math.radians(30.0)

        self.tile_delta_local = {
            'straight_path': self._arc_like_delta(self.tile_length, 0.0),
            # 90° 转弯使用精确位移增量，与 SDF 物理模型盲道出口坐标对齐
            'turn_90_left': self._turn_90_delta('left'),
            'turn_90_right': self._turn_90_delta('right'),
            'turn_30_left': self._arc_like_delta(self.tile_length, +a30),
            'turn_30_right': self._arc_like_delta(self.tile_length, -a30),
        }

        # ---------------------------
        # ROS 通信
        # ---------------------------
        spawn_service_name = str(self.get_parameter('spawn_service').value)
        delete_service_name = str(self.get_parameter('delete_service').value)

        self.spawn_client = self.create_client(SpawnEntity, spawn_service_name)
        self.delete_client = self.create_client(DeleteEntity, delete_service_name)

        self.create_subscription(Odometry, self.odom_topic, self._odom_cb, 10)

        self.create_timer(self.service_probe_period_sec, self._service_probe_cb)
        self.create_timer(self.generation_period_sec, self._generation_cb)
        self.create_timer(self.gc_period_sec, self._gc_cb)

        self.get_logger().info(
            'EndlessDirectorNode 已启动，等待 /odom 与 Gazebo 服务就绪...'
        )
        self.get_logger().info(
            f'model_root = {self.model_root}'
        )

    # ----------------------------------------------------------------------
    # 几何与 tile 相关
    # ----------------------------------------------------------------------
    def _arc_like_delta(self, arc_length: float,
                        delta_yaw: float) -> Tuple[float, float, float]:
        """
        将“弧长 + 转角”转成局部坐标位移增量 (dx, dy, dyaw).

        说明：
        - 直道时 delta_yaw=0，直接返回 (arc_length, 0, 0)
        - 转弯时假设道路中心线是一段圆弧，弧长 s=R*|theta|
          => R = s/|theta|
        - 在 tile 局部坐标里，圆弧末端相对起点位移可写成：
            dx = R * sin(|theta|)
            dy = sign(theta) * R * (1 - cos(|theta|))
          这样左转 dy>0，右转 dy<0，且都保持 dx>0（前向推进）
        """
        if abs(delta_yaw) < 1e-9:
            return arc_length, 0.0, 0.0

        theta = abs(delta_yaw)
        radius = arc_length / theta
        dx = radius * math.sin(theta)
        dy = (1.0 if delta_yaw > 0.0 else -1.0) * radius * (1.0 - math.cos(theta))
        return dx, dy, delta_yaw

    def _turn_90_delta(self, direction: str) -> Tuple[float, float, float]:
        """
        L 型 90° 转弯的物理出口位移增量（在 tile 局部坐标系中）。

        依据 _get_builtin_model_xml 中 turn_90_left / turn_90_right 的
        SDF 物理模型构建，盲道出口点坐标如下：
          - 左转 (turn_90_left):  出口在局部系 (x=2.5, y=+2.5), 航向 +π/2
          - 右转 (turn_90_right): 出口在局部系 (x=2.5, y=-2.5), 航向 -π/2

        这三个值 (dx, dy, dyaw) 直接对应 compose_pose 中的局部位移叠加，
        与物理模型中的盲道终端坐标 0 误差，不再使用圆弧近似。

        Args:
            direction: 'left' 或 'right'，指定转弯方向。

        Returns:
            (dx_local, dy_local, dyaw) 三元组，单位米/弧度。
        """
        if direction == 'left':
            # 出口在 (2.5, +2.5)，朝向旋转 +90°
            return (2, 2, math.pi / 2.0)
        if direction == 'right':
            # 出口在 (2.5, -2.5)，朝向旋转 -90°
            return (2, -2, -math.pi / 2.0)

        raise ValueError(
            f"_turn_90_delta 不支持 direction='{direction}'，仅接受 'left' 或 'right'"
        )

    def _pick_next_tile(self) -> str:
        """挑选下一块地形。

        当前策略：
        - 常态生成直道（宽主路 + 盲道）
        - 若触发“道路90度转弯事件”，下一块强制转弯（左/右90）

        这样满足“更宽道路只出现左/右90度转弯事件”的设计要求。
        """
        if self.pending_turn_tile is not None:
            forced = self.pending_turn_tile
            self.pending_turn_tile = None
            return forced
        return 'straight_path'

    # ----------------------------------------------------------------------
    # 模型 XML 获取（可按你的目录结构自行增强）
    # ----------------------------------------------------------------------
    def get_model_xml(self, model_type: str,
                      speed: Optional[float] = None) -> str:
        """
        读取模型 XML（SDF/URDF）字符串.

        你后续可以替换为更复杂的“模型仓库检索逻辑”：
        - 从参数服务器读取每个 model 的绝对路径
        - 从数据库/远程配置拉取
        - 动态拼接 SDF 并注入插件参数

        speed 参数说明：
        - 若 model_type 为 pedestrian，可尝试将 XML 中占位符
          `__PEDESTRIAN_SPEED__` 或 `__ACTOR_SPEED__` 替换为速度值。
        """
        if model_type not in self.model_file_map:
            self.get_logger().error(f'未知 model_type: {model_type}')
            return ''

        # 先用缓存，减少频繁 IO
        if model_type in self.model_xml_cache:
            xml = self.model_xml_cache[model_type]
        else:
            file_name = self.model_file_map[model_type]
            file_path = os.path.join(self.model_root, file_name)

            if not os.path.isfile(file_path):
                if model_type not in self.missing_model_warned:
                    self.missing_model_warned.add(model_type)
                    self.get_logger().warn(
                        f'模型文件不存在: {file_path}，将使用内置 fallback 模型。'
                    )

                fallback_xml = self._get_builtin_model_xml(model_type)
                if not fallback_xml:
                    self.get_logger().error(
                        f'未能生成 fallback 模型 XML: model_type={model_type}'
                    )
                    return ''
                xml = fallback_xml
                self.model_xml_cache[model_type] = xml
            else:
                try:
                    with open(file_path, 'r', encoding='utf-8') as f:
                        xml = f.read()
                    self.model_xml_cache[model_type] = xml
                except OSError as exc:
                    self.get_logger().error(f'读取模型文件失败 {file_path}: {exc}')
                    return ''

        if speed is not None:
            speed_text = f'{speed:.3f}'
            xml = xml.replace('__PEDESTRIAN_SPEED__', speed_text)
            xml = xml.replace('__ACTOR_SPEED__', speed_text)

        return xml

    def _get_builtin_model_xml(self, model_type: str) -> str:
        """当本地模型文件缺失时，返回最小可用 SDF 作为兜底."""
        tile_size = (
            f'{self.tile_length:.3f} '
            f'{self.wide_road_width:.3f} '
            f'{self.road_thickness:.3f}'
        )
        blind_size = (
            f'{self.tile_length:.3f} '
            f'{self.blind_lane_width:.3f} '
            f'{self.blind_lane_thickness:.3f}'
        )

        if model_type in {
                'straight_path',
                'turn_30_left',
                'turn_30_right'}:
            return f"""<?xml version='1.0'?>
<sdf version='1.7'>
  <model name='fallback_tile'>
    <static>true</static>
    <link name='tile_link'>
      <pose>0 0 {self.road_thickness * 0.5:.3f} 0 0 0</pose>
      <collision name='tile_collision'>
        <geometry>
          <box>
            <size>{tile_size}</size>
          </box>
        </geometry>
      </collision>
      <visual name='tile_visual'>
        <geometry>
          <box>
            <size>{tile_size}</size>
          </box>
        </geometry>
        <material>
          <ambient>0.18 0.18 0.18 1</ambient>
          <diffuse>0.28 0.28 0.28 1</diffuse>
        </material>
      </visual>
    </link>
  </model>
</sdf>"""

        if model_type == 'turn_90_left':
            # ------------------------------------------------------------------
            # turn_90_left: L 型 90° 左转弯，纯 <box> 拼接，全局原点设在入口横截面正中心。
            #
            # 坐标系约定（SDF 局部系）：
            #   +X → 入口朝向（行进方向）
            #   +Y → 左侧
            #   -Y → 右侧
            #   原点 (0,0,0) 位于道路入口横截面的正中心。
            #
            # 道路宽度 4.0m → y 向半宽 2.0m，即路面覆盖 y∈[-2.0, 2.0]。
            #
            # ===== 深灰色路面基底 (z=0.025, dz=0.05) =====
            #
            # 1) 直行段 box：
            #    - 目标覆盖 x∈[0, 3.5], y∈[-2.0, 2.0]
            #    - 几何中心 x = (0+3.5)/2 = 1.75, y = 0, z = 0.025
            #    - <size> = 3.5(x) × 4.0(y) × 0.05(z)
            #
            # 2) 左转延伸段 box：
            #    - 目标覆盖 x∈[1.5, 3.5], y∈[1.0, 2.5]
            #    - 几何中心 x = (1.5+3.5)/2 = 2.5, y = (1.0+2.5)/2 = 1.75, z = 0.025
            #    - <size> = 2.0(x) × 1.5(y) × 0.05(z)
            #    注意此处故意不与直行段在 y=1.0 处留缝，确保两段 box 有重叠区域以避免裂缝。
            #
            # ===== 明黄色盲道 (z=0.055, dz=0.01) =====
            #
            # 3) 向前行进盲道 box（入口 → 拐角中心 x=2.5）：
            #    - 目标覆盖 x∈[0, 2.5], y∈[-0.15, 0.15]（宽度 0.3m）
            #    - 几何中心 x = (0+2.5)/2 = 1.25, y = 0, z = 0.055
            #    - <size> = 2.5(x) × 0.3(y) × 0.01(z)
            #
            # 4) 向左行进盲道 box（拐角中心 → 出口 y=2.5）：
            #    - 目标覆盖 x∈[2.35, 2.65]（宽度 0.3m）, y∈[0, 2.5]
            #    - 几何中心 x = 2.5, y = (0+2.5)/2 = 1.25, z = 0.055
            #    - <size> = 0.3(x) × 2.5(y) × 0.01(z)
            #
            # 物理出口点坐标：(2.5, 2.5)，航向 +90°（即朝向 +Y, yaw=π/2）。
            # ------------------------------------------------------------------
            return """<?xml version='1.0'?>
<sdf version='1.7'>
  <model name='turn_90_left'>
   <static>true</static>
    <pose>0 0 0 0 0 0</pose>

    <!-- 深灰色路面基底 -->

    <!-- 直行段: 覆盖 x∈[0,4] y∈[-2,2], 中心 (2, 0, 0.6) -->
    <link name='road_straight'>
      <pose>2 0 0.06 0 0 0</pose>
      <collision name='road_straight_collision'>
        <geometry><box><size>4.0 4.0 0.12</size></box></geometry>
      </collision>
      <visual name='road_straight_visual'>
        <geometry><box><size>4.0 4.0 0.12</size></box></geometry>
        <material>
          <ambient>0.2 0.2 0.2 1</ambient>
          <diffuse>0.3 0.3 0.3 1</diffuse>
        </material>
      </visual>
    </link>

    <!-- 明黄色盲道 -->

    <!-- 向前行进盲道: 入口→拐角中心 x=2.5, 中心 (1.25, 0, 0.055) -->
    <link name='blind_path_straight'>
      <pose>0.8 0 0.14 0 0 0</pose>
      <collision name='blind_path_straight_collision'>
        <geometry><box><size>1.6 0.8 0.04</size></box></geometry>
      </collision>
      <visual name='blind_path_straight_visual'>
        <geometry><box><size>1.6 0.8 0.04</size></box></geometry>
        <material>
          <ambient>0.9 0.8 0.1 1</ambient>
          <diffuse>0.95 0.85 0.15 1</diffuse>
        </material>
      </visual>
    </link>

    <!-- 向左行进盲道: 拐角中心→出口 y=-2.5, 中心 (2.5, -1.25, 0.055) -->
    <link name='blind_path_turn_right'>
      <pose>2.0 0.8 0.14 0 0 0</pose>
      <collision name='blind_path_turn_right_collision'>
        <geometry><box><size>0.8 2.4 0.04</size></box></geometry>
      </collision>
      <visual name='blind_path_turn_right_visual'>
        <geometry><box><size>0.8 2.4 0.04</size></box></geometry>
        <material>
          <ambient>0.9 0.8 0.1 1</ambient>
          <diffuse>0.95 0.85 0.15 1</diffuse>
        </material>
      </visual>
    </link>
  </model>
</sdf>"""

        if model_type == 'turn_90_right':
            # ------------------------------------------------------------------
            # turn_90_right: L 型 90° 右转弯，纯 <box> 拼接，全局原点设在入口横截面正中心。
            #
            # 由左转模型沿 X 轴镜像（Y 坐标取反）得到：
            #   直行段 box 不变（关于 X 轴对称），
            #   右转延伸段 y 坐标取负，
            #   盲道转向段 y 坐标取负。
            #
            # 1) 直行段: 覆盖 x∈[0,3.5] y∈[-1,1], 中心 (1.75, 0, 0.025) ← 不变
            #
            # 2) 右转延伸段: 覆盖 x∈[1.5,3.5] y∈[-2.5,-1],
            #    中心 (2.5, -1.75, 0.025), <size> 2.0×1.5×0.05 ← Y 取反
            #
            # 3) 向前行进盲道: 入口→拐角中心 x=2.5, 中心 (1.25, 0, 0.055) ← 不变
            #
            # 4) 向右行进盲道: 拐角中心→出口 y=-2.5, 中心 (2.5, -1.25, 0.055) ← Y 取反
            #
            # 物理出口点坐标：(2.5, -2.5)，航向 -90°（即朝向 -Y, yaw=-π/2）。
            # ------------------------------------------------------------------
            return """<?xml version='1.0'?>
<sdf version='1.7'>
  <model name='turn_90_right'>
    <static>true</static>
    <pose>0 0 0 0 0 0</pose>

    <!-- 深灰色路面基底 -->

    <!-- 直行段: 覆盖 x∈[0,4] y∈[-2,2], 中心 (2, 0, 0.6) -->
    <link name='road_straight'>
      <pose>2 0 0.06 0 0 0</pose>
      <collision name='road_straight_collision'>
        <geometry><box><size>4.0 4.0 0.12</size></box></geometry>
      </collision>
      <visual name='road_straight_visual'>
        <geometry><box><size>4.0 4.0 0.12</size></box></geometry>
        <material>
          <ambient>0.2 0.2 0.2 1</ambient>
          <diffuse>0.3 0.3 0.3 1</diffuse>
        </material>
      </visual>
    </link>

    <!-- 明黄色盲道 -->

    <!-- 向前行进盲道: 入口→拐角中心 x=2.5, 中心 (1.25, 0, 0.055) -->
    <link name='blind_path_straight'>
      <pose>0.8 0 0.14 0 0 0</pose>
      <collision name='blind_path_straight_collision'>
        <geometry><box><size>1.6 0.8 0.04</size></box></geometry>
      </collision>
      <visual name='blind_path_straight_visual'>
        <geometry><box><size>1.6 0.8 0.04</size></box></geometry>
        <material>
          <ambient>0.9 0.8 0.1 1</ambient>
          <diffuse>0.95 0.85 0.15 1</diffuse>
        </material>
      </visual>
    </link>

    <!-- 向右行进盲道: 拐角中心→出口 y=-2.5, 中心 (2.5, -1.25, 0.055) -->
    <link name='blind_path_turn_right'>
      <pose>2.0 -0.8 0.14 0 0 0</pose>
      <collision name='blind_path_turn_right_collision'>
        <geometry><box><size>0.8 2.4 0.04</size></box></geometry>
      </collision>
      <visual name='blind_path_turn_right_visual'>
        <geometry><box><size>0.8 2.4 0.04</size></box></geometry>
        <material>
          <ambient>0.9 0.8 0.1 1</ambient>
          <diffuse>0.95 0.85 0.15 1</diffuse>
        </material>
      </visual>
    </link>
  </model>
</sdf>"""

        if model_type == 'bike':
            return """<?xml version='1.0'?>
<sdf version='1.7'>
  <model name='fallback_bike'>
    <static>true</static>
    <link name='bike_link'>
      <pose>0 0 0.4 0 0 0</pose>
      <collision name='bike_collision'>
        <geometry><box><size>1.0 0.35 0.8</size></box></geometry>
      </collision>
      <visual name='bike_visual'>
        <geometry><box><size>1.0 0.35 0.8</size></box></geometry>
        <material>
          <ambient>0.1 0.1 0.8 1</ambient>
          <diffuse>0.2 0.2 0.9 1</diffuse>
        </material>
      </visual>
    </link>
  </model>
</sdf>"""

        if model_type == 'pedestrian':
            # 注意：fallback 行人仅用于可视化，默认不带运动插件。
            return """<?xml version='1.0'?>
<sdf version='1.7'>
  <model name='fallback_pedestrian'>
    <static>false</static>
    <link name='ped_link'>
      <pose>0 0 0.9 0 0 0</pose>
      <inertial>
        <mass>55.0</mass>
        <inertia>
          <ixx>7.0</ixx><iyy>7.0</iyy><izz>0.8</izz>
          <ixy>0.0</ixy><ixz>0.0</ixz><iyz>0.0</iyz>
        </inertia>
      </inertial>
      <collision name='ped_collision'>
        <geometry><cylinder><radius>0.25</radius><length>1.8</length></cylinder></geometry>
      </collision>
      <visual name='ped_visual'>
        <geometry><cylinder><radius>0.25</radius><length>1.8</length></cylinder></geometry>
        <material>
          <ambient>0.8 0.3 0.2 1</ambient>
          <diffuse>0.9 0.4 0.3 1</diffuse>
        </material>
      </visual>
    </link>
  </model>
</sdf>"""

        return ''

    # ----------------------------------------------------------------------
    # /odom
    # ----------------------------------------------------------------------
    def _odom_cb(self, msg: Odometry) -> None:
        self.robot_x = float(msg.pose.pose.position.x)
        self.robot_y = float(msg.pose.pose.position.y)

        q = msg.pose.pose.orientation
        self.robot_yaw = quaternion_to_yaw(
            float(q.x), float(q.y), float(q.z), float(q.w)
        )
        self.have_odom = True

    # ----------------------------------------------------------------------
    # 服务状态探测
    # ----------------------------------------------------------------------
    def _service_probe_cb(self) -> None:
        spawn_ready = self.spawn_client.service_is_ready()
        delete_ready = self.delete_client.service_is_ready()
        self.services_ready = bool(spawn_ready and delete_ready)

        if self.services_ready != self._last_service_state:
            self._last_service_state = self.services_ready
            if self.services_ready:
                self.get_logger().info('Gazebo /spawn_entity 与 /delete_entity 已就绪。')
            else:
                self.get_logger().warn('Gazebo 服务暂不可用，节点进入等待状态。')

        if not self.services_ready:
            self.get_logger().warn(
                '等待 Gazebo 服务中: '
                f'spawn_ready={spawn_ready}, delete_ready={delete_ready}'
            )

    # ----------------------------------------------------------------------
    # 铺路主循环
    # ----------------------------------------------------------------------
    def _generation_cb(self) -> None:
        if not self.services_ready:
            return

        if (len(self.pending_spawns) + len(self.pending_deletes)
                >= self.max_pending_requests):
            self.get_logger().warn(
                '异步请求过多，暂缓生成，防止服务请求堆积。'
            )
            return

        if not self._bootstrap_done:
            self._bootstrap_initial_tiles()

        if not self.have_odom:
            return

        spawned_in_this_tick = 0

        while spawned_in_this_tick < self.max_tiles_per_tick:
            tail_x, tail_y, _ = self.current_tail_pose
            dist_to_tail = math.hypot(self.robot_x - tail_x, self.robot_y - tail_y)

            if dist_to_tail >= self.trigger_distance:
                break

            tile_type = self._pick_next_tile()
            start_pose = list(self.current_tail_pose)

            delta = self.tile_delta_local[tile_type]
            next_tail_pose = compose_pose(self.current_tail_pose, delta)

            # 仅当 spawn 请求成功发出时才推进 tail，避免”逻辑路段超前于物理世界”。
            tile_queued = self._spawn_tile(tile_type, start_pose)
            if not tile_queued:
                break
            self.current_tail_pose = next_tail_pose

            # 只有直道才触发随机事件
            if tile_type == 'straight_path':
                self._maybe_spawn_event_on_straight(start_pose)

            spawned_in_this_tick += 1

    def _bootstrap_initial_tiles(self) -> None:
        """在未收到 odom 前先铺设若干直道，避免 Gazebo 画面空白."""
        self._bootstrap_done = True
        if self.bootstrap_tiles <= 0:
            return

        spawned = 0
        for _ in range(self.bootstrap_tiles):
            start_pose = list(self.current_tail_pose)
            delta = self.tile_delta_local['straight_path']
            next_tail_pose = compose_pose(self.current_tail_pose, delta)
            if not self._spawn_tile('straight_path', start_pose):
                break
            self.current_tail_pose = next_tail_pose
            self._maybe_spawn_event_on_straight(start_pose)
            spawned += 1

        self.get_logger().info(
            f'初始可视化铺路完成: requested={self.bootstrap_tiles}, spawned={spawned}'
        )

    def _spawn_tile(self, tile_type: str, tile_pose: List[float]) -> bool:
        # 1) 先生成宽主路 tile
        name = self._new_entity_name(tile_type)
        x, y, yaw = tile_pose
        main_tile_ok = self._request_spawn(
            model_type=tile_type,
            entity_name=name,
            x=x,
            y=y,
            z=self.tile_z,
            yaw=yaw,
            entity_kind='tile',
        )
        if not main_tile_ok:
            return False

        # 2) 在主路中心叠加更窄的黄色盲道
        blind_name = self._new_entity_name('blind_path')
        self._request_spawn(
            model_type='blind_path',
            entity_name=blind_name,
            x=x,
            y=y,
            # 盲道略微抬高，避免与主路 Z-fighting
            z=self.tile_z + self.road_thickness * 0.5 + self.blind_lane_thickness * 0.5,
            yaw=yaw,
            entity_kind='tile',
        )
        return True

    def _maybe_spawn_event_on_straight(self, tile_pose: List[float]) -> None:
        if random.random() > self.event_probability:
            return

        # 事件库升级：
        # - TURN_90: 宽主路的转弯事件（左/右90度）
        # - A/B/C: 原有障碍事件，转为“盲道随机事件”
        if random.random() < self.turn_event_ratio:
            self._event_turn_90()
            return

        event = random.choice(['A', 'B', 'C'])

        if event == 'A':
            self._event_illegal_bike(tile_pose)
        elif event == 'B':
            self._event_oncoming_pedestrian(tile_pose)
        else:
            self._event_crossing_pedestrians(tile_pose)

    def _event_turn_90(self) -> None:
        """道路事件：下一块路强制左/右90度转弯。"""
        self.pending_turn_tile = random.choice(['turn_90_left', 'turn_90_right'])

    # ----------------------------------------------------------------------
    # 事件注入
    # ----------------------------------------------------------------------
    def _event_illegal_bike(self, tile_pose: List[float]) -> None:
        """盲道事件 A：违停占道（在盲道中心附近生成 bike）."""
        tx, ty, tyaw = tile_pose

        local_x = 5.0 + random.uniform(-1.0, 1.0)
        local_y = random.uniform(-self.blind_lane_width * 0.25,
                                 self.blind_lane_width * 0.25)
        wx, wy = local_to_world(tx, ty, tyaw, local_x, local_y)

        name = self._new_entity_name('bike')
        self._request_spawn(
            model_type='bike',
            entity_name=name,
            x=wx,
            y=wy,
            z=self.obstacle_z,
            yaw=tyaw,
            entity_kind='obstacle',
        )

    def _event_oncoming_pedestrian(self, tile_pose: List[float]) -> None:
        """盲道事件 B：对向行人（盲道末端，朝向与道路反向）."""
        tx, ty, tyaw = tile_pose

        local_x = 8.8 + random.uniform(-0.5, 0.5)
        local_y = random.uniform(-self.blind_lane_width * 0.3,
                                 self.blind_lane_width * 0.3)
        wx, wy = local_to_world(tx, ty, tyaw, local_x, local_y)

        name = self._new_entity_name('pedestrian')
        self._request_spawn(
            model_type='pedestrian',
            entity_name=name,
            x=wx,
            y=wy,
            z=self.obstacle_z,
            yaw=normalize_angle(tyaw + math.pi),
            entity_kind='obstacle',
            speed=1.0,
        )

    def _event_crossing_pedestrians(self, tile_pose: List[float]) -> None:
        """盲道事件 C：横穿行人（从盲道两侧穿越，朝向垂直道路）."""
        tx, ty, tyaw = tile_pose

        side_offset = self.blind_lane_width * 0.5 + 0.45

        # 左侧 -> 朝右横穿
        wx1, wy1 = local_to_world(tx, ty, tyaw, 5.0, +side_offset)
        name1 = self._new_entity_name('pedestrian')
        self._request_spawn(
            model_type='pedestrian',
            entity_name=name1,
            x=wx1,
            y=wy1,
            z=self.obstacle_z,
            yaw=normalize_angle(tyaw - math.pi * 0.5),
            entity_kind='obstacle',
            speed=0.8,
        )

        # 右侧 -> 朝左横穿
        wx2, wy2 = local_to_world(tx, ty, tyaw, 5.0, -side_offset)
        name2 = self._new_entity_name('pedestrian')
        self._request_spawn(
            model_type='pedestrian',
            entity_name=name2,
            x=wx2,
            y=wy2,
            z=self.obstacle_z,
            yaw=normalize_angle(tyaw + math.pi * 0.5),
            entity_kind='obstacle',
            speed=0.8,
        )

    # ----------------------------------------------------------------------
    # 垃圾回收
    # ----------------------------------------------------------------------
    def _gc_cb(self) -> None:
        if not self.have_odom:
            return
        if not self.services_ready:
            return

        # 机器人朝向单位向量（世界系）
        fx = math.cos(self.robot_yaw)
        fy = math.sin(self.robot_yaw)

        to_delete: List[str] = []

        for entity in self.active_entities:
            # entity 相对机器人位置向量
            rx = float(entity['x']) - self.robot_x
            ry = float(entity['y']) - self.robot_y

            # 投影到机器人前向轴：
            # proj = [rx, ry] · [fx, fy]
            # proj < 0 表示在后方；proj < -10 表示后方超过 10m
            proj = rx * fx + ry * fy

            if proj < -self.cleanup_behind_distance:
                name = str(entity['name'])
                if name not in self.pending_deletes:
                    to_delete.append(name)

        for name in to_delete:
            self._request_delete(name)

    # ----------------------------------------------------------------------
    # Gazebo 异步服务调用（重点：防死锁）
    # ----------------------------------------------------------------------
    def _request_spawn(self, model_type: str, entity_name: str,
                       x: float, y: float, z: float, yaw: float,
                       entity_kind: str,
                       speed: Optional[float] = None) -> bool:
        """
        异步请求 spawn_entity.

        防死锁策略：
        - 仅使用 call_async，不在任何回调里调用阻塞式 call()
        - 不使用 spin_until_future_complete
        - 完成逻辑放在 done_callback 中，短小、无阻塞
        """
        if len(self.pending_spawns) >= self.max_pending_requests:
            self.get_logger().warn('pending_spawns 已达上限，丢弃本次 spawn 请求。')
            return False

        xml = self.get_model_xml(model_type, speed=speed)
        if not xml:
            return False

        req = SpawnEntity.Request()
        req.name = entity_name
        req.xml = xml
        req.robot_namespace = ''
        req.reference_frame = self.reference_frame

        req.initial_pose.position.x = float(x)
        req.initial_pose.position.y = float(y)
        req.initial_pose.position.z = float(z)

        qx, qy, qz, qw = yaw_to_quaternion(yaw)
        req.initial_pose.orientation.x = qx
        req.initial_pose.orientation.y = qy
        req.initial_pose.orientation.z = qz
        req.initial_pose.orientation.w = qw

        self.pending_spawns[entity_name] = {
            'name': entity_name,
            'x': float(x),
            'y': float(y),
            'yaw': float(yaw),
            'type': entity_kind,
            'model_type': model_type,
        }

        future = self.spawn_client.call_async(req)
        future.add_done_callback(
            lambda f, n=entity_name: self._on_spawn_done(n, f)
        )
        return True

    def _on_spawn_done(self, entity_name, future) -> None:
        meta = self.pending_spawns.pop(entity_name, None)
        if meta is None:
            return

        try:
            resp = future.result()
        except Exception as exc:  # noqa: BLE001
            self.get_logger().error(f'spawn 异常 [{entity_name}]: {exc}')
            return

        if resp is None:
            self.get_logger().error(f'spawn 返回空响应 [{entity_name}]')
            return

        if bool(resp.success):
            self.active_entities.append(meta)
        else:
            self.get_logger().warn(
                f'spawn 失败 [{entity_name}]: {resp.status_message}'
            )

    def _request_delete(self, entity_name: str) -> None:
        if len(self.pending_deletes) >= self.max_pending_requests:
            self.get_logger().warn('pending_deletes 已达上限，暂缓 delete 请求。')
            return

        req = DeleteEntity.Request()
        req.name = entity_name

        self.pending_deletes[entity_name] = True

        future = self.delete_client.call_async(req)
        future.add_done_callback(
            lambda f, n=entity_name: self._on_delete_done(n, f)
        )

    def _on_delete_done(self, entity_name, future) -> None:
        self.pending_deletes.pop(entity_name, None)

        try:
            resp = future.result()
        except Exception as exc:  # noqa: BLE001
            self.get_logger().error(f'delete 异常 [{entity_name}]: {exc}')
            return

        if resp is None:
            self.get_logger().error(f'delete 返回空响应 [{entity_name}]')
            return

        if bool(resp.success):
            self.active_entities = [
                e for e in self.active_entities if str(e['name']) != entity_name
            ]
        else:
            # 若是“实体不存在”一类错误，也可认为已清理完成，避免反复请求。
            msg = str(resp.status_message)
            if 'not found' in msg.lower() or 'does not exist' in msg.lower():
                self.active_entities = [
                    e for e in self.active_entities if str(e['name']) != entity_name
                ]
            else:
                self.get_logger().warn(
                    f'delete 失败 [{entity_name}]: {resp.status_message}'
                )

    # ----------------------------------------------------------------------
    # 工具
    # ----------------------------------------------------------------------
    def _new_entity_name(self, model_type: str) -> str:
        self.entity_seq += 1
        return f'{model_type}_{self.entity_seq:06d}'


def main(args=None) -> None:
    rclpy.init(args=args)
    node = EndlessDirectorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        # SIGINT 触发时，rclpy 可能已自动开始 shutdown，此处不再写 rosout 日志，
        # 避免在 context 无效时触发二次报错。
        pass
    finally:
        node.destroy_node()
        # 避免重复 shutdown（Humble 下 Ctrl+C 常见会先自动触发一次）。
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
