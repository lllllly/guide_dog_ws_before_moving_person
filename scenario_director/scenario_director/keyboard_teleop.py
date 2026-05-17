#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""ROS 2 Humble 键盘遥控节点（rclpy）。"""

from __future__ import annotations

import select
import sys
import termios
import time
import tty
from typing import Dict, Tuple

import rclpy
from geometry_msgs.msg import Twist
from rclpy.node import Node


class KeyboardTeleopNode(Node):
    """差速底盘键盘遥控节点。"""

    def __init__(self) -> None:
        super().__init__('keyboard_teleop')

        self.declare_parameter('cmd_vel_topic', '/cmd_vel_raw')
        self.declare_parameter('linear_speed', 0.5)
        self.declare_parameter('angular_speed', 1.0)
        self.declare_parameter('poll_timeout_sec', 0.05)

        self.cmd_vel_topic = str(self.get_parameter('cmd_vel_topic').value)
        self.linear_speed = float(self.get_parameter('linear_speed').value)
        self.angular_speed = float(self.get_parameter('angular_speed').value)
        self.poll_timeout_sec = float(self.get_parameter('poll_timeout_sec').value)

        self.cmd_pub = self.create_publisher(Twist, self.cmd_vel_topic, 10)

        # 按键到速度符号的映射：
        # (linear_sign, angular_sign)
        # 例如 w -> (1, 0) 表示 +linear.x, 0*angular.z
        self.key_bindings: Dict[str, Tuple[int, int]] = {
            'w': (1, 0),
            's': (-1, 0),
            'a': (0, 1),
            'd': (0, -1),
            ' ': (0, 0),
            '\x03': (0, 0),  # Ctrl+C，作为退出指令
        }

        self.current_linear = 0.0
        self.current_angular = 0.0

        self._stdin_fd = sys.stdin.fileno()
        self._term_settings = None

        self._print_help()

    def _print_help(self) -> None:
        """启动时打印操作说明。"""
        self.get_logger().info(
            '\n'
            '========================================\n'
            '   Keyboard Teleop For Differential Bot\n'
            '========================================\n'
            '按键说明:\n'
            '          [ w ]\n'
            '    [ a ] [   ] [ d ]\n'
            '          [ s ]\n'
            '  空格 : 紧急刹车\n'
            '  Ctrl+C : 退出\n'
            f'发布话题: {self.cmd_vel_topic}\n'
            f'线速度: {self.linear_speed:.2f} m/s, 角速度: {self.angular_speed:.2f} rad/s\n'
            '----------------------------------------'
        )

    def _build_twist(self, linear_x: float, angular_z: float) -> Twist:
        """构造 Twist 消息。"""
        msg = Twist()
        msg.linear.x = float(linear_x)
        msg.angular.z = float(angular_z)
        return msg

    def _publish_velocity(self, linear_x: float, angular_z: float) -> None:
        """发布速度并刷新终端仪表盘。"""
        self.current_linear = float(linear_x)
        self.current_angular = float(angular_z)

        self.cmd_pub.publish(self._build_twist(self.current_linear, self.current_angular))

        # 使用 \r 在同一行刷新，形成实时仪表盘效果。
        print(
            (
                '\r当前指令 -> '
                f'linear.x: {self.current_linear:+.2f} m/s | '
                f'angular.z: {self.current_angular:+.2f} rad/s'
            ),
            end='',
            flush=True,
        )

    def _publish_stop(self) -> None:
        """发布零速，防止飞车。"""
        self._publish_velocity(0.0, 0.0)

    def _set_terminal_raw(self) -> None:
        """保存并设置终端为 raw 模式，实现单字符实时捕获。"""
        self._term_settings = termios.tcgetattr(self._stdin_fd)

        # tty.setraw 会关闭行缓冲/回显，按键无需回车即可被读取。
        tty.setraw(self._stdin_fd)

    def _restore_terminal(self) -> None:
        """恢复终端设置，避免退出后终端异常。"""
        if self._term_settings is not None:
            termios.tcsetattr(self._stdin_fd, termios.TCSADRAIN, self._term_settings)
            self._term_settings = None

    def _get_key_nonblocking(self) -> str:
        """非阻塞读取一个按键；无按键时返回空字符串。"""
        readable, _, _ = select.select([sys.stdin], [], [], self.poll_timeout_sec)
        if readable:
            return sys.stdin.read(1)
        return ''

    def run(self) -> None:
        """主循环：捕获按键、映射速度、发布 Twist。"""
        if not sys.stdin.isatty():
            self.get_logger().error('当前 stdin 不是 TTY，无法进行 raw 键盘遥控。')
            return

        try:
            self._set_terminal_raw()

            while rclpy.ok():
                key = self._get_key_nonblocking()
                if not key:
                    continue

                if key == '\x03':
                    # Ctrl+C：主动跳出循环，进入 finally 安全停车。
                    break

                cmd = self.key_bindings.get(key)
                if cmd is None:
                    # 无效按键：忽略，保持上一帧速度，避免误触引发急停。
                    continue

                linear_sign, angular_sign = cmd
                target_linear = linear_sign * self.linear_speed
                target_angular = angular_sign * self.angular_speed
                self._publish_velocity(target_linear, target_angular)

        except KeyboardInterrupt:
            # 与 '\x03' 路径等价，最终都会进入 finally。
            pass
        finally:
            # 绝对安全退出机制：
            # 1) 先停车，防止节点退出后机器人保持旧速度继续运动。
            # 2) 再恢复终端，防止 shell 处于 raw 模式。
            try:
                self._publish_stop()
                # 给中间件一点发送时间，尽量提高“停车指令”送达概率。
                time.sleep(0.05)
            except Exception as exc:  # noqa: BLE001
                self.get_logger().warn(f'发布停车指令时出现异常: {exc}')
            finally:
                self._restore_terminal()
                # 换行，避免光标停留在仪表盘行末。
                print()


def main(args=None) -> None:
    rclpy.init(args=args)
    node = KeyboardTeleopNode()
    try:
        node.run()
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
