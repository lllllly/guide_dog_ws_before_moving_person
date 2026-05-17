#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Velocity rate-limiter: subscribes raw cmd_vel, publishes smoothed cmd_vel."""

from __future__ import annotations

import math

import rclpy
from geometry_msgs.msg import Twist
from rclpy.node import Node


def _sign(x: float) -> float:
    if x > 0.0:
        return 1.0
    if x < 0.0:
        return -1.0
    return 0.0


class VelocitySmootherNode(Node):
    """Rate-limit linear.x and angular.z between raw input and output."""

    def __init__(self) -> None:
        super().__init__('velocity_smoother')

        self.declare_parameter('max_linear_accel', 1.0)
        self.declare_parameter('max_linear_decel', 2.0)
        self.declare_parameter('max_angular_accel', 2.0)
        self.declare_parameter('max_angular_decel', 4.0)
        self.declare_parameter('max_linear_speed', 0.5)
        self.declare_parameter('max_angular_speed', 1.0)
        self.declare_parameter('update_rate', 50.0)

        self.max_linear_accel = float(self.get_parameter('max_linear_accel').value)
        self.max_linear_decel = float(self.get_parameter('max_linear_decel').value)
        self.max_angular_accel = float(self.get_parameter('max_angular_accel').value)
        self.max_angular_decel = float(self.get_parameter('max_angular_decel').value)
        self.max_linear_speed = float(self.get_parameter('max_linear_speed').value)
        self.max_angular_speed = float(self.get_parameter('max_angular_speed').value)

        self._current_linear = 0.0
        self._current_angular = 0.0

        self._target_linear = 0.0
        self._target_angular = 0.0

        self.sub = self.create_subscription(
            Twist, '/cmd_vel_raw', self._cmd_vel_cb, 10
        )
        self.pub = self.create_publisher(Twist, '/cmd_vel', 10)

        update_rate = float(self.get_parameter('update_rate').value)
        self.create_timer(1.0 / update_rate, self._tick_cb)

        self.get_logger().info(
            f'VelocitySmoother 已启动'
            f'  max_linear_accel={self.max_linear_accel} m/s²'
            f'  max_linear_decel={self.max_linear_decel} m/s²'
            f'  max_angular_accel={self.max_angular_accel} rad/s²'
            f'  max_angular_decel={self.max_angular_decel} rad/s²'
        )

    def _cmd_vel_cb(self, msg: Twist) -> None:
        self._target_linear = max(
            -self.max_linear_speed,
            min(self.max_linear_speed, float(msg.linear.x)),
        )
        self._target_angular = max(
            -self.max_angular_speed,
            min(self.max_angular_speed, float(msg.angular.z)),
        )

    def _tick_cb(self) -> None:
        dt = 1.0 / float(self.get_parameter('update_rate').value)

        # ---------- linear ----------
        lin_err = self._target_linear - self._current_linear
        if abs(lin_err) < 1e-6:
            self._current_linear = self._target_linear
        else:
            # decel if moving away from zero / target is smaller magnitude
            need_decel = (
                abs(self._target_linear) < abs(self._current_linear)
                or _sign(lin_err) != _sign(self._current_linear)
                and abs(self._current_linear) > 1e-6
            )
            max_step = (
                self.max_linear_decel if need_decel else self.max_linear_accel
            )
            step = min(abs(lin_err), max_step * dt)
            self._current_linear += _sign(lin_err) * step

        # ---------- angular ----------
        ang_err = self._target_angular - self._current_angular
        if abs(ang_err) < 1e-6:
            self._current_angular = self._target_angular
        else:
            need_decel = (
                abs(self._target_angular) < abs(self._current_angular)
                or _sign(ang_err) != _sign(self._current_angular)
                and abs(self._current_angular) > 1e-6
            )
            max_step = (
                self.max_angular_decel if need_decel else self.max_angular_accel
            )
            step = min(abs(ang_err), max_step * dt)
            self._current_angular += _sign(ang_err) * step

        msg = Twist()
        msg.linear.x = self._current_linear
        msg.angular.z = self._current_angular
        self.pub.publish(msg)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = VelocitySmootherNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
