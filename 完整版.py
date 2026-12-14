#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
船舶运动仿真器 —— Nomoto / MMG 模型 + 地图模式 + 随机/手动干扰船 + 自动避障
===========================================================================
依赖:  pip install PyQt5
运行:  python ship_sim.py
"""
import sys
import os
import math
import time
import random
import traceback


def _keep_console_then_exit(message="", code=1):
    if message:
        sys.stderr.write(message.rstrip() + "\n")
        try:
            log_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                    "ship_sim_error.log")
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(time.strftime("%Y-%m-%d %H:%M:%S\n"))
                f.write(message.rstrip() + "\n\n")
        except Exception:
            pass
    try:
        if sys.stdin is not None and sys.stdin.isatty():
            input("\n程序遇到问题已停止，按回车键关闭窗口…")
    except Exception:
        pass
    sys.exit(code)


try:
    from PyQt5.QtCore import Qt, QTimer, QPointF, QRectF, pyqtSignal, QMimeData
    from PyQt5.QtGui import (
        QColor, QPainter, QPen, QBrush, QLinearGradient, QRadialGradient,
        QPolygonF, QPainterPath, QFont, QDrag, QPixmap
    )
    from PyQt5.QtWidgets import (
        QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QLabel,
        QSlider, QPushButton, QButtonGroup, QSizePolicy, QFileDialog, QCheckBox,
        QMessageBox, QDialog, QSpinBox, QStyle, QStyleOptionSlider
    )
except ImportError as _imp_err:
    _keep_console_then_exit(
        "\n==================================================\n"
        "无法导入 PyQt5，程序会因此立即关闭。\n"
        "请在命令行执行下面任一命令安装后再运行：\n"
        "    pip install PyQt5\n"
        "    python -m pip install PyQt5\n"
        "    pip3 install PyQt5\n"
        "==================================================\n\n原始错误：\n"
        + repr(_imp_err)
    )

# ───────────────────────── 常量 ─────────────────────────
DT = 0.1                 # 物理固定步长 (s)
KNOT = 1.94384           # m/s -> kn
MAX_SUBSTEPS_PER_TICK = 24
MAX_TRAIL_POINTS = 15000
FIRST_PERSON_Y_RATIO = 0.72
_BETA_MAX_TAN = math.tan(0.35)   # MMG 漂角上限 ±0.35 rad 的正切，省掉 atan/tan 往返
_OBSTACLE_LEN_M = 32.0           # 干扰船真实舰长（米），与 collision_radius 同一口径

C_INK, C_INK_SOFT, C_INK_FNT = "#2A2438", "#5E5674", "#8D85A3"
C_ACCENT, C_ACCENT2 = "#8B6FD4", "#B79CF0"
C_HOVER_LINE = QColor(183, 156, 240, 215)
C_HOVER_FILL = QColor(139, 111, 212, 16)
C_END = QColor(255, 140, 0)
C_END_FILL = QColor(255, 240, 220)
C_OBSTACLE_FILL = QColor(126, 217, 166, 235)
C_OBSTACLE_BORDER = QColor(42, 145, 92, 245)


def _shortest_angle_diff_deg(target_deg: float, current_deg: float) -> float:
    """计算从 current_deg 到 target_deg 的最短有向角度差 (-180, 180]。"""
    return (target_deg - current_deg + 180.0) % 360.0 - 180.0


def make_hex_ship_polygon(origin_x: float, origin_y: float, psi_deg: float,
                          length: float = 26.0, half_width: float = 7.0) -> QPolygonF:
    """生成以 (origin_x, origin_y) 为中心、朝向 psi_deg（正北顺时针）的长形六边形船体"""
    psi_rad = math.radians(psi_deg)
    sp, cp = math.sin(psi_rad), math.cos(psi_rad)

    def to_screen(lx: float, ly: float) -> QPointF:
        sx = origin_x + lx * sp + ly * cp
        sy = origin_y - lx * cp + ly * sp
        return QPointF(sx, sy)

    hl = length * 0.5
    bow_shoulder = hl * 0.48
    stern_shoulder = -hl * 0.55
    hw = half_width

    pts = [
        to_screen(hl, 0.0),
        to_screen(bow_shoulder, hw),
        to_screen(stern_shoulder, hw),
        to_screen(-hl, hw * 0.45),
        to_screen(-hl, -hw * 0.45),
        to_screen(stern_shoulder, -hw),
        to_screen(bow_shoulder, -hw),
    ]
    return QPolygonF(pts)


class ObstacleShip:
    """其他船只：
    - 随机船 (manual_placed=False)：自动随机游走，到期消失
    - 拖放船 (manual_placed=True)：放下即静止(u_kn=0)；右键拖动设置方向后，转向该方向并沿直线移动
    """
    def __init__(self, x: float, y: float, psi: float, u_kn: float,
                 lifetime: float, manual_placed: bool = False):
        self.x = float(x)
        self.y = float(y)
        self.psi = float(psi) % 360.0
        self.u_kn = float(u_kn)
        self.manual_cruise_kn = 5.5
        self.lifetime = float(lifetime)
        self.manual_placed = manual_placed
        self.r = 0.0
        self.delta = 0.0
        self.K = 0.09
        self.T = 6.0
        self.manual_dir_target = None
        self.length_m = _OBSTACLE_LEN_M
        self._random_change_timer = random.uniform(2.0, 8.0)
        self._random_target_psi = self.psi
        self.collision_radius = 16.0

    def step(self, dt: float):
        if not self.manual_placed:
            self.lifetime -= dt
        self._random_change_timer -= dt

        if self.manual_placed:
            if self.manual_dir_target is None:
                self.u_kn = 0.0
                self.r = 0.0
                self.delta = 0.0
                return
            self.u_kn += (self.manual_cruise_kn - self.u_kn) * min(1.0, 1.5 * dt)
            err = _shortest_angle_diff_deg(self.manual_dir_target, self.psi)
            self.delta = 0.0 if abs(err) < 0.8 else max(-30.0, min(30.0, err * 0.8))
        else:
            if self._random_change_timer <= 0:
                self._random_change_timer = random.uniform(6.0, 18.0)
                self._random_target_psi = random.uniform(0.0, 360.0)
            err = _shortest_angle_diff_deg(self._random_target_psi, self.psi)
            self.delta = max(-25.0, min(25.0, err * 0.5))

        d_rad = math.radians(max(-35.0, min(35.0, self.delta)))
        r_dot = (self.K * d_rad - self.r) / max(self.T, 0.5)
        self.r += r_dot * dt
        self.psi = (self.psi + math.degrees(self.r * dt)) % 360.0

        u_ms = self.u_kn / KNOT
        pr = math.radians(self.psi)
        self.x += u_ms * math.sin(pr) * dt
        self.y += u_ms * math.cos(pr) * dt

    def set_manual_heading_from_point(self, tx: float, ty: float):
        dx = tx - self.x
        dy = ty - self.y
        if math.hypot(dx, dy) > 1e-3:
            self.manual_dir_target = math.degrees(math.atan2(dx, dy)) % 360.0
            self.psi = self.manual_dir_target


# ═════════════════════ 1. 船舶运动模型 ═════════════════════
class ShipModel:
    """三自由度（纵荡 / 横荡 / 艏摇）船舶运动模型"""
    def __init__(self):
        self.K = 0.08
        self.T = 12.0
        self.Tu = 15.0
        self.u_max = 20.0
        self.L = 50.0
        self.k_beta = 0.20
        self.model_type = "Nomoto"

        self.current_on = False
        self.current_speed = 0.0
        self.current_dir = 0.0
        self.wind_on = False
        self.wind_speed = 0.0
        self.wind_dir = 0.0
        self._trail_gap = 1.0

        # 风漂：风压加速度积分 + 一阶阻尼，稳态漂移 ≈ k_wind*|rel|*rel*wind_T
        self.k_wind = 0.0008
        self.wind_T = 30.0
        self._wind_vx = 0.0
        self._wind_vy = 0.0

        self.random_ships_enabled = False
        self.random_ship_target_total = 5
        self.obstacle_ships = []
        self.collision_radius = 18.0

        self.reset()

    def reset(self):
        self.x = 0.0
        self.y = 0.0
        self.psi = 0.0
        self.u = 0.0
        self.v = 0.0
        self.r = 0.0
        self.delta = 0.0
        self.throttle = 0.0
        self.t = 0.0
        self.trail = [(0.0, 0.0)]
        self._trail_gap = 1.0
        self.bbox = [0.0, 0.0, 0.0, 0.0]
        self._wind_vx = 0.0
        self._wind_vy = 0.0
        # 手动拖放的船（lifetime=999999）应常驻，不随“回到原点”消失
        self.obstacle_ships = [s for s in self.obstacle_ships if s.manual_placed]

    def set_pose(self, x, y, psi):
        self.x = float(x)
        self.y = float(y)
        self.psi = float(psi) % 360.0
        self.trail = [(self.x, self.y)]
        self.bbox = [self.x, self.x, self.y, self.y]
        self.t = 0.0
        self.u = 0.0
        self.v = 0.0
        self.r = 0.0
        self._trail_gap = 1.0      # 否则轨迹抽稀过一次后永久变稀
        self._wind_vx = 0.0
        self._wind_vy = 0.0

    def _create_single_random_ship(self, map_bbox=None, center_hint=None) -> ObstacleShip:
        # 采样时要求与本船、其他船保持最小间距，避免贴脸生成导致误报“碰撞预警”
        min_sep = 2.0 * (self.collision_radius + 16.0)
        sx, sy = self.x, self.y
        for _ in range(12):
            if map_bbox is not None:
                minx, maxx, miny, maxy = map_bbox
                sx = random.uniform(minx * 0.85, maxx * 0.85)
                sy = random.uniform(miny * 0.85, maxy * 0.85)
            else:
                hx, hy = center_hint if center_hint is not None else (self.x, self.y)
                span = 450.0
                sx = hx + random.uniform(-span, span)
                sy = hy + random.uniform(-span, span)
            if math.hypot(sx - self.x, sy - self.y) < min_sep:
                continue
            if any(math.hypot(sx - o.x, sy - o.y) < min_sep
                   for o in self.obstacle_ships):
                continue
            break
        psi0 = random.uniform(0.0, 360.0)
        speed = random.uniform(3.5, 11.0)
        life = random.uniform(12.0, 45.0)
        return ObstacleShip(sx, sy, psi0, speed, life, manual_placed=False)

    def sync_random_ships_population(self, map_bbox=None, center_hint=None):
        if not self.random_ships_enabled:
            self.obstacle_ships = [s for s in self.obstacle_ships if s.manual_placed]
            return

        target_total = max(0, int(self.random_ship_target_total))
        auto_ships = [s for s in self.obstacle_ships if not s.manual_placed]
        manual_ships = [s for s in self.obstacle_ships if s.manual_placed]

        if len(auto_ships) > target_total:
            auto_ships = auto_ships[:target_total]
        while len(auto_ships) < target_total:
            auto_ships.append(self._create_single_random_ship(map_bbox, center_hint))

        self.obstacle_ships = manual_ships + auto_ships

    def check_collisions(self):
        collided = []
        for obs in self.obstacle_ships:
            dist = math.hypot(self.x - obs.x, self.y - obs.y)
            if dist <= (self.collision_radius + obs.collision_radius):
                collided.append(obs)
        return collided

    def step(self, dt, map_bbox=None, center_hint=None):
        d_rad = math.radians(max(-35.0, min(35.0, self.delta)))
        r_dot = (self.K * d_rad - self.r) / max(self.T, 0.5)
        self.r += r_dot * dt
        self.psi = (self.psi + math.degrees(self.r * dt)) % 360.0

        u_target = (self.throttle * self.u_max) / KNOT
        self.u += (u_target - self.u) / max(self.Tu, 0.5) * dt
        self.u = max(self.u, 0.0)

        if self.model_type == "MMG":
            v_raw = -self.k_beta * self.L * self.r
            lim = self.u * _BETA_MAX_TAN          # 等价于原来的 beta 限幅
            self.v = max(-lim, min(lim, v_raw))
        else:
            self.v = 0.0

        pr = math.radians(self.psi)
        sp, cp = math.sin(pr), math.cos(pr)
        vx = self.u * sp + self.v * cp
        vy = self.u * cp - self.v * sp
        if self.current_on and self.current_speed > 0:
            c_rad = math.radians(self.current_dir)
            c_speed_ms = self.current_speed / KNOT
            vx += c_speed_ms * math.sin(c_rad)
            vy += c_speed_ms * math.cos(c_rad)

        # 先计入当前风漂速度，得到含风漂的对地速度后再算相对风速
        vx_ground = vx + self._wind_vx
        vy_ground = vy + self._wind_vy

        if self.wind_on and self.wind_speed > 0:
            # wind_dir 为“风吹向的角度”（去向），与水流方向一致
            w_rad = math.radians(self.wind_dir)
            w_ms = self.wind_speed / KNOT
            rel_wx = w_ms * math.sin(w_rad) - vx_ground
            rel_wy = w_ms * math.cos(w_rad) - vy_ground
            rel_spd = math.hypot(rel_wx, rel_wy)
            damp = dt / max(self.wind_T, 1.0)
            # 方向沿相对风速矢量，大小与 |V_rel|^2 成正比，避免逐轴平方偏折
            self._wind_vx += (self.k_wind * rel_spd * rel_wx * dt
                              - self._wind_vx * damp)
            self._wind_vy += (self.k_wind * rel_spd * rel_wy * dt
                              - self._wind_vy * damp)
        else:
            damp = dt / max(self.wind_T, 1.0)
            self._wind_vx *= max(0.0, 1.0 - damp)
            self._wind_vy *= max(0.0, 1.0 - damp)

        vx = vx_ground
        vy = vy_ground
        self.x += vx * dt
        self.y += vy * dt
        self.t += dt


        lx, ly = self.trail[-1]
        if (self.x - lx) ** 2 + (self.y - ly) ** 2 >= self._trail_gap ** 2:
            self.trail.append((self.x, self.y))
            if len(self.trail) > MAX_TRAIL_POINTS:
                self.trail = self.trail[::2]
                self._trail_gap *= 2.0
        self.bbox[0] = min(self.bbox[0], self.x)
        self.bbox[1] = max(self.bbox[1], self.x)
        self.bbox[2] = min(self.bbox[2], self.y)
        self.bbox[3] = max(self.bbox[3], self.y)

        keep = []
        for obs in self.obstacle_ships:
            obs.step(dt)
            if obs.manual_placed or obs.lifetime > 0:
                keep.append(obs)
        self.obstacle_ships = keep

        if self.random_ships_enabled:
            self.sync_random_ships_population(map_bbox=map_bbox, center_hint=center_hint)

        return self.check_collisions()


# ═════════════════════ 2. 地图数据结构 ═════════════════════
class MapData:
    """地图数据：以原点为中心，宽高单位为米"""
    def __init__(self, width, height):
        self.width = float(width)
        self.height = float(height)
        self.start_pos = (0.0, 0.0)
        self.start_heading = 0.0
        self.waypoints = []
        self.route = []
        self.end_waypoint = None

    def bbox(self):
        return (-self.width / 2.0, self.width / 2.0,
                -self.height / 2.0, self.height / 2.0)


# ═════════════════════ 2.5 自动航行控制器（含避障） ═════════════════════
class Autopilot:
    ARRIVE_RADIUS = 30.0

    def __init__(self):
        self.enabled = False
        self.path = []
        self.end_pos = None
        self.arrived = False
        self.target = None
        self.y_int = 0.0
        self._last_seg = -1
        self._proj_seg = 0         # 上次投影所在段，用于邻域窗口搜索
        self.L_search = 60.0

    def build(self, map_data):
        self.path = []
        self.end_pos = None
        self.arrived = False
        self.target = None
        self.y_int = 0.0
        self._last_seg = -1
        self._proj_seg = 0
        if map_data is None:
            return False
        if len(map_data.route) > 1:
            self.path = list(map_data.route)
        elif len(map_data.waypoints) >= 2:
            self.path = [(wx, wy) for wx, wy, _ in map_data.waypoints]
        else:
            return False
        if (map_data.end_waypoint is not None and
                0 <= map_data.end_waypoint < len(map_data.waypoints)):
            wx, wy, _ = map_data.waypoints[map_data.end_waypoint]
            self.end_pos = (wx, wy)
        else:
            self.end_pos = self.path[-1]
        return True

    def _project(self, x, y, hint=None):
        """返回 (px, py, seg, t)。hint 是上次投影段索引：先在其邻域窗口内搜索，
        窗口内找不到足够近的投影才回退全量遍历。手绘航线可达 2000 段，
        而每个物理子步要投影两次，全量遍历是自动航行的主要热点。"""
        n = len(self.path)
        if n < 2:
            return None
        if hint is not None:
            lo = max(0, min(n - 2, int(hint) - 3))
            hi = min(n - 1, int(hint) + 40)
            d2, res = self._project_range(x, y, lo, hi)
            if res is not None and d2 <= (2.0 * max(self.L_search, 1.0)) ** 2:
                return res
        return self._project_range(x, y, 0, n - 1)[1]

    def _project_range(self, x, y, lo, hi):
        best = None
        best_d2 = float('inf')
        path = self.path
        for i in range(lo, hi):
            x1, y1 = path[i]
            x2, y2 = path[i + 1]
            dx = x2 - x1
            dy = y2 - y1
            L2 = dx * dx + dy * dy
            t = 0.0 if L2 < 1e-9 else max(0.0, min(1.0, ((x - x1) * dx + (y - y1) * dy) / L2))
            px = x1 + t * dx
            py = y1 + t * dy
            d2 = (x - px) ** 2 + (y - py) ** 2
            if d2 < best_d2:
                best_d2 = d2
                best = (px, py, i, t)
        return best_d2, best

    def _walk(self, seg, t, dist):
        path = self.path
        n = len(path)
        x1, y1 = path[seg]
        x2, y2 = path[seg + 1]
        px = x1 + t * (x2 - x1)
        py = y1 + t * (y2 - y1)
        remaining = dist
        i = seg
        while i < n - 1:
            ex, ey = path[i + 1]
            d = math.hypot(ex - px, ey - py)
            if d >= remaining and d > 1e-9:
                r = remaining / d
                return (px + (ex - px) * r, py + (ey - py) * r)
            remaining -= d
            px, py = ex, ey
            i += 1
        return path[-1]

    def _compute_avoidance(self, x, y, psi, u_ms, obstacles):
        if not obstacles:
            return 0.0, 1.0

        psi_rad = math.radians(psi)
        fwd_x, fwd_y = math.sin(psi_rad), math.cos(psi_rad)
        right_x, right_y = math.cos(psi_rad), -math.sin(psi_rad)

        detect_range = max(135.0, 100.0 + u_ms * 10.0)
        repulse_r = 0.0
        speed_factor = 1.0

        for obs in obstacles:
            obs_rad = math.radians(obs.psi)
            obs_ms = obs.u_kn / KNOT
            ox = obs.x + obs_ms * math.sin(obs_rad) * 1.5
            oy = obs.y + obs_ms * math.cos(obs_rad) * 1.5

            dx = ox - x
            dy = oy - y
            dist = math.hypot(dx, dy)
            safe_dist = obs.collision_radius + 34.0

            if dist < 1e-4 or dist > detect_range:
                continue

            along = dx * fwd_x + dy * fwd_y
            lateral = dx * right_x + dy * right_y

            if along < -safe_dist * 0.5 and dist > safe_dist:
                continue

            w = ((detect_range - dist) / detect_range) ** 1.55
            if along > 0:
                w *= 1.45

            steer_sign = -1.0 if lateral >= 0 else 1.0
            repulse_r += steer_sign * w * 0.88

            if dist < safe_dist * 1.6 and along > -10.0:
                speed_factor = min(speed_factor, 0.42)
            elif dist < detect_range * 0.65 and along > 0:
                speed_factor = min(speed_factor, 0.68)

        avoid_rad = max(-0.68, min(0.68, repulse_r))
        return avoid_rad, speed_factor

    def compute_controls(self, x, y, psi, u_ms, r, model_K, model_T,
                         model_u_max=20.0, dt=DT, obstacles=None):
        if not self.enabled or len(self.path) < 2:
            return None, None
        d_end = math.hypot(x - self.end_pos[0], y - self.end_pos[1]) if self.end_pos else 99999
        if d_end < self.ARRIVE_RADIUS:
            self.arrived = True
            self.target = self.end_pos
            self.y_int = 0.0
            return 0.0, 0.0
        if self.arrived:
            return 0.0, 0.0

        t_lag = max(1.5, model_T * 0.6)
        psi_rad = math.radians(psi)
        x_pred = x + u_ms * math.sin(psi_rad) * t_lag
        y_pred = y + u_ms * math.cos(psi_rad) * t_lag

        proj_cur = self._project(x, y, hint=self._proj_seg)
        if proj_cur is not None:
            self._proj_seg = proj_cur[2]
        proj_pred = self._project(x_pred, y_pred, hint=self._proj_seg)
        if proj_pred is None or proj_cur is None:
            return None, None
        px, py, seg, t = proj_pred
        cpx, cpy, cseg, _ = proj_cur

        path_dx = self.path[cseg + 1][0] - self.path[cseg][0]
        path_dy = self.path[cseg + 1][1] - self.path[cseg][1]
        path_len = math.hypot(path_dx, path_dy)
        tx, ty = (path_dx / path_len, path_dy / path_len) if path_len > 1e-6 else (0.0, 1.0)
        e_y = (x - cpx) * ty - (y - cpy) * tx

        L_la = max(25.0, 25.0 + u_ms * 6.0 + model_T * 2.0 - min(abs(e_y) * 1.2, 25.0))
        tx_p, ty_p = self._walk(seg, t, L_la)
        self.target = (tx_p, ty_p)

        if self._last_seg != -1 and self._last_seg != cseg:
            self.y_int *= 0.5
        self._last_seg = cseg
        sigma = 0.04
        if abs(e_y) < L_la * 1.5 and u_ms > 0.5:
            self.y_int += (L_la * e_y / (L_la * L_la + (e_y + sigma * self.y_int) ** 2)) * dt
            self.y_int = max(-L_la * 0.6 / sigma, min(L_la * 0.6 / sigma, self.y_int))

        dx = tx_p - x
        dy = ty_p - y
        los_bearing = math.degrees(math.atan2(dx, dy)) % 360.0
        ilos_comp = math.degrees(math.atan2(sigma * self.y_int, L_la))
        target_bearing = (los_bearing - ilos_comp) % 360.0

        # 避障仍叠加进 target_bearing：实测挪到舵角层会削弱避让力度（制导层经
        # 1/K≈12.5 放大），最近会遇距离从 59 m 掉到 47 m。真正的问题只在于下面
        # 的 ±25/±30 饱和分支会反过来覆盖避让意图，故另加“方向冲突则否决”分支。
        avoid_rad, speed_factor = self._compute_avoidance(x, y, psi, u_ms, obstacles)
        if abs(avoid_rad) > 1e-4:
            target_bearing = (target_bearing + math.degrees(avoid_rad)) % 360.0
            self.y_int *= 0.92     # 避让期间冻结横向积分，免得积分项与避障对打

        err = _shortest_angle_diff_deg(target_bearing, psi)
        alpha_rad = math.radians(err)
        abs_err = abs(err)

        turn_ahead = 0.0
        if seg + 2 < len(self.path):
            v1x = self.path[seg + 1][0] - self.path[seg][0]
            v1y = self.path[seg + 1][1] - self.path[seg][1]
            v2x = self.path[seg + 2][0] - self.path[seg + 1][0]
            v2y = self.path[seg + 2][1] - self.path[seg + 1][1]
            l1, l2 = math.hypot(v1x, v1y), math.hypot(v2x, v2y)
            if l1 > 1e-6 and l2 > 1e-6:
                cos_a = max(-1.0, min(1.0, (v1x * v2x + v1y * v2y) / (l1 * l2)))
                turn_ahead = math.degrees(math.acos(cos_a))

        u_max_ms = max(model_u_max, 1.0) / KNOT
        u_des_ms = u_max_ms
        if abs_err > 45.0:
            u_des_ms = min(u_des_ms, u_max_ms * 0.35)
        elif abs_err > 25.0:
            u_des_ms = min(u_des_ms, u_max_ms * 0.55)
        elif abs_err > 10.0:
            u_des_ms = min(u_des_ms, u_max_ms * 0.80)
        if turn_ahead > 50.0:
            u_des_ms = min(u_des_ms, u_max_ms * 0.50)
        elif turn_ahead > 25.0:
            u_des_ms = min(u_des_ms, u_max_ms * 0.70)
        if abs(e_y) > 40.0 and abs(avoid_rad) <= 1e-4:
            u_des_ms = min(u_des_ms, u_max_ms * 0.50)
        if d_end < 200.0:
            approach_ratio = max(0.22, d_end / 200.0)
            u_des_ms = min(u_des_ms, u_max_ms * approach_ratio)

        u_des_ms *= speed_factor
        target_throttle = min(1.0, max(0.0, u_des_ms / u_max_ms))

        r_des = u_ms * math.sin(alpha_rad) / max(L_la * 0.5, 10.0)
        K_r = 1.5 / max(model_T, 1.0)
        delta_rad = (r_des + model_T * K_r * (r_des - r)) / max(model_K, 1e-4)
        delta_calc = math.degrees(delta_rad)
        if abs_err > 60.0:
            base_delta = 30.0 if err > 0 else -30.0
        elif abs_err > 30.0:
            base_delta = 25.0 if err > 0 else -25.0
        else:
            base_delta = delta_calc
        if (err > 0 and r > 0.03) or (err < 0 and r < -0.03):
            base_delta *= 0.6

        # 冲突处理：饱和修正舵量与避让意图方向相反时，按障碍紧迫度分级让步。
        # 实测 avoid_rad 量级只有几度，用“|avoid| > |base|”当条件等于永不触发，
        # 所以这里改用 speed_factor（_compute_avoidance 给出的紧迫度）判紧迫。
        avoid_deg = math.degrees(avoid_rad)
        if avoid_deg * base_delta < 0.0:
            # delta_calc 在这类场景能算到上百度，光折一半仍然顶到 ±35 限幅，等于没
            # 让步。改为给“朝障碍方向”的修正设 12 度硬上限，再叠上避让意图。
            if speed_factor <= 0.68:
                target_delta = avoid_deg                       # 紧迫：先让船，暂停归线
            else:
                cap = min(abs(base_delta), 12.0)
                target_delta = (cap if base_delta > 0.0 else -cap) + avoid_deg
        else:
            target_delta = base_delta
        return max(-35.0, min(35.0, target_delta)), target_throttle


# ═════════════════════ 3. 地图编辑器画布 ═════════════════════
class MapEditorCanvas(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(600, 480)
        self.setMouseTracking(True)
        self.setContextMenuPolicy(Qt.NoContextMenu)
        self.width_m = 2000.0
        self.height_m = 2000.0
        self.start_pos = None
        self.start_heading = 0.0
        self.waypoints = []
        self.route = []
        self.end_waypoint = None
        self.mode = "start"
        self._drawing = False
        self._click_count = 0
        self._last_click_idx = -1
        self._last_click_time = 0.0

    def set_map_size(self, w, h):
        self.width_m = float(w)
        self.height_m = float(h)
        self.update()

    def clear_all(self):
        self.start_pos = None
        self.start_heading = 0.0
        self.waypoints.clear()
        self.route.clear()
        self.end_waypoint = None
        self.update()

    def _transform(self):
        W = max(self.width(), 1)
        H = max(self.height(), 1)
        margin = 24.0
        sx = (W - 2 * margin) / self.width_m
        sy = (H - 2 * margin) / self.height_m
        s = min(sx, sy)
        ox = W / 2.0 - self.width_m * s / 2.0
        oy = H / 2.0 - self.height_m * s / 2.0
        return s, ox, oy

    def _to_screen(self, mx, my):
        s, ox, oy = self._transform()
        return (ox + (mx + self.width_m / 2.0) * s,
                oy + (self.height_m / 2.0 - my) * s)

    def _to_map(self, px, py):
        s, ox, oy = self._transform()
        return ((px - ox) / s - self.width_m / 2.0,
                self.height_m / 2.0 - (py - oy) / s)

    def paintEvent(self, ev):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        p.fillRect(self.rect(), QColor("#FFFFFF"))
        s, ox, oy = self._transform()
        mr = QRectF(ox, oy, self.width_m * s, self.height_m * s)
        p.setPen(QPen(QColor(139, 111, 212, 130), 1.5))
        p.setBrush(QColor(250, 247, 255))
        p.drawRect(mr)
        size = max(self.width_m, self.height_m)
        if size <= 1000:
            step = 50.0
        elif size <= 3000:
            step = 100.0
        elif size <= 10000:
            step = 500.0
        else:
            step = 1000.0
        p.setPen(QPen(QColor(139, 111, 212, 22), 1))
        x = -self.width_m / 2.0
        guard = 0
        while x <= self.width_m / 2.0 + 1e-6 and guard < 400:
            sx, _ = self._to_screen(x, 0)
            p.drawLine(QPointF(sx, mr.top()), QPointF(sx, mr.bottom()))
            x += step
            guard += 1
        y = -self.height_m / 2.0
        guard = 0
        while y <= self.height_m / 2.0 + 1e-6 and guard < 400:
            _, sy = self._to_screen(0, y)
            p.drawLine(QPointF(mr.left(), sy), QPointF(mr.right(), sy))
            y += step
            guard += 1
        sx0, sy0 = self._to_screen(0, 0)
        p.setPen(QPen(QColor(139, 111, 212, 60), 1, Qt.DashLine))
        p.drawLine(QPointF(sx0, mr.top()), QPointF(sx0, mr.bottom()))
        p.drawLine(QPointF(mr.left(), sy0), QPointF(mr.right(), sy0))

        if len(self.route) > 1:
            path = QPainterPath()
            for i, (wx, wy) in enumerate(self.route):
                sx, sy = self._to_screen(wx, wy)
                if i == 0:
                    path.moveTo(sx, sy)
                else:
                    path.lineTo(sx, sy)
            pen = QPen(QColor(90, 170, 230), 2.0, Qt.DashLine)
            pen.setDashPattern([6, 4])
            pen.setCapStyle(Qt.RoundCap)
            pen.setJoinStyle(Qt.RoundJoin)
            p.setPen(pen)
            p.setBrush(Qt.NoBrush)
            p.drawPath(path)

        if self.start_pos is not None:
            sx, sy = self._to_screen(self.start_pos[0], self.start_pos[1])
            rad = math.radians(self.start_heading)
            dx, dy = math.sin(rad), -math.cos(rad)
            ex, ey = sx + dx * 24, sy + dy * 24
            p.setPen(QPen(QColor(56, 178, 121), 2.0, Qt.SolidLine, Qt.RoundCap))
            p.drawLine(QPointF(sx, sy), QPointF(ex, ey))
            head_len = 8
            head_w = 4
            px, py = -dy, dx
            hx1 = ex - dx * head_len + px * head_w
            hy1 = ey - dy * head_len + py * head_w
            hx2 = ex - dx * head_len - px * head_w
            hy2 = ey - dy * head_len - py * head_w
            p.setBrush(QColor(56, 178, 121))
            p.setPen(Qt.NoPen)
            p.drawPolygon(QPolygonF([QPointF(ex, ey), QPointF(hx1, hy1), QPointF(hx2, hy2)]))
            p.setPen(QPen(QColor(56, 178, 121), 1.5))
            p.setBrush(QColor(255, 255, 255))
            p.drawEllipse(QPointF(sx, sy), 6, 6)
            p.setPen(QColor(56, 178, 121))
            p.setFont(QFont("Microsoft YaHei", 8, QFont.Bold))
            p.drawText(QRectF(sx + 8, sy - 22, 80, 16), Qt.AlignLeft | Qt.AlignVCenter,
                       "起点 {:.0f}°".format(self.start_heading))

        for i, (wx, wy, label) in enumerate(self.waypoints):
            sx, sy = self._to_screen(wx, wy)
            is_end = (i == self.end_waypoint)
            if is_end:
                p.setPen(QPen(C_END, 2.0))
                p.setBrush(C_END_FILL)
                p.drawEllipse(QPointF(sx, sy), 9, 9)
                p.setPen(QPen(C_END, 1.2))
                p.drawLine(QPointF(sx - 9, sy), QPointF(sx + 9, sy))
                p.drawLine(QPointF(sx, sy - 9), QPointF(sx, sy + 9))
            p.setPen(QPen(QColor(224, 108, 117), 1.6))
            p.setBrush(QColor(255, 200, 200))
            p.drawEllipse(QPointF(sx, sy), 5, 5)
            p.setPen(QColor("#2A2438"))
            p.setFont(QFont("Microsoft YaHei", 8))
            txt = label + ("  ⚑终点" if is_end else "")
            p.drawText(QRectF(sx + 8, sy - 8, 110, 16),
                       Qt.AlignLeft | Qt.AlignVCenter, txt)

        hints = {
            "start": "起点模式：点击放置起点，按住拖动可设置初始朝向",
            "waypoint": "航点模式：左键放置编号点位 · 右键设为/取消终点 · 左键三击可删除",
            "route": "航线模式：按住左键拖动描绘计划航线"
        }
        p.setPen(QColor(141, 133, 163))
        p.setFont(QFont("Microsoft YaHei", 9))
        p.drawText(QRectF(mr.left(), mr.bottom() + 4, mr.width(), 18),
                   Qt.AlignCenter, hints.get(self.mode, ""))

    def mousePressEvent(self, ev):
        if ev.button() == Qt.RightButton:
            self._handle_right_click(ev)
            return
        if ev.button() != Qt.LeftButton:
            return
        
        mx, my = self._to_map(ev.x(), ev.y())
        
        if self.mode == "start":
            self.start_pos = (mx, my)
            self.start_heading = 0.0
            self._drawing = True
            self.update()
            
        elif self.mode == "waypoint":
            # ⚠️ 新增：检查是否左键点击到了已有的航点
            click_idx = -1
            for i, (wx, wy, _) in enumerate(self.waypoints):
                sx, sy = self._to_screen(wx, wy)
                if math.hypot(ev.x() - sx, ev.y() - sy) < 15: # 鼠标在航点15像素范围内
                    click_idx = i
                    break
            
            if click_idx >= 0:
                # 处理三击删除逻辑
                now = time.perf_counter()
                if click_idx == self._last_click_idx and (now - self._last_click_time) < 0.6:
                    self._click_count += 1
                else:
                    self._click_count = 1
                
                self._last_click_time = now
                self._last_click_idx = click_idx
                
                if self._click_count >= 3:
                    # 执行删除航点
                    del self.waypoints[click_idx]
                    # 修正终点索引
                    if self.end_waypoint == click_idx:
                        self.end_waypoint = None
                    elif self.end_waypoint is not None and self.end_waypoint > click_idx:
                        self.end_waypoint -= 1
                    # 重编号，避免出现 P1、P3 这种断号
                    self.waypoints = [(wx, wy, "P{}".format(i + 1))
                                      for i, (wx, wy, _) in enumerate(self.waypoints)]
                    
                    # 重置状态
                    self._click_count = 0
                    self._last_click_idx = -1
                    self.update()
                return # 如果点到了已有航点，就不添加新航点
            
            # 如果没点到已有航点，则正常添加新航点
            self._click_count = 0
            self._last_click_idx = -1
            self.waypoints.append((mx, my, "P{}".format(len(self.waypoints) + 1)))
            self.update()
            
        elif self.mode == "route":
            self._drawing = True
            self.route.append((mx, my))
            self.update()

    def _handle_right_click(self, ev):
        mx, my = self._to_map(ev.x(), ev.y())
        s, _, _ = self._transform()
        thresh = 14.0 / max(s, 1e-9)
        best_i = -1
        best_d = thresh
        for i, (wx, wy, _) in enumerate(self.waypoints):
            d = math.hypot(wx - mx, wy - my)
            if d < best_d:
                best_d = d
                best_i = i
        if best_i >= 0:
            self.end_waypoint = None if self.end_waypoint == best_i else best_i
            self.update()

    def mouseMoveEvent(self, ev):
        if not self._drawing or not (ev.buttons() & Qt.LeftButton):
            return
        mx, my = self._to_map(ev.x(), ev.y())
        if self.mode == "start" and self.start_pos:
            sx, sy = self.start_pos
            dx = mx - sx
            dy = my - sy
            if abs(dx) > 1e-4 or abs(dy) > 1e-4:
                self.start_heading = math.degrees(math.atan2(dx, dy)) % 360.0
                self.update()
        elif self.mode == "route":
            if len(self.route) >= 2000:
                return
            if not self.route:
                self.route.append((mx, my))
            else:
                lx, ly = self.route[-1]
                step = max(self.width_m, self.height_m) / 200.0
                if (mx - lx) ** 2 + (my - ly) ** 2 >= step ** 2:
                    self.route.append((mx, my))
                    self.update()

    def mouseReleaseEvent(self, ev):
        if ev.button() == Qt.LeftButton:
            self._drawing = False


# ═════════════════════ 4. 地图编辑器对话框 ═════════════════════
class MapEditorDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("绘制地图")
        self.resize(940, 760)
        self.map_data = None
        lay = QVBoxLayout(self)
        lay.setContentsMargins(20, 18, 20, 18)
        lay.setSpacing(12)

        ctrl = QHBoxLayout()
        ctrl.setSpacing(8)
        lbl_w = QLabel("地图宽度 (m):")
        lbl_w.setObjectName("FieldLabel")
        ctrl.addWidget(lbl_w)
        self.width_input = QSpinBox()
        self.width_input.setRange(100, 100000)
        self.width_input.setValue(2000)
        self.width_input.setSingleStep(100)
        self.width_input.setFixedWidth(100)
        self.width_input.valueChanged.connect(self._on_size_change)
        ctrl.addWidget(self.width_input)
        ctrl.addSpacing(12)
        lbl_h = QLabel("地图高度 (m):")
        lbl_h.setObjectName("FieldLabel")
        ctrl.addWidget(lbl_h)
        self.height_input = QSpinBox()
        self.height_input.setRange(100, 100000)
        self.height_input.setValue(2000)
        self.height_input.setSingleStep(100)
        self.height_input.setFixedWidth(100)
        self.height_input.valueChanged.connect(self._on_size_change)
        ctrl.addWidget(self.height_input)
        ctrl.addStretch(1)

        self.tool_group = QButtonGroup(self)
        self.btn_start = QPushButton("🎯 起点")
        self.btn_start.setObjectName("SegBtn")
        self.btn_start.setCheckable(True)
        self.btn_start.setChecked(True)
        self.btn_start.setCursor(Qt.PointingHandCursor)
        self.btn_start.clicked.connect(lambda: self._set_mode("start"))
        self.btn_waypoint = QPushButton("📍 航点")
        self.btn_waypoint.setObjectName("SegBtn")
        self.btn_waypoint.setCheckable(True)
        self.btn_waypoint.setCursor(Qt.PointingHandCursor)
        self.btn_waypoint.clicked.connect(lambda: self._set_mode("waypoint"))
        self.btn_route = QPushButton("✏️ 航线")
        self.btn_route.setObjectName("SegBtn")
        self.btn_route.setCheckable(True)
        self.btn_route.setCursor(Qt.PointingHandCursor)
        self.btn_route.clicked.connect(lambda: self._set_mode("route"))

        seg = QWidget()
        seg.setObjectName("SegWrap")
        seg.setAttribute(Qt.WA_StyledBackground, True)
        seg_lay = QHBoxLayout(seg)
        seg_lay.setContentsMargins(4, 4, 4, 4)
        seg_lay.setSpacing(4)
        for b in (self.btn_start, self.btn_waypoint, self.btn_route):
            self.tool_group.addButton(b)
            seg_lay.addWidget(b)
        ctrl.addWidget(seg)
        lay.addLayout(ctrl)

        self.editor_canvas = MapEditorCanvas()
        self.editor_canvas.set_map_size(2000, 2000)
        lay.addWidget(self.editor_canvas, 1)

        bot = QHBoxLayout()
        bot.setSpacing(10)
        btn_clear = QPushButton("🗑  清除全部")
        btn_clear.setObjectName("Ghost")
        btn_clear.setCursor(Qt.PointingHandCursor)
        btn_clear.clicked.connect(self.editor_canvas.clear_all)
        bot.addWidget(btn_clear)
        bot.addStretch(1)
        btn_cancel = QPushButton("取消")
        btn_cancel.setObjectName("Ghost")
        btn_cancel.setCursor(Qt.PointingHandCursor)
        btn_cancel.clicked.connect(self.reject)
        btn_ok = QPushButton("✓  确认")
        btn_ok.setObjectName("Primary")
        btn_ok.setCursor(Qt.PointingHandCursor)
        btn_ok.clicked.connect(self._accept)
        bot.addWidget(btn_cancel)
        bot.addWidget(btn_ok)
        lay.addLayout(bot)

    def _set_mode(self, mode):
        self.editor_canvas.mode = mode

    def _on_size_change(self):
        self.editor_canvas.set_map_size(
            self.width_input.value(), self.height_input.value())

    def _accept(self):
        data = MapData(self.width_input.value(), self.height_input.value())
        if self.editor_canvas.start_pos is not None:
            data.start_pos = self.editor_canvas.start_pos
            data.start_heading = self.editor_canvas.start_heading
        else:
            data.start_pos = (0.0, 0.0)
            data.start_heading = 0.0
        data.waypoints = list(self.editor_canvas.waypoints)
        data.route = list(self.editor_canvas.route)
        data.end_waypoint = self.editor_canvas.end_waypoint
        self.map_data = data
        self.accept()


# ═════════════════════ 5. 顶部地图缩略图 ═════════════════════
class MapThumbnail(QWidget):
    clicked = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.map_data = None
        self.active = False
        self.setFixedSize(150, 46)
        self.setCursor(Qt.PointingHandCursor)
        self.setToolTip("点击切换自由航行 / 地图模式")

    def set_map(self, data):
        self.map_data = data
        self.update()

    def set_active(self, active):
        self.active = active
        self.update()

    def paintEvent(self, ev):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        r = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        if self.active:
            p.setBrush(QColor(139, 111, 212, 40))
            p.setPen(QPen(QColor(139, 111, 212, 200), 1.6))
        else:
            p.setBrush(QColor(255, 255, 255, 140))
            p.setPen(QPen(QColor(139, 111, 212, 80), 1))
        p.drawRoundedRect(r, 10, 10)
        if self.map_data is None:
            p.setPen(QColor(141, 133, 163))
            p.setFont(QFont("Microsoft YaHei", 8))
            p.drawText(r, Qt.AlignCenter, "未绘制地图")
            return
        inner = r.adjusted(5, 5, -5, -5)
        clip = QPainterPath()
        clip.addRoundedRect(inner, 6, 6)
        p.setClipPath(clip)
        b = self.map_data.bbox()
        span_x = max(b[1] - b[0], 1.0)
        span_y = max(b[3] - b[2], 1.0)
        s = min(inner.width() / span_x, inner.height() / span_y)
        cx = inner.center().x()
        cy = inner.center().y()
        mr = QRectF(cx - span_x * s / 2.0, cy - span_y * s / 2.0,
                    span_x * s, span_y * s)
        p.setBrush(QColor(248, 244, 255))
        p.setPen(Qt.NoPen)
        p.drawRect(mr)
        if len(self.map_data.route) > 1:
            path = QPainterPath()
            for i, (wx, wy) in enumerate(self.map_data.route):
                sx = cx + wx * s
                sy = cy - wy * s
                if i == 0:
                    path.moveTo(sx, sy)
                else:
                    path.lineTo(sx, sy)
            pen = QPen(QColor(90, 170, 230), 1.0, Qt.DashLine)
            pen.setDashPattern([3, 2])
            p.setPen(pen)
            p.setBrush(Qt.NoBrush)
            p.drawPath(path)
        for i, (wx, wy, _) in enumerate(self.map_data.waypoints):
            sx = cx + wx * s
            sy = cy - wy * s
            if i == self.map_data.end_waypoint:
                p.setPen(Qt.NoPen)
                p.setBrush(C_END)
                p.drawEllipse(QPointF(sx, sy), 3.5, 3.5)
            else:
                p.setPen(Qt.NoPen)
                p.setBrush(QColor(224, 108, 117))
                p.drawEllipse(QPointF(sx, sy), 2.0, 2.0)
        sx = cx + self.map_data.start_pos[0] * s
        sy = cy - self.map_data.start_pos[1] * s
        p.setBrush(QColor(56, 178, 121))
        p.drawEllipse(QPointF(sx, sy), 2.5, 2.5)
        rad = math.radians(self.map_data.start_heading)
        dx, dy = math.sin(rad), -math.cos(rad)
        p.setPen(QPen(QColor(56, 178, 121), 1.2))
        p.drawLine(QPointF(sx, sy), QPointF(sx + dx * 8, sy + dy * 8))
        if self.active:
            p.setClipping(False)
            p.setPen(QPen(QColor(139, 111, 212, 180), 1.6))
            p.setBrush(Qt.NoBrush)
            p.drawRoundedRect(r, 10, 10)

    def mousePressEvent(self, ev):
        if ev.button() == Qt.LeftButton and self.map_data is not None:
            self.clicked.emit()


# ═════════════════════ 6. 通用视觉组件 ═════════════════════
class BackgroundWidget(QWidget):
    def paintEvent(self, ev):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        r = QRectF(self.rect())
        g = QLinearGradient(r.topLeft(), r.bottomRight())
        g.setColorAt(0.00, QColor("#FBF9FE"))
        g.setColorAt(0.38, QColor("#F6F2FC"))
        g.setColorAt(1.00, QColor("#EDE6F9"))
        p.fillRect(r, g)
        rg = QRadialGradient(QPointF(r.width() * 0.10, r.height() * 0.05),
                             max(r.width() * 0.62, 1))
        rg.setColorAt(0.0, QColor(183, 156, 240, 78))
        rg.setColorAt(1.0, QColor(183, 156, 240, 0))
        p.fillRect(r, rg)
        rg2 = QRadialGradient(QPointF(r.width() * 0.92, r.height() * 0.14),
                              max(r.width() * 0.55, 1))
        rg2.setColorAt(0.0, QColor(139, 111, 212, 55))
        rg2.setColorAt(1.0, QColor(139, 111, 212, 0))
        p.fillRect(r, rg2)


class GlassPanel(QWidget):
    def __init__(self, radius=26, parent=None):
        super().__init__(parent)
        self._r = radius
        self.setAttribute(Qt.WA_StyledBackground, False)

    def paintEvent(self, ev):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        p.setPen(QPen(QColor(255, 255, 255, 220), 1))
        p.setBrush(QColor(255, 255, 255, 150))
        p.drawRoundedRect(QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5),
                          self._r, self._r)


class HoverSlider(QSlider):
    def __init__(self, parent=None):
        super().__init__(Qt.Horizontal, parent)
        self._hover = False
        self.is_centered = False
        self.setMouseTracking(True)
        self.setMinimumHeight(26)
        self.setFocusPolicy(Qt.NoFocus)

    def enterEvent(self, ev):
        self._hover = True
        self.update()
        super().enterEvent(ev)

    def leaveEvent(self, ev):
        self._hover = False
        self.update()
        super().leaveEvent(ev)

    def wheelEvent(self, ev):
        if not self._hover:
            ev.ignore()
            return
        dy = ev.angleDelta().y() or ev.angleDelta().x()
        if dy == 0:
            ev.ignore()
            return
        self.setValue(min(self.maximum(), self.value() + 1) if dy > 0
                      else max(self.minimum(), self.value() - 1))
        ev.accept()

    def paintEvent(self, ev):
        if self.is_centered:
            p = QPainter(self)
            p.setRenderHint(QPainter.Antialiasing)
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(139, 111, 212))
            opt = QStyleOptionSlider()
            self.initStyleOption(opt)
            groove_rect = self.style().subControlRect(
                QStyle.CC_Slider, opt, QStyle.SC_SliderGroove, self)
            handle_rect = self.style().subControlRect(
                QStyle.CC_Slider, opt, QStyle.SC_SliderHandle, self)
            cy = groove_rect.center().y()
            h = 6
            handle_cx = handle_rect.center().x()
            mid_cx = (groove_rect.left() + groove_rect.right()) / 2.0
            x1 = min(handle_cx, mid_cx)
            x2 = max(handle_cx, mid_cx)
            if x2 - x1 > 0.1:
                p.drawRoundedRect(QRectF(x1, cy - h / 2.0, x2 - x1, h), 3, 3)
        super().paintEvent(ev)
        if not self._hover:
            return
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        pen = QPen(C_HOVER_LINE, 1.3, Qt.DashLine)
        pen.setDashPattern([3.2, 2.6])
        pen.setCapStyle(Qt.RoundCap)
        p.setPen(pen)
        p.setBrush(QBrush(C_HOVER_FILL))
        p.drawRect(QRectF(self.rect()).adjusted(1.5, 1.5, -1.5, -1.5))


class CollapsibleBox(QWidget):
    def __init__(self, title, parent=None):
        super().__init__(parent)
        self._title_text = title
        self._collapsed = False
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        self.head = QPushButton()
        self.head.setObjectName("CollapseHead")
        self.head.setCursor(Qt.PointingHandCursor)
        self.head.setFocusPolicy(Qt.NoFocus)
        self.head.clicked.connect(self.toggle)
        outer.addWidget(self.head)
        self.body = QWidget()
        self.body.setObjectName("CollapseBody")
        self.body.setAttribute(Qt.WA_StyledBackground, True)
        self.body_lay = QVBoxLayout(self.body)
        self.body_lay.setContentsMargins(12, 10, 12, 12)
        self.body_lay.setSpacing(9)
        outer.addWidget(self.body)
        self._refresh()

    def content_layout(self):
        return self.body_lay

    def toggle(self):
        self.set_collapsed(not self._collapsed)

    def set_collapsed(self, value):
        value = bool(value)
        if value == self._collapsed:
            return
        self._collapsed = value
        self.body.setVisible(not value)
        self._refresh()

    def is_collapsed(self):
        return self._collapsed

    def _refresh(self):
        arrow = "▸" if self._collapsed else "▾"
        self.head.setText("  {}   {}".format(arrow, self._title_text))


class DraggableShipToken(QWidget):
    """可拖拽的浅绿色六边形船只图标，拖入地图即可放置静止船只"""
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedSize(112, 34)
        self.setCursor(Qt.OpenHandCursor)
        self.setToolTip("按住并拖动到右侧地图放置静止船只")
        self._press_pos = None

    def paintEvent(self, ev):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        r = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        p.setBrush(QColor(255, 255, 255, 190))
        p.setPen(QPen(C_OBSTACLE_BORDER, 1.2))
        p.drawRoundedRect(r, 9, 9)

        cx, cy = 24.0, r.center().y()
        poly = QPolygonF([
            QPointF(cx + 15.0, cy),
            QPointF(cx + 6.0, cy - 6.0),
            QPointF(cx - 8.0, cy - 6.0),
            QPointF(cx - 14.0, cy - 2.5),
            QPointF(cx - 14.0, cy + 2.5),
            QPointF(cx - 8.0, cy + 6.0),
            QPointF(cx + 6.0, cy + 6.0),
        ])
        p.setBrush(C_OBSTACLE_FILL)
        p.setPen(QPen(C_OBSTACLE_BORDER, 1.3))
        p.drawPolygon(poly)

        p.setPen(QColor("#1F6E43"))
        p.setFont(QFont("Microsoft YaHei", 9, QFont.Bold))
        p.drawText(QRectF(44, 0,64, r.height()), Qt.AlignVCenter | Qt.AlignLeft, "手动添加船")

    def mousePressEvent(self, ev):
        if ev.button() == Qt.LeftButton:
            self._press_pos = ev.pos()
            self.setCursor(Qt.ClosedHandCursor)
        super().mousePressEvent(ev)

    def mouseMoveEvent(self, ev):
        if not (ev.buttons() & Qt.LeftButton) or self._press_pos is None:
            return
        if (ev.pos() - self._press_pos).manhattanLength() < 6:
            return
        drag = QDrag(self)
        mime = QMimeData()
        mime.setData("application/x-obstacleship", b"manual_ship")
        drag.setMimeData(mime)

        pm = QPixmap(44, 24)
        pm.fill(Qt.transparent)
        dp = QPainter(pm)
        dp.setRenderHint(QPainter.Antialiasing, True)
        poly = QPolygonF([
            QPointF(38, 12), QPointF(26, 5), QPointF(10, 5),
            QPointF(4, 9), QPointF(4, 15), QPointF(10, 19), QPointF(26, 19)
        ])
        dp.setBrush(C_OBSTACLE_FILL)
        dp.setPen(QPen(C_OBSTACLE_BORDER, 1.5))
        dp.drawPolygon(poly)
        dp.end()
        drag.setPixmap(pm)
        drag.setHotSpot(pm.rect().center())
        drag.exec_(Qt.CopyAction)
        self.setCursor(Qt.OpenHandCursor)
        self._press_pos = None

    def mouseReleaseEvent(self, ev):
        self.setCursor(Qt.OpenHandCursor)
        self._press_pos = None
        super().mouseReleaseEvent(ev)


# ═════════════════════ 7. 船舶运动可视化画布 ═════════════════════
class ShipCanvas(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(420, 340)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setMouseTracking(True)
        self.setAcceptDrops(True)
        self.x = self.y = self.psi = 0.0
        self._render_psi = 0.0
        self.trail = [(0.0, 0.0)]
        self.bbox = [0.0, 0.0, 0.0, 0.0]
        self.k_wind = 0.0008
        self.wind_T = 30.0
        self.scale = 1.0
        self.cx = self.cy = 0.0
        self._first = True
        self._speed_kn = 0.0
        self.view_mode = "third_person"
        self.current_on = False
        self.current_speed = 0.0
        self.current_dir = 0.0
        self.wind_on = False
        self.wind_speed = 0.0
        self.wind_dir = 0.0
        self.map_mode = False
        self.map_data = None
        self.autopilot_target = None

        self._host_model = None
        self._selected_obs_idx = -1
        self._right_drag_dir = False
        self._drag_obs_idx = -1        # 正在被右键拖动设航向的船索引
        self._last_right_idx = -1      # 上次右键命中的船索引（用于双击删除）
        self._last_right_ts = 0.0

        self._toast_text = ""
        self._toast_expire_ts = 0.0
        self._toast_timer = QTimer(self)
        self._toast_timer.setSingleShot(True)
        self._toast_timer.timeout.connect(self.update)

    def cleanup(self):
        self._toast_timer.stop()
        self._host_model = None
        self.trail = []

    def show_toast(self, message: str, duration_s: float = 2.2):
        self._toast_text = message
        self._toast_expire_ts = time.perf_counter() + duration_s
        self._toast_timer.start(int(duration_s * 1000) + 50)
        self.update()

    def set_host_model(self, model):
        self._host_model = model

    def dragEnterEvent(self, event):
        if event.mimeData().hasFormat("application/x-obstacleship"):
            event.acceptProposedAction()

    def dropEvent(self, event):
        if not event.mimeData().hasFormat("application/x-obstacleship"):
            return
        pos = event.pos()
        mx, my = self._widgetpos_to_map(pos.x(), pos.y())
        if self._host_model is not None:
            obs = ObstacleShip(
                mx, my,
                psi=0.0,
                u_kn=0.0,
                lifetime=999999.0,
                manual_placed=True
            )
            self._host_model.obstacle_ships.append(obs)
            self._selected_obs_idx = len(self._host_model.obstacle_ships) - 1
            self.show_toast("已放置静止船只：右键拖动设航向并直线移动，右键双击删除", 2.4)
        event.acceptProposedAction()
        self.update()

    # ─────────── 右键交互：设航向 / 再点一次删除 ───────────
    def _pick_obstacle(self, px, py):
        """屏幕点先反投影到地图坐标，再在地图坐标系里找最近的船（视角无关）。
        命中阈值换算成米，保证任何缩放级别下都是约 22 像素的容差。"""
        if self._host_model is None or not self._host_model.obstacle_ships:
            return -1
        mx, my = self._widgetpos_to_map(px, py)
        best_i, best_d = -1, 22.0 / max(self.scale, 1e-6)
        for i, obs in enumerate(self._host_model.obstacle_ships):
            d = math.hypot(obs.x - mx, obs.y - my)
            if d < best_d:
                best_d, best_i = d, i
        return best_i

    def mousePressEvent(self, ev):
        if ev.button() == Qt.RightButton:
            if self._host_model is None:
                return
            idx = self._pick_obstacle(ev.x(), ev.y())
            ships = self._host_model.obstacle_ships
            if idx < 0:
                self._selected_obs_idx = -1
                self._drag_obs_idx = -1
                self._right_drag_dir = False
                self._last_right_idx = -1
                self.update()
                return
            now = time.perf_counter()
            if idx == self._last_right_idx and (now - self._last_right_ts) < 0.45:
                # 同一艘船 0.45s 内第二次右键按下 = 右键双击删除
                del ships[idx]
                self._selected_obs_idx = -1
                self._drag_obs_idx = -1
                self._right_drag_dir = False
                self._last_right_idx = -1
                self.show_toast("已删除该船只", 1.6)
                self.update()
                return
            self._last_right_ts = now
            self._last_right_idx = idx
            self._selected_obs_idx = idx
            self._drag_obs_idx = idx
            self._right_drag_dir = True
            self.show_toast("拖动设置航向，松开即沿该方向直线航行；再右键点同一船删除", 2.0)
            self.update()
            return
        if ev.button() == Qt.LeftButton:
            self._selected_obs_idx = -1
            self.update()

    def mouseMoveEvent(self, ev):
        if not self._right_drag_dir or self._drag_obs_idx < 0:
            return
        if self._host_model is None:
            return
        ships = self._host_model.obstacle_ships
        if self._drag_obs_idx >= len(ships):
            return
        mx, my = self._widgetpos_to_map(ev.x(), ev.y())
        ships[self._drag_obs_idx].set_manual_heading_from_point(mx, my)
        self.update()

    def mouseReleaseEvent(self, ev):
        if ev.button() == Qt.RightButton:
            self._right_drag_dir = False
            self._drag_obs_idx = -1
            self.update()

    def reset_view(self):
        self._first = True
        self._render_psi = self.psi

    def set_map_mode(self, mode, data=None):
        self.map_mode = mode
        if data is not None:
            self.map_data = data
        self.update()

    def set_autopilot_target(self, target):
        self.autopilot_target = target

    def _fp_anchor(self, W, H):
        return W / 2.0, H * FIRST_PERSON_Y_RATIO

    def _widgetpos_to_map(self, px, py):
        W = self.width()
        H = self.height()
        s = max(self.scale, 1e-6)
        if self.view_mode == "first_person":
            ax, ay = self._fp_anchor(W, H)
            dx_px = px - ax
            dy_px = py - ay
            rad = math.radians(self._render_psi)
            sp, cp = math.sin(rad), math.cos(rad)
            wx = self.x + (dx_px * cp - dy_px * sp) / s
            wy = self.y + (-dx_px * sp - dy_px * cp) / s
            return wx, wy

        dx_px = px - W / 2.0
        dy_px = py - H / 2.0
        return self.cx + dx_px / s, self.cy - dy_px / s

    def _obs_to_screen(self, obs: ObstacleShip):
        s = self.scale
        sx = (obs.x - self.cx) * s
        sy = -(obs.y - self.cy) * s
        return sx, sy, obs.psi

    def sync(self, model):
        self.x, self.y, self.psi = model.x, model.y, model.psi
        self.trail = model.trail
        self.bbox = model.bbox
        self.k_wind = model.k_wind
        self.wind_T = model.wind_T
        self.current_on = model.current_on
        self.current_speed = model.current_speed
        self.current_dir = model.current_dir
        self.wind_on = model.wind_on
        self.wind_speed = model.wind_speed
        self.wind_dir = model.wind_dir
        self._speed_kn = model.u * KNOT
        self.update()

    def _update_view(self, W, H):
        cx, cy = self.x, self.y
        pad = 66.0
        if self.view_mode == "first_person":
            self.cx, self.cy = self.x, self.y
            span = max(140.0, 110.0 + self._speed_kn * 10.0)
            s = max(min((W - 2 * pad) / span, (H - 2 * pad) / span), 0.01)
            if self._first:
                self.scale = s
                self._render_psi = self.psi
                self._first = False
            else:
                self.scale += (s - self.scale) * 0.14
                diff = _shortest_angle_diff_deg(self.psi, self._render_psi)
                self._render_psi = (self._render_psi + diff * 0.28) % 360.0
        else:
            span_x = span_y = 300.0
            s = max(min((W - 2 * pad) / span_x, (H - 2 * pad) / span_y), 0.01)
            if self._first:
                self.scale, self.cx, self.cy = s, cx, cy
                self._render_psi = self.psi
                self._first = False
            else:
                a = 0.20
                self.scale += (s - self.scale) * a
                self.cx += (cx - self.cx) * a
                self.cy += (cy - self.cy) * a
                self._render_psi = self.psi

    def _nice_step(self, target_px):
        raw = target_px / max(self.scale, 1e-9)
        for v in (1, 2, 5, 10, 20, 25, 50, 100, 200, 250, 500, 1000, 2000,
                  2500, 5000, 10000, 20000, 50000, 100000):
            if v >= raw:
                return float(v)
        return 200000.0

    def paintEvent(self, ev):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        W = max(self.width(), 120)
        H = max(self.height(), 120)
        clip = QPainterPath()
        clip.addRoundedRect(QRectF(0, 0, W, H), 18, 18)
        p.setClipPath(clip)
        g = QLinearGradient(0, 0, 0, H)
        g.setColorAt(0.0, QColor("#FFFFFF"))
        g.setColorAt(1.0, QColor("#F8F4FF"))
        p.fillRect(QRectF(0, 0, W, H), QBrush(g))
        self._update_view(W, H)

        p.save()
        if self.view_mode == "first_person":
            ax, ay = self._fp_anchor(W, H)
            p.translate(ax, ay)
            p.rotate(-self._render_psi)
        else:
            p.translate(W / 2.0, H / 2.0)

        self._draw_grid(p, W, H)
        if self.map_mode and self.map_data is not None:
            self._draw_map_background(p)
        self._draw_trail(p, W, H)

        if self._host_model is not None:
            for idx, obs in enumerate(self._host_model.obstacle_ships):
                self._draw_obstacle_ship(p, obs, selected=(idx == self._selected_obs_idx))

        if self.autopilot_target is not None:
            self._draw_autopilot_target(p)

        self._draw_ship(p, W, H)
        p.restore()
        self._draw_vector_dial(p, W, H)
        self._draw_compass(p)
        self._draw_minimap(p, W, H)
        self._draw_scale(p, W, H)
        self._draw_bottom_toast(p, W, H)

    def _draw_vector_dial(self, p, W, H):
        cx, cy = W - 70.0, 70.0
        R = 50.0
        p.setPen(QPen(QColor(139, 111, 212, 80), 1))
        p.setBrush(QColor(255, 255, 255, 180))
        p.drawEllipse(QPointF(cx, cy), R, R)
        p.setPen(QPen(QColor(139, 111, 212, 50), 1, Qt.DashLine))
        p.drawLine(QPointF(cx - R + 12, cy), QPointF(cx + R - 12, cy))
        p.drawLine(QPointF(cx, cy - R + 12), QPointF(cx, cy + R - 12))
        angle_offset = -self._render_psi if self.view_mode == "first_person" else 0.0

        vcx, vcy = 0.0, 0.0
        c_disp_kn = 0.0
        if self.current_on and self.current_speed > 0:
            c_disp_kn = self.current_speed
            abs_rad = math.radians(self.current_dir)
            vcx = c_disp_kn * math.sin(abs_rad)
            vcy = c_disp_kn * math.cos(abs_rad)

        vwx, vwy = 0.0, 0.0
        w_disp_kn = 0.0
        if self.wind_on and self.wind_speed > 0:
            w_ms = self.wind_speed / KNOT
            w_disp_kn = (self.k_wind * max(self.wind_T, 1.0) * (w_ms ** 2)) * KNOT
            abs_rad = math.radians(self.wind_dir)
            vwx = w_disp_kn * math.sin(abs_rad)
            vwy = w_disp_kn * math.cos(abs_rad)

        vrx = vcx + vwx
        vry = vcy + vwy
        res_speed = math.hypot(vrx, vry)

        # 纯相对长度：圆盘固定，以当前三者中的最大值为满标尺，严格按比例缩放
        max_r = R * 0.82
        ref_max = max(c_disp_kn, w_disp_kn, res_speed)

        def rel_len(val: float) -> float:
            if val <= 1e-6 or ref_max <= 1e-6:
                return 0.0
            return max_r * (val / ref_max)

        if c_disp_kn > 1e-6:
            draw_angle = self.current_dir + angle_offset
            rad_draw = math.radians(draw_angle)
            self._draw_arrow(p, cx, cy, math.sin(rad_draw), -math.cos(rad_draw),
                             rel_len(c_disp_kn), QColor(86, 182, 194))

        if w_disp_kn > 1e-6:
            draw_angle = self.wind_dir + angle_offset
            rad_draw = math.radians(draw_angle)
            self._draw_arrow(p, cx, cy, math.sin(rad_draw), -math.cos(rad_draw),
                             rel_len(w_disp_kn), QColor(139, 111, 212))

        if res_speed > 1e-6:
            abs_angle = math.degrees(math.atan2(vrx, vry))
            draw_angle = abs_angle + angle_offset
            rad_draw = math.radians(draw_angle)
            self._draw_arrow(p, cx, cy, math.sin(rad_draw), -math.cos(rad_draw),
                             rel_len(res_speed), QColor(224, 108, 117))

        leg_x = cx - R - 92
        leg_y = cy - 24
        p.setFont(QFont("Microsoft YaHei", 8))
        self._draw_arrow(p, leg_x, leg_y, 1, 0, 10, QColor(86, 182, 194))
        p.setPen(QColor(86, 182, 194))
        p.drawText(QRectF(leg_x + 15, leg_y - 8, 52, 16), Qt.AlignLeft | Qt.AlignVCenter, "水流")

        self._draw_arrow(p, leg_x, leg_y + 20, 1, 0, 10, QColor(139, 111, 212))
        p.setPen(QColor(139, 111, 212))
        p.drawText(QRectF(leg_x + 15, leg_y + 12, 52, 16), Qt.AlignLeft | Qt.AlignVCenter, "风漂/风")

        self._draw_arrow(p, leg_x, leg_y + 40, 1, 0, 10, QColor(224, 108, 117))
        p.setPen(QColor(224, 108, 117))
        p.drawText(QRectF(leg_x + 15, leg_y + 32, 52, 16), Qt.AlignLeft | Qt.AlignVCenter, "合力")

        p.setFont(QFont("Microsoft YaHei", 7))
        val_x = leg_x + 56
        c_str = "{:.1f}".format(c_disp_kn) if self.current_on else "-"
        w_str = "{:.1f}/{:.1f}".format(w_disp_kn, self.wind_speed) if self.wind_on else "-"
        r_str = "{:.1f}".format(res_speed)

        p.setPen(QColor(86, 182, 194))
        p.drawText(QRectF(val_x, leg_y - 8, 48, 16), Qt.AlignLeft | Qt.AlignVCenter, c_str)
        p.setPen(QColor(139, 111, 212))
        p.drawText(QRectF(val_x, leg_y + 12, 48, 16), Qt.AlignLeft | Qt.AlignVCenter, w_str)
        p.setPen(QColor(224, 108, 117))
        p.drawText(QRectF(val_x, leg_y + 32, 48, 16), Qt.AlignLeft | Qt.AlignVCenter, r_str)

        p.setPen(QColor(141, 133, 163))
        p.drawText(QRectF(leg_x, leg_y + 58, 105, 12),
                   Qt.AlignLeft | Qt.AlignVCenter, "单位: kn (漂/速)")

    def _draw_bottom_toast(self, p: QPainter, W: float, H: float):
        now = time.perf_counter()
        if not self._toast_text or now >= self._toast_expire_ts:
            return
        remaining = self._toast_expire_ts - now
        alpha = 1.0 if remaining > 0.45 else max(0.0, remaining / 0.45)

        p.save()
        p.setOpacity(alpha)
        font = QFont("Microsoft YaHei", 10, QFont.Bold)
        p.setFont(font)
        fm = p.fontMetrics()
        text_w = fm.horizontalAdvance(self._toast_text) + 34
        box_w = min(max(text_w, 180.0), W - 40.0)
        box_h = 36.0
        bx = (W - box_w) / 2.0
        by = H - box_h - 18.0

        rect = QRectF(bx, by, box_w, box_h)
        p.setPen(QPen(QColor(224, 92, 92, 220), 1.4))
        p.setBrush(QColor(42, 36, 56, 225))
        p.drawRoundedRect(rect, 18.0, 18.0)

        p.setPen(QColor("#FFFFFF"))
        p.drawText(rect, Qt.AlignCenter, self._toast_text)
        p.restore()

    def _draw_grid(self, p, W, H):
        step = self._nice_step(76)
        span = max(W, H) * 2.0 / max(self.scale, 1e-9)
        x0 = self.cx - span
        x1 = self.cx + span
        y0 = self.cy - span
        y1 = self.cy + span
        span_px = math.hypot(W, H) * 1.5
        p.setPen(QPen(QColor(139, 111, 212, 26), 1))
        for k in range(int(math.floor(x0 / step)),
                       int(math.ceil(x1 / step)) + 1):
            sx = (k * step - self.cx) * self.scale
            p.drawLine(QPointF(sx, -span_px), QPointF(sx, span_px))
        for k in range(int(math.floor(y0 / step)),
                       int(math.ceil(y1 / step)) + 1):
            sy = -(k * step - self.cy) * self.scale
            p.drawLine(QPointF(-span_px, sy), QPointF(span_px, sy))
        ox = (0.0 - self.cx) * self.scale
        oy = -(0.0 - self.cy) * self.scale
        if -span_px < ox < span_px and -span_px < oy < span_px:
            pen = QPen(QColor(139, 111, 212, 65), 1, Qt.DashLine)
            p.setPen(pen)
            p.drawLine(QPointF(ox, -span_px), QPointF(ox, span_px))
            p.drawLine(QPointF(-span_px, oy), QPointF(span_px, oy))

    def _draw_autopilot_target(self, p):
        tx, ty = self.autopilot_target
        s = self.scale
        px = (tx - self.cx) * s
        py = -(ty - self.cy) * s
        sx = (self.x - self.cx) * s
        sy = -(self.y - self.cy) * s
        p.setPen(QPen(QColor(255, 140, 0, 150), 1.4, Qt.DashLine))
        p.setBrush(Qt.NoBrush)
        p.drawLine(QPointF(sx, sy), QPointF(px, py))
        p.setPen(QPen(C_END, 1.6))
        p.setBrush(QColor(255, 240, 220, 200))
        p.drawEllipse(QPointF(px, py), 5, 5)
        p.setPen(QPen(C_END, 1.0))
        p.drawLine(QPointF(px - 5, py), QPointF(px + 5, py))
        p.drawLine(QPointF(px, py - 5), QPointF(px, py + 5))

    def _draw_map_background(self, p):
        if not self.map_data:
            return
        s = self.scale
        b = self.map_data.bbox()
        sx0 = (b[0] - self.cx) * s
        sy0 = -(b[3] - self.cy) * s
        sx1 = (b[1] - self.cx) * s
        sy1 = -(b[2] - self.cy) * s
        p.setPen(QPen(QColor(139, 111, 212, 90), 1.5, Qt.DashLine))
        p.setBrush(QColor(183, 156, 240, 15))
        p.drawRect(QRectF(sx0, sy0, sx1 - sx0, sy1 - sy0))

        if len(self.map_data.route) > 1:
            path = QPainterPath()
            for i, (wx, wy) in enumerate(self.map_data.route):
                px = (wx - self.cx) * s
                py = -(wy - self.cy) * s
                if i == 0:
                    path.moveTo(px, py)
                else:
                    path.lineTo(px, py)
            pen = QPen(QColor(90, 170, 230, 220), 1.8, Qt.DashLine)
            pen.setDashPattern([6, 4])
            pen.setCapStyle(Qt.RoundCap)
            pen.setJoinStyle(Qt.RoundJoin)
            p.setPen(pen)
            p.setBrush(Qt.NoBrush)
            p.drawPath(path)

        if self.map_data.start_pos:
            wx, wy = self.map_data.start_pos
            px = (wx - self.cx) * s
            py = -(wy - self.cy) * s
            rad = math.radians(self.map_data.start_heading)
            dx, dy = math.sin(rad), -math.cos(rad)
            ex, ey = px + dx * 20, py + dy * 20
            p.setPen(QPen(QColor(56, 178, 121), 1.8, Qt.SolidLine, Qt.RoundCap))
            p.drawLine(QPointF(px, py), QPointF(ex, ey))
            head_len = 6
            head_w = 3
            arx, ary = -dy, dx
            hx1 = ex - dx * head_len + arx * head_w
            hy1 = ey - dy * head_len + ary * head_w
            hx2 = ex - dx * head_len - arx * head_w
            hy2 = ey - dy * head_len - ary * head_w
            p.setBrush(QColor(56, 178, 121))
            p.setPen(Qt.NoPen)
            p.drawPolygon(QPolygonF([QPointF(ex, ey), QPointF(hx1, hy1), QPointF(hx2, hy2)]))
            p.setPen(QPen(QColor(56, 178, 121), 1.5))
            p.setBrush(QColor(255, 255, 255))
            p.drawEllipse(QPointF(px, py), 5, 5)
            p.setPen(QColor(56, 178, 121))
            p.setFont(QFont("Microsoft YaHei", 8, QFont.Bold))
            p.drawText(QRectF(px + 7, py - 8, 50, 16), Qt.AlignLeft | Qt.AlignVCenter, "起点")

        for i, (wx, wy, label) in enumerate(self.map_data.waypoints):
            px = (wx - self.cx) * s
            py = -(wy - self.cy) * s
            is_end = (i == self.map_data.end_waypoint)
            if is_end:
                p.setPen(QPen(C_END, 1.8))
                p.setBrush(C_END_FILL)
                p.drawEllipse(QPointF(px, py), 7, 7)
                p.setPen(QPen(C_END, 1.2))
                p.drawLine(QPointF(px - 7, py), QPointF(px + 7, py))
                p.drawLine(QPointF(px, py - 7), QPointF(px, py + 7))
            p.setPen(QPen(QColor(224, 108, 117), 1.5))
            p.setBrush(QColor(255, 200, 200))
            p.drawEllipse(QPointF(px, py), 4, 4)
            p.setPen(QColor(C_INK))
            p.setFont(QFont("Microsoft YaHei", 8))
            txt = label + ("  ⚑终点" if is_end else "")
            p.drawText(QRectF(px + 7, py - 8, 110, 16),
                       Qt.AlignLeft | Qt.AlignVCenter, txt)

    def _draw_trail(self, p, W, H):
        pts = self.trail
        n = len(pts)
        if n < 2:
            return
        k = max(1, n // 1500)
        s = self.scale
        path = QPainterPath()
        first = True
        for i in range(0, n, k):
            wx, wy = pts[i]
            sx = (wx - self.cx) * s
            sy = -(wy - self.cy) * s
            if first:
                path.moveTo(sx, sy)
                first = False
            else:
                path.lineTo(sx, sy)
        wx, wy = pts[-1]
        path.lineTo((wx - self.cx) * s, -(wy - self.cy) * s)
        pen = QPen(QColor(139, 111, 212, 205), 2.2)
        pen.setCapStyle(Qt.RoundCap)
        pen.setJoinStyle(Qt.RoundJoin)
        p.setPen(pen)
        p.setBrush(Qt.NoBrush)
        p.drawPath(path)

    def _draw_ship(self, p, W, H):
        s = self.scale
        is_nav_up = (self.view_mode == "first_person")
        if is_nav_up:
            # 头朝上导航模式：船体在旋转原点 (0,0)，船头严格指向正上方 (0 rad)
            sx, sy = 0.0, 0.0
            psi_rad = math.radians(self._render_psi)
        else:
            sx = (self.x - self.cx) * s
            sy = -(self.y - self.cy) * s
            psi_rad = math.radians(self.psi)
        sp, cp = math.sin(psi_rad), math.cos(psi_rad)

        def tp(lx, ly):
            return QPointF(sx + lx * sp + ly * cp, sy - lx * cp + ly * sp)

        # 底部光晕
        rg = QRadialGradient(QPointF(sx, sy), 38.0 if is_nav_up else 32.0)
        rg.setColorAt(0.0, QColor(139, 111, 212, 95))
        rg.setColorAt(1.0, QColor(139, 111, 212, 0))
        p.setPen(Qt.NoPen)
        p.setBrush(QBrush(rg))
        p.drawEllipse(QPointF(sx, sy), 38.0 if is_nav_up else 32.0, 38.0 if is_nav_up else 32.0)

        if is_nav_up:
            # 手机导航“头朝上”前向导引锥与正前方航向线
            cone = QPolygonF([
                tp(0, 0),
                tp(78, -26),
                tp(78, 26),
            ])
            cg = QLinearGradient(tp(0, 0), tp(78, 0))
            cg.setColorAt(0.0, QColor(139, 111, 212, 65))
            cg.setColorAt(1.0, QColor(139, 111, 212, 0))
            p.setPen(Qt.NoPen)
            p.setBrush(QBrush(cg))
            p.drawPolygon(cone)

            p.setPen(QPen(QColor(110, 82, 190, 165), 1.8, Qt.DashLine))
            p.drawLine(tp(14, 0), tp(82, 0))

            # 鲜明导航船头箭头（锐利船首 + 两侧舷翼 + 内凹船尾）
            poly = QPolygonF([
                tp(19.0, 0.0),     # 锐利船首尖端（指向正上方）
                tp(-10.0, 9.5),    # 右舷后角
                tp(-4.5, 0.0),     # 船尾内凹中心
                tp(-10.0, -9.5),   # 左舷后角
            ])
        else:
            p.setPen(QPen(QColor(139, 111, 212, 115), 1.5, Qt.DashLine))
            p.drawLine(QPointF(sx, sy), tp(62, 0))
            poly = QPolygonF([tp(15, 0), tp(-9, 8.0), tp(-4.5, 0), tp(-9, -8.0)])

        lg = QLinearGradient(tp(-10, 0), tp(19, 0))
        lg.setColorAt(0.0, QColor(C_ACCENT2))
        lg.setColorAt(1.0, QColor("#6E52BE" if is_nav_up else C_ACCENT))
        p.setBrush(QBrush(lg))
        p.setPen(QPen(QColor(255, 255, 255), 2.0 if is_nav_up else 1.8))
        p.drawPolygon(poly)

        # 船首高亮指示点，清晰标示船头方向
        p.setPen(Qt.NoPen)
        p.setBrush(QColor("#FFFFFF"))
        p.drawEllipse(tp(15.5 if is_nav_up else 11.5, 0.0), 2.4, 2.4)

    def _draw_obstacle_ship(self, p, obs: ObstacleShip, selected: bool = False):
        sx, sy, psi_deg = self._obs_to_screen(obs)
        # 屏幕尺寸随缩放适度放大，同时保留最小可视尺寸，避免缩小时看不清
        length_px = max(16.0, min(42.0, obs.length_m * self.scale))
        half_w_px = max(4.5, length_px * 0.24)
        poly = make_hex_ship_polygon(sx, sy, psi_deg, length=length_px, half_width=half_w_px)

        if selected:
            p.setPen(QPen(QColor(255, 193, 7, 220), 2.0, Qt.DashLine))
            p.setBrush(QColor(255, 235, 150, 55))
            p.drawEllipse(QPointF(sx, sy), length_px * 0.72, length_px * 0.72)

        p.setPen(QPen(C_OBSTACLE_BORDER, 1.5))
        p.setBrush(C_OBSTACLE_FILL)
        p.drawPolygon(poly)

        # 绘制船头方向线，方便观察游走/设定的航向
        rad = math.radians(psi_deg)
        dx, dy = math.sin(rad), -math.cos(rad)
        head_len = length_px * 0.85
        p.setPen(QPen(C_OBSTACLE_BORDER, 1.4, Qt.DotLine))
        p.drawLine(QPointF(sx, sy), QPointF(sx + dx * head_len, sy + dy * head_len))


    def _draw_arrow(self, p, cx, cy, dx, dy, length, color):
        if length < 1e-3:
            return
        ex = cx + dx * length
        ey = cy + dy * length
        p.setPen(QPen(color, 2.2, Qt.SolidLine, Qt.RoundCap))
        p.drawLine(QPointF(cx, cy), QPointF(ex, ey))
        head_len = 7.0
        head_w = 4.0
        px, py = -dy, dx
        hx1 = ex - dx * head_len + px * head_w
        hy1 = ey - dy * head_len + py * head_w
        hx2 = ex - dx * head_len - px * head_w
        hy2 = ey - dy * head_len - py * head_w
        poly = QPolygonF([QPointF(ex, ey), QPointF(hx1, hy1), QPointF(hx2, hy2)])
        p.setBrush(color)
        p.setPen(Qt.NoPen)
        p.drawPolygon(poly)

    def _draw_compass(self, p):
        cx, cy = 40.0, 195.0
        p.setPen(QPen(QColor(139, 111, 212, 95), 1.2))
        p.setBrush(QColor(255, 255, 255, 160))
        p.drawEllipse(QPointF(cx, cy), 14, 14)
        p.save()
        p.translate(cx, cy)
        if self.view_mode == "first_person":
            p.rotate(-self._render_psi)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(C_ACCENT))
        p.drawPolygon(QPolygonF([QPointF(0, -10), QPointF(-3.5, 2), QPointF(3.5, 2)]))
        p.setBrush(QColor(139, 111, 212, 90))
        p.drawPolygon(QPolygonF([QPointF(0, 10), QPointF(-3.5, 2), QPointF(3.5, 2)]))
        p.restore()

    def _draw_minimap(self, p, W, H):
        mw, mh = 150.0, 150.0
        mx, my = 20.0, 20.0
        p.setPen(QPen(QColor(139, 111, 212, 80), 1))
        p.setBrush(QColor(255, 255, 255, 200))
        p.drawRoundedRect(QRectF(mx, my, mw, mh), 12, 12)
        if self.map_mode and self.map_data is not None:
            b = self.map_data.bbox()
            span_x = max(b[1] - b[0], 1.0)
            span_y = max(b[3] - b[2], 1.0)
            bcx, bcy = (b[0] + b[1]) / 2.0, (b[2] + b[3]) / 2.0
            pad = 15.0
            m_scale = min((mw - 2 * pad) / span_x, (mh - 2 * pad) / span_y)
            p.save()
            clip = QPainterPath()
            clip.addRoundedRect(QRectF(mx, my, mw, mh), 12, 12)
            p.setClipPath(clip)
            mr = QRectF(
                mx + mw / 2.0 - span_x * m_scale / 2.0,
                my + mh / 2.0 - span_y * m_scale / 2.0,
                span_x * m_scale,
                span_y * m_scale
            )
            p.setPen(QPen(QColor(139, 111, 212, 50), 1))
            p.setBrush(QColor(248, 244, 255, 100))
            p.drawRect(mr)
            if len(self.map_data.route) > 1:
                path = QPainterPath()
                for i, (wx, wy) in enumerate(self.map_data.route):
                    sx = mx + mw / 2.0 + (wx - bcx) * m_scale
                    sy = my + mh / 2.0 - (wy - bcy) * m_scale
                    if i == 0:
                        path.moveTo(sx, sy)
                    else:
                        path.lineTo(sx, sy)
                pen = QPen(QColor(90, 170, 230, 200), 1.0, Qt.DashLine)
                pen.setDashPattern([3, 2])
                p.setPen(pen)
                p.setBrush(Qt.NoBrush)
                p.drawPath(path)
            for i, (wx, wy, _) in enumerate(self.map_data.waypoints):
                sx = mx + mw / 2.0 + (wx - bcx) * m_scale
                sy = my + mh / 2.0 - (wy - bcy) * m_scale
                if i == self.map_data.end_waypoint:
                    p.setPen(Qt.NoPen)
                    p.setBrush(C_END)
                    p.drawEllipse(QPointF(sx, sy), 3.2, 3.2)
                else:
                    p.setPen(Qt.NoPen)
                    p.setBrush(QColor(224, 108, 117))
                    p.drawEllipse(QPointF(sx, sy), 2.0, 2.0)
            sx = mx + mw / 2.0 + (self.map_data.start_pos[0] - bcx) * m_scale
            sy = my + mh / 2.0 - (self.map_data.start_pos[1] - bcy) * m_scale
            p.setBrush(QColor(56, 178, 121))
            p.drawEllipse(QPointF(sx, sy), 2.5, 2.5)
            rad = math.radians(self.map_data.start_heading)
            dx, dy = math.sin(rad), -math.cos(rad)
            p.setPen(QPen(QColor(56, 178, 121), 1.2))
            p.drawLine(QPointF(sx, sy), QPointF(sx + dx * 8, sy + dy * 8))

            n_pts = len(self.trail)
            if n_pts > 1:
                step_k = max(1, n_pts // 500)
                t_path = QPainterPath()
                first = True
                for i in range(0, n_pts, step_k):
                    wx, wy = self.trail[i]
                    sx = mx + mw / 2.0 + (wx - bcx) * m_scale
                    sy = my + mh / 2.0 - (wy - bcy) * m_scale
                    if first:
                        t_path.moveTo(sx, sy)
                        first = False
                    else:
                        t_path.lineTo(sx, sy)
                wx, wy = self.trail[-1]
                t_path.lineTo(mx + mw / 2.0 + (wx - bcx) * m_scale,
                              my + mh / 2.0 - (wy - bcy) * m_scale)
                p.setPen(QPen(QColor(139, 111, 212, 180), 1.2))
                p.setBrush(Qt.NoBrush)
                p.drawPath(t_path)

            if self._host_model is not None:
                for obs in self._host_model.obstacle_ships:
                    sx = mx + mw / 2.0 + (obs.x - bcx) * m_scale
                    sy = my + mh / 2.0 - (obs.y - bcy) * m_scale
                    p.setPen(Qt.NoPen)
                    p.setBrush(C_OBSTACLE_BORDER)
                    p.drawEllipse(QPointF(sx, sy), 2.4, 2.4)

            hx = mx + mw / 2.0 + (self.x - bcx) * m_scale
            hy = my + mh / 2.0 - (self.y - bcy) * m_scale
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(255, 80, 80))
            p.drawEllipse(QPointF(hx, hy), 3.5, 3.5)
            p.restore()
            p.setPen(QColor(C_INK_FNT))
            p.setFont(QFont("Microsoft YaHei", 8))
            p.drawText(QRectF(mx, my + mh - 18, mw, 15), Qt.AlignHCenter, "总地图")
        else:
            b = self.bbox
            span_x = max(b[1] - b[0], 120.0)
            span_y = max(b[3] - b[2], 120.0)
            bcx, bcy = (b[0] + b[1]) / 2.0, (b[2] + b[3]) / 2.0
            pad = 15.0
            m_scale = max(min((mw - 2 * pad) / span_x, (mh - 2 * pad) / span_y), 0.0001)
            p.save()
            clip = QPainterPath()
            clip.addRoundedRect(QRectF(mx, my, mw, mh), 12, 12)
            p.setClipPath(clip)
            n_pts = len(self.trail)
            if n_pts > 1:
                step_k = max(1, n_pts // 500)
                path = QPainterPath()
                first = True
                for i in range(0, n_pts, step_k):
                    wx, wy = self.trail[i]
                    sx = mx + mw / 2.0 + (wx - bcx) * m_scale
                    sy = my + mh / 2.0 - (wy - bcy) * m_scale
                    if first:
                        path.moveTo(sx, sy)
                        first = False
                    else:
                        path.lineTo(sx, sy)
                wx, wy = self.trail[-1]
                path.lineTo(mx + mw / 2.0 + (wx - bcx) * m_scale,
                            my + mh / 2.0 - (wy - bcy) * m_scale)
                p.setPen(QPen(QColor(139, 111, 212, 100), 1.2))
                p.setBrush(Qt.NoBrush)
                p.drawPath(path)

            if self._host_model is not None:
                for obs in self._host_model.obstacle_ships:
                    sx = mx + mw / 2.0 + (obs.x - bcx) * m_scale
                    sy = my + mh / 2.0 - (obs.y - bcy) * m_scale
                    p.setPen(Qt.NoPen)
                    p.setBrush(C_OBSTACLE_BORDER)
                    p.drawEllipse(QPointF(sx, sy), 2.4, 2.4)

            hx = mx + mw / 2.0 + (self.x - bcx) * m_scale
            hy = my + mh / 2.0 - (self.y - bcy) * m_scale
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(255, 80, 80))
            p.drawEllipse(QPointF(hx, hy), 3.5, 3.5)
            p.restore()
            p.setPen(QColor(C_INK_FNT))
            p.setFont(QFont("Microsoft YaHei", 8))
            p.drawText(QRectF(mx, my + mh - 18, mw, 15), Qt.AlignHCenter, "总轨迹图")

    def _draw_scale(self, p, W, H):
        step = self._nice_step(96)
        px = step * self.scale
        guard = 0
        while px > 180 and guard < 20:
            step /= 2.0
            px = step * self.scale
            guard += 1
        while px < 50 and guard < 40:
            step *= 2.0
            px = step * self.scale
            guard += 1
        bx, by = 26.0, H - 26.0
        p.setPen(QPen(QColor(C_INK_SOFT), 1.6))
        p.drawLine(QPointF(bx, by), QPointF(bx + px, by))
        p.drawLine(QPointF(bx, by - 5), QPointF(bx, by + 5))
        p.drawLine(QPointF(bx + px, by - 5), QPointF(bx + px, by + 5))
        txt = "{:.0f} m".format(step) if step < 1000 else "{:.0f} km".format(step / 1000)
        p.setPen(QColor(C_INK_FNT))
        p.setFont(QFont("Microsoft YaHei", 8))
        p.drawText(QRectF(bx, by - 26, 180, 18), Qt.AlignLeft | Qt.AlignVCenter, txt)


# ═════════════════════ 8. 主窗口 ═════════════════════
class EnvDialog(QDialog):
    def __init__(self, model, canvas, parent=None):
        super().__init__(parent)
        self.setWindowTitle("环境因素设置")
        self.setFixedSize(420, 340)
        self.model = model
        self.canvas = canvas
        
        lay = QVBoxLayout(self)
        lay.setContentsMargins(20, 20, 20, 20)
        lay.setSpacing(16)

        # ───── 水流设置 ─────
        c_row = QHBoxLayout()
        self.current_check = QCheckBox("水文")
        self.current_check.setObjectName("EnvCheck")
        self.current_check.setChecked(self.model.current_on)
        self.current_check.stateChanged.connect(self._update_model)
        
        self.current_speed_slider = HoverSlider()
        self.current_speed_slider.setRange(0, 50)
        self.current_speed_slider.setValue(int(self.model.current_speed * 10))
        self.current_speed_slider.valueChanged.connect(self._update_model)
        self.current_speed_label = QLabel("{:.1f} kn".format(self.model.current_speed))
        self.current_speed_label.setObjectName("ValuePill")
        self.current_speed_label.setFixedWidth(58)
        self.current_speed_label.setAlignment(Qt.AlignCenter)
        
        c_row.addWidget(self.current_check)
        c_row.addWidget(self.current_speed_slider, 1)
        c_row.addWidget(self.current_speed_label)
        lay.addLayout(c_row)

        c_dir_row = QHBoxLayout()
        c_dir_title = QLabel("水流方向")
        c_dir_title.setObjectName("FieldHelp")
        self.current_dir_slider = HoverSlider()
        self.current_dir_slider.setRange(0, 359)
        self.current_dir_slider.setValue(int(self.model.current_dir))
        self.current_dir_slider.valueChanged.connect(self._update_model)
        self.current_dir_val = QLabel("{:.0f}°".format(self.model.current_dir))
        self.current_dir_val.setObjectName("ValuePill")
        self.current_dir_val.setFixedWidth(58)
        self.current_dir_val.setAlignment(Qt.AlignCenter)
        c_dir_row.addWidget(c_dir_title)
        c_dir_row.addWidget(self.current_dir_slider, 1)
        c_dir_row.addWidget(self.current_dir_val)
        lay.addLayout(c_dir_row)

        # 分割线
        line = QWidget()
        line.setFixedHeight(1)
        line.setStyleSheet("background-color: #E9E2F8; margin: 10px 0;")
        lay.addWidget(line)

        # ───── 风设置 ─────
        w_row = QHBoxLayout()
        self.wind_check = QCheckBox("风")
        self.wind_check.setObjectName("EnvCheck")
        self.wind_check.setChecked(self.model.wind_on)
        self.wind_check.stateChanged.connect(self._update_model)
        
        self.wind_speed_slider = HoverSlider()
        self.wind_speed_slider.setRange(0, 100)
        self.wind_speed_slider.setValue(int(self.model.wind_speed * 10))
        self.wind_speed_slider.valueChanged.connect(self._update_model)
        self.wind_speed_label = QLabel("{:.1f} kn".format(self.model.wind_speed))
        self.wind_speed_label.setObjectName("ValuePill")
        self.wind_speed_label.setFixedWidth(58)
        self.wind_speed_label.setAlignment(Qt.AlignCenter)
        
        w_row.addWidget(self.wind_check)
        w_row.addWidget(self.wind_speed_slider, 1)
        w_row.addWidget(self.wind_speed_label)
        lay.addLayout(w_row)

        w_dir_row = QHBoxLayout()
        w_dir_title = QLabel("风向")
        w_dir_title.setObjectName("FieldHelp")
        self.wind_dir_slider = HoverSlider()
        self.wind_dir_slider.setRange(0, 359)
        self.wind_dir_slider.setValue(int(self.model.wind_dir))
        self.wind_dir_slider.valueChanged.connect(self._update_model)
        self.wind_dir_val = QLabel("{:.0f}°".format(self.model.wind_dir))
        self.wind_dir_val.setObjectName("ValuePill")
        self.wind_dir_val.setFixedWidth(58)
        self.wind_dir_val.setAlignment(Qt.AlignCenter)
        w_dir_row.addWidget(w_dir_title)
        w_dir_row.addWidget(self.wind_dir_slider, 1)
        w_dir_row.addWidget(self.wind_dir_val)
        lay.addLayout(w_dir_row)

        lay.addStretch(1)

        # 关闭按钮
        btn_close = QPushButton("✓OK")
        btn_close.setObjectName("Primary")
        btn_close.setCursor(Qt.PointingHandCursor)
        btn_close.clicked.connect(self.accept)
        lay.addWidget(btn_close)

    def _update_model(self):
        self.model.current_on = self.current_check.isChecked()
        self.model.current_speed = self.current_speed_slider.value() / 10.0
        self.model.current_dir = float(self.current_dir_slider.value())
        self.current_speed_label.setText("{:.1f} kn".format(self.model.current_speed))
        self.current_dir_val.setText("{:.0f}°".format(self.model.current_dir))

        self.model.wind_on = self.wind_check.isChecked()
        self.model.wind_speed = self.wind_speed_slider.value() / 10.0
        self.model.wind_dir = float(self.wind_dir_slider.value())
        self.wind_speed_label.setText("{:.1f} kn".format(self.model.wind_speed))
        self.wind_dir_val.setText("{:.0f}°".format(self.model.wind_dir))

        self.canvas.sync(self.model)
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("船舶航行模拟")
        self.resize(1230, 830)
        self.setMinimumSize(1040, 720)
        self.model = ShipModel()
        self.autopilot = Autopilot()
        self.running = True
        self.keys = set()
        self.time_scale = 1.0
        self._speed_kn = 0.0
        self._accum = 0.0
        self._last = time.perf_counter()
        self._last_collision_toast_ts = 0.0
        self._syncing = False
        self.env_box = None
        self.random_ship_check = None
        self.obstacle_count_spin = None
        self.drag_ship_token = None
        self.map_data = None
        self.map_mode = False

        self._build_ui()
        self.canvas.set_host_model(self.model)
        self.setStyleSheet(STYLE)
        for w in self.findChildren(QWidget):
            if isinstance(w, QSpinBox):
                continue          # 全量刷 NoFocus 会让 QSpinBox 只能点箭头、无法打字
            w.setFocusPolicy(Qt.NoFocus)
        self.setFocusPolicy(Qt.StrongFocus)

        self.timer = QTimer(self)
        self.timer.timeout.connect(self._tick)
        self.timer.start(33)

    def _build_ui(self):
        root = BackgroundWidget()
        self.setCentralWidget(root)
        outer = QVBoxLayout(root)
        outer.setContentsMargins(30, 16, 30, 22)
        outer.setSpacing(14)
        outer.addWidget(self._make_nav())
        head = QVBoxLayout()
        head.setSpacing(2)
        kicker = QLabel("SHIP DYNAMICS · NOMOTO / MMG")
        kicker.setObjectName("Kicker")
        title = QLabel("船舶运动仿真")
        title.setObjectName("Title")
        head.addWidget(kicker)
        head.addWidget(title)
        outer.addLayout(head)
        body = QHBoxLayout()
        body.setSpacing(18)
        body.addWidget(self._make_control_card())
        body.addWidget(self._make_preview_card(), 1)
        outer.addLayout(body, 1)

    def _make_nav(self):
        bar = GlassPanel(radius=18)
        bar.setFixedHeight(52)
        lay = QHBoxLayout(bar)
        lay.setContentsMargins(14, 6, 18, 6)
        lay.setSpacing(10)
        logo = QLabel("航")
        logo.setObjectName("Logo")
        logo.setFixedSize(32, 32)
        logo.setAlignment(Qt.AlignCenter)
        name = QLabel("by Steve_Alex")
        name.setObjectName("NavName")
        tag = QLabel("CJU · CHUANDIAN260318")
        tag.setObjectName("NavTag")
        lay.addWidget(logo)
        lay.addWidget(name)
        lay.addStretch(1)
        self.map_thumbnail = MapThumbnail()
        self.map_thumbnail.clicked.connect(self._toggle_map_mode)
        lay.addWidget(self.map_thumbnail)
        lay.addWidget(tag)
        return bar

    def _field_block(self, title, help_text, slider, value_label, help_visible=True):
        box = QWidget()
        v = QVBoxLayout(box)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(6)
        head = QHBoxLayout()
        head.setContentsMargins(0, 0, 0, 0)
        head.setSpacing(6)
        t = QLabel(title)
        t.setObjectName("FieldLabel")
        head.addWidget(t)
        head.addStretch(1)
        head.addWidget(value_label)
        v.addLayout(head)
        v.addWidget(slider)
        if help_text:
            if help_visible:
                h = QLabel(help_text)
                h.setObjectName("FieldHelp")
                h.setWordWrap(True)
                v.addWidget(h)
            else:
                box.setToolTip(help_text)
        return box

    def _make_control_card(self):
        card = GlassPanel(radius=26)
        card.setFixedWidth(486)
        lay = QVBoxLayout(card)
        lay.setContentsMargins(22, 20, 22, 20)
        lay.setSpacing(12)

        row1 = QHBoxLayout()
        row1.setSpacing(16)
        self.throttle_slider = HoverSlider()
        self.throttle_slider.setRange(0, 100)
        self.throttle_slider.setValue(0)
        self.throttle_slider.valueChanged.connect(self._on_throttle)
        self.throttle_label = QLabel("0 %")
        self.throttle_label.setObjectName("ValuePill")
        self.throttle_label.setAlignment(Qt.AlignCenter)
        self.throttle_label.setFixedWidth(58)
        row1.addWidget(self._field_block(
            "推进力（加速度）", "↑/↓ 或 W/S 调节，决定目标航速",
            self.throttle_slider, self.throttle_label), 1)

        self.rudder_slider = HoverSlider()
        self.rudder_slider.setObjectName("RudderSlider")
        self.rudder_slider.is_centered = True
        self.rudder_slider.setRange(-35, 35)
        self.rudder_slider.setValue(0)
        self.rudder_slider.valueChanged.connect(self._on_rudder)
        self.rudder_label = QLabel("+0°")
        self.rudder_label.setObjectName("ValuePill")
        self.rudder_label.setAlignment(Qt.AlignCenter)
        self.rudder_label.setFixedWidth(58)
        row1.addWidget(self._field_block(
            "舵角 δ", "←/→ 或 A/D 键控制左右舵，范围 ±35°",
            self.rudder_slider, self.rudder_label), 1)
        lay.addLayout(row1)

        mode_wrap = QWidget()
        mode_wrap.setObjectName("SegWrap")
        mode_wrap.setAttribute(Qt.WA_StyledBackground, True)
        mode_lay = QHBoxLayout(mode_wrap)
        mode_lay.setContentsMargins(4, 4, 4, 4)
        mode_lay.setSpacing(4)
        self.btn_mode_free = QPushButton("在无尽的大海上自由航行")
        self.btn_mode_map = QPushButton("自定义地图")
        self.mode_group = QButtonGroup(self)
        for b in (self.btn_mode_free, self.btn_mode_map):
            b.setCheckable(True)
            b.setObjectName("SegBtn")
            b.setCursor(Qt.PointingHandCursor)
            self.mode_group.addButton(b)
            mode_lay.addWidget(b)
        self.btn_mode_free.setChecked(True)
        self.btn_mode_map.setEnabled(False)
        self.btn_mode_free.clicked.connect(lambda: self._set_nav_mode(False))
        self.btn_mode_map.clicked.connect(lambda: self._set_nav_mode(True))
        mbox = QWidget()
        mv = QVBoxLayout(mbox)
        mv.setContentsMargins(0, 0, 0, 0)
        mv.setSpacing(6)
        mt = QLabel("航行模式")
        mt.setObjectName("FieldLabel")
        mv.addWidget(mt)
        mv.addWidget(mode_wrap)
        lay.addWidget(mbox)

        seg_wrap = QWidget()
        seg_wrap.setObjectName("SegWrap")
        seg_wrap.setAttribute(Qt.WA_StyledBackground, True)
        seg_lay = QHBoxLayout(seg_wrap)
        seg_lay.setContentsMargins(4, 4, 4, 4)
        seg_lay.setSpacing(4)
        self.btn_nomoto = QPushButton("Nomoto")
        self.btn_mmg = QPushButton("MMG")
        grp = QButtonGroup(self)
        for b in (self.btn_nomoto, self.btn_mmg):
            b.setCheckable(True)
            b.setObjectName("SegBtn")
            b.setCursor(Qt.PointingHandCursor)
            grp.addButton(b)
            seg_lay.addWidget(b)
        self.btn_nomoto.setChecked(True)
        self.btn_nomoto.clicked.connect(lambda: self._set_model("Nomoto"))
        self.btn_mmg.clicked.connect(lambda: self._set_model("MMG"))
        mbox2 = QWidget()
        mv2 = QVBoxLayout(mbox2)
        mv2.setContentsMargins(0, 0, 0, 0)
        mv2.setSpacing(6)
        mt2 = QLabel("运动模型")
        mt2.setObjectName("FieldLabel")
        mv2.addWidget(mt2)
        mv2.addWidget(seg_wrap)
        lay.addWidget(mbox2)

        # ───── 干扰船只控件（直接从原折叠框移出） ─────
        obs_row = QHBoxLayout()
        obs_row.setSpacing(8)
        self.random_ship_check = QCheckBox("其他船")
        self.random_ship_check.setObjectName("EnvCheck")
        self.random_ship_check.setCursor(Qt.PointingHandCursor)
        self.random_ship_check.stateChanged.connect(self._on_random_ship_toggle)

        lbl_obs = QLabel("总数:")
        lbl_obs.setObjectName("FieldHelp")
        self.obstacle_count_spin = QSpinBox()
        self.obstacle_count_spin.setRange(0, 50)
        self.obstacle_count_spin.setValue(5)
        self.obstacle_count_spin.setFixedWidth(68)
        self.obstacle_count_spin.valueChanged.connect(self._on_random_ship_count_change)

        self.drag_ship_token = DraggableShipToken()
        obs_row.addWidget(self.random_ship_check)
        obs_row.addWidget(lbl_obs)
        obs_row.addWidget(self.obstacle_count_spin)
        obs_row.addStretch(1)
        obs_row.addWidget(self.drag_ship_token)
        lay.addLayout(obs_row)

        tip_label = QLabel("提示：拖放船只放下即静止；右键拖动设航向后直线移动；右键双击删除")
        tip_label.setObjectName("FieldHelp")
        tip_label.setWordWrap(True)
        lay.addWidget(tip_label)

        # ───── 环境设置按钮 ─────
        env_row = QHBoxLayout()
        self.btn_env = QPushButton("🌊  环境因素设置")
        self.btn_env.setObjectName("Ghost")
        self.btn_env.setCursor(Qt.PointingHandCursor)
        self.btn_env.clicked.connect(self._open_env_dialog)
        env_row.addWidget(self.btn_env)
        lay.addLayout(env_row)
        
        # 下面接着原本的 K, T, 倍速控件 (保持原样)

        row2 = QHBoxLayout()
        row2.setSpacing(14)
        self.k_slider = HoverSlider()
        self.k_slider.setRange(2, 30)
        self.k_slider.setValue(8)
        self.k_slider.valueChanged.connect(self._on_k)
        self.k_label = QLabel("0.08")
        self.k_label.setObjectName("ValuePill")
        self.k_label.setAlignment(Qt.AlignCenter)
        self.k_label.setFixedWidth(52)
        row2.addWidget(self._field_block(
            "K", "旋回性指数，越大转舵响应越灵敏（1/s）",
            self.k_slider, self.k_label, help_visible=False), 1)

        self.t_slider = HoverSlider()
        self.t_slider.setRange(4, 30)
        self.t_slider.setValue(12)
        self.t_slider.valueChanged.connect(self._on_t)
        self.t_label = QLabel("12 s")
        self.t_label.setObjectName("ValuePill")
        self.t_label.setAlignment(Qt.AlignCenter)
        self.t_label.setFixedWidth(52)
        row2.addWidget(self._field_block(
            "T", "追随性指数，越大转艏越迟钝、越平稳（s）",
            self.t_slider, self.t_label, help_visible=False), 1)

        self.speed_slider = HoverSlider()
        self.speed_slider.setRange(1, 10)
        self.speed_slider.setValue(2)
        self.speed_slider.valueChanged.connect(self._on_speed)
        self.speed_label = QLabel("1.0×")
        self.speed_label.setObjectName("ValuePill")
        self.speed_label.setAlignment(Qt.AlignCenter)
        self.speed_label.setFixedWidth(52)
        row2.addWidget(self._field_block(
            "倍速", "固定步长 Δt = 0.1 s，倍速仅改变推进速率",
            self.speed_slider, self.speed_label, help_visible=False), 1)
        lay.addLayout(row2)
        lay.addStretch(1)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(12)
        self.btn_run = QPushButton("⏸暂停")
        self.btn_run.setObjectName("Primary")
        self.btn_run.setCursor(Qt.PointingHandCursor)
        self.btn_run.clicked.connect(self._toggle_run)
        self.btn_reset = QPushButton("↺ 回到原点（初始状态）")
        self.btn_reset.setObjectName("Ghost")
        self.btn_reset.setCursor(Qt.PointingHandCursor)
        self.btn_reset.clicked.connect(self._reset)
        btn_row.addWidget(self.btn_run, 1)
        btn_row.addWidget(self.btn_reset, 1)
        lay.addLayout(btn_row)

        map_row = QHBoxLayout()
        map_row.setSpacing(12)
        self.btn_map = QPushButton("🗺点这里手绘一张地图")
        self.btn_map.setObjectName("Ghost")
        self.btn_map.setCursor(Qt.PointingHandCursor)
        self.btn_map.clicked.connect(self._open_map_editor)
        map_row.addWidget(self.btn_map, 1)
        self.btn_autopilot = QPushButton("🧭自动航行")
        self.btn_autopilot.setObjectName("Ghost")
        self.btn_autopilot.setCheckable(True)
        self.btn_autopilot.setCursor(Qt.PointingHandCursor)
        self.btn_autopilot.clicked.connect(self._toggle_autopilot)
        map_row.addWidget(self.btn_autopilot, 1)
        lay.addLayout(map_row)

        hint = QLabel("W/S 或 ↑/↓ 推进力（加速度）  ·  A/D 或 ←/→ 操舵  ·  空格 暂停")
        hint.setObjectName("FieldHelp")
        hint.setAlignment(Qt.AlignCenter)
        lay.addWidget(hint)
        return card

    def _current_spawn_context(self):
        bbox = self.map_data.bbox() if (self.map_mode and self.map_data is not None) else None
        center = (self.canvas.cx, self.canvas.cy)
        return bbox, center

    def _on_random_ship_toggle(self, state):
        enabled = (state == Qt.Checked)
        self.model.random_ships_enabled = enabled
        self.model.random_ship_target_total = self.obstacle_count_spin.value()
        bbox, center = self._current_spawn_context()
        self.model.sync_random_ships_population(map_bbox=bbox, center_hint=center)
        self.canvas.sync(self.model)

    def _on_random_ship_count_change(self, val):
        self.model.random_ship_target_total = int(val)
        if self.model.random_ships_enabled:
            bbox, center = self._current_spawn_context()
            self.model.sync_random_ships_population(map_bbox=bbox, center_hint=center)
            self.canvas.sync(self.model)

    def _make_preview_card(self):
        card = GlassPanel(radius=26)
        lay = QVBoxLayout(card)
        lay.setContentsMargins(20, 20, 20, 18)
        lay.setSpacing(14)
        self.canvas = ShipCanvas()
        lay.addWidget(self.canvas, 1)

        strip = QWidget()
        strip.setObjectName("Readout")
        strip.setAttribute(Qt.WA_StyledBackground, True)
        grid = QHBoxLayout(strip)
        grid.setContentsMargins(14, 10, 14, 10)
        grid.setSpacing(0)

        def item(title):
            w = QWidget()
            v = QVBoxLayout(w)
            v.setContentsMargins(0, 0, 0, 0)
            v.setSpacing(1)
            t = QLabel(title)
            t.setObjectName("ReadTitle")
            t.setAlignment(Qt.AlignCenter)
            val = QLabel("—")
            val.setObjectName("ReadValue")
            val.setAlignment(Qt.AlignCenter)
            v.addWidget(t)
            v.addWidget(val)
            return w, val

        self.rv_x, self.rv_x_val = item("x (m)")
        grid.addWidget(self.rv_x, 1)
        self.rv_y, self.rv_y_val = item("y (m)")
        grid.addWidget(self.rv_y, 1)
        self.rv_u, self.rv_u_val = item("航速 u (kn)")
        grid.addWidget(self.rv_u, 1)
        self.rv_psi, self.rv_psi_val = item("航向 ψ (°)")
        grid.addWidget(self.rv_psi, 1)
        self.rv_d, self.rv_d_val = item("舵角 δ (°)")
        grid.addWidget(self.rv_d, 1)
        self.rv_t, self.rv_t_val = item("航行总时间 t (s)")
        grid.addWidget(self.rv_t, 1)
        lay.addWidget(strip)

        # ───── 底部按钮行 ─────
        row = QHBoxLayout()
        row.setSpacing(12)
        
        # 视角切换按钮（保留）
        self.btn_view = QPushButton("第三人称视角: 正北朝上")
        self.btn_view.setObjectName("Primary")
        self.btn_view.setCursor(Qt.PointingHandCursor)
        self.btn_view.clicked.connect(self._toggle_view)
        row.addWidget(self.btn_view, 1) # 注意这里的 1，表示它占满整行
        
        lay.addLayout(row)
        return card
    
    def _set_nav_mode(self, is_map):
        if is_map and self.map_data is None:
            self.btn_mode_free.setChecked(True)     # 别让按钮亮着却没真切过去
            return
        if self.map_mode == is_map:
            (self.btn_mode_map if is_map else self.btn_mode_free).setChecked(True)
            return
        self.map_mode = is_map
        self.btn_mode_free.setChecked(not is_map)
        self.btn_mode_map.setChecked(is_map)
        self.map_thumbnail.set_active(is_map)
        self.canvas.set_map_mode(is_map, self.map_data)
        if not is_map:
            self.autopilot.enabled = False
            self.btn_autopilot.setChecked(False)
            self.btn_autopilot.setText("🧭自动航行")
            self.canvas.set_autopilot_target(None)
            self.model.reset()
            self._accum = 0.0
            self.canvas.reset_view()
            self._set_throttle(0.0)
            self._set_rudder(0.0)
            self.model.sync_random_ships_population(None, (0.0, 0.0))
            self.canvas.sync(self.model)
        else:
            if self.map_data:
                self.autopilot.enabled = False
                self.btn_autopilot.setChecked(False)
                self.btn_autopilot.setText("🧭自动航行")
                self.canvas.set_autopilot_target(None)
                self.model.set_pose(self.map_data.start_pos[0],
                                    self.map_data.start_pos[1],
                                    self.map_data.start_heading)
                self._accum = 0.0
                self.canvas.reset_view()
                self._set_throttle(0.0)
                self._set_rudder(0.0)
                self.model.sync_random_ships_population(self.map_data.bbox(), self.map_data.start_pos)
                self.canvas.sync(self.model)

    def _open_env_dialog(self):
        dlg = EnvDialog(self.model, self.canvas, self)
        dlg.exec_()

    def _open_map_editor(self):
        if self.autopilot.enabled:
            self.autopilot.enabled = False
            self.btn_autopilot.setChecked(False)
            self.btn_autopilot.setText("🧭自动航行")
            self.canvas.set_autopilot_target(None)
        dlg = MapEditorDialog(self)
        if dlg.exec() == QDialog.Accepted and dlg.map_data is not None:
            self.map_data = dlg.map_data
            self.btn_mode_map.setEnabled(True)
            self.map_thumbnail.set_map(self.map_data)
            self.model.set_pose(self.map_data.start_pos[0],
                                self.map_data.start_pos[1],
                                self.map_data.start_heading)
            self.canvas.reset_view()
            self._accum = 0.0
            self._set_throttle(0.0)
            self._set_rudder(0.0)
            self.canvas.sync(self.model)
            self._set_nav_mode(True)

    def _toggle_map_mode(self):
        if self.map_data is None:
            return
        self._set_nav_mode(not self.map_mode)

    def _toggle_view(self):
        if self.canvas.view_mode == "third_person":
            self.canvas.view_mode = "first_person"
            self.btn_view.setText("第一人称视角: 头朝上")
        else:
            self.canvas.view_mode = "third_person"
            self.btn_view.setText("第三人称视角: 正北朝上")
        self.canvas.reset_view()
        self.canvas.update()

    def _on_throttle(self, val):
        if self._syncing:
            return
        self.model.throttle = val / 100.0
        self.throttle_label.setText("{} %".format(val))

    def _on_rudder(self, val):
        if self._syncing:
            return
        self.model.delta = float(val)
        self.rudder_label.setText("{:+d}°".format(val))

    def _on_k(self, val):
        self.model.K = val / 100.0
        self.k_label.setText("{:.2f}".format(val / 100.0))

    def _on_t(self, val):
        self.model.T = float(val)
        self.t_label.setText("{} s".format(val))

    def _on_speed(self, val):
        self.time_scale = val / 2.0
        self.speed_label.setText("{:.1f}×".format(self.time_scale))

    def _set_model(self, name):
        self.model.model_type = name
        self.model.v = 0.0

    def _set_throttle(self, v):
        v = max(0.0, min(1.0, v))
        if abs(self.model.throttle - v) < 1e-4:
            return
        self.model.throttle = v
        self._syncing = True
        self.throttle_slider.setValue(int(round(v * 100)))
        self.throttle_label.setText("{:.0f} %".format(v * 100))
        self._syncing = False

    def _set_rudder(self, v):
        v = max(-35.0, min(35.0, v))
        if abs(self.model.delta - v) < 1e-4:
            return
        self.model.delta = v
        self._syncing = True
        self.rudder_slider.setValue(int(round(v)))
        self.rudder_label.setText("{:+.0f}°".format(v))
        self._syncing = False

    def _toggle_autopilot(self):
        if self.btn_autopilot.isChecked():
            ok = self.autopilot.build(self.map_data)
            if not ok:
                QMessageBox.information(
                    self, "无法启用自动航行",
                    "请先点击「绘制地图」，设置起点并绘制航线（或在航点模式放置至少两个航点）。\n\n"
                    "提示：在地图编辑器中右键点击航点，可将其设为终点；再次右键取消。"
                )
                self.btn_autopilot.setChecked(False)
                return
            self.autopilot.enabled = True
            self.autopilot.arrived = False
            self.btn_autopilot.setText("🧭 自动航行中…")
            if not self.running:
                self._toggle_run()
            if not self.map_mode and self.map_data is not None:
                self._set_nav_mode(True)
        else:
            self.autopilot.enabled = False
            self.autopilot.arrived = False
            self.btn_autopilot.setText("🧭自动航行")
            self.canvas.set_autopilot_target(None)

    def _run_autopilot_step(self, dt):
        ap = self.autopilot
        if not ap.enabled:
            return
        delta, throttle = ap.compute_controls(
            self.model.x, self.model.y, self.model.psi,
            self.model.u, self.model.r, self.model.K, self.model.T,
            self.model.u_max, dt, obstacles=self.model.obstacle_ships)
        if delta is not None:
            cur = self.model.delta
            a = min(1.0, 8.0 * dt)
            self.model.delta = cur + (delta - cur) * a
        if throttle is not None:
            cur_t = self.model.throttle
            a_t = min(1.0, (1.0 if throttle > cur_t else 4.0) * dt)
            self.model.throttle = cur_t + (throttle - cur_t) * a_t
        if ap.arrived:
            ap.enabled = False
            self.model.throttle = 0.0
            self.model.delta = 0.0

    def _toggle_run(self):
        self.running = not self.running
        self.btn_run.setText("⏸暂停" if self.running else "▶开始")
        self._last = time.perf_counter()

    def _reset(self):
        if self.map_mode and self.map_data:
            self.model.set_pose(self.map_data.start_pos[0],
                                self.map_data.start_pos[1],
                                self.map_data.start_heading)
        else:
            self.model.reset()
        self._accum = 0.0
        self.canvas.reset_view()
        self._set_throttle(0.0)
        self._set_rudder(0.0)
        bbox, center = self._current_spawn_context()
        self.model.sync_random_ships_population(map_bbox=bbox, center_hint=center)
        self.canvas.sync(self.model)
        if self.autopilot.enabled:
            if not self.autopilot.build(self.map_data):
                self.autopilot.enabled = False
                self.btn_autopilot.setChecked(False)
                self.btn_autopilot.setText("🧭自动航行")
            else:
                self.autopilot.arrived = False

    def _tick(self):
        now = time.perf_counter()
        dt_real = min(now - self._last, 0.05)
        self._last = now
        if not self.running:
            return

        if not self.autopilot.enabled:
            if "up" in self.keys:
                self._set_throttle(self.model.throttle + 0.55 * dt_real)
            if "down" in self.keys:
                self._set_throttle(self.model.throttle - 0.55 * dt_real)
            if "left" in self.keys:
                self._set_rudder(self.model.delta - 26.0 * dt_real)
            if "right" in self.keys:
                self._set_rudder(self.model.delta + 26.0 * dt_real)

        bbox, center = self._current_spawn_context()
        self._accum = min(self._accum + dt_real * self.time_scale, MAX_SUBSTEPS_PER_TICK * DT * 2.0)
        n = 0
        collided_any = []
        while self._accum >= DT and n < MAX_SUBSTEPS_PER_TICK:
            if self.autopilot.enabled:
                self._run_autopilot_step(DT)
            step_collisions = self.model.step(DT, map_bbox=bbox, center_hint=center)
            if step_collisions:
                collided_any = step_collisions
            self._accum -= DT
            n += 1
        if n >= MAX_SUBSTEPS_PER_TICK:
            self._accum = 0.0

        if collided_any and (now - self._last_collision_toast_ts) > 1.3:
            self._last_collision_toast_ts = now
            self.canvas.show_toast(
                f"碰撞预警：与 {len(collided_any)} 艘船只发生碰撞！", 2.2
            )

        self.canvas.sync(self.model)
        self._update_readout()

        if self.autopilot.enabled:
            self.canvas.set_autopilot_target(self.autopilot.target)
            self._syncing = True
            self.throttle_slider.setValue(int(round(self.model.throttle * 100)))
            self.throttle_label.setText("{:.0f} %".format(self.model.throttle * 100))
            self.rudder_slider.setValue(int(round(self.model.delta)))
            self.rudder_label.setText("{:+.0f}°".format(self.model.delta))
            self._syncing = False
        else:
            if self.btn_autopilot.isChecked():
                self.btn_autopilot.setChecked(False)
                self.btn_autopilot.setText("🧭 自动航行")
                self._syncing = True
                self.throttle_slider.setValue(int(round(self.model.throttle * 100)))
                self.throttle_label.setText("{:.0f} %".format(self.model.throttle * 100))
                self.rudder_slider.setValue(int(round(self.model.delta)))
                self.rudder_label.setText("{:+.0f}°".format(self.model.delta))
                self._syncing = False
            self.canvas.set_autopilot_target(None)

    def _update_readout(self):
        m = self.model
        self.rv_x_val.setText("{:,.0f}".format(m.x))
        self.rv_y_val.setText("{:,.0f}".format(m.y))
        self.rv_u_val.setText("{:.2f}".format(m.u * KNOT))
        self.rv_psi_val.setText("{:05.1f}".format(m.psi))
        self.rv_d_val.setText("{:+.1f}".format(m.delta))
        self.rv_t_val.setText("{:.1f}".format(m.t))

    def keyPressEvent(self, ev):
        if ev.isAutoRepeat():
            return
        k = ev.key()
        if k in (Qt.Key_Up, Qt.Key_W):
            self.keys.add("up")
        elif k in (Qt.Key_Down, Qt.Key_S):
            self.keys.add("down")
        elif k in (Qt.Key_Left, Qt.Key_A):
            self.keys.add("left")
        elif k in (Qt.Key_Right, Qt.Key_D):
            self.keys.add("right")
        elif k == Qt.Key_Space:
            self._toggle_run()
        elif k == Qt.Key_R:
            self._reset()
        else:
            super().keyPressEvent(ev)

    def keyReleaseEvent(self, ev):
        if ev.isAutoRepeat():
            return
        k = ev.key()
        if k in (Qt.Key_Up, Qt.Key_W):
            self.keys.discard("up")
        elif k in (Qt.Key_Down, Qt.Key_S):
            self.keys.discard("down")
        elif k in (Qt.Key_Left, Qt.Key_A):
            self.keys.discard("left")
        elif k in (Qt.Key_Right, Qt.Key_D):
            self.keys.discard("right")
        else:
            super().keyReleaseEvent(ev)

    def focusOutEvent(self, ev):
        self.keys.clear()
        super().focusOutEvent(ev)

    def closeEvent(self, ev):
        self.running = False
        self.keys.clear()
        if hasattr(self, "timer") and self.timer is not None:
            self.timer.stop()
        if hasattr(self, "canvas") and self.canvas is not None:
            self.canvas.cleanup()
        if hasattr(self, "model") and self.model is not None:
            self.model.obstacle_ships.clear()
            self.model.trail = []
        super().closeEvent(ev)



# ═════════════════════ 9. 全局样式表 ═════════════════════
STYLE = """
* {
    font-family: "Microsoft YaHei", "PingFang SC", "Noto Sans SC", "Segoe UI", sans-serif;
    outline: none;
}
QWidget { color: #2A2438; }
QLabel { background: transparent; }
QLabel#Kicker {
    color: #8B6FD4;
    font-size: 10px;
    letter-spacing: 2px;
    font-weight: 600;
}
QLabel#Title {
    color: #2A2438;
    font-size: 26px;
    font-weight: 700;
}
QLabel#Logo {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 #8B6FD4, stop:1 #B79CF0);
    color: #FFFFFF;
    border-radius: 16px;
    font-weight: 700;
    font-size: 16px;
}
QLabel#NavName {
    color: #2A2438;
    font-weight: 600;
}
QLabel#NavTag {
    color: #8D85A3;
    font-size: 10px;
}
QLabel#FieldLabel {
    color: #2A2438;
    font-size: 11px;
    font-weight: 600;
}
QLabel#FieldHelp {
    color: #8D85A3;
    font-size: 10px;
}
QLabel#ValuePill {
    background: rgba(139, 111, 212, 0.14);
    color: #8B6FD4;
    border: 1px solid rgba(139, 111, 212, 0.32);
    border-radius: 9px;
    padding: 2px 6px;
    font-size: 11px;
    font-weight: 600;
}
QWidget#Readout {
    background: rgba(255, 255, 255, 0.55);
    border-radius: 16px;
}
QLabel#ReadTitle {
    color: #8D85A3;
    font-size: 9px;
}
QLabel#ReadValue {
    color: #2A2438;
    font-size: 14px;
    font-weight: 700;
}
QWidget#SegWrap {
    background: rgba(255, 255, 255, 0.60);
    border-radius: 12px;
}
QPushButton#SegBtn {
    background: transparent;
    border: none;
    border-radius: 9px;
    padding: 7px 10px;
    font-size: 11px;
    font-weight: 600;
    color: #5E5674;
}
QPushButton#SegBtn:checked {
    background: rgba(139, 111, 212, 0.18);
    color: #8B6FD4;
    border: 1px solid rgba(139, 111, 212, 0.42);
}
QPushButton#SegBtn:hover:!checked {
    background: rgba(139, 111, 212, 0.10);
}
QPushButton#SegBtn:disabled {
    color: #B0A8C0;
}
QPushButton#CollapseHead {
    text-align: left;
    background: rgba(139, 111, 212, 0.10);
    border: none;
    border-radius: 10px;
    padding: 4px 0;
    font-weight: 600;
    color: #6E52BE;
}
QPushButton#CollapseHead:hover {
    background: rgba(139, 111, 212, 0.18);
}
QPushButton#CollapseHead:pressed {
    background: rgba(139, 111, 212, 0.26);
}
QWidget#CollapseBody {
    background: rgba(255, 255, 255, 0.42);
    border-radius: 12px;
}
QCheckBox#EnvCheck {
    color: #2A2438;
    font-size: 11px;
    spacing: 6px;
}
QCheckBox#EnvCheck::indicator {
    width: 16px;
    height: 16px;
    border-radius: 5px;
    border: 1px solid #B79CF0;
    background: #FFFFFF;
}
QCheckBox#EnvCheck::indicator:checked {
    background: #8B6FD4;
    border-color: #8B6FD4;
}
QPushButton#Primary {
    background: rgba(139, 111, 212, 0.16);
    border: none;
    border-radius: 12px;
    color: #6E52BE;
    padding: 10px 14px;
    font-weight: 600;
}
QPushButton#Primary:hover { background: rgba(139, 111, 212, 0.26); }
QPushButton#Primary:pressed { background: rgba(139, 111, 212, 0.36); }
QPushButton#Ghost {
    background: rgba(255, 255, 255, 0.62);
    border: 1px solid rgba(255, 255, 255, 0.98);
    border-radius: 12px;
    color: #2A2438;
    padding: 9px 12px;
    font-weight: 600;
}
QPushButton#Ghost:hover { background: rgba(255, 255, 255, 0.88); }
QPushButton#Ghost:pressed { background: rgba(240, 234, 252, 0.95); }
QPushButton#Ghost:checked {
    background: rgba(139, 111, 212, 0.22);
    border: 1px solid rgba(139, 111, 212, 0.55);
    color: #6E52BE;
}
QPushButton#Ghost:checked:hover {
    background: rgba(139, 111, 212, 0.30);
}
QSpinBox {
    background: rgba(255, 255, 255, 0.85);
    border: 1px solid rgba(139, 111, 212, 0.32);
    border-radius: 8px;
    padding: 3px 6px;
    color: #2A2438;
}
QSpinBox:focus {
    border: 1px solid #8B6FD4;
}
QSlider::groove:horizontal {
    height: 6px;
    border-radius: 3px;
    background: #E9E2F8;
}
QSlider::sub-page:horizontal {
    height: 6px;
    border-radius: 3px;
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #8B6FD4, stop:1 #B79CF0);
}
QSlider::handle:horizontal {
    width: 16px;
    height: 16px;
    margin: -6px 0;
    border-radius: 8px;
    background: #8B6FD4;
    border: 2px solid #FFFFFF;
}
QSlider::handle:horizontal:hover {
    background: #7A5DC8;
}
QSlider#RudderSlider::sub-page:horizontal {
    background: transparent;
}
QSlider#RudderSlider::add-page:horizontal {
    background: transparent;
}
QToolTip {
    background: #2A2438;
    color: white;
    border: none;
    padding: 4px 8px;
    border-radius: 4px;
}
QDialog {
    background: #FBF9FE;
}
"""
# ═════════════════════ 10. 入口 ═════════════════════
_IN_EXCEPTION_HOOK = False

def _excepthook(exc_type, exc_value, exc_tb):
    global _IN_EXCEPTION_HOOK
    if _IN_EXCEPTION_HOOK:
        return
    _IN_EXCEPTION_HOOK = True
    try:
        tb = "".join(traceback.format_exception(exc_type, exc_value, exc_tb))
        sys.stderr.write(tb)
        _log_gui_error(tb)
        if QApplication.instance() is not None:
            try:
                QMessageBox.critical(None, "程序异常", tb)
            except Exception:
                pass
    finally:
        _IN_EXCEPTION_HOOK = False

def _log_gui_error(tb):
    try:
        log_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ship_sim_error.log")
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(time.strftime("%Y-%m-%d %H:%M:%S\n"))
            f.write(tb + "\n\n")
    except Exception:
        pass

def main():
    sys.excepthook = _excepthook
    
    # 关键修复：在创建 QApplication 之前设置 High DPI 属性
    # 并且增加版本检查以避免在新版 Qt 中报错
    try:
        if hasattr(Qt, 'AA_EnableHighDpiScaling'):
            QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
        if hasattr(Qt, 'AA_UseHighDpiPixmaps'):
            QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps, True)
    except Exception as e:
        print(f"Warning: Could not set High DPI attributes: {e}")

    app = QApplication.instance()
    if app is None:
        app = QApplication(sys.argv)
    
    app.setApplicationName("船舶航行模拟")

    font = QApplication.font()
    if font.pointSize() > 0:
        font.setPointSize(max(font.pointSize(), 10))
        QApplication.setFont(font)

    try:
        win = MainWindow()
    except Exception:
        tb = traceback.format_exc()
        sys.stderr.write(tb)
        _log_gui_error(tb)
        try:
            QMessageBox.critical(
                None, "程序初始化失败",
                "界面初始化时发生错误，程序无法启动：\n\n" + tb)
        except Exception:
            pass
        return

    screen = app.primaryScreen()
    if screen is not None:
        avail = screen.availableGeometry()
        w = max(win.minimumWidth(), min(1320, int(avail.width() * 0.85)))
        h = max(win.minimumHeight(), min(900, int(avail.height() * 0.85)))
        win.resize(w, h)
        win.move(avail.x() + (avail.width() - w) // 2,
                 avail.y() + (avail.height() - h) // 2)

    win.show()
    win.activateWindow()
    win.raise_()  # 确保窗口在最前
    win.setFocus()
    
    # 关键修复：确保事件循环正确启动
    sys.exit(app.exec_())


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception:
        traceback.print_exc()
        _keep_console_then_exit("程序异常退出，详见上方 traceback")
