#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
船舶运动仿真器 —— Nomoto / MMG 模型 + 随机/手动干扰船 + 自动避障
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
    from PyQt5.QtCore import Qt, QTimer, QPointF, QRectF, QMimeData
    from PyQt5.QtGui import (
        QColor, QPainter, QPen, QBrush, QLinearGradient, QRadialGradient,
        QPolygonF, QPainterPath, QFont, QDrag, QPixmap
    )
    from PyQt5.QtWidgets import (
        QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QLabel,
        QSlider, QPushButton, QButtonGroup, QSizePolicy, QCheckBox,
        QSpinBox, QStyle, QStyleOptionSlider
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
_BETA_MAX_TAN = math.tan(0.35)   # MMG 漂角上限 ±0.35 rad 的正切
_OBSTACLE_LEN_M = 32.0           # 干扰船真实舰长（米）

# 浅蓝莫奈取色
C_INK = "#24445A"
C_INK_SOFT = "#5F7F92"
C_INK_FNT = "#7C9AA8"
C_ACCENT = "#6FA8C9"
C_ACCENT2 = "#A8D0E0"
C_HOVER_LINE = QColor(143, 191, 212, 215)
C_HOVER_FILL = QColor(111, 168, 201, 16)
C_OBSTACLE_FILL = QColor(168, 216, 200, 235)
C_OBSTACLE_BORDER = QColor(79, 138, 139, 245)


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

        self._trail_gap = 1.0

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
        self._trail_gap = 1.0

    def _create_single_random_ship(self, center_hint=None) -> ObstacleShip:
        # 采样时要求与本船、其他船保持最小间距，避免贴脸生成导致误报“碰撞预警”
        min_sep = 2.0 * (self.collision_radius + 16.0)
        hx, hy = center_hint if center_hint is not None else (self.x, self.y)
        span = 450.0
        sx, sy = hx, hy
        for _ in range(12):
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

    def sync_random_ships_population(self, center_hint=None):
        if not self.random_ships_enabled:
            self.obstacle_ships = [s for s in self.obstacle_ships if s.manual_placed]
            return

        target_total = max(0, int(self.random_ship_target_total))
        auto_ships = [s for s in self.obstacle_ships if not s.manual_placed]
        manual_ships = [s for s in self.obstacle_ships if s.manual_placed]

        if len(auto_ships) > target_total:
            auto_ships = auto_ships[:target_total]
        while len(auto_ships) < target_total:
            auto_ships.append(self._create_single_random_ship(center_hint))

        self.obstacle_ships = manual_ships + auto_ships

    def check_collisions(self):
        collided = []
        for obs in self.obstacle_ships:
            dist = math.hypot(self.x - obs.x, self.y - obs.y)
            if dist <= (self.collision_radius + obs.collision_radius):
                collided.append(obs)
        return collided

    def step(self, dt):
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
            self.sync_random_ships_population()

        return self.check_collisions()


# ═════════════════════ 2. 通用视觉组件 ═════════════════════
class BackgroundWidget(QWidget):
    def paintEvent(self, ev):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        r = QRectF(self.rect())
        g = QLinearGradient(r.topLeft(), r.bottomRight())
        g.setColorAt(0.00, QColor("#F7FBFD"))
        g.setColorAt(0.38, QColor("#EDF6FA"))
        g.setColorAt(1.00, QColor("#DDEBF3"))
        p.fillRect(r, g)
        rg = QRadialGradient(QPointF(r.width() * 0.10, r.height() * 0.05),
                             max(r.width() * 0.62, 1))
        rg.setColorAt(0.0, QColor(168, 216, 234, 78))
        rg.setColorAt(1.0, QColor(168, 216, 234, 0))
        p.fillRect(r, rg)
        rg2 = QRadialGradient(QPointF(r.width() * 0.92, r.height() * 0.14),
                              max(r.width() * 0.55, 1))
        rg2.setColorAt(0.0, QColor(111, 168, 201, 55))
        rg2.setColorAt(1.0, QColor(111, 168, 201, 0))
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
        p.setBrush(QColor(255, 255, 255, 160))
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
            p.setBrush(QColor(C_ACCENT))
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
        self.setToolTip("按住并拖动到右侧画布放置静止船只")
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

        p.setPen(QColor("#2E6B5E"))
        p.setFont(QFont("Microsoft YaHei", 9, QFont.Bold))
        p.drawText(QRectF(44, 0, 64, r.height()), Qt.AlignVCenter | Qt.AlignLeft, "手动添加船")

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


# ═════════════════════ 3. 船舶运动可视化画布 ═════════════════════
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
        self.scale = 1.0
        self.cx = self.cy = 0.0
        self._first = True
        self._speed_kn = 0.0
        self.view_mode = "third_person"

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
        """屏幕点先反投影到地图坐标，再在地图坐标系里找最近的船（视角无关）。"""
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
        g.setColorAt(1.0, QColor("#F4FAFD"))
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
        self._draw_trail(p, W, H)

        if self._host_model is not None:
            for idx, obs in enumerate(self._host_model.obstacle_ships):
                self._draw_obstacle_ship(p, obs, selected=(idx == self._selected_obs_idx))

        self._draw_ship(p, W, H)
        p.restore()
        self._draw_compass(p)
        self._draw_minimap(p, W, H)
        self._draw_scale(p, W, H)
        self._draw_bottom_toast(p, W, H)

    def _draw_obstacle_ship(self, p: QPainter, obs: ObstacleShip, selected: bool = False):
        sx, sy, psi_deg = self._obs_to_screen(obs)
        # 按真实舰长换算像素，并设像素下限保证远视角仍可见。
        len_px = max(14.0, _OBSTACLE_LEN_M * self.scale)
        poly = make_hex_ship_polygon(sx, sy, psi_deg, length=len_px,
                                     half_width=len_px * 0.27)
        p.setBrush(C_OBSTACLE_FILL)
        p.setPen(QPen(C_OBSTACLE_BORDER, 1.5))
        p.drawPolygon(poly)

        target_psi = obs.manual_dir_target if obs.manual_dir_target is not None else (
            obs.psi if (selected and self._right_drag_dir) else None
        )
        if target_psi is not None:
            rad = math.radians(target_psi)
            tx = sx + math.sin(rad) * 44.0
            ty = sy - math.cos(rad) * 44.0
            p.setPen(QPen(QColor(79, 138, 139, 200), 1.5, Qt.DashLine))
            p.drawLine(QPointF(sx, sy), QPointF(tx, ty))
            p.setBrush(C_OBSTACLE_BORDER)
            p.setPen(Qt.NoPen)
            p.drawEllipse(QPointF(tx, ty), 3.5, 3.5)

        if selected:
            p.setPen(QPen(QColor(79, 138, 139, 140), 1.2, Qt.DotLine))
            p.setBrush(Qt.NoBrush)
            p.drawEllipse(QPointF(sx, sy), 18.0, 18.0)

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
        p.setPen(QPen(QColor(217, 140, 140, 220), 1.4))
        p.setBrush(QColor(36, 68, 90, 225))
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
        p.setPen(QPen(QColor(111, 168, 201, 26), 1))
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
            pen = QPen(QColor(111, 168, 201, 65), 1, Qt.DashLine)
            p.setPen(pen)
            p.drawLine(QPointF(ox, -span_px), QPointF(ox, span_px))
            p.drawLine(QPointF(-span_px, oy), QPointF(span_px, oy))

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
        pen = QPen(QColor(111, 168, 201, 205), 2.2)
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
        rg.setColorAt(0.0, QColor(111, 168, 201, 95))
        rg.setColorAt(1.0, QColor(111, 168, 201, 0))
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
            cg.setColorAt(0.0, QColor(111, 168, 201, 65))
            cg.setColorAt(1.0, QColor(111, 168, 201, 0))
            p.setPen(Qt.NoPen)
            p.setBrush(QBrush(cg))
            p.drawPolygon(cone)

            p.setPen(QPen(QColor(70, 130, 160, 165), 1.8, Qt.DashLine))
            p.drawLine(tp(14, 0), tp(82, 0))

            # 鲜明导航船头箭头（锐利船首 + 两侧舷翼 + 内凹船尾）
            poly = QPolygonF([
                tp(19.0, 0.0),     # 锐利船首尖端（指向正上方）
                tp(-10.0, 9.5),    # 右舷后角
                tp(-4.5, 0.0),     # 船尾内凹中心
                tp(-10.0, -9.5),   # 左舷后角
            ])
        else:
            p.setPen(QPen(QColor(111, 168, 201, 115), 1.5, Qt.DashLine))
            p.drawLine(QPointF(sx, sy), tp(62, 0))
            poly = QPolygonF([tp(15, 0), tp(-9, 8.0), tp(-4.5, 0), tp(-9, -8.0)])

        lg = QLinearGradient(tp(-10, 0), tp(19, 0))
        lg.setColorAt(0.0, QColor(C_ACCENT2))
        lg.setColorAt(1.0, QColor("#4F8AA8" if is_nav_up else C_ACCENT))
        p.setBrush(QBrush(lg))
        p.setPen(QPen(QColor(255, 255, 255), 2.0 if is_nav_up else 1.8))
        p.drawPolygon(poly)

        # 船首高亮指示点，清晰标示船头方向
        p.setPen(Qt.NoPen)
        p.setBrush(QColor("#FFFFFF"))
        p.drawEllipse(tp(15.5 if is_nav_up else 11.5, 0.0), 2.4, 2.4)

    def _draw_compass(self, p):
        cx, cy = 40.0, 195.0
        p.setPen(QPen(QColor(111, 168, 201, 95), 1.2))
        p.setBrush(QColor(255, 255, 255, 160))
        p.drawEllipse(QPointF(cx, cy), 14, 14)
        p.save()
        p.translate(cx, cy)
        if self.view_mode == "first_person":
            p.rotate(-self._render_psi)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(C_ACCENT))
        p.drawPolygon(QPolygonF([QPointF(0, -10), QPointF(-3.5, 2), QPointF(3.5, 2)]))
        p.setBrush(QColor(111, 168, 201, 90))
        p.drawPolygon(QPolygonF([QPointF(0, 10), QPointF(-3.5, 2), QPointF(3.5, 2)]))
        p.restore()

    def _draw_minimap(self, p, W, H):
        mw, mh = 150.0, 150.0
        mx, my = 20.0, 20.0
        p.setPen(QPen(QColor(111, 168, 201, 80), 1))
        p.setBrush(QColor(255, 255, 255, 200))
        p.drawRoundedRect(QRectF(mx, my, mw, mh), 12, 12)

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
            p.setPen(QPen(QColor(111, 168, 201, 100), 1.2))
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
        p.drawText(QRectF(mx, my + mh - 18, mw, 15), Qt.AlignHCenter, "轨迹图")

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


# ═════════════════════ 4. 主窗口 ═════════════════════
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("船舶航行模拟")
        self.resize(1230, 830)
        self.setMinimumSize(1040, 720)
        self.model = ShipModel()
        self.running = True
        self.keys = set()
        self.time_scale = 1.0
        self._speed_kn = 0.0
        self._accum = 0.0
        self._last = time.perf_counter()
        self._last_collision_toast_ts = 0.0
        self._syncing = False
        self.random_ship_check = None
        self.obstacle_count_spin = None
        self.drag_ship_token = None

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

        # ───── 干扰船只控件 ─────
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

        hint = QLabel("W/S 或 ↑/↓ 推进力（加速度）  ·  A/D 或 ←/→ 操舵  ·  空格 暂停")
        hint.setObjectName("FieldHelp")
        hint.setAlignment(Qt.AlignCenter)
        lay.addWidget(hint)
        return card

    def _on_random_ship_toggle(self, state):
        enabled = (state == Qt.Checked)
        self.model.random_ships_enabled = enabled
        self.model.random_ship_target_total = self.obstacle_count_spin.value()
        self.model.sync_random_ships_population()
        self.canvas.sync(self.model)

    def _on_random_ship_count_change(self, val):
        self.model.random_ship_target_total = int(val)
        if self.model.random_ships_enabled:
            self.model.sync_random_ships_population()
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

        row = QHBoxLayout()
        row.setSpacing(12)
        self.btn_view = QPushButton("第三人称视角: 正北朝上")
        self.btn_view.setObjectName("Primary")
        self.btn_view.setCursor(Qt.PointingHandCursor)
        self.btn_view.clicked.connect(self._toggle_view)
        row.addWidget(self.btn_view, 1)
        lay.addLayout(row)
        return card

    # ─────────── 控制与状态 ───────────
    def _set_model(self, kind):
        self.model.model_type = kind
        self.btn_nomoto.setChecked(kind == "Nomoto")
        self.btn_mmg.setChecked(kind == "MMG")
        if kind == "Nomoto":
            self.model.v = 0.0

    def _set_throttle(self, value):
        self.throttle_slider.setValue(int(round(value * 100)))
        self.model.throttle = float(value)
        self.throttle_label.setText("{:.0f} %".format(value * 100))

    def _on_throttle(self, value):
        self.model.throttle = value / 100.0
        self.throttle_label.setText("{} %".format(value))

    def _set_rudder(self, value):
        self.rudder_slider.setValue(int(round(value)))
        self.model.delta = float(value)
        self.rudder_label.setText("{:+.0f}°".format(value))

    def _on_rudder(self, value):
        self.model.delta = float(value)
        self.rudder_label.setText("{:+.0f}°".format(value))

    def _on_k(self, value):
        self.model.K = value / 100.0
        self.k_label.setText("{:.2f}".format(self.model.K))

    def _on_t(self, value):
        self.model.T = float(value)
        self.t_label.setText("{} s".format(value))

    def _on_speed(self, value):
        self.time_scale = value / 2.0
        self.speed_label.setText("{:.1f}×".format(self.time_scale))

    def _toggle_view(self):
        if self.canvas.view_mode == "third_person":
            self.canvas.view_mode = "first_person"
            self.btn_view.setText("第一人称视角: 船头朝上")
        else:
            self.canvas.view_mode = "third_person"
            self.btn_view.setText("第三人称视角: 正北朝上")
        self.canvas.reset_view()

    def _toggle_run(self):
        self.running = not self.running
        self.btn_run.setText("⏸暂停" if self.running else "▶继续")

    def _reset(self):
        self.model.reset()
        self._accum = 0.0
        self._set_throttle(0.0)
        self._set_rudder(0.0)
        self.canvas.reset_view()
        self.canvas.sync(self.model)
        self.canvas.show_toast("已回到初始状态", 1.5)

    def keyPressEvent(self, ev):
        key = ev.key()
        if key in (Qt.Key_W, Qt.Key_Up):
            self._set_throttle(min(1.0, self.model.throttle + 0.05))
        elif key in (Qt.Key_S, Qt.Key_Down):
            self._set_throttle(max(0.0, self.model.throttle - 0.05))
        elif key in (Qt.Key_A, Qt.Key_Left):
            self._set_rudder(max(-35.0, self.model.delta - 5.0))
        elif key in (Qt.Key_D, Qt.Key_Right):
            self._set_rudder(min(35.0, self.model.delta + 5.0))
        elif key == Qt.Key_Space:
            self._toggle_run()
        else:
            super().keyPressEvent(ev)

    def _tick(self):
        now = time.perf_counter()
        elapsed = now - self._last
        self._last = now
        if elapsed > 0.25:
            elapsed = 0.25
        if self.running:
            self._accum += elapsed * self.time_scale
            substeps = 0
            while self._accum >= DT and substeps < MAX_SUBSTEPS_PER_TICK:
                collided = self.model.step(DT)
                if collided and (now - self._last_collision_toast_ts) > 1.5:
                    self.canvas.show_toast("⚠ 碰撞预警：与干扰船距离过近", 1.8)
                    self._last_collision_toast_ts = now
                self._accum -= DT
                substeps += 1
            if substeps >= MAX_SUBSTEPS_PER_TICK:
                self._accum = 0.0

        self.canvas.sync(self.model)
        self.rv_x_val.setText("{:.0f}".format(self.model.x))
        self.rv_y_val.setText("{:.0f}".format(self.model.y))
        self.rv_u_val.setText("{:.1f}".format(self.model.u * KNOT))
        self.rv_psi_val.setText("{:.1f}".format(self.model.psi))
        self.rv_d_val.setText("{:+.1f}".format(self.model.delta))
        self.rv_t_val.setText("{:.0f}".format(self.model.t))


# ═════════════════════ 5. 浅蓝莫奈样式 ═════════════════════
STYLE = """
* {
    font-family: "Microsoft YaHei", "PingFang SC", sans-serif;
}
QWidget {
    color: #2E4A5A;
}
#Kicker {
    color: #7C9AA8;
    font-size: 10px;
    letter-spacing: 2px;
    font-weight: 600;
}
#Title {
    color: #24445A;
    font-size: 26px;
    font-weight: 700;
}
#Logo {
    background: #6FA8C9;
    color: white;
    border-radius: 16px;
    font-weight: 700;
    font-size: 16px;
}
#NavName {
    color: #4A6B7C;
    font-weight: 600;
}
#NavTag {
    color: #8FB0BE;
    font-size: 10px;
}
#FieldLabel {
    color: #3C5F72;
    font-size: 11px;
    font-weight: 600;
}
#FieldHelp {
    color: #7C9AA8;
    font-size: 10px;
}
#ValuePill {
    background: #EAF4F9;
    color: #3C6E8A;
    border: 1px solid #C7DDE8;
    border-radius: 9px;
    padding: 2px 6px;
    font-size: 11px;
    font-weight: 600;
}
#SegWrap {
    background: #EAF4F9;
    border-radius: 12px;
}
#SegBtn {
    background: transparent;
    border: none;
    border-radius: 9px;
    padding: 7px 10px;
    color: #5F7F92;
    font-size: 11px;
    font-weight: 600;
}
#SegBtn:checked {
    background: #FFFFFF;
    color: #2E6E8E;
    border: 1px solid #B9D6E4;
}
#SegBtn:hover:!checked {
    background: #DCEBF3;
}
#Primary {
    background: #6FA8C9;
    color: white;
    border: none;
    border-radius: 12px;
    padding: 10px 14px;
    font-weight: 600;
}
#Primary:hover {
    background: #5E97B8;
}
#Primary:pressed {
    background: #4F8AA8;
}
#Ghost {
    background: rgba(255, 255, 255, 0.7);
    color: #3C6E8A;
    border: 1px solid #B9D6E4;
    border-radius: 12px;
    padding: 9px 12px;
    font-weight: 600;
}
#Ghost:hover {
    background: #EAF4F9;
}
#Ghost:checked {
    background: #D6EAF3;
    border-color: #6FA8C9;
}
#Readout {
    background: #EAF4F9;
    border-radius: 16px;
}
#ReadTitle {
    color: #7C9AA8;
    font-size: 9px;
}
#ReadValue {
    color: #24445A;
    font-size: 14px;
    font-weight: 700;
}
#EnvCheck {
    color: #3C5F72;
    font-size: 11px;
    spacing: 6px;
}
#EnvCheck::indicator {
    width: 16px;
    height: 16px;
    border-radius: 5px;
    border: 1px solid #B9D6E4;
    background: white;
}
#EnvCheck::indicator:checked {
    background: #6FA8C9;
    border-color: #6FA8C9;
}
QSlider::groove:horizontal {
    height: 6px;
    border-radius: 3px;
    background: #D6E8F1;
}
QSlider::sub-page:horizontal {
    background: #6FA8C9;
    border-radius: 3px;
}
QSlider::handle:horizontal {
    width: 16px;
    height: 16px;
    margin: -6px 0;
    border-radius: 8px;
    background: #FFFFFF;
    border: 2px solid #6FA8C9;
}
QSlider::handle:horizontal:hover {
    border-color: #4F8AA8;
}
QSpinBox {
    background: #FFFFFF;
    border: 1px solid #B9D6E4;
    border-radius: 8px;
    padding: 3px 6px;
    color: #2E4A5A;
    selection-background-color: #6FA8C9;
}
QPushButton {
    outline: none;
}
QToolTip {
    background: #24445A;
    color: white;
    border: none;
    padding: 4px 8px;
    border-radius: 4px;
}
#CollapseHead {
    text-align: left;
    background: transparent;
    border: none;
    color: #3C5F72;
    font-weight: 600;
    padding: 4px 0;
}
#CollapseBody {
    background: #F5FAFD;
    border-radius: 12px;
}
"""


def main():
    app = QApplication(sys.argv)
    win = MainWindow()
    win.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
