import cv2
import time
import math
import urllib.request
from collections import deque
from pathlib import Path

import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# ======================================================
# Download MediaPipe Hand Landmarker model (Tasks API)
# ======================================================

MODEL_PATH = "hand_landmarker.task"
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"

if not Path(MODEL_PATH).exists():
    print("Downloading MediaPipe hand model...")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    print("Model downloaded:", MODEL_PATH)


# ======================================================
# Game Settings
# ======================================================

CAMERA_INDEX = 0

# --- CPU / integrated-GPU laptops (no discrete GPU) ---
# MediaPipe: force CPU delegate (GPU Tasks delegate is mainly Linux; explicit CPU avoids surprises).
USE_MEDIAPIPE_CPU_DELEGATE = True
# Smaller capture = less pixels to flip, dim, and run hand detection on (set 0 to use camera default).
REQUEST_CAMERA_WIDTH = 640
REQUEST_CAMERA_HEIGHT = 480
# Ball air integration substeps per frame (4 = heavier CPU, 2 = lighter, still stable).
PHYS_SUBSTEPS = 2

PLAYER_RACKET_W = 155
PLAYER_RACKET_H = 95
RACKET_HANDLE_W = 30
RACKET_HANDLE_H = 85

AI_RACKET_W = 160
AI_RACKET_H = 28

BALL_RADIUS = 18

# Slightly faster than original 2D baseline
BALL_START_SPEED_Y = 6.4
BALL_START_SPEED_X = 3.9
BALL_SPEED_INCREASE = 0.24

# Smash / fast-hand — threshold in pixels/frame (screen coords)
SMASH_THRESHOLD = 14
NORMAL_RACKET_RADIUS = 60
SMASH_RACKET_RADIUS = 100
MAX_SMASH_OFFSET = 130
SMASH_ANIM_TOTAL_FRAMES = 5
MAX_LOST_HAND_FRAMES = 10
NORMAL_SMOOTH_FACTOR = 0.35
SMASH_SMOOTH_FACTOR = 1.0
HIT_COOLDOWN_FRAMES = 5
PREDICTION_DECAY = 0.75
DETECTION_WIDTH = 640
DETECTION_EVERY_N_FRAMES = 1

# Player return speed scales with hand + racket motion (px/frame); soft touch vs drive
HIT_COMBINED_SPEED_SOFT = 1.2
HIT_COMBINED_SPEED_HARD = 36.0
HIT_ALIGN_MIN_SCALE = 0.2
HIT_PATH_CONTACT_SCALE = 0.44
HIT_ASSIST_CONTACT_SCALE = 0.34
HIT_MOVEMENT_GATE_SPEED = 8.5
HIT_IMPULSE_MIN = 0.1

# Total UV speed √(vu²+vv²) — snappier rally band; still capped so it never goes “extreme”
BALL_UV_SPEED_MIN = 0.0076
BALL_UV_SPEED_MAX = 0.118
BALL_UV_SPEED_MAX_SMASH = 0.148

# Alias: player racket hit cooldown (same as HIT_COOLDOWN_FRAMES)
PLAYER_HIT_COOLDOWN_FRAMES = HIT_COOLDOWN_FRAMES

MAX_LIVES = 3

HIT_COOLDOWN = 0.18

# Recent paddle poses (screen space) so fast swings still register hits
PLAYER_POSE_HISTORY_LEN = 14

# Wrist motion (px/frame) → smash strength for bigger hitbox + harder return
SMASH_SPEED_SOFT = 8.0
SMASH_SPEED_HARD = 48.0
# Minimum wrist speed for ellipse smash-assist (pixels/frame)
SMASH_ASSIST_MIN_WRIST = 10.0

# Table depth in normalized coords (0 = far / AI, 1 = near / you)
AI_V = 0.14
PLAYER_V_CENTER = 0.88

# UV ball speed scale (units per frame along v and u)
BALL_VV_BASE = 0.0098
BALL_VU_JITTER = 0.0022

# AI tracks ball along table width (normalized u)
AI_TRACK_U = 0.14

# --- Ball flight & racket collision (UV table plane; SI-style where noted) ---
BALL_MASS_KG = 0.0027
BALL_RADIUS_M = 0.02
COR_ITTF = 0.9  # Coefficient of restitution (ITTF 40+ ball / racket)
PHYS_FPS = 120
PHYS_DT = 1.0 / float(PHYS_FPS)

# Legacy / AI smash visuals (kept for compatibility with existing AI tilt animation)
AIR_DENSITY_KG_M3 = 1.27
BALL_DRAG_CD = 0.44
BALL_CROSS_SECTION_M2 = math.pi * BALL_RADIUS_M**2
MAGNUS_S = 0.00008
SPIN_TRANSFER_FRAC = 0.20
TABLE_LENGTH_M = 2.74
VEL_UV_TO_MPS = TABLE_LENGTH_M * 30.0
PREDICT_HIT_S = 0.010
NET_V = 0.48
AI_SMASH_CLEARANCE_M = 0.30
AI_SMASH_TARGET_INSET_M = 0.05
AI_SMASH_SPEED_MULT = 1.65
AI_SMASH_TILT_DEG = 52.0

# MediaPipe world Z → table depth tweak (meters-scale; clamped)
WORLD_Z_TO_V = 0.055

# Tasks hand landmarks: index 0 == wrist, 9 == middle finger MCP
WRIST_IDX = 0
MIDDLE_MCP_IDX = 9



# ======================================================
# Perspective table (pseudo-3D)
# ======================================================


def table_corners(frame_w, frame_h):
    """Trapezoid: narrow far edge (opponent), wide near edge (you)."""
    mx = 42
    by = frame_h - 48
    oy = int(frame_h * 0.12)
    half_far = int(0.20 * frame_w)
    half_near = (frame_w // 2) - mx
    cx = frame_w // 2
    far_left = (cx - half_far, oy)
    far_right = (cx + half_far, oy)
    near_left = (mx, by)
    near_right = (frame_w - mx, by)
    return far_left, far_right, near_left, near_right


def lerp2(a, b, t):
    return (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)


def uv_to_screen(u, v, corners):
    """u,v in [0,1]: u left-right on table, v from far (AI) to near (player)."""
    u = clamp(float(u), 0.0, 1.0)
    v = clamp(float(v), 0.0, 1.0)
    fl, fr, nl, nr = corners
    top = lerp2(fl, fr, u)
    bot = lerp2(nl, nr, u)
    return lerp2(top, bot, v)


def depth_scale(v):
    """Objects farther away (low v) draw smaller."""
    return 0.50 + 0.50 * clamp(float(v), 0.0, 1.0)


def draw_perspective_table(frame, corners):
    fl, fr, nl, nr = corners
    pts = np.array(
        [[(fl[0], fl[1]), (fr[0], fr[1]), (nr[0], nr[1]), (nl[0], nl[1])]],
        dtype=np.int32,
    )
    overlay = frame.copy()
    cv2.fillPoly(overlay, pts, (34, 72, 38))
    frame[:] = cv2.addWeighted(overlay, 0.55, frame, 0.45, 0)

    cv2.polylines(frame, pts, True, (60, 140, 70), 2)

    # Net at mid-depth
    um = 0.5
    vm = 0.48
    p0 = uv_to_screen(0.0, vm, corners)
    p1 = uv_to_screen(1.0, vm, corners)
    cv2.line(frame, (int(p0[0]), int(p0[1])), (int(p1[0]), int(p1[1])), (240, 240, 240), 2)

    # Center line (length of table)
    c0 = uv_to_screen(um, 0.08, corners)
    c1 = uv_to_screen(um, 0.96, corners)
    cv2.line(frame, (int(c0[0]), int(c0[1])), (int(c1[0]), int(c1[1])), (200, 200, 200), 1)


# ======================================================
# Helper Functions
# ======================================================

def clamp(value, min_value, max_value):
    return max(min_value, min(max_value, value))


def clamp_ball_uv_speed(ball_vu, ball_vv, speed_min, speed_max):
    """Scale (vu, vv) so hypot stays in [speed_min, speed_max]; direction unchanged."""
    m = math.hypot(ball_vu, ball_vv)
    if m < 1e-12:
        return ball_vu, ball_vv
    if m < speed_min:
        s = speed_min / m
        return ball_vu * s, ball_vv * s
    if m > speed_max:
        s = speed_max / m
        return ball_vu * s, ball_vv * s
    return ball_vu, ball_vv


def distance(ax, ay, bx, by):
    return ((ax - bx) ** 2 + (ay - by) ** 2) ** 0.5


def point_to_line_distance(px, py, x1, y1, x2, y2):
    A = px - x1
    B = py - y1
    C = x2 - x1
    D = y2 - y1

    dot = A * C + B * D
    length_sq = C * C + D * D

    if length_sq == 0:
        return ((px - x1) ** 2 + (py - y1) ** 2) ** 0.5

    t = max(0, min(1, dot / length_sq))
    closest_x = x1 + t * C
    closest_y = y1 + t * D

    return ((px - closest_x) ** 2 + (py - closest_y) ** 2) ** 0.5


def player_circle_path_hits_ball(ball_x, ball_y, racket_x, racket_y, prev_rx, prev_ry, test_radius):
    current_dist = distance(ball_x, ball_y, racket_x, racket_y)
    path_dist = point_to_line_distance(ball_x, ball_y, prev_rx, prev_ry, racket_x, racket_y)
    return current_dist < test_radius or path_dist < test_radius


def _ball_velocity_uv_to_mps(ball_vu, ball_vv):
    """Map normalized-table UV rates (per ~1/30 s frame scale) to ~m/s for aerodynamic forces."""
    return ball_vu * VEL_UV_TO_MPS, ball_vv * VEL_UV_TO_MPS


def _ball_accel_mps2_to_dvu_dvv(ax_m, ay_m):
    """Convert SI linear acceleration to increments in stored UV-velocity units."""
    return ax_m * PHYS_DT / VEL_UV_TO_MPS, ay_m * PHYS_DT / VEL_UV_TO_MPS


def integrate_ball_air(ball_u, ball_v, ball_vu, ball_vv, ball_omega):
    """
    One fixed-timestep (1/120 s) integration of drag + Magnus in the table plane.

    Drag (SI): F_d = -0.5 * Cd * rho * A * |v| * v  (vector form; magnitude 0.5*Cd*rho*A*|v|^2).
    Magnus: F_m = S * (omega x v); here omega is out-of-plane (z), producing in-plane deflection.
    """
    vu_m, vv_m = _ball_velocity_uv_to_mps(ball_vu, ball_vv)
    v_mag = math.hypot(vu_m, vv_m)
    if v_mag > 1e-9:
        # Drag magnitude 0.5 * Cd * rho * A * v^2, direction -v_hat
        fd_mag = 0.5 * BALL_DRAG_CD * AIR_DENSITY_KG_M3 * BALL_CROSS_SECTION_M2 * v_mag * v_mag
        ax_drag = -fd_mag * (vu_m / v_mag) / BALL_MASS_KG
        ay_drag = -fd_mag * (vv_m / v_mag) / BALL_MASS_KG
    else:
        ax_drag = ay_drag = 0.0
    d_vu, d_vv = _ball_accel_mps2_to_dvu_dvv(ax_drag, ay_drag)
    ball_vu += d_vu
    ball_vv += d_vv

    # Magnus (z-component spin, velocity in table plane): a ~ omega x v
    # Scale S absorbs lift curve slope / air density coupling into this 2D game.
    om = float(ball_omega)
    d_vu_m = MAGNUS_S * om * (-vv_m) * PHYS_DT
    d_vv_m = MAGNUS_S * om * (vu_m) * PHYS_DT
    ball_vu += d_vu_m / VEL_UV_TO_MPS
    ball_vv += d_vv_m / VEL_UV_TO_MPS

    # Position: UV "velocity" stored as per-frame-ish; advance consistently at PHYS_DT with 30 FPS nominal
    ball_u += ball_vu * 30.0 * PHYS_DT
    ball_v += ball_vv * 30.0 * PHYS_DT
    # Light spin decay in flight (air viscosity on rotation — simplified)
    ball_omega = ball_omega * (1.0 - 0.12 * PHYS_DT)
    return ball_u, ball_v, ball_vu, ball_vv, ball_omega


def table_pixels_per_meter(corners):
    """Approximate screen pixels per meter along table depth (far to near midline)."""
    fl, fr, nl, nr = corners
    far_mid_y = 0.5 * (fl[1] + fr[1])
    near_mid_y = 0.5 * (nl[1] + nr[1])
    return max(40.0, abs(near_mid_y - far_mid_y) / TABLE_LENGTH_M)


def ai_smash_opportunity(ball_u, ball_v, ball_vv, ball_x, ball_y, corners, frame_w, frame_h):
    """
    Smash opportunity: ball on AI side (low v), moving toward AI (ball_vv < 0), and
    screen-space clearance above the net line ~30 cm (ITTF net height proxy).
    """
    if ball_vv >= 0.0:
        return False
    if ball_v >= NET_V - 0.02:
        return False
    _, net_y = uv_to_screen(0.5, NET_V, corners)
    ppm = table_pixels_per_meter(corners)
    # Ball image y above net (smaller y) by at least ~30 cm along table projection
    if (float(net_y) - float(ball_y)) <= AI_SMASH_CLEARANCE_M * ppm:
        return False
    return True


def predict_ball_uv(ball_u, ball_v, ball_vu, ball_vv, lookahead_s):
    """Linear 10 ms lookahead for impact / aim (predictive hitting)."""
    return (
        ball_u + ball_vu * 30.0 * lookahead_s,
        ball_v + ball_vv * 30.0 * lookahead_s,
    )


def apply_spin_from_tangential(ball_omega, v_tangent_uv):
    """Friction-to-spin: 20% of relative tangential motion feeds spin rate (game units)."""
    w = ball_omega + SPIN_TRANSFER_FRAC * (v_tangent_uv / max(BALL_RADIUS_M, 1e-6))
    return clamp(w, -220.0, 220.0)


def draw_text(frame, text, x, y, color=(255, 255, 255), scale=0.8, thickness=2):
    cv2.putText(
        frame,
        text,
        (int(x), int(y)),
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        color,
        thickness,
        cv2.LINE_AA,
    )


def rotate_point(px, py, cx, cy, angle_deg):
    angle = math.radians(angle_deg)
    s = math.sin(angle)
    c = math.cos(angle)

    px -= cx
    py -= cy

    x_new = px * c - py * s
    y_new = px * s + py * c

    return int(x_new + cx), int(y_new + cy)


def draw_rotated_rectangle(frame, center, size, angle, color):
    rect = (center, size, angle)
    box = cv2.boxPoints(rect)
    box = box.astype(np.int32)
    cv2.fillPoly(frame, [box], color)
    cv2.polylines(frame, [box], True, (255, 255, 255), 2)


def draw_player_racket(frame, cx, cy, angle, scale):
    sw = max(24, int(PLAYER_RACKET_W * scale))
    sh = max(18, int(PLAYER_RACKET_H * scale))

    cv2.ellipse(
        frame,
        (int(cx), int(cy)),
        (sw // 2, sh // 2),
        angle,
        0,
        360,
        (20, 20, 210),
        -1,
    )
    cv2.ellipse(
        frame,
        (int(cx), int(cy)),
        (max(6, sw // 2 - 10), max(6, sh // 2 - 10)),
        angle,
        0,
        360,
        (30, 30, 160),
        -1,
    )
    cv2.ellipse(
        frame,
        (int(cx), int(cy)),
        (sw // 2, sh // 2),
        angle,
        0,
        360,
        (255, 255, 255),
        max(2, int(2 * scale)),
    )

    handle_center_x = cx
    handle_center_y = cy + sh // 2 + int(RACKET_HANDLE_H * scale * 0.5) - 6
    hx, hy = rotate_point(handle_center_x, handle_center_y, cx, cy, angle)
    hw = max(16, int(RACKET_HANDLE_W * scale))
    hh = max(28, int(RACKET_HANDLE_H * scale))
    draw_rotated_rectangle(frame, (hx, hy), (hw, hh), angle, (80, 45, 20))


def draw_ai_racket(frame, cx, cy, scale, tilt_deg=0.0):
    hw = max(50, int(AI_RACKET_W * scale))
    hh = max(12, int(AI_RACKET_H * scale))
    if abs(tilt_deg) < 0.5:
        x1 = int(cx - hw // 2)
        y1 = int(cy - hh // 2)
        x2 = int(cx + hw // 2)
        y2 = int(cy + hh // 2)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (180, 70, 20), -1)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 255, 255), max(1, int(2 * scale)))
    else:
        rect = ((float(cx), float(cy)), (float(hw), float(hh)), float(tilt_deg))
        box = cv2.boxPoints(rect)
        box = np.int32(box)
        cv2.fillPoly(frame, [box], (180, 70, 20))
        cv2.polylines(frame, [box], True, (255, 255, 255), max(1, int(2 * scale)))
    draw_text(frame, "AI (across table)", int(cx - hw // 2), int(cy - hh // 2) - 8, (255, 255, 255), 0.48, 1)


def rotated_ellipse_collision(
    ball_x, ball_y, radius, cx, cy, ellipse_w, ellipse_h, angle_deg, margin=22
):
    a = ellipse_w / 2 + radius + margin
    b = ellipse_h / 2 + radius + margin

    angle = math.radians(-angle_deg)
    cos_a = math.cos(angle)
    sin_a = math.sin(angle)

    dx = ball_x - cx
    dy = ball_y - cy

    local_x = dx * cos_a - dy * sin_a
    local_y = dx * sin_a + dy * cos_a

    value = (local_x * local_x) / (a * a) + (local_y * local_y) / (b * b)

    return value <= 1.0


def ai_rect_collision(ball_x, ball_y, radius, ai_x, ai_y, scale):
    hw = AI_RACKET_W * scale
    hh = AI_RACKET_H * scale
    x1 = ai_x - hw / 2
    y1 = ai_y - hh / 2
    x2 = ai_x + hw / 2
    y2 = ai_y + hh / 2

    closest_x = clamp(ball_x, x1, x2)
    closest_y = clamp(ball_y, y1, y2)

    dx = ball_x - closest_x
    dy = ball_y - closest_y

    return dx * dx + dy * dy <= radius * radius


def ball_hits_player_paddle(
    ball_x,
    ball_y,
    ball_r,
    prev_ball_x,
    prev_ball_y,
    cx,
    cy,
    pw,
    ph,
    angle_deg,
    margin,
    pose_history,
    sweep_steps=10,
):
    """
    Segment sweep (fast ball) + current pose + recent poses so smashes and
    follow-through still collide reliably.
    """

    def hit_at(px, py, pcx, pcy, ppw, pph, pang):
        return rotated_ellipse_collision(
            px, py, ball_r, pcx, pcy, ppw, pph, pang, margin=margin
        )

    n = max(5, int(sweep_steps))
    for i in range(n):
        t = i / max(1, (n - 1))
        sx = prev_ball_x + (ball_x - prev_ball_x) * t
        sy = prev_ball_y + (ball_y - prev_ball_y) * t
        if hit_at(sx, sy, cx, cy, pw, ph, angle_deg):
            return True
        for hx, hy, ha, hpw, hph in reversed(pose_history):
            if hit_at(sx, sy, hx, hy, hpw, hph, ha):
                return True
    return False


def smash_contact_allows_hit(
    ball_x,
    ball_y,
    ball_r,
    prev_ball_x,
    prev_ball_y,
    player_x,
    player_y,
    pw,
    ph,
    wrist_speed,
    ball_vv,
    ball_v,
    player_v,
):
    """
    Dedicated smash assist: when the ball is coming to you (ball_vv > 0) and
    your wrist moved fast this frame, treat near-misses along the ball path
    as hits so smashes connect reliably.
    """
    if ball_vv <= 0 or wrist_speed < SMASH_ASSIST_MIN_WRIST:
        return False
    # Only when the ball is already in your half of the table (normalized v)
    if ball_v < 0.48 or ball_v > min(0.99, player_v + 0.12):
        return False

    pad = 22.0 + min(55.0, wrist_speed * 0.62)
    reach = max(pw, ph) * 0.48 + float(ball_r) + pad

    def near_paddle(bx, by):
        return math.hypot(bx - player_x, by - player_y) <= reach

    if near_paddle(ball_x, ball_y):
        return True

    steps = 14
    for i in range(steps):
        t = i / max(1, steps - 1)
        bx = prev_ball_x + (ball_x - prev_ball_x) * t
        by = prev_ball_y + (ball_y - prev_ball_y) * t
        if near_paddle(bx, by):
            return True
    return False


# ======================================================
# MediaPipe Setup (Tasks Hand Landmarker — works on mediapipe>=0.10.31)
# ======================================================

BaseOptions = python.BaseOptions
HandLandmarker = vision.HandLandmarker
HandLandmarkerOptions = vision.HandLandmarkerOptions
VisionRunningMode = vision.RunningMode

landmarker = HandLandmarker.create_from_options(
    HandLandmarkerOptions(
        base_options=BaseOptions(
            model_asset_path=MODEL_PATH,
            delegate=(
                BaseOptions.Delegate.CPU
                if USE_MEDIAPIPE_CPU_DELEGATE
                else None
            ),
        ),
        running_mode=VisionRunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
)


# ======================================================
# Camera Setup
# ======================================================

cap = cv2.VideoCapture(CAMERA_INDEX)

if not cap.isOpened():
    print("Camera not opened. Try CAMERA_INDEX = 1 or 2")
    exit()

if REQUEST_CAMERA_WIDTH > 0 and REQUEST_CAMERA_HEIGHT > 0:
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(REQUEST_CAMERA_WIDTH))
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(REQUEST_CAMERA_HEIGHT))
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

ret, test_frame = cap.read()
if not ret:
    print("Camera frame not received.")
    cap.release()
    exit()

frame_h, frame_w, _ = test_frame.shape


# ======================================================
# Game Variables
# ======================================================

score = 0
lives = MAX_LIVES
game_over = False

# Normalized table coords
player_u = 0.5
player_v = PLAYER_V_CENTER
smooth_u = None
smooth_v = None
player_angle = 0
smooth_angle = 0

ai_u = 0.5
ai_v = AI_V

ball_u = 0.5
ball_v = 0.25
ball_vu = 0.0
ball_vv = BALL_VV_BASE
ball_omega = 0.0  # spin (rad/s game units) for Magnus coupling in-plane

ai_smash_pending = False
ai_tilt_deg = 0.0
ai_smash_cooldown_until = 0.0
last_player_hit_time = 0
last_ai_hit_time = 0
hit_message_time = 0

start_time = time.time()

pose_history = deque(maxlen=PLAYER_POSE_HISTORY_LEN)
prev_wrist_x = None
prev_wrist_y = None
last_wrist_speed = 0.0
last_ball_screen_x = None
last_ball_screen_y = None

wrist_vx = 0.0
wrist_vy = 0.0
hand_speed = 0.0
prev_racket_x = None
prev_racket_y = None
player_hit_cooldown_frames = 0
lost_hand_frames = 0

last_valid_wrist_x = None
last_valid_wrist_y = None
last_valid_vx = 0.0
last_valid_vy = 0.0
last_valid_racket_x = None
last_valid_racket_y = None
last_valid_racket_vx = 0.0
last_valid_racket_vy = 0.0

smash_anim_frames = 0
stored_smash_dir_x = 0.0
stored_smash_dir_y = 0.0
stored_smash_offset = 0.0

racket_x = None
racket_y = None
racket_speed = 0.0

loop_frame_idx = 0
cached_hand_lms = None
_fps_accum_frames = 0
_fps_accum_t0 = time.perf_counter()
_fps_display = 0.0
mp_hand_visible = False


def reset_ball(to_player=True):
    global ball_u, ball_v, ball_vu, ball_vv, ball_omega, last_ball_screen_x, last_ball_screen_y, prev_racket_x, prev_racket_y

    ball_u = float(np.random.uniform(0.38, 0.62))
    ball_v = float(AI_V + 0.08)

    ball_vu = float(np.random.choice([-1.0, 1.0]) * np.random.uniform(BALL_VU_JITTER * 0.6, BALL_VU_JITTER * 2.2))

    if to_player:
        ball_vv = float(np.random.uniform(BALL_VV_BASE * 0.85, BALL_VV_BASE * 1.35) * (BALL_START_SPEED_Y / 5.0))
    else:
        ball_vv = -float(np.random.uniform(BALL_VV_BASE * 0.85, BALL_VV_BASE * 1.35) * (BALL_START_SPEED_Y / 5.0))

    ball_vu, ball_vv = clamp_ball_uv_speed(ball_vu, ball_vv, BALL_UV_SPEED_MIN, BALL_UV_SPEED_MAX * 0.98)

    ball_omega = 0.0

    last_ball_screen_x = None
    last_ball_screen_y = None
    prev_racket_x = None
    prev_racket_y = None


def reset_game():
    global score, lives, game_over, last_player_hit_time, last_ai_hit_time, hit_message_time, ai_u
    global pose_history, prev_wrist_x, prev_wrist_y, last_wrist_speed, last_ball_screen_x, last_ball_screen_y
    global wrist_vx, wrist_vy, hand_speed, prev_racket_x, prev_racket_y, player_hit_cooldown_frames, lost_hand_frames
    global last_valid_wrist_x, last_valid_wrist_y, last_valid_vx, last_valid_vy
    global last_valid_racket_x, last_valid_racket_y, last_valid_racket_vx, last_valid_racket_vy
    global smash_anim_frames, stored_smash_dir_x, stored_smash_dir_y, stored_smash_offset
    global racket_x, racket_y, racket_speed
    global ball_omega, ai_smash_pending, ai_tilt_deg, ai_smash_cooldown_until
    global loop_frame_idx, cached_hand_lms, _fps_accum_frames, _fps_accum_t0, _fps_display, mp_hand_visible

    score = 0
    lives = MAX_LIVES
    game_over = False
    last_player_hit_time = 0
    last_ai_hit_time = 0
    hit_message_time = 0
    ai_u = 0.5
    pose_history.clear()
    prev_wrist_x = None
    prev_wrist_y = None
    last_wrist_speed = 0.0
    last_ball_screen_x = None
    last_ball_screen_y = None
    wrist_vx = 0.0
    wrist_vy = 0.0
    hand_speed = 0.0
    prev_racket_x = None
    prev_racket_y = None
    player_hit_cooldown_frames = 0
    lost_hand_frames = 0
    last_valid_wrist_x = None
    last_valid_wrist_y = None
    last_valid_vx = 0.0
    last_valid_vy = 0.0
    last_valid_racket_x = None
    last_valid_racket_y = None
    last_valid_racket_vx = 0.0
    last_valid_racket_vy = 0.0
    smash_anim_frames = 0
    stored_smash_dir_x = 0.0
    stored_smash_dir_y = 0.0
    stored_smash_offset = 0.0
    racket_x = None
    racket_y = None
    racket_speed = 0.0
    loop_frame_idx = 0
    cached_hand_lms = None
    _fps_accum_frames = 0
    _fps_accum_t0 = time.perf_counter()
    _fps_display = 0.0
    mp_hand_visible = False
    ball_omega = 0.0
    ai_smash_pending = False
    ai_tilt_deg = 0.0
    ai_smash_cooldown_until = 0.0
    reset_ball(to_player=True)


reset_ball(to_player=True)


# ======================================================
# Main Loop
# ======================================================

while True:
    ret, frame = cap.read()
    if not ret:
        break

    debug_player_hit = False
    debug_ball_speed = 0.0

    if player_hit_cooldown_frames > 0:
        player_hit_cooldown_frames -= 1

    frame = cv2.flip(frame, 1)
    frame_h, frame_w, _ = frame.shape

    corners = table_corners(frame_w, frame_h)

    det_w = DETECTION_WIDTH
    det_h = max(1, int(frame_h * det_w / frame_w))
    scale_x = frame_w / float(det_w)
    scale_y = frame_h / float(det_h)

    detection_ran = (loop_frame_idx % DETECTION_EVERY_N_FRAMES == 0)
    loop_frame_idx += 1

    hand_lms = None
    mp_result = None
    if detection_ran:
        det_frame = cv2.resize(frame, (det_w, det_h))
        rgb_det = cv2.cvtColor(det_frame, cv2.COLOR_BGR2RGB)
        rgb_det.flags.writeable = False
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_det)
        timestamp_ms = int((time.time() - start_time) * 1000)
        mp_result = landmarker.detect_for_video(mp_image, timestamp_ms)
        rgb_det.flags.writeable = True
        mp_hand_visible = bool(mp_result.hand_landmarks)
        if mp_hand_visible:
            hand_lms = mp_result.hand_landmarks[0]
            cached_hand_lms = hand_lms
            lost_hand_frames = 0
        else:
            lost_hand_frames += 1
    elif lost_hand_frames == 0 and cached_hand_lms is not None:
        hand_lms = cached_hand_lms

    have_hand_landmarks = hand_lms is not None

    _fps_accum_frames += 1
    _fps_now = time.perf_counter()
    if _fps_now - _fps_accum_t0 >= 0.5:
        _fps_display = _fps_accum_frames / (_fps_now - _fps_accum_t0)
        _fps_accum_frames = 0
        _fps_accum_t0 = _fps_now

    dark = np.zeros_like(frame)
    frame = cv2.addWeighted(frame, 0.62, dark, 0.38, 0)

    draw_perspective_table(frame, corners)

    hand_speed = 0.0
    wrist_vx = 0.0
    wrist_vy = 0.0

    if smooth_u is None:
        smooth_u = player_u
        smooth_v = player_v

    wrist_px = None
    wrist_py = None

    if have_hand_landmarks:
        wrist = hand_lms[WRIST_IDX]
        middle_base = hand_lms[MIDDLE_MCP_IDX]

        wrist_x_small = wrist.x * det_w
        wrist_y_small = wrist.y * det_h
        wrist_px = int(wrist_x_small * scale_x)
        wrist_py = int(wrist_y_small * scale_y)

        if prev_wrist_x is None or prev_wrist_y is None:
            prev_wrist_x = wrist_px
            prev_wrist_y = wrist_py
            wrist_vx = 0.0
            wrist_vy = 0.0
            hand_speed = 0.0
        else:
            wrist_vx = float(wrist_px - prev_wrist_x)
            wrist_vy = float(wrist_py - prev_wrist_y)
            hand_speed = float(math.sqrt(wrist_vx * wrist_vx + wrist_vy * wrist_vy))

        prev_wrist_x = wrist_px
        prev_wrist_y = wrist_py
        last_wrist_speed = hand_speed

        last_valid_wrist_x = float(wrist_px)
        last_valid_wrist_y = float(wrist_py)
        last_valid_vx = wrist_vx
        last_valid_vy = wrist_vy

        smash_mode = hand_speed > SMASH_THRESHOLD

        if smash_mode and smash_anim_frames <= 0:
            smash_anim_frames = SMASH_ANIM_TOTAL_FRAMES
            if hand_speed > 0.0:
                stored_smash_dir_x = wrist_vx / hand_speed
                stored_smash_dir_y = wrist_vy / hand_speed
            else:
                stored_smash_dir_x = 0.0
                stored_smash_dir_y = 0.0
            stored_smash_offset = min(hand_speed * 2.5, float(MAX_SMASH_OFFSET))

        target_u = clamp((wrist_px / frame_w - 0.08) / 0.84, 0.12, 0.88)
        target_v = clamp(0.52 + (wrist_py / frame_h) * 0.44, 0.70, 0.96)

        if (
            mp_result is not None
            and mp_result.hand_world_landmarks
            and len(mp_result.hand_world_landmarks) > 0
        ):
            wlm = mp_result.hand_world_landmarks[0]
            world_z = float(wlm[WRIST_IDX].z)
            target_v += clamp(-world_z * WORLD_Z_TO_V, -0.07, 0.07)

        smooth_u = smooth_u * (1.0 - NORMAL_SMOOTH_FACTOR) + target_u * NORMAL_SMOOTH_FACTOR
        smooth_v = smooth_v * (1.0 - NORMAL_SMOOTH_FACTOR) + target_v * NORMAL_SMOOTH_FACTOR

        player_u = float(smooth_u)
        player_v = float(smooth_v)

        middle_x = middle_base.x * det_w * scale_x
        middle_y = middle_base.y * det_h * scale_y

        dx = middle_x - wrist_px
        dy = middle_y - wrist_py
        raw_angle = math.degrees(math.atan2(dy, dx)) + 90

        angle_blend = 0.85 if smash_mode else 0.2
        smooth_angle = smooth_angle * (1.0 - angle_blend) + raw_angle * angle_blend
        player_angle = clamp(smooth_angle, -55, 55)

        for lm in hand_lms:
            px_lm = int(lm.x * det_w * scale_x)
            py_lm = int(lm.y * det_h * scale_y)
            cv2.circle(frame, (px_lm, py_lm), 3, (255, 150, 0), -1)

        cv2.circle(frame, (int(wrist_px), int(wrist_py)), 9, (0, 255, 0), -1)

    else:
        if lost_hand_frames <= MAX_LOST_HAND_FRAMES and last_valid_wrist_x is not None:
            wrist_px = int(
                clamp(last_valid_wrist_x + last_valid_vx * PREDICTION_DECAY, 0.0, float(frame_w - 1))
            )
            wrist_py = int(
                clamp(last_valid_wrist_y + last_valid_vy * PREDICTION_DECAY, 0.0, float(frame_h - 1))
            )
            last_valid_wrist_x = float(wrist_px)
            last_valid_wrist_y = float(wrist_py)
            last_valid_vx *= 0.9
            last_valid_vy *= 0.9
            wrist_vx = float(last_valid_vx)
            wrist_vy = float(last_valid_vy)
            hand_speed = float(math.sqrt(wrist_vx * wrist_vx + wrist_vy * wrist_vy))
            last_wrist_speed = max(last_wrist_speed * 0.95, hand_speed)

            target_u = clamp((wrist_px / frame_w - 0.08) / 0.84, 0.12, 0.88)
            target_v = clamp(0.52 + (wrist_py / frame_h) * 0.44, 0.70, 0.96)
            smooth_u = smooth_u * (1.0 - NORMAL_SMOOTH_FACTOR) + target_u * NORMAL_SMOOTH_FACTOR
            smooth_v = smooth_v * (1.0 - NORMAL_SMOOTH_FACTOR) + target_v * NORMAL_SMOOTH_FACTOR
            player_u = float(smooth_u)
            player_v = float(smooth_v)
        elif lost_hand_frames > MAX_LOST_HAND_FRAMES:
            prev_wrist_x = None
            prev_wrist_y = None
            last_wrist_speed *= 0.88
            hand_speed = 0.0
            smash_anim_frames = 0
            last_valid_wrist_x = None
            last_valid_wrist_y = None
            last_valid_vx = 0.0
            last_valid_vy = 0.0
            last_valid_racket_x = None
            last_valid_racket_y = None
            last_valid_racket_vx = 0.0
            last_valid_racket_vy = 0.0
            cached_hand_lms = None

    hand_detected = have_hand_landmarks or (0 < lost_hand_frames <= MAX_LOST_HAND_FRAMES)

    if not have_hand_landmarks and not detection_ran and lost_hand_frames > 0:
        lost_hand_frames += 1

    player_u = clamp(player_u, 0.14, 0.86)
    player_v = clamp(player_v, 0.68, 0.96)

    player_x, player_y = uv_to_screen(player_u, player_v, corners)
    s_player = depth_scale(player_v)
    pw = PLAYER_RACKET_W * s_player
    ph = PLAYER_RACKET_H * s_player

    wx = (
        float(wrist_px)
        if wrist_px is not None
        else (
            float(last_valid_wrist_x)
            if last_valid_wrist_x is not None
            else float(player_x)
        )
    )
    wy = (
        float(wrist_py)
        if wrist_py is not None
        else (
            float(last_valid_wrist_y)
            if last_valid_wrist_y is not None
            else float(player_y)
        )
    )

    smash_anim_this_frame = smash_anim_frames

    margin = 40.0
    if smash_anim_this_frame > 0:
        target_racket_x = wx + stored_smash_dir_x * stored_smash_offset
        target_racket_y = wy + stored_smash_dir_y * stored_smash_offset
        smash_anim_frames -= 1
    elif not have_hand_landmarks and 0 < lost_hand_frames <= MAX_LOST_HAND_FRAMES and last_valid_racket_x is not None:
        target_racket_x = last_valid_racket_x + last_valid_racket_vx * PREDICTION_DECAY
        target_racket_y = last_valid_racket_y + last_valid_racket_vy * PREDICTION_DECAY
    else:
        target_racket_x = wx
        target_racket_y = wy

    target_racket_x = clamp(target_racket_x, margin, float(frame_w - 1) - margin)
    target_racket_y = clamp(target_racket_y, margin, float(frame_h - 1) - margin)

    smooth_factor = SMASH_SMOOTH_FACTOR if smash_anim_this_frame > 0 else NORMAL_SMOOTH_FACTOR
    if prev_racket_x is None or prev_racket_y is None:
        racket_x = target_racket_x
        racket_y = target_racket_y
    else:
        racket_x = prev_racket_x * (1.0 - smooth_factor) + target_racket_x * smooth_factor
        racket_y = prev_racket_y * (1.0 - smooth_factor) + target_racket_y * smooth_factor

    racket_x = clamp(racket_x, 0.0, float(frame_w - 1))
    racket_y = clamp(racket_y, 0.0, float(frame_h - 1))

    if prev_racket_x is not None and prev_racket_y is not None:
        racket_speed = float(distance(racket_x, racket_y, prev_racket_x, prev_racket_y))
    else:
        racket_speed = float(hand_speed)

    last_valid_racket_x = float(racket_x)
    last_valid_racket_y = float(racket_y)
    if prev_racket_x is not None and prev_racket_y is not None:
        last_valid_racket_vx = float(racket_x - prev_racket_x)
        last_valid_racket_vy = float(racket_y - prev_racket_y)
    else:
        last_valid_racket_vx = 0.0
        last_valid_racket_vy = 0.0

    if not game_over:
        if last_ball_screen_x is None:
            prev_ball_x, prev_ball_y = uv_to_screen(ball_u, ball_v, corners)
        else:
            prev_ball_x, prev_ball_y = last_ball_screen_x, last_ball_screen_y

        current_time = time.time()
        bx_pre, by_pre = uv_to_screen(ball_u, ball_v, corners)
        if (
            ai_smash_opportunity(ball_u, ball_v, ball_vv, bx_pre, by_pre, corners, frame_w, frame_h)
            and current_time > ai_smash_cooldown_until
        ):
            ai_smash_pending = True
        if ball_vv > 0.0:
            ai_smash_pending = False

        for _ in range(PHYS_SUBSTEPS):
            ball_u, ball_v, ball_vu, ball_vv, ball_omega = integrate_ball_air(
                ball_u, ball_v, ball_vu, ball_vv, ball_omega
            )
            if ball_u <= 0.06:
                ball_u = 0.06
                ball_vu *= -1.0
            if ball_u >= 0.94:
                ball_u = 0.94
                ball_vu *= -1.0

        ai_tilt_deg *= 0.92

        pu, pv = predict_ball_uv(ball_u, ball_v, ball_vu, ball_vv, PREDICT_HIT_S)
        ai_u = ai_u * (1.0 - AI_TRACK_U) + pu * AI_TRACK_U
        ai_u = clamp(ai_u, 0.22, 0.78)

        ball_x, ball_y = uv_to_screen(ball_u, ball_v, corners)
        s_ball = depth_scale(ball_v)
        ball_r = max(8, int(BALL_RADIUS * s_ball))

        ai_x, ai_y = uv_to_screen(ai_u, ai_v, corners)
        s_ai = depth_scale(ai_v)

        smash_strength = clamp(
            (last_wrist_speed - SMASH_SPEED_SOFT)
            / max(1e-6, SMASH_SPEED_HARD - SMASH_SPEED_SOFT),
            0.0,
            1.0,
        )
        extra_margin = (
            (SMASH_RACKET_RADIUS - NORMAL_RACKET_RADIUS) * 0.35
            if smash_anim_this_frame > 0
            else 0
        )
        hit_margin = min(
            58,
            int(24 + smash_strength * 30 + min(22.0, ball_vv * 2600.0) + extra_margin),
        )

        sweep_steps = 18 if max(last_wrist_speed, racket_speed) > 14.0 else 11

        player_hit_geom = ball_hits_player_paddle(
            ball_x,
            ball_y,
            ball_r,
            prev_ball_x,
            prev_ball_y,
            racket_x,
            racket_y,
            pw,
            ph,
            player_angle,
            hit_margin,
            pose_history,
            sweep_steps=sweep_steps,
        )
        player_hit_smash = smash_contact_allows_hit(
            ball_x,
            ball_y,
            ball_r,
            prev_ball_x,
            prev_ball_y,
            racket_x,
            racket_y,
            pw,
            ph,
            max(last_wrist_speed, racket_speed),
            ball_vv,
            ball_v,
            player_v,
        )
        prx = prev_racket_x if prev_racket_x is not None else racket_x
        pry = prev_racket_y if prev_racket_y is not None else racket_y
        path_radius = SMASH_RACKET_RADIUS if smash_anim_this_frame > 0 else NORMAL_RACKET_RADIUS
        player_hit_path = player_circle_path_hits_ball(
            ball_x, ball_y, racket_x, racket_y, prx, pry, path_radius
        )
        player_hit = player_hit_geom or player_hit_smash or player_hit_path

        if player_hit and ball_vv > 0 and player_hit_cooldown_frames <= 0:
            player_hit_cooldown_frames = HIT_COOLDOWN_FRAMES
            hit_message_time = time.time()
            score += 1

            ball_v = clamp(player_v - 0.06, AI_V + 0.04, 0.94)

            direction = 1 if racket_x < (frame_w // 2) else -1
            racket_vx_px = last_valid_racket_vx
            racket_vy_px = last_valid_racket_vy

            combined_racket = math.hypot(racket_vx_px, racket_vy_px)
            wrist_s = max(hand_speed, last_wrist_speed)
            strike_speed = 0.58 * combined_racket + 0.42 * wrist_s

            hit_face = player_hit_geom
            hit_path_only = player_hit_path and not hit_face
            hit_assist_only = player_hit_smash and not hit_face and not hit_path_only

            if hit_face:
                q_contact = 1.0
            elif hit_path_only:
                q_contact = HIT_PATH_CONTACT_SCALE + (1.0 - HIT_PATH_CONTACT_SCALE) * min(
                    1.0, strike_speed / 22.0
                )
            elif hit_assist_only:
                q_contact = HIT_ASSIST_CONTACT_SCALE + (1.0 - HIT_ASSIST_CONTACT_SCALE) * min(
                    1.0, wrist_s / 24.0
                )
            else:
                q_contact = 0.52

            shot_x = float(direction)
            shot_y = -0.55
            shot_mag = math.hypot(shot_x, shot_y) + 1e-9
            sx, sy = shot_x / shot_mag, shot_y / shot_mag
            rm = combined_racket + 1e-6
            if combined_racket < 0.25:
                q_align = 0.62
            else:
                rdx, rdy = racket_vx_px / rm, racket_vy_px / rm
                align = rdx * sx + rdy * sy
                q_align = clamp(
                    HIT_ALIGN_MIN_SCALE
                    + (1.0 - HIT_ALIGN_MIN_SCALE)
                    * max(0.0, min(1.0, (align + 0.4) / 1.45)),
                    HIT_ALIGN_MIN_SCALE,
                    1.0,
                )

            q_move = min(1.0, strike_speed / HIT_MOVEMENT_GATE_SPEED) ** 0.78
            if strike_speed < 0.75:
                q_move *= strike_speed / 0.75

            impulse = clamp(q_contact * q_align * q_move, HIT_IMPULSE_MIN, 1.0)

            t_hit = clamp(
                (strike_speed - HIT_COMBINED_SPEED_SOFT)
                / max(1e-6, HIT_COMBINED_SPEED_HARD - HIT_COMBINED_SPEED_SOFT),
                0.0,
                1.0,
            )

            wants_smash = (
                smash_anim_this_frame > 0
                and wrist_s > SMASH_THRESHOLD * 0.55
                and t_hit > 0.22
                and q_contact > 0.55
            )

            if wants_smash:
                smash_power = impulse * (6.8 + t_hit * t_hit * 58.0)
                ball_vu = float(direction) * (smash_power / 200.0) * COR_ITTF
                ball_vv = (
                    -(
                        abs(ball_vv) * (0.4 + 0.6 * impulse)
                        + smash_power / 152.0
                        + BALL_SPEED_INCREASE / 68.0
                    )
                    * COR_ITTF
                    + racket_vy_px * (0.15 / 380.0) * impulse
                )
            else:
                normal_power = impulse * (0.88 + t_hit * 23.5)
                ball_vu = float(direction) * (normal_power / 358.0) * COR_ITTF
                ball_vv = (
                    -(
                        abs(ball_vv) * (0.52 + 0.48 * impulse)
                        + (BALL_SPEED_INCREASE / 138.0) * (0.5 + 0.5 * t_hit)
                    )
                    * COR_ITTF
                    + racket_vy_px * (0.08 / 380.0) * impulse
                )

            ball_vu += float((ball_u - player_u) / 0.35) * (BALL_START_SPEED_X / 920.0)
            if abs(ball_vu) < BALL_VU_JITTER * 0.35:
                ball_vu += float(np.random.choice([-1.0, 1.0]) * BALL_VU_JITTER)

            _sp_max = BALL_UV_SPEED_MAX_SMASH if wants_smash else BALL_UV_SPEED_MAX
            ball_vu, ball_vv = clamp_ball_uv_speed(ball_vu, ball_vv, BALL_UV_SPEED_MIN, _sp_max)

            # Friction-to-spin: portion of racket tangential motion feeds omega (Magnus source)
            v_rel_t = (last_valid_racket_vx + last_valid_racket_vy) * 0.0024 - ball_vu * 0.05
            ball_omega = apply_spin_from_tangential(ball_omega, v_rel_t)

            rr_hit = SMASH_RACKET_RADIUS if smash_anim_this_frame > 0 else NORMAL_RACKET_RADIUS
            left_x, _ = uv_to_screen(0.0, ball_v, corners)
            right_x, _ = uv_to_screen(1.0, ball_v, corners)
            span_px = abs(right_x - left_x)
            du_px = float(direction) * (rr_hit + float(ball_r) + 2.0)
            if span_px > 1e-3:
                ball_u = clamp(ball_u + du_px / span_px, 0.06, 0.94)
            else:
                ball_u = clamp(
                    ball_u
                    + float(direction)
                    * min(0.07, (rr_hit + float(ball_r) + 2.0) / max(180.0, float(frame_w)) * 0.14),
                    0.06,
                    0.94,
                )

        ai_hit = ai_rect_collision(ball_x, ball_y, ball_r, ai_x, ai_y, s_ai)

        if ai_hit and ball_vv < 0 and current_time - last_ai_hit_time > HIT_COOLDOWN:
            last_ai_hit_time = current_time
            do_smash = ai_smash_pending
            ai_smash_pending = False

            if do_smash:
                ai_smash_cooldown_until = current_time + 1.05
                ai_tilt_deg = AI_SMASH_TILT_DEG
                ball_v = clamp(ai_v + 0.05, AI_V, 0.55)
                pu, pv = predict_ball_uv(ball_u, ball_v, ball_vu, ball_vv, PREDICT_HIT_S)
                # Aim ~5 cm inside opponent back edge (near v = 1): shallow inset in normalized v
                inset_v = (AI_SMASH_TARGET_INSET_M / TABLE_LENGTH_M) * 0.22
                tgt_u = clamp(pu, 0.26, 0.74)
                tgt_v = clamp(0.97 - inset_v, 0.70, 0.985)
                du = tgt_u - ball_u
                dv = tgt_v - ball_v
                mag = math.hypot(du, dv) + 1e-7
                base = 0.034 * AI_SMASH_SPEED_MULT
                ball_vu = (du / mag) * base
                ball_vv = (dv / mag) * base
                ball_vu, ball_vv = clamp_ball_uv_speed(
                    ball_vu, ball_vv, BALL_UV_SPEED_MIN, BALL_UV_SPEED_MAX_SMASH
                )
                vt = ball_vu * 0.9 + ball_vv * 0.4
                ball_omega = apply_spin_from_tangential(ball_omega, vt * 0.09)
            else:
                ai_tilt_deg *= 0.55
                ball_v = clamp(ai_v + 0.05, AI_V, 0.5)
                ball_vv = (abs(ball_vv) + (BALL_SPEED_INCREASE / 138.0)) * COR_ITTF

                offset = (ball_u - ai_u) / 0.35
                ball_vu = float(offset) * (BALL_START_SPEED_X / 400.0) * COR_ITTF
                if abs(ball_vu) < BALL_VU_JITTER * 0.5:
                    ball_vu = float(np.random.choice([-1.0, 1.0]) * BALL_VU_JITTER)
                ball_omega = apply_spin_from_tangential(ball_omega, (ball_u - ai_u) * 0.14)
                ball_vu, ball_vv = clamp_ball_uv_speed(ball_vu, ball_vv, BALL_UV_SPEED_MIN, BALL_UV_SPEED_MAX)

        if ball_v < 0.02:
            score += 2
            reset_ball(to_player=True)

        if ball_v > 1.01:
            lives -= 1
            if lives <= 0:
                game_over = True
            else:
                reset_ball(to_player=True)

        ball_x, ball_y = uv_to_screen(ball_u, ball_v, corners)
        s_ball = depth_scale(ball_v)
        ball_r = max(8, int(BALL_RADIUS * s_ball))

        debug_player_hit = player_hit
        debug_ball_speed = math.hypot(ball_vu, ball_vv)

        last_ball_screen_x = float(ball_x)
        last_ball_screen_y = float(ball_y)
    else:
        ball_x, ball_y = uv_to_screen(ball_u, ball_v, corners)
        s_ball = depth_scale(ball_v)
        ball_r = max(8, int(BALL_RADIUS * s_ball))
        ai_x, ai_y = uv_to_screen(ai_u, ai_v, corners)
        s_ai = depth_scale(ai_v)
        debug_ball_speed = math.hypot(ball_vu, ball_vv)

    dbg_hand = max(hand_speed, last_wrist_speed)
    dbg_rr = SMASH_RACKET_RADIUS if smash_anim_this_frame > 0 else NORMAL_RACKET_RADIUS
    dbg_x = 35
    dbg_y = 52
    dbg_fs = 0.45
    dbg_th = 1
    dc = (200, 255, 200)

    draw_text(frame, f"FPS: {_fps_display:.1f}", dbg_x, dbg_y, dc, dbg_fs, dbg_th)
    dbg_y += 16
    draw_text(frame, f"hand_detected: {hand_detected}", dbg_x, dbg_y, dc, dbg_fs, dbg_th)
    dbg_y += 16
    draw_text(frame, f"hand_speed: {dbg_hand:.1f}", dbg_x, dbg_y, dc, dbg_fs, dbg_th)
    dbg_y += 16
    draw_text(frame, f"racket_speed: {racket_speed:.1f}", dbg_x, dbg_y, dc, dbg_fs, dbg_th)
    dbg_y += 16
    draw_text(frame, f"smash_mode: {dbg_hand > SMASH_THRESHOLD}", dbg_x, dbg_y, dc, dbg_fs, dbg_th)
    dbg_y += 16
    draw_text(frame, f"smash_anim_frames: {smash_anim_frames}", dbg_x, dbg_y, dc, dbg_fs, dbg_th)
    dbg_y += 16
    draw_text(frame, f"lost_hand_frames: {lost_hand_frames}", dbg_x, dbg_y, dc, dbg_fs, dbg_th)
    dbg_y += 16
    draw_text(frame, f"hit_detected: {debug_player_hit}", dbg_x, dbg_y, dc, dbg_fs, dbg_th)
    dbg_y += 16
    draw_text(frame, f"racket_radius: {dbg_rr}", dbg_x, dbg_y, dc, dbg_fs, dbg_th)
    dbg_y += 16
    draw_text(frame, "HandLandmarker (tasks)", dbg_x, dbg_y, dc, dbg_fs, dbg_th)
    dbg_y += 16
    draw_text(frame, f"detection_width: {DETECTION_WIDTH}", dbg_x, dbg_y, dc, dbg_fs, dbg_th)
    dbg_y += 16
    _dtxt = "CPU" if USE_MEDIAPIPE_CPU_DELEGATE else "auto"
    draw_text(frame, f"MP delegate: {_dtxt}", dbg_x, dbg_y, dc, dbg_fs, dbg_th)
    dbg_y += 16
    draw_text(frame, f"phys_substeps: {PHYS_SUBSTEPS}", dbg_x, dbg_y, dc, dbg_fs, dbg_th)
    dbg_y += 16
    draw_text(frame, f"ball_speed: {debug_ball_speed:.4f}", dbg_x, dbg_y, dc, dbg_fs, dbg_th)

    draw_ai_racket(frame, ai_x, ai_y, s_ai, ai_tilt_deg)
    draw_player_racket(frame, int(racket_x), int(racket_y), player_angle, s_player)

    cv2.circle(frame, (int(ball_x), int(ball_y)), ball_r, (0, 255, 255), -1)
    cv2.circle(frame, (int(ball_x), int(ball_y)), ball_r, (255, 255, 255), 2)

    draw_text(frame, f"Score: {score}", 35, 42, (255, 255, 255), 0.9, 2)
    draw_text(frame, f"Lives: {lives}", frame_w - 150, 42, (255, 255, 255), 0.9, 2)

    if hand_detected:
        draw_text(
            frame,
            "Hard swing = fast return  |  Soft hand = gentle return",
            35,
            frame_h - 20,
            (0, 255, 0),
            0.48,
            2,
        )
    else:
        draw_text(frame, "Show your hand clearly to camera", 35, frame_h - 18, (0, 0, 255), 0.7, 2)

    if time.time() - hit_message_time < 0.35:
        draw_text(frame, "HIT!", frame_w // 2 - 55, 65, (0, 255, 0), 1.5, 4)

    if game_over:
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (frame_w, frame_h), (0, 0, 0), -1)
        frame = cv2.addWeighted(overlay, 0.60, frame, 0.40, 0)

        draw_text(frame, "GAME OVER", frame_w // 2 - 165, frame_h // 2 - 60, (0, 0, 255), 1.5, 4)
        draw_text(frame, f"Final Score: {score}", frame_w // 2 - 125, frame_h // 2, (255, 255, 255), 1.0, 2)
        draw_text(frame, "Press R to Restart", frame_w // 2 - 135, frame_h // 2 + 55, (0, 255, 255), 0.9, 2)

    cv2.imshow("AI Table Tennis - 3D Table (Perspective)", frame)

    key = cv2.waitKey(1) & 0xFF

    if key == ord("q"):
        break

    if key == ord("r"):
        reset_game()

    pose_history.append((racket_x, racket_y, player_angle, pw, ph))
    prev_racket_x = float(racket_x)
    prev_racket_y = float(racket_y)

cap.release()
landmarker.close()
cv2.destroyAllWindows()
