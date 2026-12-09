import cv2
import time
import numpy as np
import serial
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

arduino = serial.Serial('COM7', 115200)
time.sleep(1)

HAND_MODEL = 'hand_landmarker.task'
POSE_MODEL = 'pose_landmarker_full.task'

# ---------------------------------------------------------------- fingers
# order: thumb, index, middle, ring, pinky
NAMES = ["T", "I", "M", "R", "P"]
CHAINS = [
    [0, 1, 2, 3, 4],
    [0, 5, 6, 7, 8],
    [0, 9, 10, 11, 12],
    [0, 13, 14, 15, 16],
    [0, 17, 18, 19, 20],
]
N = len(CHAINS)

#                T      I      M      R      P
ENABLED    = [True,  True, True, True, True]   # only enabled fingers move
CURL_ON    = [100.0, 170.0, 170.0, 170.0, 170.0]   # curl deg above this -> close
CURL_OFF   = [ 50.0, 130.0, 130.0, 130.0, 130.0]   # curl deg below this -> open
INVERT     = [True, False, False, False, False]   # flip if that spool turns the wrong way
RUN_SPEED  = [   50,    50,    50,    50,    50]   # servo speed while moving, 1..100
RATE_CLOSE = [295.0, 295.0, 295.0, 295.0, 295.0]   # spool deg/s closing at RUN_SPEED
RATE_OPEN  = [200.0, 200.0, 200.0, 200.0, 200.0]   # spool deg/s opening at RUN_SPEED
POS_MIN    = [  0.0,   0.0,   0.0,   0.0,   0.0]   # hard lower bound (fully open)
POS_MAX    = [550.0, 550.0, 550.0, 550.0, 550.0]   # hard upper bound (fully closed)

# ---------------------------------------------------------------- arm (pitch / yaw source)
ARM = 'right'                       # which of YOUR arms drives yaw (and pitch if PITCH_SOURCE = 'arm')
ELBOW, WRIST = (14, 16) if ARM == 'right' else (13, 15)
SHOW_UI = False                     # False = hide the HUD numbers only (tracking dots stay); 'u' toggles live
# Where pitch comes from:
#   'hand' = wrist bend forward / back relative to your palm (hand direction vs forearm direction, about the
#            axis across the palm). Works at any forearm roll; the bend direction rolls with your hand.
#   'arm'  = tilt of the elbow -> wrist line (pose landmarks), the old method (camera-fixed, not roll-proof).
PITCH_SOURCE = 'arm'
# Yaw as 3 discrete positions (like finger curl / uncurl): -YAW_STEP, 0, +YAW_STEP.
YAW_DISCRETE = False                # False = yaw mirrors the forearm continuously (limited to AX_LIMIT); True = 3 fixed positions
YAW_STEP = 15.0                     # output deg for the left / right positions
YAW_ON = 15.0                       # tracked arm deg past neutral -> jump to that side
YAW_OFF = 8.0                       # tracked arm deg back inside this -> return to 0
# Pitch as 3 discrete positions: -PITCH_STEP, 0, +PITCH_STEP.
PITCH_DISCRETE = True               # False = go back to free pitch tracking
PITCH_STEP = 20.0                   # output deg for the toward / away positions
PITCH_ON = 15.0                     # tracked deg past neutral -> jump to that side
PITCH_OFF = 8.0                     # tracked deg back inside this -> return to 0
MIN_VIS = 0.5                       # ignore elbow/wrist below this visibility
UPRIGHT_MAX = 90.0                  # ignore frames where the forearm / hand is >90 deg from vertical
# Drop-out hold: one tracker losing you for a moment (because the OTHER motion hid or blurred it)
# must not reset the axis it feeds.
POSE_HOLD = 0.4                     # s: keep the last yaw / pitch when the arm drops out briefly (e.g. wrist hidden while rolling)
HAND_HOLD = 0.25                    # s: keep counting roll across short hand drop-outs (e.g. during a fast yaw swing)

# ---------------------------------------------------------------- roll / pitch / yaw config
# order: roll (ch5), pitch (ch6), yaw (ch7). Angles are output degrees (forearm side).
AX_NAMES     = ["ROLL", "PITCH", "YAW"]
#                  ROLL     PITCH    YAW
AX_ENABLED   = [   True,     False,    True]   # axis moves at all (r / p / y keys toggle live)
AX_LIMIT     = [    1e9,    20.0,    15.0]   # +/- deg from neutral (roll = continuous)
AX_SIGN      = [     -1,       1,      -1]   # flip if the tracked direction is backwards
AX_SERVO_INV = [  False,   False,   False]   # flip if the servo/gear turns the wrong way
AX_GEAR      = [    5.0,     1.0,     5.0]   # servo turns this many deg per 1 deg of output
AX_KP        = [    2.0,     0.8,     2.0]   # speed per servo-degree of error
AX_MIN_SPEED = [      8,      15,      15]   # below this the servo may not move at all
AX_MAX_SPEED = [    100,     100,     100]   # speed cap, 1..100
AX_DEADBAND  = [    2.0,     5.0,     2.0]   # output deg of error ignored
AX_SMOOTH    = [    0.5,     0.4,     0.5]   # 0..1, higher = more responsive, less smooth
AX_RATE_POS  = [  295.0,   295.0,   295.0]   # servo deg/s at speed +50 (measure with d / a keys)
AX_RATE_NEG  = [  295.0,   295.0,   295.0]   # servo deg/s at speed -50
AX_DEAD_ZONE = [    0,     1.0,     1.0]    # tracked deg ignored around neutral (unused for discrete axes)
AX_RET_MIN   = [      8,      60,      15]   # min speed on the return
AX_OVERSHOOT = [    0.0,    0.8,    0.0]   # swing past the target by this FRACTION of how far the arm was from center when the return began (0 = off)


class Axis:

    def __init__(self, name, limit, sign=1, servo_invert=False, gear=5.0,
                 kp=0.8, min_speed=8, max_speed=100, deadband=3.0,
                 smooth=0.3, rate50=295.0, rate50_neg=None, dead_zone=0.0,
                 return_min_speed=45, overshoot=0.0):
        self.name = name
        self.enabled = True
        self.limit = limit              # +/- degrees from neutral
        self.sign = sign                # flip if the tracked direction is backwards
        self.servo_invert = servo_invert  # flip if the servo/gear turns the wrong way
        self.gear = gear
        self.kp = kp                    # speed per servo-degree of error
        self.min_speed = min_speed      # below this the servo may not move at all
        self.max_speed = max_speed
        self.deadband = deadband        # output deg
        self.smooth = smooth            # 0..1, higher = more responsive, less smooth
        self.rate50 = rate50            # servo deg/s at speed +50 (MEASURE THIS per axis)
        self.rate50_neg = rate50 if rate50_neg is None else rate50_neg  # servo deg/s at speed -50
        self.dead_zone = dead_zone      # tracked deg ignored around neutral; only the excess counts
        self.return_min_speed = return_min_speed  # floor speed on the return, to beat gravity
        self.overshoot = overshoot      # fraction of the starting displacement to swing past the target
        self.over_active = False        # currently doing the overshoot leg of a return
        self.over_dir = 0.0             # direction of that return (+1 / -1)
        self.over_amt = 0.0             # overshoot distance for this return, output deg
        self.settling = False           # overshoot done, settling back (blocks a re-trigger)
        self.filt = 0.0
        self.target = 0.0
        self.pos = 0.0                  # dead-reckoned output degrees
        self.speed = 0

    def set_value(self, v):
        """v = tracked angle relative to neutral, in output degrees."""
        v = v * self.sign
        v = float(np.sign(v) * max(abs(v) - self.dead_zone, 0.0))   # ignore first dead_zone deg
        self.filt += self.smooth * (v - self.filt)
        self.target = float(np.clip(self.filt, -self.limit, self.limit))

    def set_target(self, v):
        """Set the target directly, in output degrees (no smoothing, no dead zone)."""
        self.filt = float(np.clip(v, -self.limit, self.limit))
        self.target = self.filt

    def step(self, dt):
        if not self.enabled:
            self.speed = 0
            self.over_active = False
            self.settling = False
            return
        err = self.target - self.pos
        if self.overshoot > 0:
            if self.settling and (abs(err) < self.deadband or err * self.over_dir > 0):
                self.settling = False               # settled, or arm moved off again: re-arm
            if not self.over_active and not self.settling and self.pos * err < 0:
                amt = self.overshoot * abs(self.pos)    # scales with how far out the arm was
                if amt > self.deadband and abs(err) > amt:
                    self.over_active = True
                    self.over_dir = 1.0 if err > 0 else -1.0
                    self.over_amt = amt
            if self.over_active:
                aim = float(np.clip(self.target + self.over_dir * self.over_amt,
                                    -self.limit, self.limit))
                if (aim - self.pos) * self.over_dir <= self.deadband:
                    self.over_active = False        # reached the overshoot point: settle back
                    self.settling = True
                else:
                    err = aim - self.pos
        if abs(err) < self.deadband:
            self.speed = 0
            return
        s = self.kp * err * self.gear
        returning = (self.pos * err) < 0      # target is closer to center than we are
        lo = self.return_min_speed if returning else self.min_speed
        s = np.sign(s) * np.clip(abs(s), lo, self.max_speed)
        self.speed = int(s)
        base = self.rate50 if self.speed > 0 else self.rate50_neg
        servo_rate = base * self.speed / 50.0               # servo deg/s, signed
        self.pos += servo_rate * dt / self.gear             # output deg
        self.pos = float(np.clip(self.pos, -self.limit, self.limit))

    def output(self):
        return -self.speed if self.servo_invert else self.speed

    def flip(self):
        """Reverse the tracked direction (toggles sign)."""
        self.sign = -self.sign
        self.filt = -self.filt
        self.target = -self.target
        self.over_active = False
        self.settling = False

    def zero_target(self):
        self.filt = 0.0
        self.target = 0.0
        self.over_active = False
        self.settling = False

    def zero_all(self):
        self.zero_target()
        self.pos = 0.0


AXES = [
    Axis(AX_NAMES[i], limit=AX_LIMIT[i], sign=AX_SIGN[i], servo_invert=AX_SERVO_INV[i],
         gear=AX_GEAR[i], kp=AX_KP[i], min_speed=AX_MIN_SPEED[i], max_speed=AX_MAX_SPEED[i],
         deadband=AX_DEADBAND[i], smooth=AX_SMOOTH[i], rate50=AX_RATE_POS[i],
         rate50_neg=AX_RATE_NEG[i], dead_zone=AX_DEAD_ZONE[i],
         return_min_speed=AX_RET_MIN[i],
         overshoot=AX_OVERSHOOT[i])
    for i in range(3)
]
for ax, en in zip(AXES, AX_ENABLED):
    ax.enabled = en
roll, pitch, yaw = AXES                         # channels 5, 6, 7
BASE_SIGN = {ax.name: ax.sign for ax in AXES}   # starting directions, for the REV indicator

hands = vision.HandLandmarker.create_from_options(
    vision.HandLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=HAND_MODEL),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
    )
)

pose = vision.PoseLandmarker.create_from_options(
    vision.PoseLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=POSE_MODEL),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
)


def vec(lm):
    return np.array([lm.x, lm.y, lm.z])


def vis(lm):
    v = getattr(lm, 'visibility', None)
    return 1.0 if v is None else v


def angle_deg(a, b):
    cos = np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9)
    return float(np.degrees(np.arccos(np.clip(cos, -1, 1))))


def finger_curl(hw, chain):
    pts = [vec(hw[i]) for i in chain]
    return sum(angle_deg(pts[i] - pts[i - 1], pts[i + 1] - pts[i])
               for i in range(1, len(pts) - 1))


def wrap180(a):
    return (a + 180.0) % 360.0 - 180.0


def palm_roll(hw):
    """Rotation of the palm about the wrist->middle-knuckle axis, in degrees.

    The zero-roll reference is the camera x axis carried through the hand's own tilt
    (swing in the image plane, then lift toward / away from the camera). So when the
    forearm yaws or pitches, the reference turns with it and the roll reading does not
    move; it only changes when the palm really turns about the forearm.
    With the hand upright this is identical to measuring against the camera x axis."""
    p0, p5, p9, p17 = vec(hw[0]), vec(hw[5]), vec(hw[9]), vec(hw[17])
    u = p9 - p0
    u /= np.linalg.norm(u) + 1e-9
    k = p5 - p17                       # pinky knuckle -> index knuckle
    k = k - np.dot(k, u) * u
    hxy = np.hypot(u[0], u[1])
    if hxy > 1e-3:
        r = np.array([-u[1] / hxy, u[0] / hxy, 0.0])   # camera x through the tilt; already perpendicular to u
    else:                              # hand pointing straight at the camera: fall back to plain camera x
        r = np.array([1.0, 0.0, 0.0])
        r = r - np.dot(r, u) * u
    kn, rn = np.linalg.norm(k), np.linalg.norm(r)
    if kn < 1e-6 or rn < 1e-6:
        return None                    # degenerate pose, skip this frame
    k /= kn
    r /= rn
    return float(np.degrees(np.arctan2(np.dot(np.cross(r, k), u), np.dot(r, k))))


def hand_pitch(hw, fvec=None):
    """Wrist bend, forward / back relative to the PALM (flexion / extension).

    Measured as the rotation of the hand direction (wrist -> middle knuckle) away from the
    forearm direction, about the axis running across the palm (pinky -> index knuckle).
    That axis turns with your hand, so the result means the same thing however far the
    forearm is rolled: palm to camera, thumb to camera, palm down, etc.

    fvec = forearm direction (elbow -> wrist) from the pose model. If None (arm not
    tracked), the forearm is assumed to point straight up.
    0 when the hand is in line with the forearm. Flip with AX_SIGN / Shift+P if backwards."""
    u = vec(hw[9]) - vec(hw[0])
    k = vec(hw[5]) - vec(hw[17])
    f = np.array([0.0, -1.0, 0.0]) if fvec is None else np.asarray(fvec, dtype=float)
    kn = np.linalg.norm(k)
    if np.linalg.norm(u) < 1e-6 or np.linalg.norm(f) < 1e-6 or kn < 1e-6:
        return None
    k = k / kn
    up = u - np.dot(u, k) * k          # hand direction, seen along the bend axis
    fp = f - np.dot(f, k) * k          # forearm direction, seen along the bend axis
    if np.linalg.norm(up) < 1e-6 or np.linalg.norm(fp) < 1e-6:
        return None
    return float(np.degrees(np.arctan2(np.dot(np.cross(fp, up), k), np.dot(fp, up))))


def forearm_angles(world):
    """Forearm direction (elbow -> wrist) from the pose world landmarks.
    Both angles are 0 when the forearm points straight up.
      pitch: tilt toward (+) / away from (-) the camera (elevation out of the image plane)
      yaw:   swing toward image +x (+) / -x (-) (swing within the image plane)
    The two are independent of each other: yaw is unchanged by pitch, and pitch is unchanged by yaw.
    Use the PITCH/YAW sign settings if a direction comes out backwards."""
    d = vec(world[WRIST]) - vec(world[ELBOW])
    dn = np.linalg.norm(d)
    if dn < 1e-6:
        return None
    d = d / dn
    yaw_a = float(np.degrees(np.arctan2(d[0], -d[1])))
    pitch_a = float(np.degrees(np.arcsin(np.clip(-d[2], -1.0, 1.0))))
    return pitch_a, yaw_a


def update_pitch(rel, state):
    """Feed a tracked pitch angle (relative to neutral) to the pitch axis. Returns the new state."""
    if PITCH_DISCRETE:
        v = rel * pitch.sign            # tracked deg, in the pitch axis' direction
        if v > PITCH_ON:
            state = 1
        elif v < -PITCH_ON:
            state = -1
        elif abs(v) < PITCH_OFF:
            state = 0                   # between OFF and ON: keep last state
        pitch.set_target(state * PITCH_STEP)
    else:
        pitch.set_value(rel)
    return state


def send(speeds, axis_out):
    out = [(-s if INVERT[i] else s) if ENABLED[i] else 0 for i, s in enumerate(speeds)]
    out += list(axis_out)                          # ch5 roll, ch6 pitch, ch7 yaw
    arduino.write((",".join(str(int(s)) for s in out) + "\n").encode())


# ---------------------------------------------------------------- state
curl = [0.0] * N
closed = [False] * N        # last commanded state, kept when the hand is lost
speed = [0] * N
pos = list(POS_MIN)         # estimated spool position, always within [POS_MIN, POS_MAX]

roll_raw = None
roll_prev = None       # previous raw roll angle, for frame-to-frame deltas
roll_total = 0.0       # cumulative forearm roll, never wraps

pitch_raw = None
yaw_raw = None
pitch_zero = 0.0       # neutral = hand / forearm straight up (absolute zero)
yaw_zero = 0.0         # press 'c' to re-zero at your current arm position if needed
pitch_state = 0         # discrete pitch: -1, 0, +1
yaw_state = 0           # discrete yaw: -1, 0, +1
pitch_ok = False          # HUD: is the pitch source currently tracked and upright?
pose_ok = False           # HUD: is the elbow/wrist currently tracked and upright?

manual_roll = 0        # debug: d = +40, a = -40, s = stop
manual_yaw = 0         # debug: j = +40, l = -40, k = stop (to test / time the yaw servo on its own)

videoCap = cv2.VideoCapture(0)
t0 = time.time()
last_ts = -1
last_loop = t0
last_hand_ok = t0      # last time the hand was seen (for the roll drop-out hold)
last_pose_ok = t0      # last time yaw was valid (for the yaw drop-out hold)
last_pitch_ok = t0     # last time pitch was valid (for the pitch drop-out hold)

while videoCap.isOpened():
    success, img = videoCap.read()
    if not success:
        continue

    now = time.time()
    loop_dt = now - last_loop
    last_loop = now

    h, w, _ = img.shape
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB,
                        data=cv2.cvtColor(img, cv2.COLOR_BGR2RGB))

    ts = int((now - t0) * 1000)
    if ts <= last_ts:
        ts = last_ts + 1
    last_ts = ts

    res = hands.detect_for_video(mp_image, ts)
    pres = pose.detect_for_video(mp_image, ts)

    pitch_ok = False

    # forearm direction (elbow -> wrist), the reference the wrist bend is measured against
    forearm_vec = None
    if pres.pose_world_landmarks and pres.pose_landmarks:
        _pl = pres.pose_landmarks[0]
        if vis(_pl[ELBOW]) > MIN_VIS and vis(_pl[WRIST]) > MIN_VIS:
            _wl = pres.pose_world_landmarks[0]
            forearm_vec = vec(_wl[WRIST]) - vec(_wl[ELBOW])

    # ---- hand: fingers + roll (+ pitch when PITCH_SOURCE = 'hand')
    if res.hand_world_landmarks:
        last_hand_ok = now
        hw = res.hand_world_landmarks[0]
        for lm in res.hand_landmarks[0]:
            cv2.circle(img, (int(lm.x * w), int(lm.y * h)), 6, (255, 0, 255), cv2.FILLED)

        for i in range(N):
            if not ENABLED[i]:
                continue
            curl[i] = finger_curl(hw, CHAINS[i])
            if curl[i] > CURL_ON[i]:
                closed[i] = True
            elif curl[i] < CURL_OFF[i]:
                closed[i] = False

        raw = palm_roll(hw)
        if raw is not None:
            roll_raw = raw
            if roll_prev is not None:
                roll_total += wrap180(raw - roll_prev)      # frame-to-frame change only
            roll_prev = raw
            roll.set_value(roll_total)

        if PITCH_SOURCE == 'hand':
            hp = hand_pitch(hw, forearm_vec)
            if hp is not None:
                pitch_raw = hp
                pitch_rel = wrap180(hp - pitch_zero)
                if abs(pitch_rel) < UPRIGHT_MAX:
                    pitch_state = update_pitch(pitch_rel, pitch_state)
                    pitch_ok = True

                # highlight the wrist -> middle knuckle line used for pitch
                p0 = res.hand_landmarks[0][0]
                p9 = res.hand_landmarks[0][9]
                cv2.line(img, (int(p0.x * w), int(p0.y * h)),
                         (int(p9.x * w), int(p9.y * h)), (0, 255, 255), 3)
    else:
        # hand lost. Short drop-outs (e.g. during a fast yaw swing) keep roll_prev so the
        # roll made during the gap is still counted; only a long loss resets it.
        if now - last_hand_ok > HAND_HOLD:
            roll_prev = None

    # ---- pose: forearm yaw (+ pitch when PITCH_SOURCE = 'arm')
    pose_ok = False
    if pres.pose_world_landmarks and pres.pose_landmarks:
        wl = pres.pose_world_landmarks[0]
        pl = pres.pose_landmarks[0]

        e = (int(pl[ELBOW].x * w), int(pl[ELBOW].y * h))
        wr = (int(pl[WRIST].x * w), int(pl[WRIST].y * h))
        cv2.line(img, e, wr, (0, 165, 255), 3)
        cv2.circle(img, e, 8, (0, 165, 255), cv2.FILLED)
        cv2.circle(img, wr, 8, (0, 165, 255), cv2.FILLED)

        if vis(pl[ELBOW]) > MIN_VIS and vis(pl[WRIST]) > MIN_VIS:
            ang = forearm_angles(wl)
            if ang is not None:
                arm_pitch, yaw_raw = ang
                yaw_rel = wrap180(yaw_raw - yaw_zero)

                if PITCH_SOURCE == 'arm':
                    pitch_raw = arm_pitch
                    pitch_rel = wrap180(arm_pitch - pitch_zero)
                    if abs(pitch_rel) < UPRIGHT_MAX:
                        pitch_state = update_pitch(pitch_rel, pitch_state)
                        pitch_ok = True

                if abs(yaw_rel) < UPRIGHT_MAX:
                    if YAW_DISCRETE:
                        v = yaw_rel * yaw.sign          # tracked deg, in the yaw axis' direction
                        if v > YAW_ON:
                            yaw_state = 1
                        elif v < -YAW_ON:
                            yaw_state = -1
                        elif abs(v) < YAW_OFF:
                            yaw_state = 0               # between OFF and ON: keep last state
                        yaw.set_target(yaw_state * YAW_STEP)
                    else:
                        yaw.set_value(yaw_rel)
                    pose_ok = True

    if pitch_ok:
        last_pitch_ok = now
    elif now - last_pitch_ok > POSE_HOLD:     # pitch source lost / not upright for a while -> return to center
        if PITCH_DISCRETE:
            pitch_state = 0
            pitch.set_target(0.0)
        else:
            pitch.set_value(0.0)

    if pose_ok:
        last_pose_ok = now
    elif now - last_pose_ok > POSE_HOLD:      # arm lost / not upright for a while -> yaw returns to center
        if YAW_DISCRETE:
            yaw_state = 0
            yaw.set_target(0.0)
        else:
            yaw.set_value(0.0)

    # ---- finger speeds
    for i in range(N):
        if not ENABLED[i]:
            speed[i] = 0
            continue

        target = POS_MAX[i] if closed[i] else POS_MIN[i]

        if pos[i] == target:
            speed[i] = 0
        else:
            direction = 1 if target > pos[i] else -1
            rate = RATE_CLOSE[i] if direction > 0 else RATE_OPEN[i]
            speed[i] = direction * RUN_SPEED[i]

            new_pos = pos[i] + direction * rate * loop_dt
            if (direction > 0 and new_pos >= target) or (direction < 0 and new_pos <= target):
                new_pos = target        # hard bound: stop exactly at the limit
                speed[i] = 0
            pos[i] = new_pos

    # ---- roll / pitch / yaw speeds
    for ax in AXES:
        ax.step(loop_dt)

    if manual_roll:
        roll_cmd = -manual_roll if roll.servo_invert else manual_roll
    else:
        roll_cmd = roll.output()

    if manual_yaw:
        yaw_cmd = -manual_yaw if yaw.servo_invert else manual_yaw
    else:
        yaw_cmd = yaw.output()

    send(speed, [roll_cmd, pitch.output(), yaw_cmd])

    # ---- HUD
    if SHOW_UI:
        row = 0
        for i in range(N):
            if not ENABLED[i]:
                continue
            cv2.putText(img,
                        f"{NAMES[i]} curl:{curl[i]:4.0f} {'CLOSED' if closed[i] else 'OPEN  '} "
                        f"spd:{speed[i]:+4d} pos:{pos[i]:3.0f}/{POS_MAX[i]:.0f}",
                        (10, 25 + 25 * row), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
            row += 1

        colors = [(0, 255, 255), (0, 165, 255), (255, 200, 0)]
        for ax, col in zip(AXES, colors):
            cv2.putText(img,
                        f"{ax.name} tgt:{ax.target:+6.0f} pos:{ax.pos:+6.0f} spd:{ax.speed:+4d}"
                        f"{'' if ax.enabled else '  OFF'}"
                        f"{'  REV' if ax.sign != BASE_SIGN[ax.name] else ''}",
                        (10, 25 + 25 * row), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2)
            row += 1

        cv2.putText(img,
                    f"RAW roll:{(roll_raw or 0):+7.1f} total:{roll_total:+8.1f}  "
                    f"pitch[{PITCH_SOURCE}]:{(pitch_raw or 0):+6.1f} yaw:{(yaw_raw or 0):+6.1f}",
                    (10, 25 + 25 * row), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        row += 1
        cv2.putText(img,
                    f"PITCH:{'OK' if pitch_ok else 'LOST'} {pitch_state:+d}  "
                    f"YAW:{'OK' if pose_ok else 'LOST'} {yaw_state:+d}  MANUAL:{manual_roll:+d}",
                    (10, 25 + 25 * row), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    cv2.imshow("CamOutput", cv2.flip(img, 1))
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('h'):       # finger physically fully open: set estimate to lower bound
        for i in range(N):
            pos[i] = POS_MIN[i]
    elif key == ord('m'):       # finger physically fully closed: set estimate to upper bound
        for i in range(N):
            pos[i] = POS_MAX[i]
    elif key == ord('c'):       # hold your arm / hand in neutral: zero roll, pitch and yaw tracking
        if roll_raw is not None:
            roll_prev = roll_raw
        roll_total = 0.0
        roll.zero_target()
        if pitch_raw is not None:
            pitch_zero = pitch_raw
        if yaw_raw is not None:
            yaw_zero = yaw_raw
        pitch.zero_target()
        yaw.zero_target()
        pitch_state = 0
        yaw_state = 0
    elif key == ord('z'):       # mechanism at neutral: zero all three position estimates
        roll_total = 0.0
        pitch_state = 0
        yaw_state = 0
        for ax in AXES:
            ax.zero_all()
    elif key == ord('r'):       # toggle roll
        roll.enabled = not roll.enabled
    elif key == ord('p'):       # toggle pitch
        pitch.enabled = not pitch.enabled
    elif key == ord('y'):       # toggle yaw
        yaw.enabled = not yaw.enabled
    elif key == ord('u'):       # toggle HUD numbers
        SHOW_UI = not SHOW_UI
    elif key == ord('R'):       # Shift+R: reverse roll direction
        roll.flip()
    elif key == ord('P'):       # Shift+P: reverse pitch direction
        pitch.flip()
        pitch_state = -pitch_state
    elif key == ord('Y'):       # Shift+Y: reverse yaw direction
        yaw.flip()
        yaw_state = -yaw_state
    elif key == ord('d'):       # debug: spin roll servo one way
        manual_roll = 40
    elif key == ord('a'):       # debug: spin roll servo the other way
        manual_roll = -40
    elif key == ord('s'):       # debug: stop manual roll, back to tracking
        manual_roll = 0
    elif key == ord('j'):       # debug: spin yaw servo one way
        manual_yaw = 40
    elif key == ord('l'):       # debug: spin yaw servo the other way
        manual_yaw = -40
    elif key == ord('k'):       # debug: stop manual yaw, back to tracking
        manual_yaw = 0

send([0] * N, [0, 0, 0])
videoCap.release()
cv2.destroyAllWindows()
