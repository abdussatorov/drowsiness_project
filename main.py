"""
main.py v4 — Real-Time Multimodal Driver Drowsiness Detection
=============================================================
NEW IN V4:
  [FIX]    False-alarm fix — stronger debounce, softer thresholds, hysteresis
  [NEW-1]  LSTM temporal buffer — fatigue averaged over last N frames (not just 1)
  [NEW-2]  Telegram bot — sends alert photo + message to your phone
  [NEW-3]  Gaze heatmap — accumulates where eyes look, drawn as colour overlay
  [NEW-4]  Shared JSON state file — feeds the Streamlit dashboard in real time
  [NEW-5]  Attention heatmap overlay on the video frame

Usage:
  python main.py
  python main.py --source url http://192.168.1.9:8080/video
  python main.py --telegram-token TOKEN --telegram-chat CHAT_ID
"""

import argparse, threading, os, csv, collections, datetime, json, math, time
os.environ["PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION"] = "python"
import cv2
import numpy as np
import mediapipe as mp
import tensorflow as tf
try:
    _ = tf.keras.models
except AttributeError:
    import keras as _keras; tf.keras = _keras
import pygame
from scipy.spatial import distance
from scipy.io import wavfile

# Optional Telegram
try:
    import requests as _requests
    TELEGRAM_AVAILABLE = True
except Exception:
    TELEGRAM_AVAILABLE = False

# ============================================================
# CLI
# ============================================================
parser = argparse.ArgumentParser()
parser.add_argument("--source", nargs="+", default=["0"])
parser.add_argument("--telegram-token", default="", help="Telegram bot token")
parser.add_argument("--telegram-chat",  default="", help="Telegram chat ID")
args = parser.parse_args()

TELEGRAM_TOKEN   = args.telegram_token
TELEGRAM_CHAT_ID = args.telegram_chat
USE_TELEGRAM     = TELEGRAM_AVAILABLE and bool(TELEGRAM_TOKEN) and bool(TELEGRAM_CHAT_ID)

_src = args.source
if len(_src) == 1 and _src[0] == "phone":
    CAMERA_SOURCE = "http://192.168.0.166:8080/video"; IS_IP_CAMERA = True
elif len(_src) == 2 and _src[0] == "url":
    CAMERA_SOURCE = _src[1]; IS_IP_CAMERA = True
else:
    try:    CAMERA_SOURCE = int(_src[0])
    except: CAMERA_SOURCE = _src[0]
    IS_IP_CAMERA = False

print(f"📷 Camera: {CAMERA_SOURCE} | Telegram: {'ON' if USE_TELEGRAM else 'OFF'}")

# ============================================================
# CONSTANTS
# ============================================================
DISPLAY_W, DISPLAY_H = 640, 480
SKIP_FRAMES   = 8 if IS_IP_CAMERA else 5
CALIB_SECONDS = 30
ALARM_WAV     = "alarm.wav"

# ---- Fusion weights ----
W_EYE, W_MOUTH, W_HEAD   = 0.50, 0.30, 0.20
W_CNN_EYE,  W_GEO_EYE    = 0.70, 0.30
W_CNN_MOUTH, W_GEO_MOUTH = 0.50, 0.50
EAR_SMOOTH_ALPHA          = 0.4
SMOOTH_ALPHA              = 0.25   # softer smoothing → less jumpy score

# ---- FIX: Safer default thresholds ----
EAR_THRESHOLD_DEF = 0.22   # was 0.25 — less sensitive
MAR_THRESHOLD_DEF = 0.65   # was 0.60 — less sensitive
EYE_CLOSE_FRAMES  = 20     # was 15
YAWN_FRAMES       = 25     # was 20

# ---- FIX: Stronger debounce ----
DANGER_CONFIRM    = 30     # was 10 — need 30 consecutive danger frames
DANGER_RELEASE    = 20     # frames of non-danger before cancelling alarm (hysteresis)

# ---- NEW: LSTM temporal buffer ----
LSTM_WINDOW       = 15     # average fatigue over last 15 frames
lstm_buffer       = collections.deque(maxlen=LSTM_WINDOW)

# ---- Environmental ----
HIGH_RISK_HOURS   = list(range(2, 6))
DRIVE_WARN_SEC    = 2 * 3600
DRIVE_DANGER_SEC  = 4 * 3600

# ---- Recording ----
RECORD_PRE_SEC, RECORD_POST_SEC, RECORD_FPS = 5, 5, 10
_frame_buffer    = collections.deque(maxlen=int(RECORD_PRE_SEC * RECORD_FPS))
_recording       = False
_rec_writer      = None
_rec_frames_left = 0
_rec_lock        = threading.Lock()

# ---- Trend ----
TREND_WINDOW_SEC  = 60
TREND_RISE_THRESH = 0.30   # was 0.25 — less trigger-happy
TREND_SAMPLES     = collections.deque(maxlen=300)

# ---- NEW: Gaze heatmap ----
_heatmap          = np.zeros((DISPLAY_H, DISPLAY_W), dtype=np.float32)
HEATMAP_DECAY     = 0.98   # each frame: heatmap * decay
HEATMAP_ALPHA     = 0.35   # blend opacity

# ---- Shared state for dashboard ----
STATE_FILE        = "outputs/state.json"

# Landmarks
LEFT_EYE  = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33,  160, 158, 133, 153, 144]
MOUTH     = [61, 291, 39, 181, 0, 17, 269, 405]
LEFT_EYE_DRAW  = [362,382,381,380,374,373,390,249,263,466,388,387,386,385,384,398]
RIGHT_EYE_DRAW = [33,7,163,144,145,153,154,155,133,173,157,158,159,160,161,246]
MOUTH_DRAW     = [61,185,40,39,37,0,267,269,270,409,291,375,321,405,314,17,84,181,91,146]
LEFT_IRIS  = [474, 475, 476, 477]
RIGHT_IRIS = [469, 470, 471, 472]

# ============================================================
# ALARM
# ============================================================
def _generate_alarm_wav(path, duration=3.0, sr=44100):
    pulse=int(sr*0.25); fade=int(sr*0.05); n=int(sr*duration)
    sig=np.zeros(n,dtype=np.float32)
    for i,s in enumerate(range(0,n,pulse)):
        e=min(s+pulse,n); seg=np.arange(e-s)
        freq=880 if i%2==0 else 440
        wave=np.sin(2*np.pi*freq*seg/sr).astype(np.float32)
        env=np.ones(len(wave),dtype=np.float32); f=min(fade,len(wave)//2)
        env[:f]=np.linspace(0,1,f); env[-f:]=np.linspace(1,0,f)
        sig[s:e]=wave*env
    peak=np.max(np.abs(sig)) or 1.0
    wavfile.write(path,sr,(sig/peak*0.9*32767).astype(np.int16))

# ============================================================
# INIT
# ============================================================
print("⏳ Initialising …")
pygame.mixer.init(frequency=44100, size=-16, channels=1, buffer=512)
if not os.path.isfile(ALARM_WAV): _generate_alarm_wav(ALARM_WAV)
try:
    alarm_sound=pygame.mixer.Sound(ALARM_WAV); alarm_channel=None
    print("✅ Alarm loaded.")
except Exception as e:
    alarm_sound=alarm_channel=None; print(f"⚠️ Alarm: {e}")

print("⏳ Loading CNN models …")
try:
    eye_model   = tf.keras.models.load_model('models/eye_model.keras')
    mouth_model = tf.keras.models.load_model('models/mouth_model.keras')
    print("✅ Models loaded.")
except Exception as e:
    print(f"❌ Model failed: {e}"); raise SystemExit(1)

mp_face_mesh = mp.solutions.face_mesh
face_mesh    = mp_face_mesh.FaceMesh(
    max_num_faces=1, refine_landmarks=True,
    min_detection_confidence=0.5, min_tracking_confidence=0.5)

os.makedirs('outputs', exist_ok=True)
os.makedirs('outputs/videos', exist_ok=True)

# ============================================================
# HELPERS
# ============================================================
def ear(lm,idx,w,h):
    pts=[(lm[i].x*w,lm[i].y*h) for i in idx]
    A=distance.euclidean(pts[1],pts[5]); B=distance.euclidean(pts[2],pts[4])
    C=distance.euclidean(pts[0],pts[3]); return (A+B)/(2*C+1e-6)

def mar(lm,idx,w,h):
    pts=[(lm[i].x*w,lm[i].y*h) for i in idx]
    A=distance.euclidean(pts[2],pts[6]); B=distance.euclidean(pts[3],pts[7])
    C=distance.euclidean(pts[0],pts[1]); return (A+B)/(2*C+1e-6)

def head_tilt(lm,w,h):
    le=(lm[133].x*w,lm[133].y*h); re=(lm[362].x*w,lm[362].y*h)
    nose=(lm[1].x*w,lm[1].y*h); chin=(lm[152].x*w,lm[152].y*h)
    roll=abs(np.degrees(np.arctan2(re[1]-le[1],re[0]-le[0])))
    pitch=abs((chin[1]-nose[1])/(h*0.1+1e-6)); return roll,pitch

def prep_frame(f):
    img=cv2.resize(f,(64,64)); img=cv2.cvtColor(img,cv2.COLOR_BGR2RGB)
    return np.expand_dims(img.astype(np.float32)/255.0,axis=0)

def prep_eye(f,lm,w,h):
    idx=LEFT_EYE+RIGHT_EYE
    xs=[int(lm[i].x*w) for i in idx]; ys=[int(lm[i].y*h) for i in idx]
    p=20; x1,y1=max(0,min(xs)-p),max(0,min(ys)-p)
    x2,y2=min(w,max(xs)+p),min(h,max(ys)+p)
    crop=f[y1:y2,x1:x2]
    if crop.size==0: return prep_frame(f)
    img=cv2.resize(crop,(64,64)); img=cv2.cvtColor(img,cv2.COLOR_BGR2RGB)
    return np.expand_dims(img.astype(np.float32)/255.0,axis=0)

def prep_face(f,lm,w,h):
    fidx=[10,338,297,332,284,251,389,356,454,323,361,288,397,365,
          379,378,400,377,152,148,176,149,150,136,172,58,132,93,
          234,127,162,21,54,103,67,109]
    xs=[int(lm[i].x*w) for i in fidx]; ys=[int(lm[i].y*h) for i in fidx]
    p=10; x1,y1=max(0,min(xs)-p),max(0,min(ys)-p)
    x2,y2=min(w,max(xs)+p),min(h,max(ys)+p)
    crop=f[y1:y2,x1:x2]
    if crop.size==0: return prep_frame(f)
    img=cv2.resize(crop,(64,64)); img=cv2.cvtColor(img,cv2.COLOR_BGR2RGB)
    return np.expand_dims(img.astype(np.float32)/255.0,axis=0)

def icolor(pct):
    if pct<30: r=int(pct/30*200); return (0,200-r,r)
    elif pct<60: t=(pct-30)/30; return (0,int((1-t)*165),90+int(t*255)//2)
    return (0,0,255)

def draw_outline(frame,lm,idx,w,h,color,t=1):
    pts=np.array([(int(lm[i].x*w),int(lm[i].y*h)) for i in idx],dtype=np.int32)
    cv2.polylines(frame,[pts],True,color,t)

def save_screenshot(frame,level):
    ts=time.strftime("%Y%m%d_%H%M%S"); path=f'outputs/alert_{level}_{ts}.jpg'
    cv2.imwrite(path,frame); return path

def start_alarm():
    global alarm_channel
    if alarm_sound and (alarm_channel is None or not alarm_channel.get_busy()):
        alarm_channel=alarm_sound.play(loops=-1)

def stop_alarm():
    global alarm_channel
    if alarm_channel: alarm_channel.stop(); alarm_channel=None

# ============================================================
# NEW: TELEGRAM
# ============================================================
def send_telegram(msg: str, image_path: str = None):
    if not USE_TELEGRAM: return
    def _send():
        try:
            url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}"
            _requests.post(f"{url}/sendMessage",
                           data={"chat_id": TELEGRAM_CHAT_ID, "text": msg}, timeout=5)
            if image_path and os.path.isfile(image_path):
                with open(image_path, "rb") as img:
                    _requests.post(f"{url}/sendPhoto",
                                   data={"chat_id": TELEGRAM_CHAT_ID},
                                   files={"photo": img}, timeout=10)
        except Exception as e:
            print(f"⚠️ Telegram error: {e}")
    threading.Thread(target=_send, daemon=True).start()

# ============================================================
# NEW: GAZE HEATMAP
# ============================================================
def update_heatmap(lm, w, h):
    global _heatmap
    try:
        # Get iris centre (average of iris landmarks)
        lx = int(np.mean([lm[i].x for i in LEFT_IRIS])  * w)
        ly = int(np.mean([lm[i].y for i in LEFT_IRIS])  * h)
        rx = int(np.mean([lm[i].x for i in RIGHT_IRIS]) * w)
        ry = int(np.mean([lm[i].y for i in RIGHT_IRIS]) * h)
        gx = (lx + rx) // 2;  gy = (ly + ry) // 2
        # Decay existing heatmap
        _heatmap *= HEATMAP_DECAY
        # Add gaussian blob at gaze point
        r = 30
        x1,y1 = max(0,gx-r), max(0,gy-r)
        x2,y2 = min(w,gx+r), min(h,gy+r)
        for y in range(y1, y2):
            for x in range(x1, x2):
                d = math.sqrt((x-gx)**2 + (y-gy)**2)
                _heatmap[y,x] += max(0.0, 1.0 - d/r)
    except Exception:
        pass

def draw_heatmap(frame):
    if _heatmap.max() < 0.01: return frame
    norm = np.clip(_heatmap / (_heatmap.max() + 1e-6), 0, 1)
    colored = cv2.applyColorMap((norm * 255).astype(np.uint8), cv2.COLORMAP_JET)
    mask = (norm > 0.05).astype(np.float32)
    mask3 = np.stack([mask]*3, axis=2)
    blended = (frame.astype(np.float32) * (1 - mask3 * HEATMAP_ALPHA) +
               colored.astype(np.float32) * mask3 * HEATMAP_ALPHA).astype(np.uint8)
    return blended

# ============================================================
# ENVIRONMENTAL
# ============================================================
def env_mult(drive_sec):
    h = datetime.datetime.now().hour
    hf = 2.0 if h in HIGH_RISK_HOURS else 1.0
    if   drive_sec >= DRIVE_DANGER_SEC: df,dl = 2.0, f">4h ×2"
    elif drive_sec >= DRIVE_WARN_SEC:   df,dl = 1.5, f">2h ×1.5"
    else:                               df,dl = 1.0, ""
    hl = f"{h:02d}h ×2" if h in HIGH_RISK_HOURS else ""
    parts = [x for x in [hl,dl] if x]
    return min(hf*df, 3.0), ("  ".join(parts) if parts else "Normal")

# ============================================================
# TREND
# ============================================================
def compute_trend(samples):
    if len(samples) < 10: return 0.0
    now_t=time.time(); pts=[(t,v) for t,v in samples if t>=now_t-TREND_WINDOW_SEC]
    if len(pts) < 5: return 0.0
    ts=np.array([p[0] for p in pts]); vs=np.array([p[1] for p in pts])
    ts=(ts-ts[0])/60.0
    return float(np.polyfit(ts,vs,1)[0]) if ts[-1]>0 else 0.0

# ============================================================
# RECORDING
# ============================================================
def start_recording(pre_frames):
    global _recording,_rec_writer,_rec_frames_left
    with _rec_lock:
        if _recording: return
        ts=time.strftime("%Y%m%d_%H%M%S"); path=f"outputs/videos/incident_{ts}.avi"
        _rec_writer=cv2.VideoWriter(path,cv2.VideoWriter_fourcc(*'XVID'),
                                    RECORD_FPS,(DISPLAY_W,DISPLAY_H))
        for f in pre_frames: _rec_writer.write(f)
        _rec_frames_left=int(RECORD_POST_SEC*RECORD_FPS); _recording=True
        print(f"🎬 Recording → {path}")

def feed_recording(frame):
    global _recording,_rec_writer,_rec_frames_left
    with _rec_lock:
        if not _recording: return
        _rec_writer.write(frame); _rec_frames_left-=1
        if _rec_frames_left<=0:
            _rec_writer.release(); _rec_writer=None; _recording=False
            print("🎬 Recording saved.")

# ============================================================
# SHARED STATE → Dashboard
# ============================================================
_state_lock = threading.Lock()
_state = {
    "fatigue_pct": 0, "status": "NORMAL", "ear": 0.0, "mar": 0.0,
    "roll": 0.0, "blink_rate": 0.0, "env_mult": 1.0, "env_label": "Normal",
    "yawn_count": 0, "eye_closure_count": 0, "distraction_count": 0,
    "drive_min": 0.0, "fps": 0.0, "trend_slope": 0.0,
    "alert_log": [], "fatigue_history": [], "timestamp": ""
}

def update_state(**kwargs):
    with _state_lock:
        _state.update(kwargs)
        _state["timestamp"] = time.strftime("%H:%M:%S")
    try:
        with open(STATE_FILE, "w") as f:
            json.dump(_state, f)
    except Exception:
        pass

# ============================================================
# SESSION LOG
# ============================================================
alert_log = []; fatigue_history = []

def log_alert(level, fatigue_pct, em, ts, drive_sec):
    entry = {"timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
             "level": level, "fatigue_pct": fatigue_pct,
             "env_mult": round(em,2), "drive_min": round(drive_sec/60,1)}
    alert_log.append(entry)
    with _state_lock: _state["alert_log"] = alert_log[-50:]
    try:
        with open(STATE_FILE,"w") as f: json.dump(_state,f)
    except Exception: pass

def save_log():
    if not alert_log: return
    with open("outputs/session_log.csv","w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=alert_log[0].keys())
        w.writeheader(); w.writerows(alert_log)
    print("📋 Log saved.")

# ============================================================
# STATE VARIABLES
# ============================================================
calib_ear_samples, calib_mar_samples = [], []
calibrated   = False; calib_start = time.time()
EAR_THRESHOLD = EAR_THRESHOLD_DEF
MAR_THRESHOLD = MAR_THRESHOLD_DEF

alert_sent     = False; pre_alert_sent = False
danger_frame_count = 0; safe_frame_count = 0

yawn_count = eye_closure_count = distraction_count = 0
consec_eye_close = consec_mouth_open = gaze_off_count = 0
yawn_active = eye_close_active = False

frame_counter = 0; eye_pred = mouth_pred = 0.0
fatigue_smooth = 0.0; ear_smooth = EAR_THRESHOLD_DEF
last_ear = last_mar = last_roll = 0.0; last_fatigue_pct = 0

# Blink rate
prev_ear_val = EAR_THRESHOLD_DEF
blink_timestamps = collections.deque()
blink_rate = 0.0

fps_time = time.time(); fps_val = fps_count = 0
start_time = time.time()

# ============================================================
# CAMERA
# ============================================================
cap = cv2.VideoCapture(CAMERA_SOURCE)
if IS_IP_CAMERA:
    cap.set(cv2.CAP_PROP_BUFFERSIZE,1)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,480); cap.set(cv2.CAP_PROP_FRAME_HEIGHT,360)
else:
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,DISPLAY_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT,DISPLAY_H); cap.set(cv2.CAP_PROP_FPS,30)

if not cap.isOpened():
    print(f"❌ Cannot open camera: {CAMERA_SOURCE}"); raise SystemExit(1)

print("🎥 System started — Press 'q' to quit | Press 'h' to toggle heatmap")
_win = f"Drowsiness Detection v4  |  {'IP Cam' if IS_IP_CAMERA else f'Cam[{CAMERA_SOURCE}]'}"
cv2.namedWindow(_win, cv2.WINDOW_NORMAL)
cv2.resizeWindow(_win, DISPLAY_W, DISPLAY_H)

show_heatmap = False   # toggle with 'h'

# ============================================================
# BACKGROUND THREADS
# ============================================================
_cap_frame=None; _cap_lock=threading.Lock(); _cap_running=True

def _cap_loop():
    global _cap_frame,_cap_running
    while _cap_running:
        ret,f=cap.read()
        if ret and f is not None:
            if f.shape[1]!=DISPLAY_W or f.shape[0]!=DISPLAY_H:
                f=cv2.resize(f,(DISPLAY_W,DISPLAY_H),interpolation=cv2.INTER_LINEAR)
            with _cap_lock: _cap_frame=f

if IS_IP_CAMERA:
    threading.Thread(target=_cap_loop,daemon=True).start()
    print("🧵 Capture thread started."); time.sleep(0.5)

_cnn_lock=threading.Lock(); _cnn_job=None; _cnn_result=(0.0,0.0); _cnn_running=True

def _cnn_loop():
    global _cnn_result,_cnn_running,_cnn_job
    while _cnn_running:
        with _cnn_lock: job=_cnn_job
        if job:
            ei,mi=job
            ep=float(eye_model(ei,training=False)[0][0])
            mp_v=float(mouth_model(mi,training=False)[0][0])
            with _cnn_lock:
                _cnn_result=(ep,mp_v)
                if _cnn_job is job: _cnn_job=None
        else: time.sleep(0.002)

threading.Thread(target=_cnn_loop,daemon=True).start()
print("🧵 CNN thread started.")

# ============================================================
# MAIN LOOP
# ============================================================
while True:
    if IS_IP_CAMERA:
        with _cap_lock: frame=_cap_frame
        if frame is None: time.sleep(0.01); continue
        frame=frame.copy()
    else:
        ret,frame=cap.read()
        if not ret: time.sleep(0.05); continue
        if frame.shape[1]!=DISPLAY_W or frame.shape[0]!=DISPLAY_H:
            frame=cv2.resize(frame,(DISPLAY_W,DISPLAY_H),interpolation=cv2.INTER_LINEAR)

    h,w=DISPLAY_H,DISPLAY_W
    rgb=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)

    fps_count+=1; now=time.time()
    if now-fps_time>=1.0:
        fps_val=fps_count/(now-fps_time); fps_count=0; fps_time=now

    drive_elapsed=now-start_time
    if int(now*RECORD_FPS)!=int((now-0.001)*RECORD_FPS):
        _frame_buffer.append(frame.copy())

    em,el=env_mult(drive_elapsed)
    results=face_mesh.process(rgb)

    if results.multi_face_landmarks:
        lm=results.multi_face_landmarks[0].landmark

        ear_val=(ear(lm,LEFT_EYE,w,h)+ear(lm,RIGHT_EYE,w,h))/2.0
        mar_val=mar(lm,MOUTH,w,h)
        roll,pitch=head_tilt(lm,w,h)
        last_ear,last_mar,last_roll=ear_val,mar_val,roll

        # Calibration
        elapsed_calib=now-calib_start
        if not calibrated:
            calib_ear_samples.append(ear_val); calib_mar_samples.append(mar_val)
            if elapsed_calib>=CALIB_SECONDS:
                EAR_THRESHOLD=max(float(np.percentile(calib_ear_samples,12)),0.14)
                MAR_THRESHOLD=min(float(np.percentile(calib_mar_samples,88)),0.92)
                calibrated=True
                print(f"✅ Calibration done EAR={EAR_THRESHOLD:.3f} MAR={MAR_THRESHOLD:.3f}")

        # CNN
        frame_counter+=1
        if frame_counter%SKIP_FRAMES==0:
            with _cnn_lock: _cnn_job=(prep_eye(frame,lm,w,h),prep_face(frame,lm,w,h))
        with _cnn_lock: eye_pred,mouth_pred=_cnn_result

        # Fusion
        ear_smooth=EAR_SMOOTH_ALPHA*ear_val+(1-EAR_SMOOTH_ALPHA)*ear_smooth
        ear_score=max(0.0,(EAR_THRESHOLD-ear_smooth)/(EAR_THRESHOLD+1e-6))
        mar_score=max(0.0,(mar_val-MAR_THRESHOLD)/(MAR_THRESHOLD+1e-6))
        eye_f=W_CNN_EYE*eye_pred+W_GEO_EYE*ear_score
        mth_f=W_CNN_MOUTH*mouth_pred+W_GEO_MOUTH*mar_score
        hd_f=min(1.0,roll/30.0+pitch/5.0)
        raw=W_EYE*eye_f+W_MOUTH*mth_f+W_HEAD*hd_f

        # NEW: LSTM temporal smoothing (average over last N frames)
        lstm_buffer.append(raw)
        lstm_avg=float(np.mean(lstm_buffer))   # smoother than single frame

        fatigue_smooth=SMOOTH_ALPHA*lstm_avg+(1-SMOOTH_ALPHA)*fatigue_smooth
        fatigue_env=min(1.0,fatigue_smooth*em)
        fatigue_pct=int(fatigue_env*100)
        last_fatigue_pct=fatigue_pct

        TREND_SAMPLES.append((now,fatigue_smooth))
        trend_slope=compute_trend(TREND_SAMPLES)

        # Sample for history
        if len(fatigue_history)==0 or now-fatigue_history[-1][0]>=2.0:
            fatigue_history.append((now,fatigue_pct))
            if len(fatigue_history)>300: fatigue_history.pop(0)

        # Blink rate
        if prev_ear_val<EAR_THRESHOLD<=ear_val:
            blink_timestamps.append(now)
        prev_ear_val=ear_val
        while blink_timestamps and now-blink_timestamps[0]>60: blink_timestamps.popleft()
        blink_rate=len(blink_timestamps)

        # Counters
        if ear_smooth<EAR_THRESHOLD:
            consec_eye_close+=1
        else:
            if eye_close_active and consec_eye_close>=20: eye_closure_count+=1
            eye_close_active=False; consec_eye_close=0
        if consec_eye_close>=20: eye_close_active=True

        if mar_val>MAR_THRESHOLD:
            consec_mouth_open+=1
        else:
            if yawn_active and consec_mouth_open>=YAWN_FRAMES: yawn_count+=1
            yawn_active=False; consec_mouth_open=0
        if consec_mouth_open>=YAWN_FRAMES: yawn_active=True

        # Status — with hysteresis to prevent flickering
        if fatigue_pct < 28:   status="NORMAL"
        elif fatigue_pct < 58: status="WARNING"
        else:                  status="DANGER"

        # Pre-alert
        if (status=="WARNING" and trend_slope>=TREND_RISE_THRESH
                and not pre_alert_sent and calibrated):
            pre_alert_sent=True
            log_alert("PRE-ALERT",fatigue_pct,em,now,drive_elapsed)
            print(f"⚠️ PRE-ALERT: +{trend_slope:.2f}/min")
        if status=="NORMAL": pre_alert_sent=False

        # Alarm with hysteresis (FIX: don't cancel immediately)
        if status=="DANGER":
            danger_frame_count+=1; safe_frame_count=0
            if danger_frame_count>=DANGER_CONFIRM and not alert_sent:
                start_alarm()
                img_path=save_screenshot(frame,"DANGER")
                start_recording(list(_frame_buffer))
                log_alert("DANGER",fatigue_pct,em,now,drive_elapsed)
                send_telegram(
                    f"🚨 DROWSINESS ALERT!\n"
                    f"Fatigue: {fatigue_pct}%\n"
                    f"Drive time: {int(drive_elapsed//60)} min\n"
                    f"ENV: ×{em:.1f}  {el}\n"
                    f"Time: {time.strftime('%H:%M:%S')}",
                    img_path
                )
                alert_sent=True
        else:
            if alert_sent:
                safe_frame_count+=1
                if safe_frame_count>=DANGER_RELEASE:   # hysteresis
                    stop_alarm(); alert_sent=False; safe_frame_count=0
            else:
                danger_frame_count=0

        feed_recording(frame)

        # Gaze heatmap
        update_heatmap(lm,w,h)

        # Landmarks
        lm_c=((0,255,0) if status=="NORMAL" else
              (0,165,255) if status=="WARNING" else (0,80,255))
        draw_outline(frame,lm,LEFT_EYE_DRAW,w,h,lm_c)
        draw_outline(frame,lm,RIGHT_EYE_DRAW,w,h,lm_c)
        draw_outline(frame,lm,MOUTH_DRAW,w,h,lm_c)

        bar_color=icolor(fatigue_pct)

        # Update dashboard state
        update_state(
            fatigue_pct=fatigue_pct, status=status,
            ear=round(ear_val,3), mar=round(mar_val,3), roll=round(roll,1),
            blink_rate=blink_rate, env_mult=em, env_label=el,
            yawn_count=yawn_count, eye_closure_count=eye_closure_count,
            distraction_count=distraction_count,
            drive_min=round(drive_elapsed/60,1), fps=round(fps_val,1),
            trend_slope=round(trend_slope,3),
            fatigue_history=[[t,v] for t,v in fatigue_history[-120:]]
        )

        # ============================================================
        # HEATMAP OVERLAY (toggle 'h')
        # ============================================================
        if show_heatmap:
            frame = draw_heatmap(frame)

        # ============================================================
        # UI
        # ============================================================
        cv2.rectangle(frame,(0,0),(w,100),(18,18,18),-1)
        sc={"NORMAL":(50,220,50),"WARNING":(0,165,255),"DANGER":(50,50,255)}
        cv2.putText(frame,f"STATUS: {status}",(12,38),
                    cv2.FONT_HERSHEY_SIMPLEX,1.0,sc[status],2,cv2.LINE_AA)
        cv2.putText(frame,f"Fatigue: {fatigue_pct}%",(12,68),
                    cv2.FONT_HERSHEY_SIMPLEX,0.7,bar_color,2,cv2.LINE_AA)
        bw=int((w-20)*min(fatigue_env,1.0))
        cv2.rectangle(frame,(10,78),(w-10,92),(50,50,50),-1)
        if bw>0: cv2.rectangle(frame,(10,78),(10+bw,92),bar_color,-1)

        e2=int(drive_elapsed); m2,s2=divmod(e2,60)
        cv2.putText(frame,f"{m2:02d}:{s2:02d}",(w-85,38),
                    cv2.FONT_HERSHEY_SIMPLEX,0.85,(200,200,200),2,cv2.LINE_AA)
        cv2.putText(frame,f"FPS:{fps_val:.0f}",(w-80,65),
                    cv2.FONT_HERSHEY_SIMPLEX,0.5,(150,150,150),1,cv2.LINE_AA)

        # Right panel
        cpx=w-165
        cv2.rectangle(frame,(cpx-5,100),(w,200),(25,25,25),-1)
        for i,(label,val,clr) in enumerate([
            (f"Yawns    : {yawn_count}",      None, (200,200,200)),
            (f"Closures : {eye_closure_count}",None, (200,200,200)),
            (f"Blinks/m : {blink_rate:.0f}",  None,
                (0,100,255) if blink_rate<10 and calibrated else (200,200,200)),
            (f"Trend    : {trend_slope:+.2f}", None,
                (0,100,255) if trend_slope>0.2 else (200,200,200)),
        ]):
            cv2.putText(frame,label,(cpx,118+i*20),
                        cv2.FONT_HERSHEY_SIMPLEX,0.42,clr,1,cv2.LINE_AA)

        # ENV strip
        ec=((0,200,0) if em==1.0 else (0,165,255) if em<2.0 else (0,80,255))
        cv2.rectangle(frame,(0,h-28),(w,h),(18,18,18),-1)
        cv2.putText(frame,f"ENV ×{em:.1f} {el}  |  EAR:{ear_val:.2f}  MAR:{mar_val:.2f}  CNN_E:{eye_pred:.2f}  CNN_M:{mouth_pred:.2f}",
                    (6,h-10),cv2.FONT_HERSHEY_SIMPLEX,0.33,ec,1,cv2.LINE_AA)

        # Calibration overlay
        if not calibrated:
            cp=min(100,int(elapsed_calib/CALIB_SECONDS*100))
            rs=max(0,int(CALIB_SECONDS-elapsed_calib))
            ov=frame.copy()
            cv2.rectangle(ov,(0,h//2-30),(w,h//2+30),(30,30,30),-1)
            cv2.addWeighted(ov,0.6,frame,0.4,0,frame)
            cv2.putText(frame,f"CALIBRATING … {rs}s ({cp}%)",
                        (w//2-180,h//2+10),cv2.FONT_HERSHEY_SIMPLEX,0.7,(50,220,255),2,cv2.LINE_AA)
            cb=int((w-20)*cp/100)
            cv2.rectangle(frame,(10,h//2+38),(w-10,h//2+48),(60,60,60),-1)
            cv2.rectangle(frame,(10,h//2+38),(10+cb,h//2+48),(50,220,255),-1)

        # Banners
        if pre_alert_sent and status=="WARNING":
            cv2.rectangle(frame,(0,100),(w,128),(0,70,160),-1)
            cv2.putText(frame,"⚠  FATIGUE RISING — TAKE A BREAK SOON",
                        (10,120),cv2.FONT_HERSHEY_SIMPLEX,0.52,(255,255,255),2,cv2.LINE_AA)

        if status=="DANGER":
            cv2.rectangle(frame,(0,0),(w-1,h-1),(0,0,255),6)

        if show_heatmap:
            cv2.putText(frame,"HEATMAP ON  [H to toggle]",(6,114),
                        cv2.FONT_HERSHEY_SIMPLEX,0.4,(0,255,200),1,cv2.LINE_AA)

        if _recording:
            cv2.circle(frame,(w-20,20),8,(0,0,255),-1)
            cv2.putText(frame,"REC",(w-50,25),cv2.FONT_HERSHEY_SIMPLEX,0.45,(0,0,255),1,cv2.LINE_AA)

    else:
        cv2.rectangle(frame,(0,0),(w,55),(18,18,18),-1)
        cv2.putText(frame,"No face detected",(12,38),
                    cv2.FONT_HERSHEY_SIMPLEX,0.9,(100,100,100),2,cv2.LINE_AA)
        cv2.putText(frame,
                    f"Last — EAR:{last_ear:.2f}  MAR:{last_mar:.2f}  Fatigue:{last_fatigue_pct}%",
                    (8,h-8),cv2.FONT_HERSHEY_SIMPLEX,0.40,(100,100,100),1,cv2.LINE_AA)
        feed_recording(frame)

    cv2.imshow(_win, frame)
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'): break
    if key == ord('h'): show_heatmap = not show_heatmap

# ============================================================
# CLEANUP
# ============================================================
_cap_running=False; _cnn_running=False
stop_alarm()
if _rec_writer: _rec_writer.release()
cap.release(); cv2.destroyAllWindows(); face_mesh.close(); pygame.mixer.quit()
save_log()
total=int(time.time()-start_time)
print(f"✅ Done. Drive: {total//60}m{total%60}s | Yawns:{yawn_count} | Closures:{eye_closure_count} | Alerts:{len(alert_log)}")