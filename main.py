import cv2
import cvzone
from ultralytics import YOLO
from collections import deque, Counter
import numpy as np
import threading

from google import genai


# CONFIG
MODEL_PATH = r"runs\detect\train2\weights\best.pt"  # <-- make sure this matches your path

CONF_THRES = 0.25
MIN_BOX_AREA = 2500

HISTORY = 18
STABLE_MIN = 14
EMPTY_REARM_FRAMES = 8
CHANGE_REARM_FRAMES = 6

WIN_NAME = "ASL Letters (Camera + UI)"
CAM_W, CAM_H = 960, 720
UI_W, UI_H = 520, 720

# Gemini
GEMINI_MODEL = "gemini-2.5-flash"
client = genai.Client()  # uses GEMINI_API_KEY env var

PROMPT_TEMPLATE = """Can you autocorrect and translate this into natural English?
- Keep the meaning the same.
- Fix spelling/typos from noisy letter-by-letter input.
- Return ONLY the corrected English text. No quotes, no bullet points.

TEXT:
"""

# HELPERS
def majority_vote(seq):
    if not seq:
        return None, 0
    c = Counter(seq)
    label, count = c.most_common(1)[0]
    return label, count

def draw_panel(img, x, y, w, h, alpha=0.65):
    overlay = img.copy()
    cv2.rectangle(overlay, (x, y), (x + w, y + h), (15, 15, 15), -1)
    img[:] = cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0)
    cv2.rectangle(img, (x, y), (x + w, y + h), (220, 220, 220), 2)

def put_text(img, text, x, y, scale=1.0, thickness=2):
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (240, 240, 240), thickness)

def wrap_words(text, max_chars=28):
    words = text.split()
    if not words:
        return []
    lines, line = [], ""
    for w in words:
        cand = (line + " " + w).strip()
        if len(cand) <= max_chars:
            line = cand
        else:
            if line:
                lines.append(line)
            line = w
    if line:
        lines.append(line)
    return lines

def make_ui_panel(current_word, sentence, armed):
    ui = np.zeros((UI_H, UI_W, 3), dtype=np.uint8)

    # Title
    draw_panel(ui, 20, 20, UI_W - 40, 70)
    put_text(ui, "ASL → Text", 40, 65, scale=1.2, thickness=2)

    # WORD box
    draw_panel(ui, 20, 110, UI_W - 40, 150)
    put_text(ui, "WORD", 40, 150, scale=1.0, thickness=2)
    put_text(ui, current_word if current_word else "(spelling...)", 40, 220, scale=1.6, thickness=3)

    # Separator
    cv2.line(ui, (20, 290), (UI_W - 20, 290), (220, 220, 220), 2)

    # SENTENCE box
    draw_panel(ui, 20, 310, UI_W - 40, 320)
    put_text(ui, "SENTENCE", 40, 350, scale=1.0, thickness=2)

    sent = sentence.strip() if sentence.strip() else "(SPACE adds word | ENTER autocorrects/translate to English)"
    lines = wrap_words(sent, max_chars=28)

    yy = 400
    for line in lines[-6:]:
        put_text(ui, line, 40, yy, scale=0.95, thickness=2)
        yy += 42

    # Status + controls
    lock_status = "ARMED" if armed else "LOCKED: change/remove hand"
    draw_panel(ui, 20, UI_H - 80, UI_W - 40, 60)
    put_text(ui, lock_status, 40, UI_H - 40, scale=0.9, thickness=2)

    put_text(ui, "SPACE=commit  ENTER=Gemini  BKSP=del  C=clear  ESC=quit", 20, UI_H - 100, scale=0.6, thickness=2)

    return ui

# GEMINI 
api_lock = threading.Lock()
api_inflight = False

def gemini_autocorrect_english(text: str) -> str:
    prompt = PROMPT_TEMPLATE + text.strip()
    resp = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=prompt
    )
    return resp.text.strip()

def run_gemini_and_apply(text_to_fix: str, apply_fn):
    global api_inflight
    try:
        corrected = gemini_autocorrect_english(text_to_fix)
        if corrected:
            apply_fn(corrected)
    except Exception:
        pass
    finally:
        with api_lock:
            api_inflight = False

# LOAD MODEL + CAMERA
model = YOLO(MODEL_PATH)
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Could not access webcam.")
    raise SystemExit

cv2.namedWindow(WIN_NAME, cv2.WINDOW_NORMAL)
cv2.resizeWindow(WIN_NAME, CAM_W + UI_W, CAM_H)

# STATE
pred_history = deque(maxlen=HISTORY)
current_word = ""
sentence = ""

armed = True
last_committed_letter = None
empty_frames = 0
change_frames = 0

def apply_sentence(new_text: str):
    global sentence
    sentence = new_text

# MAIN LOOP
while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    frame = cv2.resize(frame, (CAM_W, CAM_H))

    # DETECT (best box per frame)
    results = model(frame, conf=CONF_THRES)[0]

    best_letter = None
    best_conf = 0.0
    best_box = None

    for box in results.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        conf = float(box.conf[0])
        cls = int(box.cls[0])
        letter = model.names[cls]
        area = (x2 - x1) * (y2 - y1)

        if area < MIN_BOX_AREA:
            continue

        if conf > best_conf:
            best_conf = conf
            best_letter = letter
            best_box = (x1, y1, x2, y2)

    pred_history.append(best_letter if best_letter is not None else None)

    if best_box is not None:
        x1, y1, x2, y2 = best_box
        cv2.rectangle(frame, (x1, y1), (x2, y2), (50, 50, 225), 3)
        cvzone.putTextRect(frame, f"{best_letter} | {best_conf*100:.1f}%", (x1, max(25, y1 - 10)), scale=2)


    # SMOOTHING
    filtered = [p for p in pred_history if p is not None]
    stable_letter, stable_count = majority_vote(filtered)
    stable_ok = stable_letter is not None and stable_count >= STABLE_MIN


    # REARM LOGIC (prevents double letters)
    if best_letter is None:
        empty_frames += 1
    else:
        empty_frames = 0

    if stable_ok and last_committed_letter is not None and stable_letter != last_committed_letter:
        change_frames += 1
    else:
        change_frames = 0

    if not armed:
        if empty_frames >= EMPTY_REARM_FRAMES or change_frames >= CHANGE_REARM_FRAMES:
            armed = True
            last_committed_letter = None
            change_frames = 0


    # COMMIT LETTER (auto)
    if armed and stable_ok:
        current_word += stable_letter
        last_committed_letter = stable_letter
        armed = False


    # UI + DISPLAY
    ui_panel = make_ui_panel(current_word, sentence, armed)
    combined = np.hstack([frame, ui_panel])
    cv2.imshow(WIN_NAME, combined)


    # KEYS
    key = cv2.waitKey(1) & 0xFF

    if key == 27:  # ESC
        break

    # SPACE: commit current word -> sentence
    elif key == 32 or key == ord(' '):
        if current_word:
            if sentence and not sentence.endswith(" "):
                sentence += " "
            sentence += current_word + " "
            current_word = ""
            pred_history.clear()
            armed = True
            last_committed_letter = None
            empty_frames = 0
            change_frames = 0

    # ENTER: Gemini autocorrect + translate -> update sentence
    elif key in (13, 10):
        text_to_fix = sentence.strip()
        if text_to_fix:
            with api_lock:
                if not api_inflight:
                    api_inflight = True
                    threading.Thread(
                        target=run_gemini_and_apply,
                        args=(text_to_fix, apply_sentence),
                        daemon=True
                    ).start()

    # BACKSPACE: delete from current word; if empty, delete from sentence
    elif key == 8 or key == 127:
        if current_word:
            current_word = current_word[:-1]
            pred_history.clear()
            armed = True
            last_committed_letter = None
        elif sentence:
            sentence = sentence[:-1]

    # CLEAR
    elif key == ord('c') or key == ord('C'):
        current_word = ""
        sentence = ""
        pred_history.clear()
        armed = True
        last_committed_letter = None
        empty_frames = 0
        change_frames = 0

cap.release()
cv2.destroyAllWindows()
