# yolo_tts_distance_filtered.py
from ultralytics import YOLO
import cv2
import pyttsx3
import threading
import queue
import time
import numpy as np

def tts_worker(q):
    engine = pyttsx3.init()
    engine.setProperty('rate', 150)
    while True:
        text = q.get()
        if text is None:
            break
        engine.say(text)
        engine.runAndWait()

def extract_box_data(box, results):
    xy = np.array(box.xyxy[0].cpu().numpy())
    x1, y1, x2, y2 = map(int, xy)
    conf = float(box.conf[0])
    cls = int(box.cls[0])
    name = results.names[cls] if hasattr(results, 'names') else str(cls)
    height = y2 - y1
    return x1, y1, x2, y2, conf, cls, name, height

def estimate_distance(bbox_height, calibration=1000):
    if bbox_height == 0:
        return float('inf')
    return calibration / bbox_height

def main():
    tts_queue = queue.Queue()
    t = threading.Thread(target=tts_worker, args=(tts_queue,), daemon=True)
    t.start()

    model = YOLO('yolov8n.pt')
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Cannot open webcam")
        return

    last_spoken = {}
    cooldown = 2.0
    conf_thresh = 0.35

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            results = model(frame, imgsz=640, conf=conf_thresh)[0]

            detected = []
            if results.boxes is not None and len(results.boxes) > 0:
                for box in results.boxes:
                    x1, y1, x2, y2, conf, cls, name, height = extract_box_data(box, results)
                    distance = estimate_distance(height)
                    detected.append((x1, y1, x2, y2, conf, cls, name, distance))

            # filter detections for audio: only very close or nearby
            filtered = [d for d in detected if d[7] < 30]  # distance <30 triggers speech

            if filtered:
                # pick nearest object
                nearest = min(filtered, key=lambda x: x[7])
                x1, y1, x2, y2, conf, cls, name, distance = nearest

                now = time.time()
                last = last_spoken.get(name, 0)
                if (now - last) > cooldown:
                    if distance < 10:
                        text = f"{name} very close"
                    else:  # 10 <= distance < 30
                        text = f"{name} nearby"
                    tts_queue.put(text)
                    last_spoken[name] = now

            # draw all boxes with distance for visual reference
            for x1, y1, x2, y2, conf, cls, name, distance in detected:
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 200, 0), 2)
                cv2.putText(frame, f"{name} {distance:.1f}", (x1, y1 - 6),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

            cv2.imshow("YOLO Distance TTS (filtered)", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        cv2.destroyAllWindows()
        tts_queue.put(None)
        t.join()

if __name__ == "__main__":
    main()
