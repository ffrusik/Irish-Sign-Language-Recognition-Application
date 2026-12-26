import sys
import time
sys.path.insert(0, "src")

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

video = sys.argv[1]
LIMIT = 300   # only the first 300 frames, to keep the test short

for num_hands in (1, 2):
  options = vision.HandLandmarkerOptions(
    base_options=mp_python.BaseOptions(model_asset_path="models/hand_landmarker.task"),
    running_mode=vision.RunningMode.VIDEO,
    num_hands=num_hands,
  )
  detector = vision.HandLandmarker.create_from_options(options)
  cap = cv2.VideoCapture(video)
  fps = cap.get(cv2.CAP_PROP_FPS)

  t0 = time.perf_counter()
  count = 0
  for i in range(LIMIT):
    ok, frame = cap.read()
    if not ok:
      break
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    detector.detect_for_video(image, int(i * 1000 / fps))
    count += 1
  t1 = time.perf_counter()

  print(f"num_hands={num_hands}: {(t1 - t0) / count * 1000:.0f} ms per frame")
  cap.release()
  detector.close()