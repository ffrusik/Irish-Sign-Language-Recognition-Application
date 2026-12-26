import sys
import time
sys.path.insert(0, "src")

import cv2
from video_utils import FrameProcessor

video = sys.argv[1]

cap = cv2.VideoCapture(video)
fps = cap.get(cv2.CAP_PROP_FPS)
print("size:", cap.get(cv2.CAP_PROP_FRAME_WIDTH), "x", cap.get(cv2.CAP_PROP_FRAME_HEIGHT), "fps:", fps)

# 1) decoding only: read every frame, do nothing with it
t0 = time.perf_counter()
n = 0
while True:
  ok, frame = cap.read()
  if not ok:
    break
  n += 1
t1 = time.perf_counter()
print(f"decode only: {(t1 - t0) / n * 1000:.1f} ms per frame")

# 2) the live demo code path (FrameProcessor) on the same video
cap = cv2.VideoCapture(video)
processor = FrameProcessor()
t2 = time.perf_counter()
i = 0
while True:
  ok, frame = cap.read()
  if not ok:
    break
  processor.process(frame, int(i * 1000 / fps))
  i += 1
t3 = time.perf_counter()
print(f"live path on a file: {(t3 - t2) / i * 1000:.1f} ms per frame")
processor.close()