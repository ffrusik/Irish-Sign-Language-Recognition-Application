from pathlib import Path
import csv
import sys

import cv2

video = Path(sys.argv[1]).as_posix()  # video path given on command line

rows = []
with open("data/meta/segments.csv", newline="") as f:
  for row in csv.DictReader(f):
    if row["video"] == video:
      rows.append(row)

cap = cv2.VideoCapture(video)
fps = cap.get(cv2.CAP_PROP_FPS)

for row in rows:
  start, end = int(row["start"]), int(row["end"])
  cap.set(cv2.CAP_PROP_POS_FRAMES, start)         # jump to the first frame of this segment
  for frame_index in range(start, end + 1):
    ok, frame = cap.read()
    if not ok:
      break
    text = f"rep {row ['rep']}  frame {frame_index}"
    cv2.putText(frame, text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.imshow("segments", frame)
    cv2.waitKey(int(1000 / fps))                  # show frames at normal speed
  cv2.waitKey(0)                                  # wait for a key press before the next segment

cap.release()
cv2.destroyAllWindows()