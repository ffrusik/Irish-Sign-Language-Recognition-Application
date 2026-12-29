import sys
sys.path.insert(0, "ml")

import cv2
import numpy as np

from features import body_frame
from recognise import wrist_heights_from_frames
from video_utils import find_segments, get_frame_data

video = sys.argv[1]

cap = cv2.VideoCapture(video)
width, height = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
cap.release()

def palm_size(hand):
  # longest distance between two palm points, in pixels
  palm = hand[[0, 5, 9, 13, 17], :2] * [width, height]
  return max(np.linalg.norm(a - b) for a in palm for b in palm)

frames = get_frame_data(video)

# one number per frame: palm size divided by shoulder width
sizes = []
for slots, pose, face in frames:
  hands = [hand for hand in slots.values() if hand is not None]
  if not hands or body_frame(pose) is None:
    sizes.append(np.nan)
    continue
  shoulders = abs(pose[11].x - pose[12].x) * width
  sizes.append(max(palm_size(hand) for hand in hands) / shoulders)
sizes = np.array(sizes)

rows = []
for start, end in find_segments(wrist_heights_from_frames(frames)):
  parts = np.array_split(sizes[start:end], 7)   # 7 equal parts of the sign
  rows.append([np.nanmedian(part) for part in parts])
  print("  ".join(f"{value:.2f}" for value in rows[-1]))
  ratio = rows[-1][5] / rows[-1][2]   # how much the palm grew during the sign
  if ratio < 1.03:
    answer = "me"
  elif ratio > 1.18:
    answer = "you"
  else:
    answer = "neutral"
  print(f"{ratio:.2f}", answer)

print("median:")
print("  ".join(f"{value:.2f}" for value in np.nanmedian(rows, axis=0)))