import csv
from pathlib import Path

import cv2

from direction import get_movement, get_palm_sizes, get_wrist_depths
from recognise import wrist_heights_from_frames
from video_utils import find_segments, get_frame_data

FOLDER = Path("data/raw/direction_test")

VIDEOS = [
  ("P00_Help.mp4", 1, ["neutral"] * 10),
  ("P00_HelpYou.mp4", 1, ["you"] * 10),
  ("P00_HelpMe.mp4", 1, ["me"] * 10),
  ("P00_Help_DT2.mp4", 2, ["neutral"] * 12 + ["you"] * 10 + ["me"] * 9),
]

rows = []
for name, session, answers in VIDEOS:
  path = str(FOLDER / name)
  cap = cv2.VideoCapture(path)
  width, height = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
  cap.release()

  frames = get_frame_data(path)
  sizes = get_palm_sizes(frames, width, height)
  depths = get_wrist_depths(frames)
  segments = find_segments(wrist_heights_from_frames(frames))
  if len(segments) != len(answers):
    raise SystemExit(f"{name}: found {len(segments)} signs, expected {len(answers)}")

  for (start, end), answer in zip(segments, answers):
    movement = get_movement(sizes[start:end], depths[start:end])
    if movement is None:
      continue
    growth, forward = movement
    rows.append([session, answer, round(growth, 3), round(forward, 3)])
  print(name, len(answers), "repetitions")

with open("data/meta/direction.csv", "w", newline="") as f:
  writer = csv.writer(f)
  writer.writerow(["session", "answer", "growth", "forward"])
  writer.writerows(rows)

print(len(rows))