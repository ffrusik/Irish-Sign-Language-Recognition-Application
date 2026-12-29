import sys
sys.path.insert(0, "ml")

import numpy as np

from features import body_frame
from recognise import wrist_heights_from_frames
from video_utils import find_segments, get_frame_data

frames = get_frame_data(sys.argv[1])

# one number per frame: how far the wrist is in front of the shoulders
reach = []
for slots, pose, face in frames:
  if body_frame(pose) is None:
    reach.append(np.nan)
    continue
  shoulders_z = (pose[11].z + pose[12].z) / 2
  shoulders = abs(pose[11].x - pose[12].x)
  wrist_z = min(pose[15].z, pose[16].z)   # the wrist closer to the camera
  reach.append((shoulders_z - wrist_z) / shoulders)
reach = np.array(reach)

for i, (start, end) in enumerate(find_segments(wrist_heights_from_frames(frames)), 1):
  parts = [np.nanmedian(part) for part in np.array_split(reach[start:end], 7)]
  change = parts[5] - parts[2]
  print(f"{i}:", "  ".join(f"{value:.2f}" for value in parts), f"  change {change:+.2f}")