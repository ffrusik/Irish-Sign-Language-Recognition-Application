import json
from pathlib import Path

import numpy as np

from features import body_frame

DIRECTIONAL = {"help"}   # verbs that can change direction

MODEL_PATH = Path(__file__).parent.parent / "models" / "direction.json"
MODEL = json.loads(MODEL_PATH.read_text())   # trained by train_direction.py

def palm_size(hand, width, height):
  # longest distance between two palm points, in pixels
  palm = hand[[0, 5, 9, 13, 17], :2] * [width, height]
  return max(np.linalg.norm(a - b) for a in palm for b in palm)

def get_palm_sizes(frames, width, height):
  # one number per frame: palm size divided by shoulder width
  sizes = []
  for slots, pose, face in frames:
    hands = [hand for hand in slots.values() if hand is not None]
    if not hands or body_frame(pose) is None:
      sizes.append(np.nan)
      continue
    shoulders = abs(pose[11].x - pose[12].x) * width
    sizes.append(max(palm_size(hand, width, height) for hand in hands) / shoulders)
  return np.array(sizes)

def get_direction(sizes, depths):
  # numbers of one sign -> "me", "you", "neutral" or None
  movement = get_movement(sizes, depths)
  if movement is None:
    return None
  x = (np.array(movement) - MODEL["mean"]) / MODEL["std"]        # same z-score as in training
  scores = np.array(MODEL["weights"]) @ x + MODEL["bias"]        # one score per direction
  return MODEL["names"][scores.argmax()]                         # the biggest score wins

def get_wrist_depths(frames):
  # one number per frame: how far the wrist is in front of the shoulders
  depths = []
  for slots, pose, face in frames:
    if body_frame(pose) is None:
      depths.append(np.nan)
      continue
    shoulders_z = (pose[11].z + pose[12].z) / 2
    shoulders = abs(pose[11].x - pose[12].x)
    wrist_z = min(pose[15].z, pose[16].z)   # the wrist closer to the camera
    depths.append((shoulders_z - wrist_z) / shoulders)
  return np.array(depths)

def before_and_after(values):
  # the usual value before the movement and after it, or None if there is no data
  parts = np.array_split(values, 7)
  before, after = parts[2], parts[5]
  if np.isnan(before).all() or np.isnan(after).all():
    return None
  return np.nanmedian(before), np.nanmedian(after)

def get_movement(sizes, depths):
  # numbers of one sign -> (growth, forward), or None if the hand was not visible
  size = before_and_after(sizes)
  depth = before_and_after(depths)
  if size is None or depth is None:
    return None
  growth = np.log(size[1] / size[0])   # above 0: the palm grew, below 0: it shrank
  forward = depth[1] - depth[0]        # above 0: the wrist moved towards the camera
  return growth, forward