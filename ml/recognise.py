from video_utils import get_frame_data, find_segments
from features import video_to_matrix, fill_gaps, resample
from demo import predict

def recognise_video(video_path, model, checkpoint):
  # returns a list of dicts: one per sign found in the video
  frames = get_frame_data(video_path) 
  if not frames:  # the file is broken or it is not a video
    return None
  
  segments = find_segments(wrist_heights_from_frames(frames)) # where the signs are
  matrix = fill_gaps(video_to_matrix(frames)) # (T, 191)

  results = []
  for start, end in segments:
    probs = predict(model, checkpoint, resample(matrix[start:end], 30))
    results.append({
      "start": start,                               # frame where the sign starts
      "end": end,                                   # frame where the sign ends
      "sign": checkpoint["names"][probs.argmax()],  # most likely sign
      "confidence": round(float(probs.max()), 3),    # its probability as a normal number
    })
  return results

def wrist_heights_from_frames(frames):
  # same numbers as get_wrist_heights, but taken from data we already have
  ys = []
  for slots, pose, face in frames:
    wrist_ys = [hand[0][1] for hand in slots.values() if hand is not None]  # y of the wrist of every visible hand
    ys.append(min(wrist_ys) if wrist_ys else float("nan"))                  # highest hand, or nan if no hands
  return ys