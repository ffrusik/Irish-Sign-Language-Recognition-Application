import sys
import time
sys.path.insert(0, "src")

from video_utils import get_frame_data, get_wrist_heights

video = sys.argv[1]

t0 = time.perf_counter()
heights = get_wrist_heights(video)       # pass 1: hands only
t1 = time.perf_counter()
frames = get_frame_data(video)           # pass 2: hands + pose + face
t2 = time.perf_counter()

print(f"frames: {len(heights)}")
print(f"hands only:       {t1 - t0:.1f} s ({(t1 - t0) / len(heights) * 1000:.0f} ms per frame)")
print(f"hands+pose+face:  {t2 - t1:.1f} s ({(t2 - t1) / len(heights) * 1000:.0f} ms per frame)")