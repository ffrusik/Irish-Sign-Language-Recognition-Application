import sys
sys.path.insert(0, "src")

from video_utils import get_wrist_heights, get_frame_data, find_segments
from recognise import wrist_heights_from_frames

video = sys.argv[1]
old = find_segments(get_wrist_heights(video))                            # old way: separate hand pass
new = find_segments(wrist_heights_from_frames(get_frame_data(video)))    # new way: one pass
print("same:", old == new)
print(old)
print(new)