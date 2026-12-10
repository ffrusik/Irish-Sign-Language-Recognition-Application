from pathlib import Path
import csv
from collections import Counter

EXPECTED = 10 # repetitions in each video

counts = Counter() # video path -> number of segments found
with open("data/meta/segments.csv", newline="") as f:
  for row in csv.DictReader(f):
    counts[row["video"]] += 1

for path in sorted(Path("data/raw/videos").rglob("*.mp4")):
  n = counts[path.as_posix()] # a video with no segments gives 0
  mark = "" if n == EXPECTED else "   <-- check this one"
  print(path.parent.name, path.name, n, mark)