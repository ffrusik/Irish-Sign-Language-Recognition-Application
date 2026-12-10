from pathlib import Path
import csv
import sys

video = Path(sys.argv[1]).as_posix()  # video path given on command line

rows = []
with open("data/meta/segments.csv", newline="") as f:
  for row in csv.DictReader(f):
    if row["video"] == video:
      rows.append(row)

previous_end = None
for row in rows:
  start, end = int(row["start"]), int(row["end"])
  length = end - start
  gap = "" if previous_end is None else start - previous_end
  print(row["rep"], start, end, "length", length, "gap", gap)
  previous_end = end