import sys

from demo import load_model, DEFAULT_MODEL
from recognise import recognise_video

video = sys.argv[1]
model, checkpoint = load_model(sys.argv[2] if len(sys.argv) > 2 else DEFAULT_MODEL)

for i, r in enumerate(recognise_video(video, model, checkpoint), 1):
  print(f"{i}: frames {r['start']}-{r['end']}: {r['sign']} {r['direction']} ({r['confidence']:.2f})")