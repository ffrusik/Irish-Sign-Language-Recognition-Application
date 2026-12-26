import os
import tempfile

from django.http import JsonResponse
from django.views.decorators.csrf import csrf_exempt
from django.views.decorators.http import require_POST

from demo import load_model
from recognise import recognise_video

model, checkpoint = load_model()   # runs once, when the server starts

# Create your views here.

@csrf_exempt
@require_POST
def recognise(request):
  # video file in, list of recognised signs out
  video = request.FILES["video"]
  if video is None:
    return JsonResponse({"error": "No video file provided"}, status=400)

  with tempfile.TemporaryDirectory() as folder:   # the folder is deleted at the end of this block
    path = os.path.join(folder, "video" + os.path.splitext(video.name)[1])
    with open(path, "wb") as f:
      for chunk in video.chunks():
        f.write(chunk)
    signs = recognise_video(path, model, checkpoint)

    if signs is None:
      return JsonResponse({"error": "cannot read that video"}, status=400)

  return JsonResponse({"signs": signs})