from django.core.files.uploadedfile import SimpleUploadedFile

URL = "/api/recognise/"
MP4_START = b"\x00\x00\x00\x18ftypisom"  # an MP4 file starts like this


def test_request_without_video(client):
  response = client.post(URL)

  assert response.status_code == 400


def test_text_file_named_as_video(client):
  fake = SimpleUploadedFile("video.mp4", b"ffconcat version 1.0\nfile other.mp4")

  response = client.post(URL, {"video": fake})

  assert response.status_code == 400
  assert response.json() == {"error": "this file is not a video"}


def test_video_returns_signs(client, monkeypatch):
  signs = [{"start": 0, "end": 40, "sign": "hello", "confidence": 0.99}]
  monkeypatch.setattr("api.views.recognise_video", lambda *args: signs)
  video = SimpleUploadedFile("video.mp4", MP4_START)

  response = client.post(URL, {"video": video})

  assert response.status_code == 200
  assert response.json() == {"signs": signs}


def test_broken_video(client):
  broken = SimpleUploadedFile("video.mp4", MP4_START + b"broken")

  response = client.post(URL, {"video": broken})

  assert response.status_code == 400