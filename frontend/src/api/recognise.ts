import type { Sign } from "../types";

export async function recogniseVideo(video: File): Promise<Sign[]> {
  const formData = new FormData();
  formData.append("video", video);

  const response = await fetch("/api/recognise/", {
    method: "POST",
    body: formData,
  });

  if (!response.ok) {
    throw new Error(`Failed to recognise video: ${response.statusText}`);
  }

  const data: { signs: Sign[] } = await response.json();
  return data.signs;
}
