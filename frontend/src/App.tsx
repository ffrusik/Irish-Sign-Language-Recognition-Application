import { useState } from "react";

import VideoPicker from "./components/VideoPicker/VideoPicker";
import { recogniseVideo } from "./api/recognise";
import { useMutation } from "@tanstack/react-query";
import ResultList from "./components/ResultList/ResultList";

function App() {
  const [video, setVideo] = useState<File | null>(null);
  const {
    mutate,
    data: signs,
    isPending,
    error,
    reset,
  } = useMutation({
    mutationFn: recogniseVideo,
  });

  function onSelectVideo(file: File | null) {
    setVideo(file);
    reset();
  }

  function onAnalyseVideo(video: File | null) {
    if (video) mutate(video);
  }

  return (
    <>
      <h1>Irish Sign Language</h1>
      <div>
        <VideoPicker onSelect={onSelectVideo} />
        <p>{video ? video.name : "No video yet"}</p>
      </div>
      <div>
        <button
          onClick={() => onAnalyseVideo(video)}
          disabled={!video || isPending}
        >
          Analyse
        </button>
      </div>
      <div>
        <h2>Recognised Signs</h2>
        {error && <p style={{ color: "red" }}>Error: {error.message}</p>}
        {isPending && <p>Loading...</p>}
        {signs && <ResultList signs={signs} />}
      </div>
    </>
  );
}

export default App;
