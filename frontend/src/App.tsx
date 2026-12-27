import { useState } from "react";

import VideoPicker from "./components/VideoPicker/VideoPicker";
import { recogniseVideo } from "./api/recognise";
import { useMutation } from "@tanstack/react-query";
import ResultList from "./components/ResultList/ResultList";

import styles from "./App.module.css";
import CameraRecorder from "./components/CameraRecorder/CameraRecorder";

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
    <main className={styles.page}>
      <h1 className={styles.title}>Irish Sign Language</h1>
      <div className={styles.controls}>
        <VideoPicker onSelect={onSelectVideo} />
        <button
          className={styles.button}
          onClick={() => onAnalyseVideo(video)}
          disabled={!video || isPending}
        >
          {isPending ? "Analysing..." : "Analyse"}
        </button>
      </div>
      <CameraRecorder
        onRecorded={(file) => mutate(file)}
        disabled={isPending}
      />
      <div className={styles.results}>
        {error && (
          <p role="alert" className={styles.error}>
            {error.message}
          </p>
        )}
        {signs && <ResultList signs={signs} />}
      </div>
    </main>
  );
}

export default App;
