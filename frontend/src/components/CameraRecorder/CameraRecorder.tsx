import { useEffect, useRef, useState } from "react";

import styles from "./CameraRecorder.module.css";

type CameraRecorderProps = {
  onRecorded: (file: File) => void;
  disabled: boolean;
};

export default function CameraRecorder({
  onRecorded,
  disabled,
}: CameraRecorderProps) {
  const [stream, setStream] = useState<MediaStream | null>(null);
  const [error, setError] = useState<string | null>(null);
  const videoRef = useRef<HTMLVideoElement>(null);
  const [isRecording, setIsRecording] = useState(false);
  const recorderRef = useRef<MediaRecorder | null>(null);

  useEffect(() => {
    if (!stream) return;
    if (videoRef.current) {
      videoRef.current.srcObject = stream;
    }

    return () => {
      stream.getTracks().forEach((track) => track.stop());
    };
  }, [stream]);

  async function onTurnOn() {
    setError(null);
    try {
      const newStream = await navigator.mediaDevices.getUserMedia({
        video: { width: 1280, height: 720, frameRate: 30 },
        audio: false,
      });
      setStream(newStream);
    } catch {
      setError(
        "Could not open the camera. Check the permission in your browser.",
      );
    }
  }

  function onStart() {
    if (!stream) return;

    const recorder = new MediaRecorder(stream);
    recorder.ondataavailable = (event) => {
      onRecorded(new File([event.data], "recording.webm"));
    };
    recorder.start();

    recorderRef.current = recorder;
    setIsRecording(true);
  }

  function onStop() {
    recorderRef.current?.stop();
    setIsRecording(false);
  }

  return (
    <section className={styles.camera}>
      {error && (
        <p className={styles.error} role="alert">
          {error}
        </p>
      )}
      {stream && (
        <video
          ref={videoRef}
          className={styles.preview}
          autoPlay
          muted
          playsInline
        />
      )}
      <div className={styles.buttons}>
        {!stream && (
          <button className={styles.button} onClick={onTurnOn}>
            Turn On Camera
          </button>
        )}

        {stream && (
          <button
            className={`${styles.button} ${isRecording ? styles.recording : ""}`}
            onClick={isRecording ? onStop : onStart}
            disabled={disabled && !isRecording}
          >
            {isRecording ? "Stop Recording" : "Start Recording"}
          </button>
        )}

        {stream && !isRecording && (
          <button className={styles.button} onClick={() => setStream(null)}>
            Turn Off Camera
          </button>
        )}
      </div>
    </section>
  );
}
