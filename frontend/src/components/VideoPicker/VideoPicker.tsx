import styles from "./VideoPicker.module.css";

type VideoPickerProps = {
  onSelect: (file: File | null) => void;
};

export default function VideoPicker({ onSelect }: VideoPickerProps) {
  return (
    <input
      type="file"
      accept="video/*"
      aria-label="Video"
      onChange={(event) => onSelect(event.target.files?.[0] ?? null)}
      className={styles.input}
    />
  );
}
