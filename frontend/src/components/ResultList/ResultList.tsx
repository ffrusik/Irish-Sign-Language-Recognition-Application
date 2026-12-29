import type { Sign } from "../../types";
import styles from "./ResultList.module.css";

type ResultListProps = {
  signs: Sign[];
};

export default function ResultList({ signs }: ResultListProps) {
  function signText(sign: Sign) {
    const name = sign.sign.replaceAll("_", " ");
    if (sign.direction === "me" || sign.direction === "you") {
      return `${name} ${sign.direction}`;
    }
    return name;
  }

  if (signs.length === 0) return <p>No signs found in this video.</p>;

  return (
    <ul className={styles.list}>
      {signs.map((sign, index) => (
        <li key={index} className={styles.item}>
          <span className={styles.sign}>{signText(sign)}</span>
          <span className={styles.confidence}>
            {Math.round(sign.confidence * 100)}%
          </span>
        </li>
      ))}
    </ul>
  );
}
