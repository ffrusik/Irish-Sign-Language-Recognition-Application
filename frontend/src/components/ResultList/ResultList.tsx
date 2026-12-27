import type { Sign } from "../../types";

type ResultListProps = {
  signs: Sign[];
};

export default function ResultList({ signs }: ResultListProps) {
  if (signs.length === 0) return <p>No signs found in this video.</p>;

  return (
    <ul>
      {signs.map((sign, index) => (
        <li key={index}>
          Sign: {sign.sign.replaceAll("_", " ")}, Confidence:{" "}
          {Math.round(sign.confidence * 100)}%
        </li>
      ))}
    </ul>
  );
}
