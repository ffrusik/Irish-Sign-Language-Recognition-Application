// one recognised sign
export type Sign = {
  start: number;
  end: number;
  sign: string;
  direction?: "me" | "you" | "neutral" | null;
  confidence: number;
};
