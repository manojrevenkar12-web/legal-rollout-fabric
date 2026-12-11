export const pct = (v: number) => `${Math.round(100 * v)}%`;
export const one = (v: number) => v.toFixed(1);
export const int = (v: number) => Math.round(v).toLocaleString("en-GB");
