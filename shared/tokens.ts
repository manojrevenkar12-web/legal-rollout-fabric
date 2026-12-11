/** Design tokens. Components and charts read these; nothing else carries a colour, size or duration. */
export const color = {
  ground: "#eef1f2",     // cool grey: a lab bench, not paper
  panel: "#ffffff",
  ink: "#15181d",
  inkSoft: "#525b64",
  line: "#d6dbdf",
  fabric: "#0f6b5c",     // the fabric, and busy GPU time
  fabricWash: "#dcefeb",
  sync: "#9c5d12",       // the synchronous baseline
  syncWash: "#f5ead9",
  quiet: "#a9b1b8",      // other designs
  fail: "#a23b2a",       // failed claims, zero reward
  failWash: "#f6e1dc",
  focus: "#0f6b5c",
} as const;

export const font = {
  sans: "'IBM Plex Sans', system-ui, sans-serif",
  mono: "'IBM Plex Mono', ui-monospace, monospace",   // tool calls and observations, which are code and text from tools
} as const;

/** Type scale: a 1.25 ratio from 16px. */
export const size = { xs: "0.8rem", sm: "0.9rem", base: "1rem", md: "1.25rem", lg: "1.563rem", xl: "1.953rem", xxl: "2.441rem" } as const;
export const space = { 1: "4px", 2: "8px", 3: "12px", 4: "16px", 5: "24px", 6: "32px", 7: "48px", 8: "72px" } as const;
export const radius = { sm: "2px", md: "4px" } as const;
export const measure = "70ch";
export const page = "1120px";

export const motion = {
  instant: 0.1, quick: 0.18, standard: 0.28, emphasised: 0.45, sweep: 1.6,
  enter: [0.2, 0, 0, 1] as const, exit: [0.4, 0, 1, 1] as const, move: [0.4, 0, 0.2, 1] as const,
} as const;

export const designColor = (id: string): string => (id === "fabric" ? color.fabric : id === "sync" ? color.sync : color.quiet);

export function cssVariables(): string {
  const v: string[] = [];
  for (const [k, x] of Object.entries(color)) v.push(`--c-${k}:${x}`);
  for (const [k, x] of Object.entries(font)) v.push(`--f-${k}:${x}`);
  for (const [k, x] of Object.entries(size)) v.push(`--s-${k}:${x}`);
  for (const [k, x] of Object.entries(space)) v.push(`--sp-${k}:${x}`);
  for (const [k, x] of Object.entries(radius)) v.push(`--r-${k}:${x}`);
  v.push(`--measure:${measure}`, `--page:${page}`);
  return `:root{${v.join(";")}}`;
}
