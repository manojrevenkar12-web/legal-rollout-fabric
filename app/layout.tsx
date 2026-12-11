import "@fontsource/ibm-plex-sans/400.css";
import "@fontsource/ibm-plex-sans/600.css";
import "@fontsource/ibm-plex-mono/400.css";
import "./globals.css";
import type { Metadata } from "next";
import { cssVariables } from "@/shared/tokens";

export const metadata: Metadata = {
  title: "legal-rollout-fabric",
  description: "Rollout infrastructure for RL post-training on long-horizon legal work: where the GPU time goes, and what it buys.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <head><style>{cssVariables()}</style></head>
      <body>
        <header className="top"><span className="brand">legal-rollout-fabric</span><span className="sub">RL post-training runs, simulated cluster</span></header>
        <main>{children}</main>
      </body>
    </html>
  );
}
