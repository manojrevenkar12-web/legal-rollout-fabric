import react from "@vitejs/plugin-react";
import { resolve } from "node:path";
import { defineConfig } from "vitest/config";

export default defineConfig({
  plugins: [react()],
  resolve: { alias: { "@": resolve(__dirname, ".") } },
  test: { environment: "jsdom", globals: true, include: ["web-tests/**/*.test.tsx", "web-tests/**/*.test.ts"], setupFiles: ["./web-tests/setup.ts"] },
});
