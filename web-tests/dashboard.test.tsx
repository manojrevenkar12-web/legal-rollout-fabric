import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { afterEach, describe, expect, it, vi } from "vitest";
import { EpisodeBrowser } from "@/features/episodes/EpisodeBrowser";
import { ResultsPage } from "@/features/results/ResultsPage";
import type { Episode, Results } from "@/features/results/types";

const data = JSON.parse(readFileSync(resolve(__dirname, "../public/data/results.json"), "utf8")) as Results;
afterEach(() => vi.unstubAllGlobals());

describe("results page", () => {
  it("shows a skeleton, then the study", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => new Response(JSON.stringify(data))));
    render(<ResultsPage />);
    expect(screen.getByRole("status", { name: "Loading the study" })).toBeTruthy();
    await waitFor(() => expect(screen.getByRole("heading", { level: 1 })).toBeTruthy());
    expect(screen.getByRole("img", { name: /Decode-slot occupancy/ })).toBeTruthy();
    expect(screen.getByText(new RegExp(`${data.held} of ${data.total} pre-registered claims held`))).toBeTruthy();
  });

  it("explains a failed load and retries", async () => {
    const f = vi.fn(async () => new Response("no", { status: 500 }));
    vi.stubGlobal("fetch", f);
    render(<ResultsPage />);
    await waitFor(() => expect(screen.getByRole("alert").textContent).toMatch(/did not load/));
    fireEvent.click(screen.getByRole("button", { name: "Try again" }));
    await waitFor(() => expect(f).toHaveBeenCalledTimes(2));
  });

  it("says what to run when there are no results", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => new Response(JSON.stringify({ ...data, designs: [] }))));
    render(<ResultsPage />);
    await waitFor(() => expect(screen.getByText("No study results yet")).toBeTruthy());
  });
});

describe("episode browser", () => {
  const eps: Episode[] = [
    { task: "List every agreement…", kind: "coc_consent", room_docs: 12, reward: 1, versions: [4, 5], turns: 9, seconds: 80,
      steps: [{ action: { tool: "search", query: "change of control", page: 0 }, observation: "AGR-001-02 §5: …" }] },
    { task: "For AGR-001-03…", kind: "notice_deadline", room_docs: 8, reward: 0, versions: [5], turns: 6, seconds: 40, steps: [] },
  ];
  it("filters by task, shows an empty state with a way back, and opens a transcript", () => {
    render(<EpisodeBrowser episodes={eps} />);
    fireEvent.click(screen.getByRole("button", { name: /^Chronology/ }));
    expect(screen.getByText("No sampled episodes of this task")).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "Show all tasks" }));
    const head = screen.getByText("List every agreement…").closest("button")!;
    fireEvent.click(head);
    expect(head.getAttribute("aria-expanded")).toBe("true");
    expect(screen.getByText('search(query="change of control", page=0)')).toBeTruthy();
    expect(screen.getByText("8 more turns not kept in the sample")).toBeTruthy();
    expect(screen.getByText("Reward 0%")).toBeTruthy();
  });
});
