"use client";
import { useCallback, useEffect, useState } from "react";

export type Load<T> = { state: "loading" } | { state: "error"; message: string } | { state: "ready"; data: T };

export function useJson<T>(url: string): Load<T> & { retry: () => void } {
  const [s, set] = useState<Load<T>>({ state: "loading" });
  const [n, setN] = useState(0);
  useEffect(() => {
    let live = true;
    set({ state: "loading" });
    fetch(url)
      .then(async (r) => { if (!r.ok) throw new Error(`${url} answered ${r.status}`); return (await r.json()) as T; })
      .then((data) => live && set({ state: "ready", data }))
      .catch((e: Error) => live && set({ state: "error", message: e.message }));
    return () => { live = false; };
  }, [url, n]);
  const retry = useCallback(() => setN((x) => x + 1), []);
  return { ...s, retry };
}
