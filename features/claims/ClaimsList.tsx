import type { Claim } from "@/features/results/types";
import s from "./ClaimsList.module.css";

export function ClaimsList({ claims }: { claims: Claim[] }) {
  return (
    <ul className={s.list}>
      {claims.map((c) => (
        <li key={c.id} className={c.holds ? s.held : s.failed}>
          <span className={s.verdict}>{c.holds ? "Held" : "Failed"}</span>
          <p className={s.text}>{c.text}</p>
          <p className={s.checks}>{c.checks.map((k) => `${k.path} = ${k.lhs} (needs ${k.op} ${k.rhs})`).join("; ")}</p>
        </li>
      ))}
    </ul>
  );
}
