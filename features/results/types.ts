export interface EvalPoint { hour: number; pass: number }
export interface Design {
  id: string; label: string; note: string; steps: number; steps_per_hour: number; final_pass: number; hours_to_target: number | null;
  target_reached: number; slot_utilisation: number; trainer_utilisation: number; episodes: number; prefill_tokens_m: number;
  wasted_gen_tokens_m: number; mean_lag: number; max_lag: number; cold_starts: number; sandbox_hours: number; steps_lost: number;
  checkpoint_minutes: number; evals: EvalPoint[];
}
export interface Step { action: Record<string, unknown>; observation: string }
export interface Episode { task: string; kind: string; room_docs: number; reward: number; versions: number[]; turns: number; seconds: number; steps: Step[] }
export interface Check { path: string; op: string; lhs: number | null; rhs: number | null; ok: boolean }
export interface Claim { id: string; text: string; holds: boolean; checks: Check[] }
export interface Results {
  split: "dev" | "heldout"; seeds: number[]; hours: number; target: number; lead: string; designs: Design[];
  heat: Record<string, number[][]>; examples: Episode[]; derived: Record<string, number>; claims: Claim[]; held: number; total: number;
}
