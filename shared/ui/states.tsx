"use client";
import styles from "./states.module.css";

export function Loading({ lines = 4, label }: { lines?: number; label: string }) {
  return (
    <div className={styles.loading} role="status" aria-label={label}>
      {Array.from({ length: lines }, (_, i) => <span key={i} className={styles.bar} style={{ width: `${92 - i * 13}%` }} />)}
    </div>
  );
}

export function ErrorState({ title, detail, onRetry }: { title: string; detail?: string; onRetry?: () => void }) {
  return (
    <div className={styles.error} role="alert">
      <p className={styles.title}>{title}</p>
      {detail && <p className={styles.detail}>{detail}</p>}
      {onRetry && <button className={styles.button} onClick={onRetry}>Try again</button>}
    </div>
  );
}

export function Empty({ title, detail, action }: { title: string; detail?: string; action?: { label: string; onClick: () => void } }) {
  return (
    <div className={styles.empty}>
      <p className={styles.title}>{title}</p>
      {detail && <p className={styles.detail}>{detail}</p>}
      {action && <button className={styles.button} onClick={action.onClick}>{action.label}</button>}
    </div>
  );
}
