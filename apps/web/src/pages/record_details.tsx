import { useRef, useState, type ReactNode } from "react";
export function revealRecord(element: HTMLElement | null, block: ScrollLogicalPosition = "start") {
  if (!element) return;
  element.focus({ preventScroll: true });
  element.scrollIntoView({ block, behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "instant" : "smooth" });
}
export function RecordDetails({ title = "Details", children, className = "", returnToSummary = false }: {
  title?: string; children: ReactNode; className?: string; returnToSummary?: boolean;
}) {
  const [open, setOpen] = useState(false);
  const [returned, setReturned] = useState(false);
  const summary = useRef<HTMLElement>(null);
  const panel = useRef<HTMLDivElement>(null);
  return <details open={open} className={className + (returned ? " returned-record" : "")}
    onAnimationEnd={() => setReturned(false)}
    onToggle={(event) => {
      if (event.target !== event.currentTarget) return;
      const expanded = event.currentTarget.open;
      setOpen(expanded);
      if (expanded) requestAnimationFrame(() => revealRecord(panel.current));
    }}>
    <summary ref={summary}>{title}</summary>
    <div ref={panel} tabIndex={-1} className="record-detail-content">
      {returnToSummary && <button type="button" className="detail-back" onClick={() => {
        setOpen(false); setReturned(true);
        requestAnimationFrame(() => revealRecord(summary.current, "center"));
      }}>← Back</button>}
      {children}
    </div>
  </details>;
}


export function returnToRecord(id: string) {
  requestAnimationFrame(() => {
    const row = document.getElementById(id);
    if (!row) return;
    revealRecord(row, "center");
    row.classList.remove("returned-record");
    requestAnimationFrame(() => row.classList.add("returned-record"));
  });
}
