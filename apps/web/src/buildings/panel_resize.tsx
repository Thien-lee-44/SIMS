import { useRef, type PointerEvent } from "react";

export function PanelResize({ label, value, minimum, maximum, direction = 1, proportional = false, axis = "x", onChange }: {
  label: string;
  value: number;
  minimum: number;
  maximum: number;
  direction?: number;
  proportional?: boolean;
  axis?: "x" | "y";
  onChange: (value: number) => void;
}) {
  const drag = useRef<{ x: number; value: number; scale: number } | null>(null);
  const change = (next: number) => onChange(Math.max(minimum, Math.min(maximum, next)));
  function start(event: PointerEvent<HTMLDivElement>) {
    event.currentTarget.setPointerCapture(event.pointerId);
    const parent = event.currentTarget.parentElement;
    drag.current = { x: axis === "x" ? event.clientX : event.clientY, value,
      scale: proportional ? 100 / ((axis === "x" ? parent?.clientWidth : parent?.clientHeight) || 1) : 1 };
  }
  return <div className="panel-resize" role="separator" tabIndex={0}
    aria-label={label} aria-orientation={axis === "x" ? "vertical" : "horizontal"} aria-valuenow={value}
    aria-valuemin={minimum} aria-valuemax={maximum}
    onPointerDown={start} onPointerUp={() => { drag.current = null; }}
    onLostPointerCapture={() => { drag.current = null; }}
    onPointerMove={(event) => {
      if (drag.current) change(drag.current.value + direction * ((axis === "x" ? event.clientX : event.clientY) - drag.current.x) * drag.current.scale);
    }}
    onKeyDown={(event) => {
      const backward = axis === "x" ? "ArrowLeft" : "ArrowUp";
      const forward = axis === "x" ? "ArrowRight" : "ArrowDown";
      if (event.key === backward || event.key === forward) {
        event.preventDefault();
        change(value + direction * (event.key === forward ? 1 : -1) * (proportional ? 2 : 16));
      } else if (event.key === "Home" || event.key === "End") {
        event.preventDefault();
        change(event.key === "Home" ? minimum : maximum);
      }
    }} />;
}
