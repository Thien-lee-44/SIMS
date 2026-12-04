import { useEffect, useId, useRef, useState, type KeyboardEvent } from "react";

import { MapIcon } from "./map_icon";

type Option = { value: string; label: string };

export function ViewChoice({ label, value, options, onChange }: {
  label: string;
  value: string;
  options: Option[];
  onChange: (value: string) => void;
}) {
  const [open, setOpen] = useState(false);
  const container = useRef<HTMLDivElement>(null);
  const trigger = useRef<HTMLButtonElement>(null);
  const menu = useRef<HTMLDivElement>(null);
  const focusOptions = useRef(false);
  const menuId = useId();
  const selected = options.find((option) => option.value === value);

  useEffect(() => {
    if (!open) return;
    if (focusOptions.current) {
      menu.current?.querySelector<HTMLButtonElement>('[aria-checked="true"]')?.focus();
      focusOptions.current = false;
    }
    const dismiss = (event: PointerEvent) => {
      if (event.target instanceof Node && !container.current?.contains(event.target)) setOpen(false);
    };
    document.addEventListener("pointerdown", dismiss);
    return () => document.removeEventListener("pointerdown", dismiss);
  }, [open]);

  function keyboard(event: KeyboardEvent<HTMLDivElement>) {
    if (event.key === "Escape") {
      event.preventDefault();
      event.stopPropagation();
      setOpen(false);
      trigger.current?.focus();
      return;
    }
    const keys = ["ArrowDown", "ArrowUp", "Home", "End"];
    if (!keys.includes(event.key)) return;
    event.preventDefault();
    if (!open) {
      focusOptions.current = true;
      setOpen(true);
      return;
    }
    const items = [...menu.current?.querySelectorAll<HTMLButtonElement>('[role="menuitemradio"]') ?? []];
    const index = items.findIndex((item) => item === document.activeElement);
    const next = event.key === "Home" ? 0 : event.key === "End" ? items.length - 1
      : (index + (event.key === "ArrowUp" ? -1 : 1) + items.length) % items.length;
    items[next]?.focus();
  }

  return <div ref={container} className="view-choice" onKeyDown={keyboard}
    onPointerEnter={(event) => { if (event.pointerType === "mouse") setOpen(true); }}
    onPointerLeave={(event) => { if (event.pointerType === "mouse" && !menu.current?.contains(document.activeElement)) setOpen(false); }}
    onBlur={(event) => { if (!event.currentTarget.contains(event.relatedTarget)) setOpen(false); }}>
    <button ref={trigger} type="button" className="view-choice-trigger" aria-label={label}
      aria-haspopup="menu" aria-expanded={open} aria-controls={open ? menuId : undefined}
      onClick={() => setOpen(!open)}>
      <span><span>{label}</span><strong>{selected?.label ?? value}</strong></span>
      <MapIcon name="chevron" />
    </button>
    {open && <div className="view-choice-popup">
      <div ref={menu} id={menuId} role="menu" aria-label={label}>
        {options.map((option) => <button type="button" key={option.value} role="menuitemradio"
          aria-checked={option.value === value} tabIndex={-1} onClick={() => {
            onChange(option.value);
            setOpen(false);
            trigger.current?.focus();
          }}>
          <span>{option.label}</span>{option.value === value && <MapIcon name="check" />}
        </button>)}
      </div>
    </div>}
  </div>;
}
