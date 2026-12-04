import { useEffect, useRef, useState, type FormEvent } from "react";
import { signInOperator } from "./operator_api";

export function OperatorSignIn() {
  const [open, setOpen] = useState(false);
  const [key, setKey] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const request = useRef<AbortController | null>(null);
  useEffect(() => () => request.current?.abort(), []);
  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (busy || !key.trim()) return;
    const cancel = new AbortController();
    request.current = cancel;
    setBusy(true); setError("");
    try {
      await signInOperator(key.trim(), cancel.signal);
      setKey("");
    } catch (cause) {
      if (!cancel.signal.aborted) setError(cause instanceof Error ? cause.message : "Sign-in failed.");
    } finally {
      if (!cancel.signal.aborted) setBusy(false);
    }
  }
  return <div className="operator-sign-in">
    <button type="button" className="site-button secondary" aria-expanded={open}
      onClick={() => { setOpen(!open); setKey(""); setError(""); }}>Sign in</button>
    {open && <form className="operator-sign-in-form" onSubmit={submit}>
      <h2>Operator sign-in</h2>
      <p>Enter your operator access key.</p>
      <label>Operator access key<input type="password" autoComplete="current-password" required
        value={key} disabled={busy} onChange={(event) => setKey(event.target.value)} /></label>
      <button type="submit" className="site-button" disabled={busy || !key.trim()}>{busy ? "Signing in…" : "Sign in"}</button>
      {error && <p role="alert">{error}</p>}
    </form>}
  </div>;
}
