const sessionKey = "sims-simulation-session";
const sessionChanged = "sims-operator-session-changed";

export function subscribeSimulationSession(listener: () => void): () => void {
  window.addEventListener(sessionChanged, listener);
  window.addEventListener("hashchange", listener);
  window.addEventListener("storage", listener);
  return () => {
    window.removeEventListener(sessionChanged, listener);
    window.removeEventListener("hashchange", listener);
    window.removeEventListener("storage", listener);
  };
}

// Keep the operator credential only for this browser tab and this origin.
export function readSimulationSession(): string | null {
  const fragment = new URLSearchParams(location.hash.slice(1));
  const key = fragment.get("operator") ?? fragment.get("simulation");
  try {
    if (key && sessionStorage.getItem(sessionKey) !== key) {
      sessionStorage.setItem(sessionKey, key);
      // Readers may run during render; notify other views after that render.
      queueMicrotask(() => window.dispatchEvent(new Event(sessionChanged)));
    }
    return key ?? sessionStorage.getItem(sessionKey);
  } catch {
    return key;
  }
}

export function clearSimulationSession(): void {
  try { sessionStorage.removeItem(sessionKey); } catch { /* Storage can be disabled. */ }
  const url = new URL(location.href);
  const fragment = new URLSearchParams(url.hash.slice(1));
  if (fragment.has("operator") || fragment.has("simulation")) {
    fragment.delete("operator"); fragment.delete("simulation");
    url.hash = fragment.toString();
    history.replaceState(null, "", url.pathname + url.search + url.hash);
  }
  window.dispatchEvent(new Event(sessionChanged));
}


export function saveSimulationSession(key: string): void {
  sessionStorage.setItem(sessionKey, key);
  window.dispatchEvent(new Event(sessionChanged));
}
