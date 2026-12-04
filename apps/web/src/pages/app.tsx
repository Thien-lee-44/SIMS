import { lazy, Suspense, useEffect, useLayoutEffect, useState, useSyncExternalStore, type MouseEvent } from "react";

import { readSimulationSession, subscribeSimulationSession } from "../buildings/runs/simulation_session";

import { AboutPage, HomePage } from "./introduction";
import { OperatorSignIn } from "./operator_sign_in";
import { pages, pageUrl, RECORD_NAVIGATION_EVENT, type Page } from "./navigation";

const MapPage = lazy(() => import("../buildings/map_page").then((module) => ({ default: module.MapPage })));
const LogsPage = lazy(() => import("./logs").then((module) => ({ default: module.LogsPage })));
const ReviewPage = lazy(() => import("./review").then((module) => ({ default: module.ReviewPage })));
function currentPage(): Page {
  if (new URLSearchParams(location.hash.slice(1)).has("simulation")) return "building";
  const requested = new URLSearchParams(location.search).get("page") ?? "home";
  return pages.find(({ id }) => id === requested)?.id ?? "home";
}

export function App() {
  const operatorSession = useSyncExternalStore(subscribeSimulationSession, readSimulationSession);
  const [page, setPage] = useState(currentPage);
  const [theme, setTheme] = useState<"light" | "dark">(() => {
    try {
      const saved = localStorage.getItem("sims-theme");
      if (saved === "light" || saved === "dark") return saved;
    } catch { /* Storage may be unavailable in a private browser context. */ }
    return matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
  });
  const [buildingOpened, setBuildingOpened] = useState(page === "building");
  const [homeOpened, setHomeOpened] = useState(page === "home");
  const [aboutOpened, setAboutOpened] = useState(page === "about");
  const [locationSearch, setLocationSearch] = useState(location.search);
  const [buildingSearch, setBuildingSearch] = useState(page === "building" ? location.search : "");
  const [menu, setMenu] = useState(false);
  const [run, setRun] = useState(() => new URLSearchParams(location.search).get("run") ?? "");

  useLayoutEffect(() => {
    // Record the legacy operator page before MapPage removes the private fragment.
    // Back navigation can then restore Building while its mounted session keeps the key.
    if (page === "building" && !new URLSearchParams(location.search).has("page")) {
      const url = new URL(location.href);
      url.searchParams.set("page", "building");
      history.replaceState(null, "", url.pathname + url.search + url.hash);
    }
  }, [page]);

  useEffect(() => {
    const previousRestoration = history.scrollRestoration;
    history.scrollRestoration = "manual";
    function restore() {
      const next = currentPage();
      setPage(next);
      setLocationSearch(location.search);
      if (next === "building") { setBuildingOpened(true); setBuildingSearch(location.search); }
      if (next === "home") setHomeOpened(true);
      if (next === "about") setAboutOpened(true);
      setRun(new URLSearchParams(location.search).get("run") ?? "");
      setMenu(false);
    }
    window.addEventListener("popstate", restore);
    window.addEventListener(RECORD_NAVIGATION_EVENT, restore);
    return () => {
      history.scrollRestoration = previousRestoration;
      window.removeEventListener("popstate", restore);
      window.removeEventListener(RECORD_NAVIGATION_EVENT, restore);
    };
  }, []);

  useEffect(() => {
    document.title = `${pages.find(({ id }) => id === page)?.title} · SIMS`;
    document.documentElement.lang = "en";
  }, [page]);

  useLayoutEffect(() => {
    document.documentElement.dataset.theme = theme;
    document.documentElement.style.colorScheme = theme;
    document.querySelector('meta[name="theme-color"]')?.setAttribute("content", "#00336e");
  }, [theme]);

  useLayoutEffect(() => {
    // Move after React swaps the page, before the browser paints the new layout.
    window.scrollTo({ top: 0, left: 0, behavior: "instant" });
    document.getElementById("page-content")?.focus({ preventScroll: true });
  }, [page, run]);

  function switchTheme() {
    const next = theme === "light" ? "dark" : "light";
    setTheme(next);
    try { localStorage.setItem("sims-theme", next); } catch { /* The selected theme still works for this visit. */ }
  }

  function navigate(event: MouseEvent<HTMLElement>) {
    const anchor = (event.target as HTMLElement).closest<HTMLAnchorElement>("a[data-page]");
    if (!anchor || event.button !== 0 || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
    const next = pages.find(({ id }) => id === anchor.dataset.page)?.id;
    if (!next) return;
    event.preventDefault();
    history.pushState(null, "", anchor.href);
    setPage(next);
    setLocationSearch(location.search);
    if (next === "building") { setBuildingOpened(true); setBuildingSearch(location.search); }
    if (next === "home") setHomeOpened(true);
    if (next === "about") setAboutOpened(true);
    setRun(new URL(anchor.href).searchParams.get("run") ?? "");
    setMenu(false);
  }

  return <div className="sims-app" data-page={page} data-theme={theme} onClick={navigate}>
    <a className="site-skip" href="#page-content">Skip to content</a>
    <header className="site-nav" lang="en">
      <a className="site-wordmark" href={pageUrl("home")} data-page="home" aria-label="SIMS — Home">SIMS<span>Incident management</span></a>
      <button className="site-menu" type="button" aria-expanded={menu} aria-controls="site-navigation" onClick={() => setMenu(!menu)}>{menu ? "Close menu" : "Open menu"}</button>
      <div className="site-nav-actions">
        <nav id="site-navigation" className={menu ? "is-open" : ""} aria-label="Main navigation">
          {pages.map(({ id, label }) => <a key={id} href={pageUrl(id)} data-page={id} aria-current={id === page ? "page" : undefined}>{label}</a>)}
        </nav>
        {!operatorSession && <OperatorSignIn />}
        <button className="site-theme" type="button" onClick={switchTheme}
          aria-label={`Switch to ${theme === "light" ? "dark" : "light"} theme`} title={`Switch to ${theme === "light" ? "dark" : "light"} theme`}>
          <span aria-hidden="true">{theme === "light" ? "◐" : "◑"}</span><span>{theme === "light" ? "Light" : "Dark"}</span>
        </button>
      </div>
    </header>
    <div id="page-content" tabIndex={-1}>
      {homeOpened && <div hidden={page !== "home"}><HomePage theme={theme} /></div>}
      {aboutOpened && <div hidden={page !== "about"}><AboutPage /></div>}
      <Suspense fallback={<main className="site-page console-page site-loading">Opening {page === "logs" ? "system logs" : "response review"}…</main>}>
        {page === "logs" && <LogsPage key={(operatorSession ?? "signed-out") + ":" + locationSearch} locationSearch={locationSearch} />}
        {page === "admin" && <ReviewPage key={(operatorSession ?? "signed-out") + ":" + locationSearch} locationSearch={locationSearch} />}
      </Suspense>
      {buildingOpened && <div className="building-workspace" hidden={page !== "building"} lang="en">
        <Suspense fallback={<main className="site-loading">Opening the building viewer…</main>}><MapPage key={operatorSession ?? "signed-out"} locationSearch={buildingSearch} active={page === "building"} /></Suspense>
      </div>}
    </div>

  </div>;
}
