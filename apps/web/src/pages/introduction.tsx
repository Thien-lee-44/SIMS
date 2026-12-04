import { useEffect, useRef, useState } from "react";

import { pageUrl } from "./navigation";

export function HomePage({ theme }: { theme: "light" | "dark" }) {
  const [entering, setEntering] = useState(true);
  return <main className="site-page">
    <section className="site-hero hero"><div className="wrap hero-layout">
      <div className="hero-copy" data-enter={entering || undefined} onAnimationEnd={() => setEntering(false)}><p className="site-eyebrow">SIMS / Building operations</p>
        <h1>Building incident<br />management.</h1>
        <p className="site-lead">Locate incident reports by room, compare equipment readings and review agent recommendations.</p>
        <a className="site-button primary" href={pageUrl("building")} data-page="building">Open building map <span aria-hidden="true">↗</span></a>
      </div>
      <ProductPreview theme={theme} />
    </div></section>
    <section className="site-section work-section"><div className="wrap work-layout">
      <div className="section-heading"><p className="site-eyebrow">Operations</p><h2>SIMS logs and<br />agent responses.</h2><p>Open a run to follow its processing steps and inspect the evidence behind each claim.</p></div>
      <div className="work-links">
        <a className="work-link" href={pageUrl("logs")} data-page="logs"><div><h3>SIMS event log</h3><p>Filter events, inspect details and follow the steps within a single run.</p></div><span aria-hidden="true">↗</span></a>
        <a className="work-link" href={pageUrl("admin")} data-page="admin"><div><h3>Agent response review</h3><p>Read each claim, its verification result and the evidence it cites.</p></div><span aria-hidden="true">↗</span></a>
        <a className="site-button primary" href={pageUrl("building")} data-page="building">Open building map <span aria-hidden="true">↗</span></a>
      </div>
    </div></section>
  </main>;
}

export function AboutPage() {
  const [entering, setEntering] = useState(true);
  return <main className="site-page">
    <section className="site-section about-hero hero" data-enter={entering || undefined} onAnimationEnd={() => setEntering(false)}>
      <p className="site-eyebrow">About SIMS</p><h1>Incident reports.<br />Context to review.</h1>
      <p className="site-lead">SIMS helps building operators inspect evidence, locate equipment and review incident response recommendations.</p>
      <div className="about-facts"><span>Reports from multiple sources</span><span>Digital Twin context</span><span>Verification for each claim</span></div>
      <a className="site-button primary" href={pageUrl("building")} data-page="building">Open building map <span aria-hidden="true">↗</span></a>
    </section>
    <section className="site-section about-review"><div><p className="site-eyebrow">Reviewing agent responses</p><h2>Review the sources<br />behind each claim.</h2><p className="site-lead">Admin places responses, verification results and evidence side by side. Uncertain results identify claims that need operator review.</p><a className="site-button secondary" href={pageUrl("admin")} data-page="admin">Open response review ↗</a></div><div className="source-stack" aria-label="Sources for review"><span>Incident evidence</span><span>Standard operating procedures</span><span>Digital Twin context</span><strong>Agent claims and recommendations</strong></div></section>
  </main>;
}

function ProductPreview({ theme }: { theme: "light" | "dark" }) {
  const stage = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const element = stage.current;
    if (!element || matchMedia("(prefers-reduced-motion: reduce), (pointer: coarse)").matches) return;

    const rest = { x: 0.72, y: 0.28 };
    let target = { ...rest };
    let current = { ...rest };
    let animation = 0;
    let bounds: DOMRect | undefined;

    function measure() {
      bounds = element?.getBoundingClientRect();
    }

    function draw() {
      if (!element) return;
      current = {
        x: current.x + (target.x - current.x) * 0.14,
        y: current.y + (target.y - current.y) * 0.14,
      };
      element.style.setProperty("--spotlight-x", `${(current.x * 100).toFixed(2)}%`);
      element.style.setProperty("--spotlight-y", `${(current.y * 100).toFixed(2)}%`);
      if (Math.abs(target.x - current.x) + Math.abs(target.y - current.y) > 0.001) {
        animation = requestAnimationFrame(draw);
      } else {
        animation = 0;
      }
    }

    function move(event: PointerEvent) {
      if (!element || !bounds || bounds.width === 0 || bounds.height === 0) return;
      target = {
        x: (event.clientX - bounds.left) / bounds.width,
        y: (event.clientY - bounds.top) / bounds.height,
      };
      if (!animation) animation = requestAnimationFrame(draw);
    }

    function leave() {
      target = rest;
      if (!animation) animation = requestAnimationFrame(draw);
    }

    const observer = new ResizeObserver(measure);
    observer.observe(element);
    element.addEventListener("pointerenter", measure, { passive: true });
    element.addEventListener("pointermove", move, { passive: true });
    element.addEventListener("pointerleave", leave);
    return () => {
      element.removeEventListener("pointermove", move);
      element.removeEventListener("pointerleave", leave);
      element.removeEventListener("pointerenter", measure);
      observer.disconnect();
      cancelAnimationFrame(animation);
    };
  }, []);

  return <div className="hero-product app-frame">
    <div className="product-bar"><span>SIMS / Building</span><span>Split view</span></div>
    <div ref={stage} className="product-stage">
      <img src={`/images/building-split-${theme}.jpg`} width="1416" height="876" alt="SIMS showing the same office floor and selected room in 2D and 3D, with the map key below" fetchPriority="high" />
      <div className="product-spotlight" aria-hidden="true" />
    </div>
  </div>;
}
