import React from "react";
import { createRoot } from "react-dom/client";

import { App } from "./pages/app";
import "./pages/site.css";

createRoot(document.getElementById("root")!).render(
  <React.StrictMode>
    <App />
  </React.StrictMode>,
);
