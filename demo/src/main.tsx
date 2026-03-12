import * as React from "react";
import { createRoot } from "react-dom/client";
import App from "./App.tsx";

const stylesImport = import("./index.css");
void stylesImport;

createRoot(document.getElementById("root")!).render(<App />);
