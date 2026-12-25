// Author: Arihant Jain - https://github.com/xrihnt

import type { Metadata } from "next";
import { Geist, Geist_Mono } from "next/font/google";

import { Header } from "@/components/Header";
import "./globals.css";

const geist = Geist({ subsets: ["latin"], variable: "--font-geist" });
const geistMono = Geist_Mono({ subsets: ["latin"], variable: "--font-geist-mono" });

export const metadata: Metadata = {
  title: "RAG Engine",
  description:
    "Multi-agent RAG with hybrid retrieval, neural reranking, per-claim grounding, and an explicit insufficient-evidence exit.",
  authors: [{ name: "Arihant Jain", url: "https://github.com/xrihnt" }],
  creator: "Arihant Jain",
  publisher: "Arihant Jain",
};

// Inline theme bootstrap. Runs before React hydrates so we never flash the
// wrong colour scheme. Stored under "rag-theme" so we don't collide with the
// site's other localStorage entries.
const themeBootstrap = `
(function() {
  try {
    var stored = localStorage.getItem("rag-theme");
    var prefersDark = window.matchMedia("(prefers-color-scheme: dark)").matches;
    var dark = stored ? stored === "dark" : prefersDark;
    if (dark) document.documentElement.classList.add("dark");
  } catch (_) {}
})();
`;

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html
      lang="en"
      className={`${geist.variable} ${geistMono.variable}`}
      suppressHydrationWarning
    >
      <head>
        <script dangerouslySetInnerHTML={{ __html: themeBootstrap }} />
      </head>
      <body className="min-h-screen antialiased">
        <Header />
        {children}
        <footer className="text-muted mx-auto max-w-7xl px-4 py-6 text-xs sm:px-6 lg:px-8">
          Built by{" "}
          <a
            href="https://github.com/xrihnt"
            target="_blank"
            rel="noopener noreferrer"
            className="hover:text-fg underline underline-offset-2"
          >
            Arihant Jain
          </a>
          {" "}- GitHub{" "}
          <a
            href="https://github.com/xrihnt"
            target="_blank"
            rel="noopener noreferrer"
            className="hover:text-fg font-mono underline underline-offset-2"
          >
            @xrihnt
          </a>
        </footer>
      </body>
    </html>
  );
}
