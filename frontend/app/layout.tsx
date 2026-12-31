import "./globals.css";
import type { Metadata } from "next";
export const metadata: Metadata = { title: "MLReady | Dataset Intelligence", description: "Image dataset quality and readiness auditing." };
export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) { return <html lang="en"><body>{children}</body></html>; }
