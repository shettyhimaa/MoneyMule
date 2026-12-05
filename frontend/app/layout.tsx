import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "MoneyMule — AI-Driven Account Risk & Network Analysis",
  description:
    "AI-powered money mule detection dashboard integrating machine learning risk scoring, SHAP explainability, and transaction network analysis.",
};

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html lang="en" className="h-full antialiased">
      <body className="min-h-full flex flex-col">{children}</body>
    </html>
  );
}
