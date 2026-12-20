import type { ReactNode } from "react";
import { Header } from "@/components/Header";
import { Footer } from "@/components/Footer";
import { cn } from "@/lib/utils";

interface LegalPageLayoutProps {
  badgeText: string;
  title: string;
  subtitle: string;
  contentClassName?: string;
  children: ReactNode;
}

export function LegalPageLayout({ badgeText, title, subtitle, contentClassName, children }: LegalPageLayoutProps) {
  return (
    <div className="flex min-h-screen flex-col">
      <Header />
      <main id="main-content" tabIndex={-1} className="flex-1">
        <header className="page-intro">
          <div className="site-container">
            <p className="page-eyebrow mb-2">{badgeText}</p>
            <h1>{title}</h1>
            <p className="mt-3 text-sm leading-relaxed text-muted-foreground sm:text-base">{subtitle}</p>
          </div>
        </header>
        <div className={cn("site-container py-8 sm:py-12", contentClassName)}>
          {children}
        </div>
      </main>
      <Footer />
    </div>
  );
}
