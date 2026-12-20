import { ArrowRight } from "lucide-react";
import { Link } from "react-router-dom";
import { Header } from "@/components/Header";
import { Footer } from "@/components/Footer";
import { Button } from "@/components/ui/button";

export default function NotFound() {
  return (
    <div className="flex min-h-screen flex-col">
      <Header />
      <main id="main-content" tabIndex={-1} className="site-container flex-1 py-12 sm:py-20">
        <div className="max-w-xl rounded-lg border bg-card p-5 sm:p-8">
          <p className="page-eyebrow">Error 404</p>
          <h1 className="mt-2 text-3xl font-bold tracking-tight sm:text-4xl">Page not found</h1>
          <p className="mt-3 max-w-md text-sm leading-relaxed text-muted-foreground sm:text-base">
            Check the address or open the workspace to start an audit.
          </p>
          <div className="mt-5 flex flex-wrap items-center gap-x-5 gap-y-2">
            <Button asChild><Link to="/workspace">Open workspace <ArrowRight aria-hidden="true" /></Link></Button>
            <Link className="editorial-link" to="/">Return home</Link>
          </div>
        </div>
      </main>
      <Footer />
    </div>
  );
}
