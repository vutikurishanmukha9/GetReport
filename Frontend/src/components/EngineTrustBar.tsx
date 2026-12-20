import { ShieldCheck, ArrowRight } from "lucide-react";
import { Link } from "react-router-dom";

export function EngineTrustBar() {
  return (
    <div className="home-trust">
      <div className="site-container flex flex-wrap items-center justify-between gap-x-6 gap-y-2 py-3">
        <p className="flex items-center gap-3 text-sm">
          <ShieldCheck className="size-5 shrink-0 text-brand" aria-hidden="true" />
          <span><strong>Session-scoped processing.</strong> <span className="text-muted-foreground">Review the changes made to your dataset.</span></span>
        </p>
        <Link to="/privacy-policy" className="editorial-link">Data handling <ArrowRight aria-hidden="true" /></Link>
      </div>
    </div>
  );
}
