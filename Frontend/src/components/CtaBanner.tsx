import { Link } from "react-router-dom";
import { ArrowRight } from "lucide-react";
import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";

interface CtaBannerProps {
  title?: string;
  description?: string;
  buttonText?: string;
  buttonLink?: string;
  className?: string;
}

export function CtaBanner({
  title = "Ready to audit a dataset?",
  description = "Start with your own file or try a sample in the workspace.",
  buttonText = "Start Analyzing",
  buttonLink = "/workspace",
  className,
}: CtaBannerProps) {
  return (
    <div className={cn("conversion-banner", className)}>
      <div className="site-container flex flex-wrap items-center justify-between gap-5">
        <div>
          <h2 className="text-2xl font-semibold tracking-tight">{title}</h2>
          <p className="mt-1 text-sm text-muted-foreground">{description}</p>
        </div>
        <Button asChild size="lg"><Link to={buttonLink}>{buttonText} <ArrowRight aria-hidden="true" /></Link></Button>
      </div>
    </div>
  );
}
