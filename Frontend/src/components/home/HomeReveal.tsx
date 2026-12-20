import { useEffect, useRef, useState, type ReactNode } from "react";

interface HomeRevealProps {
  children: ReactNode;
  className?: string;
}

export function HomeReveal({ children, className = "" }: HomeRevealProps) {
  const ref = useRef<HTMLDivElement>(null);
  const [phase, setPhase] = useState<"idle" | "pending" | "visible">("idle");

  useEffect(() => {
    const node = ref.current;
    if (!node) return;

    const prefersReduced =
      Boolean(window.matchMedia) &&
      window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    if (prefersReduced || !window.IntersectionObserver) {
      setPhase("visible");
      return;
    }

    const isInOrAboveViewport = () => {
      const rect = node.getBoundingClientRect();
      return rect.top <= window.innerHeight * 0.96;
    };

    if (isInOrAboveViewport()) {
      setPhase("visible");
      return;
    }

    setPhase("pending");

    const reveal = () => {
      setPhase("visible");
    };

    const observer = new window.IntersectionObserver(
      (entries) => {
        for (const entry of entries) {
          if (entry.isIntersecting || isInOrAboveViewport()) {
            reveal();
            observer.disconnect();
            break;
          }
        }
      },
      { threshold: 0.05, rootMargin: "0px 0px -16px 0px" },
    );

    const onScroll = () => {
      if (isInOrAboveViewport()) {
        reveal();
        observer.disconnect();
        window.removeEventListener("scroll", onScroll);
      }
    };

    observer.observe(node);
    window.addEventListener("scroll", onScroll, { passive: true });
    return () => {
      observer.disconnect();
      window.removeEventListener("scroll", onScroll);
    };
  }, []);

  const revealClass =
    phase === "pending"
      ? "home-reveal-pending"
      : phase === "visible"
        ? "home-reveal-active"
        : "";

  return (
    <div ref={ref} className={`${revealClass} ${className}`.trim()}>
      {children}
    </div>
  );
}
