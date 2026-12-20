import { Lock, Trash2, EyeOff, Server } from "lucide-react";
import { Card } from "@/components/ui/card";
import { LegalPageLayout } from "@/components/LegalPageLayout";

export const PrivacyPolicy = () => {
  return (
    <LegalPageLayout
      badgeText="Zero-Persistence Privacy Guarantee"
      title="Privacy & in-memory guarantees."
      subtitle="Your raw tabular datasets are executed strictly in isolated ephemeral memory. We never sell, retain on disk, or train AI models on your proprietary records."
      contentClassName="max-w-5xl space-y-6 sm:space-y-8"
    >

          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
            <Card className="p-4 sm:p-5 border border-border bg-card space-y-2.5 rounded-lg">
              <div className="h-9 w-9 rounded-xl bg-success/10 text-success dark:bg-success/10 flex items-center justify-center border border-success/40">
                <Lock className="h-4 w-4" />
              </div>
              <h3 className="font-display font-bold text-foreground text-xs sm:text-sm">100% In-Memory RAM</h3>
              <p className="text-[11px] text-muted-foreground font-sans leading-relaxed">
                Dataframes load directly into RAM for Polars execution. Zero permanent database disk writes occur for raw row records.
              </p>
            </Card>

            <Card className="p-4 sm:p-5 border border-border bg-card space-y-2.5 rounded-lg">
              <div className="h-9 w-9 rounded-xl bg-secondary text-foreground flex items-center justify-center border border-border">
                <Trash2 className="h-4 w-4" />
              </div>
              <h3 className="font-display font-bold text-foreground text-xs sm:text-sm">60-Minute Auto Purge</h3>
              <p className="text-[11px] text-muted-foreground font-sans leading-relaxed">
                All uploaded files, intermediate buffers, and generated PDF reports are automatically wiped from memory within 60 minutes of inactivity.
              </p>
            </Card>

            <Card className="p-4 sm:p-5 border border-border bg-card space-y-2.5 rounded-lg">
              <div className="h-9 w-9 rounded-xl bg-warning/10 text-warning dark:bg-warning/10 flex items-center justify-center border border-warning/40">
                <EyeOff className="h-4 w-4" />
              </div>
              <h3 className="font-display font-bold text-foreground text-xs sm:text-sm">Zero Model Training</h3>
              <p className="text-[11px] text-muted-foreground font-sans leading-relaxed">
                We never use your raw datasets to train public or private LLMs. Only aggregated mathematical summaries are analyzed.
              </p>
            </Card>

            <Card className="p-4 sm:p-5 border border-border bg-card space-y-2.5 rounded-lg">
              <div className="h-9 w-9 rounded-xl bg-brand/10 text-brand flex items-center justify-center border border-brand/40">
                <Server className="h-4 w-4" />
              </div>
              <h3 className="font-display font-bold text-foreground text-xs sm:text-sm">Local Docker Support</h3>
              <p className="text-[11px] text-muted-foreground font-sans leading-relaxed">
                Need air-gapped security? Clone the repository and run GetReport inside your private VPC or local workstation.
              </p>
            </Card>
          </div>

          {/* Legal Prose Content */}
          <div className="border border-border bg-card rounded-lg p-6 sm:p-8 space-y-6 text-xs sm:text-sm text-foreground font-sans leading-relaxed">
            <section className="space-y-2">
              <h2 className="text-base font-display font-bold text-foreground">1. Scope and Architecture</h2>
              <p>
                GetReport is designed from first principles as an ephemeral data intelligence engine. When you upload a dataset (CSV, Excel, Parquet), the binary payload is ingested into memory ChunkedArrays via Polars. No raw rows or cells are written to permanent database disks or third-party storage buckets.
              </p>
            </section>

            <section className="space-y-2">
              <h2 className="text-base font-display font-bold text-foreground">2. Ephemeral RAG Companion AI Inferences</h2>
              <p>
                When using the interactive AI companion, prompt contexts are constructed strictly from high-level mathematical aggregations (column names, inferred dtypes, null frequencies, outlier z-scores, and correlation coefficients). Raw table rows and personally identifiable information (PII) are scrubbed before prompt dispatch.
              </p>
            </section>

            <section className="space-y-2">
              <h2 className="text-base font-display font-bold text-foreground">3. Cryptographic Session Lifetime</h2>
              <p>
                Each ingestion workflow creates an ephemeral Task ID. Once you download your audit report or click &ldquo;Start Over&rdquo;, session buffers are marked for immediate garbage collection. All unreferenced memory allocations are automatically purged within 60 minutes.
              </p>
            </section>
          </div>
    </LegalPageLayout>
  );
};

export default PrivacyPolicy;
