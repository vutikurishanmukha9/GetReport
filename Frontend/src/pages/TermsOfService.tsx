import { FileText, Shield, Scale, AlertCircle, CheckCircle2 } from "lucide-react";
import { Card } from "@/components/ui/card";
import { LegalPageLayout } from "@/components/LegalPageLayout";

export const TermsOfService = () => {
  return (
    <LegalPageLayout
      badgeText="Apache 2.0 Open Source Platform Terms"
      title="Terms of service."
      subtitle="Clear guidelines and operating terms governing your access to and use of GetReport's automated data intelligence platform."
      contentClassName="max-w-4xl space-y-6"
    >
          
          <div className="space-y-5 text-xs sm:text-sm text-foreground leading-relaxed font-sans">
            
            {/* Section 1: Acceptance & Open Source */}
            <Card className="p-5 sm:p-7 border border-border bg-card space-y-3 rounded-lg">
              <div className="flex items-center gap-3 border-b border-border pb-3">
                <div className="p-2 bg-secondary text-foreground rounded-xl border border-border">
                  <Scale className="h-4 w-4" />
                </div>
                <div>
                  <span className="font-mono text-[11px] text-muted-foreground font-bold block">CLAUSE 01</span>
                  <h2 className="text-base sm:text-lg font-display font-bold text-foreground tracking-tight">
                    1. Acceptance of Terms &amp; Open Source Framework
                  </h2>
                </div>
              </div>
              <p className="text-muted-foreground leading-relaxed">
                By accessing, uploading datasets to, or self-hosting GetReport, you agree to be bound by these Terms of Service and the accompanying Apache 2.0 open source license. If you do not agree with any portion of these terms, you must refrain from using the service.
              </p>
              <div className="p-3 bg-success/10 rounded-xl border border-success/40 font-mono text-xs text-success dark:bg-success/10 flex items-center gap-2.5">
                <CheckCircle2 className="h-4 w-4 text-success shrink-0" />
                <span>GetReport is completely free to use for both personal and commercial data audits.</span>
              </div>
            </Card>

            {/* Section 2: Acceptable Use Policy */}
            <Card className="p-5 sm:p-7 border border-border bg-card space-y-3 rounded-lg">
              <div className="flex items-center gap-3 border-b border-border pb-3">
                <div className="p-2 bg-destructive/10 text-destructive rounded-xl border border-destructive/40 dark:bg-destructive/10">
                  <FileText className="h-4 w-4" />
                </div>
                <div>
                  <span className="font-mono text-[11px] text-destructive font-bold block">CLAUSE 02</span>
                  <h2 className="text-base sm:text-lg font-display font-bold text-foreground tracking-tight">
                    2. Acceptable Use &amp; Payload Safety
                  </h2>
                </div>
              </div>
              <p className="text-muted-foreground leading-relaxed">
                You agree not to upload malicious binaries, weaponized spreadsheets containing macro exploits, or decompression zip-bomb archives intended to exhaust server memory. GetReport reserves the right to rate-limit, terminate, or drop client connections exhibiting automated scanning or denial-of-service behaviors.
              </p>
            </Card>

            {/* Section 3: Data Ownership & Intellectual Property */}
            <Card className="p-5 sm:p-7 border border-border bg-card space-y-3 rounded-lg">
              <div className="flex items-center gap-3 border-b border-border pb-3">
                <div className="p-2 bg-success/10 text-success rounded-xl border border-success/40 dark:bg-success/10">
                  <Shield className="h-4 w-4" />
                </div>
                <div>
                  <span className="font-mono text-[11px] text-success font-bold block">CLAUSE 03</span>
                  <h2 className="text-base sm:text-lg font-display font-bold text-foreground tracking-tight">
                    3. Complete Data Ownership &amp; Commercial Rights
                  </h2>
                </div>
              </div>
              <p className="text-muted-foreground leading-relaxed">
                You retain 100% intellectual property, commercial licensing, and ownership rights over all uploaded tabular datasets, remediated output files (CSV, Parquet), and compiled PDF reports. GetReport claims zero ownership over your proprietary data.
              </p>
            </Card>

            {/* Section 4: Limitation of Liability */}
            <Card className="p-5 sm:p-7 border border-border bg-card space-y-3 rounded-lg">
              <div className="flex items-center gap-3 border-b border-border pb-3">
                <div className="p-2 bg-warning/10 text-warning rounded-xl border border-warning/40 dark:bg-warning/10">
                  <AlertCircle className="h-4 w-4" />
                </div>
                <div>
                  <span className="font-mono text-[11px] text-warning font-bold block">CLAUSE 04</span>
                  <h2 className="text-base sm:text-lg font-display font-bold text-foreground tracking-tight">
                    4. Limitation of Liability &amp; Audit Disclaimer
                  </h2>
                </div>
              </div>
              <p className="text-muted-foreground leading-relaxed">
                GetReport is provided &ldquo;as is&rdquo; without warranty of any kind. While automated hygiene algorithms and confidence scores are engineered with high statistical rigor, audit reports should not replace formal legal, regulatory compliance, or financial audits.
              </p>
            </Card>

          </div>
    </LegalPageLayout>
  );
};

export default TermsOfService;
