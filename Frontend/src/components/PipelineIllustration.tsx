import { Braces, Check, ChevronRight, FileSpreadsheet, FileText, Layers3 } from "lucide-react";
import type { CSSProperties } from "react";

const orders = [
  { region: "North", count: 18, revenue: 1240 },
  { region: "West", count: 23, revenue: 1560 },
  { region: "South", count: 21, revenue: 1480 },
];

const currency = new Intl.NumberFormat("en-US", { style: "currency", currency: "USD", maximumFractionDigits: 0 });
const total = orders.reduce((sum, row) => sum + row.revenue, 0);
const leader = orders[1];
const rawRevenue = `"${leader.revenue.toFixed(2)}"`;
const normalizedRevenue = currency.format(leader.revenue);
const leaderShare = new Intl.NumberFormat("en-US", { style: "percent", maximumFractionDigits: 1 }).format(leader.revenue / total);

const captions = {
  upload: "Read the file",
  inspect: "Flag a type mismatch",
  prepare: "Normalize revenue",
  analyze: "Compare regions",
  insights: "Find the leading region",
  report: "Assemble the report",
};

type PipelineIllustrationProps = {
  stage: keyof typeof captions;
  running: boolean;
  renderingPdf?: boolean;
};

function StageResult({ stage, renderingPdf }: Pick<PipelineIllustrationProps, "stage" | "renderingPdf">) {
  switch (stage) {
    case "upload":
      return (
        <div className="pipeline-art-import">
          <span className="pipeline-art-tile"><FileSpreadsheet aria-hidden="true" /></span>
          <div><strong>orders.csv</strong><p>{orders.length} rows · 3 columns</p></div>
          <Check className="pipeline-art-check" aria-hidden="true" />
        </div>
      );
    case "inspect":
      return (
        <div className="pipeline-art-import">
          <span className="pipeline-art-tile"><Braces aria-hidden="true" /></span>
          <div><strong>Text in a numeric column</strong><p>Revenue · row 2</p></div>
        </div>
      );
    case "prepare":
      return (
        <div className="pipeline-art-conversion">
          <div><span>Text</span><code>{rawRevenue}</code></div>
          <ChevronRight aria-hidden="true" />
          <div className="pipeline-art-converted"><span>Number</span><code>{normalizedRevenue}</code></div>
        </div>
      );
    case "analyze":
      return (
        <ul className="pipeline-art-chart" aria-label="Sample revenue by region">
          {orders.map((row, index) => (
            <li key={row.region} style={{ "--row": index } as CSSProperties}>
              <span>{row.region}</span>
              <span className="pipeline-art-track" aria-hidden="true">
                <span style={{ inlineSize: `${row.revenue / leader.revenue * 100}%` }} />
              </span>
              <strong>{currency.format(row.revenue)}</strong>
            </li>
          ))}
        </ul>
      );
    case "insights":
      return (
        <div className="pipeline-art-insight">
          <div><strong>{leaderShare}</strong><span>of sample revenue<br />from {leader.region}</span></div>
          <span className="pipeline-art-share" aria-hidden="true">
            {orders.map(row => <span key={row.region} style={{ flexGrow: row.revenue }} />)}
          </span>
          <p>{normalizedRevenue} of {currency.format(total)}</p>
        </div>
      );
    case "report":
      return (
        <div className="pipeline-art-report">
          <div className="pipeline-art-report-title">
            <FileText aria-hidden="true" />
            <strong>Sales audit</strong>
            <span>{renderingPdf ? "PDF" : "Layout"}</span>
          </div>
          <div className="pipeline-art-report-metric"><span>Total revenue</span><strong>{currency.format(total)}</strong></div>
          <div className="pipeline-art-report-metric"><span>Top region</span><strong>{leader.region}</strong></div>
        </div>
      );
  }
}

export function PipelineIllustration({ stage, running, renderingPdf }: PipelineIllustrationProps) {
  const raw = stage === "upload" || stage === "inspect";

  return (
    <section className="pipeline-art" aria-label="Pipeline preview">
      <div className="pipeline-art-heading">
        <span><Layers3 aria-hidden="true" />Pipeline preview</span>
        <span className="pipeline-art-source">Sample data</span>
      </div>
      <div
        key={renderingPdf ? "render-pdf" : stage}
        className="pipeline-art-flow"
        data-stage={stage}
        data-animate={running}
      >
        <div className="pipeline-art-input">
          <div className="pipeline-art-caption"><FileSpreadsheet aria-hidden="true" />Sample orders</div>
          <table aria-label="Sample orders">
            <thead><tr><th aria-label="Row" /><th scope="col">Region</th><th scope="col">Orders</th><th scope="col">Revenue</th></tr></thead>
            <tbody>
              {orders.map((row, index) => (
                <tr key={row.region} style={{ "--row": index } as CSSProperties}>
                  <td aria-hidden="true">{index + 1}</td>
                  <th scope="row">{row.region}</th>
                  <td>{row.count}</td>
                  <td className={row === leader ? "pipeline-art-focus" : undefined}>
                    {row === leader && stage === "prepare" && <span className="pipeline-art-old-revenue" aria-hidden="true">{rawRevenue}</span>}
                    <span className="pipeline-art-revenue">{row === leader && raw ? rawRevenue : currency.format(row.revenue)}</span>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <div className="pipeline-art-connector" aria-hidden="true"><span /><ChevronRight /></div>
        <div className="pipeline-art-result">
          <div className="pipeline-art-caption"><span aria-hidden="true" />{captions[stage]}</div>
          <div className="pipeline-art-result-body"><StageResult stage={stage} renderingPdf={renderingPdf} /></div>
        </div>
      </div>
    </section>
  );
}
