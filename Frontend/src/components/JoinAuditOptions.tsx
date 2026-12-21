import { useEffect, useState } from "react";
import { Button } from "@/components/ui/button";
import { api, type DatasetHeaders, type JoinPreview, type JoinRelationship } from "@/services/api";

const selectClass = "w-full min-w-0 rounded-md border border-input bg-background px-2.5 py-2 text-base text-foreground sm:text-sm";
const formatRows = (value: number) => value.toLocaleString();

function newRelationship(left: number, right: number): JoinRelationship {
  return { left_file: left, right_file: right, left_key: "", right_key: "", how: "inner" };
}

interface JoinAuditOptionsProps {
  files: File[];
  busy: boolean;
  onConfirm: (relationships: JoinRelationship[]) => void;
}

export function JoinAuditOptions({ files, busy, onConfirm }: JoinAuditOptionsProps) {
  const [startingFile, setStartingFile] = useState(0);
  const [relationships, setRelationships] = useState(() => files.slice(1).map((_, index) => newRelationship(0, index + 1)));
  const [headers, setHeaders] = useState<DatasetHeaders[] | null>(null);
  const [headersError, setHeadersError] = useState("");
  const [attempt, setAttempt] = useState(0);
  const [preview, setPreview] = useState<JoinPreview | null>(null);
  const [previewError, setPreviewError] = useState("");
  const [previewProgress, setPreviewProgress] = useState<{ label: string; percent?: number } | null>(null);
  const fileIndexes = files.map((_, index) => index);

  useEffect(() => {
    if (files.length > 5) return;
    const controller = new AbortController();
    api.inspectHeaders(files, controller.signal).then(({ files: uploadedHeaders }) => {
      if (!controller.signal.aborted) setHeaders(uploadedHeaders);
    }).catch((error: unknown) => {
      if (!controller.signal.aborted) setHeadersError(error instanceof Error ? error.message : "Could not read dataset columns.");
    });
    return () => controller.abort();
  }, [files, attempt]);

  const resetPreview = () => {
    setPreview(null);
    setPreviewError("");
  };

  const updateRelationship = (index: number, delta: Partial<JoinRelationship>) => {
    resetPreview();
    setRelationships(current => current.map((item, position) => position === index ? { ...item, ...delta } : item));
  };

  const changeStartingFile = (file: number) => {
    setStartingFile(file);
    resetPreview();
    setRelationships(fileIndexes.filter(index => index !== file).map(index => newRelationship(file, index)));
  };

  const changeRightFile = (position: number, file: number) => {
    resetPreview();
    setRelationships(current => {
      const earlierSteps = current.slice(0, position);
      const laterFiles = current.slice(position).map(row => row.right_file).filter(index => index !== file);
      return [
        ...earlierSteps,
        newRelationship(current[position].left_file, file),
        ...laterFiles.map(index => newRelationship(startingFile, index)),
      ];
    });
  };

  const preparePreview = async () => {
    resetPreview();
    setPreviewProgress({ label: "Uploading datasets for the join preview…" });
    try {
      const result = await api.previewJoinedAudit(files, relationships, (phase, percent) => {
        setPreviewProgress({
          label: phase === "uploading" ? "Uploading datasets for the join preview…" : "Comparing keys and counting joined rows…",
          percent,
        });
      });
      setPreview(result);
    } catch (error) {
      setPreviewError(error instanceof Error ? error.message : "Could not preview this join.");
    } finally {
      setPreviewProgress(null);
    }
  };

  if (files.length > 5) return <p role="status" className="text-sm text-muted-foreground">Joined audits accept up to five datasets. Choose separate audits to process this batch.</p>;
  if (headersError) return (
    <div className="space-y-2">
      <p role="alert" className="text-sm text-destructive">{headersError}</p>
      <Button type="button" variant="outline" onClick={() => { setHeadersError(""); setAttempt(value => value + 1); }}>Retry reading columns</Button>
    </div>
  );
  if (!headers) return <p role="status" className="text-sm text-muted-foreground">Reading dataset columns…</p>;

  const incompleteFiles = files.filter((_, index) => !headers[index]?.join_columns.length);
  if (incompleteFiles.length) return <p role="alert" className="text-sm text-destructive">No join columns found in {incompleteFiles.map(file => file.name).join(", ")}. Check the files or choose separate audits.</p>;

  const selectFiles = (indexes: number[]) => indexes.map(index => <option key={index} value={index}>{files[index].name}</option>);
  const selectColumns = (file: number) => headers[file].join_columns.map((column, index) => (
    <option key={column} value={column}>{headers[file].columns[index] || column}</option>
  ));
  const canPreview = relationships.every(row => row.left_key && row.right_key);

  return (
    <div className="space-y-4">
      <fieldset disabled={busy || Boolean(previewProgress)} className="min-w-0 space-y-3">
        <label className="block max-w-sm space-y-1 text-sm font-medium">
          Starting dataset
          <select className={selectClass} value={startingFile} onChange={event => changeStartingFile(Number(event.target.value))}>
            {selectFiles(fileIndexes)}
          </select>
        </label>

        {relationships.map((row, index) => {
          const included = [startingFile, ...relationships.slice(0, index).map(earlier => earlier.right_file)];
          const remaining = fileIndexes.filter(file => !included.includes(file));
          return (
            <fieldset key={index} className="min-w-0 rounded-lg border border-border px-3 pb-3">
              <legend className="px-2 text-sm font-semibold">Relationship {index + 1}</legend>
              <div className="grid gap-3 sm:grid-cols-2">
                <label className="min-w-0 space-y-1 text-xs font-medium">Included dataset
                  <select className={selectClass} value={row.left_file} onChange={event => updateRelationship(index, { left_file: Number(event.target.value), left_key: "" })}>
                    {selectFiles(included)}
                  </select>
                </label>
                <label className="min-w-0 space-y-1 text-xs font-medium">Included column
                  <select className={selectClass} value={row.left_key} onChange={event => updateRelationship(index, { left_key: event.target.value })}>
                    <option value="">Select a column</option>
                    {selectColumns(row.left_file)}
                  </select>
                </label>
                <label className="min-w-0 space-y-1 text-xs font-medium">Dataset to add
                  <select className={selectClass} value={row.right_file} onChange={event => changeRightFile(index, Number(event.target.value))}>
                    {selectFiles(remaining)}
                  </select>
                </label>
                <label className="min-w-0 space-y-1 text-xs font-medium">Matching column
                  <select className={selectClass} value={row.right_key} onChange={event => updateRelationship(index, { right_key: event.target.value })}>
                    <option value="">Select a column</option>
                    {selectColumns(row.right_file)}
                  </select>
                </label>
                <label className="min-w-0 space-y-1 text-xs font-medium">Rows to keep
                  <select className={selectClass} value={row.how} onChange={event => updateRelationship(index, { how: event.target.value as JoinRelationship["how"] })}>
                    <option value="inner">Matched rows</option>
                    <option value="left">All included rows</option>
                    <option value="full">All rows from both sides</option>
                  </select>
                </label>
              </div>
            </fieldset>
          );
        })}
        {!preview && <Button type="button" variant="outline" disabled={!canPreview} onClick={() => void preparePreview()}>Preview join</Button>}
      </fieldset>

      {previewProgress && <div className="space-y-1">
        <p role="status" className="text-sm text-muted-foreground">{previewProgress.label}</p>
        <progress className="h-1.5 w-full accent-primary" max={100} value={previewProgress.percent} aria-label={previewProgress.label} />
      </div>}
      {previewError && <p role="alert" className="text-sm text-destructive">{previewError}</p>}
      {preview && (
        <section className="space-y-3 rounded-lg border border-border bg-background p-3" aria-label="Join preview">
          <div>
            <p className="font-semibold">{formatRows(preview.output_rows)} joined {preview.output_rows === 1 ? "row" : "rows"} · {formatRows(preview.output_columns)} columns</p>
            <p className="mt-1 text-sm text-muted-foreground">{preview.files.map(file => `${file.filename} (${formatRows(file.rows)} ${file.rows === 1 ? "row" : "rows"})`).join(" · ")}</p>
          </div>
          <div className="data-scroll" tabIndex={0} role="region" aria-label="Join row counts">
            <table className="w-full min-w-[36rem] text-left text-sm">
              <caption className="sr-only">Row counts at each relationship</caption>
              <thead><tr className="border-b border-border text-xs text-muted-foreground">
                <th scope="col" className="p-2">Dataset added</th><th scope="col" className="p-2">Unmatched included</th>
                <th scope="col" className="p-2">Unmatched added</th><th scope="col" className="p-2">Matched pairs</th>
                <th scope="col" className="p-2">Output rows</th>
              </tr></thead>
              <tbody>{preview.steps.map(step => <tr key={step.right_file} className="border-b border-border last:border-0">
                <th scope="row" className="p-2 font-medium">{files[step.right_file].name}</th>
                <td className="p-2 tabular-nums">{formatRows(step.left_unmatched)}</td>
                <td className="p-2 tabular-nums">{formatRows(step.right_unmatched)}</td>
                <td className="p-2 tabular-nums">{formatRows(step.matched_pairs)}</td>
                <td className="p-2 tabular-nums">{formatRows(step.output_rows)}</td>
              </tr>)}</tbody>
            </table>
          </div>
          {preview.steps.some(step => step.extra_matches > 0) && <p className="text-sm text-muted-foreground">Some included rows appear more than once because their keys match multiple rows in an added dataset.</p>}
          {preview.output_rows === 0 && <p role="status" className="text-sm text-destructive">This join produces zero rows. Change the columns or which rows to keep.</p>}
          <Button type="button" disabled={busy || preview.output_rows === 0} onClick={() => onConfirm(relationships)}>Start joined audit</Button>
        </section>
      )}
    </div>
  );
}
