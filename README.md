# GetReport

GetReport helps you inspect tabular data, review proposed cleaning rules, and export an audit report. Explore cleaned datasets through SQL or interactive charts in the same workspace.

[Workspace](https://getreport.onrender.com/workspace) · [Sample datasets](https://getreport.onrender.com/examples) · [Documentation](https://getreport.onrender.com/documentation)

## What you can do

- Upload CSV, Excel, Parquet, or JSON files, join related datasets, or import from Snowflake (beta).
- Profile columns and review proposed fixes in the Issue Ledger before applying them.
- Explore cleaned data in DuckDB SQL Studio and build charts in the BI Studio.
- Export a PDF audit report, cleaned data, and validation contracts.

The frontend uses React, TypeScript, and Vite. The FastAPI backend uses Polars for data processing and DuckDB for SQL. Apache ECharts renders the BI charts.

## Run locally

Use Python 3.12 and Node.js 22 with npm, matching the CI setup.

In one terminal, start the backend from the repository root:

```powershell
cd Backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

On macOS or Linux, activate the environment with `source .venv/bin/activate`.

In a second terminal, start the frontend from the repository root:

```bash
cd Frontend
npm ci
npm run dev
```

Open [localhost:8080](http://localhost:8080). Vite forwards API requests to the backend on port 8000. See [Backend/.env.example](Backend/.env.example) for optional integrations and deployment settings.

## Run checks

Backend, from `Backend/` with the virtual environment active:

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

Frontend, from `Frontend/`:

```bash
npm test
npm run typecheck
npm run build
```
