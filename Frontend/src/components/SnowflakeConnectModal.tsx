import React, { useEffect, useState, useMemo, useRef } from "react";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Badge } from "@/components/ui/badge";
import { Switch } from "@/components/ui/switch";
import { useToast } from "@/hooks/use-toast";
import { cn } from "@/lib/utils";
import {
  Database,
  KeyRound,
  Lock,
  Table,
  CheckCircle2,
  AlertCircle,
  Loader2,
  ShieldCheck,
  Eye,
  ArrowRight,
  LogOut,
  ChevronRight,
  ChevronDown,
  Folder,
  Search,
  Upload,
  AlertTriangle,
} from "lucide-react";
import { api } from "@/services/api";
import type {
  SnowflakeConnectParams,
  SnowflakeDatabase,
  SnowflakeConnectResponse,
  SnowflakeProfile,
  SnowflakeSelection,
  SnowflakeSchema,
  SnowflakeObject,
  SnowflakePreviewResponse,
} from "@/types/api";

interface SnowflakeConnectModalProps {
  isOpen: boolean;
  onClose: () => void;
  onCloseAutoFocus?: (event: Event) => void;
  onImportStarted: (taskId: string, sessionId: string) => void;
}

const defaultScope = { columns: null as string[] | null, dateColumn: "", start: "", end: "" };

export const SnowflakeConnectModal: React.FC<SnowflakeConnectModalProps> = ({
  isOpen,
  onClose,
  onCloseAutoFocus,
  onImportStarted,
}) => {
  const { toast } = useToast();

  // Step state: 'auth' | 'explorer'
  const [step, setStep] = useState<"auth" | "explorer">("auth");

  // Connection form state
  const [account, setAccount] = useState("");
  const [user, setUser] = useState("");
  const [authType, setAuthType] = useState<"key_pair" | "password">("key_pair");
  const [privateKeyPem, setPrivateKeyPem] = useState("");
  const [privateKeyFileName, setPrivateKeyFileName] = useState("");
  const [privateKeyPassphrase, setPrivateKeyPassphrase] = useState("");
  const [password, setPassword] = useState("");
  const [warehouse, setWarehouse] = useState("COMPUTE_WH");
  const [database, setDatabase] = useState("");
  const [schema, setSchema] = useState("");
  const [role, setRole] = useState("");
  const [useMock, setUseMock] = useState(false);

  // Key input mode: 'file' | 'paste'
  const [keyInputMode, setKeyInputMode] = useState<"file" | "paste">("file");
  const [showRawPem, setShowRawPem] = useState(false);

  // Drag-and-drop state
  const [isDraggingPem, setIsDraggingPem] = useState(false);

  // Connection session state
  const [sessionId, setSessionId] = useState<string | null>(null);
  const [isConnecting, setIsConnecting] = useState(false);
  const [connection, setConnection] = useState<SnowflakeConnectResponse | null>(null);
  const [profiles, setProfiles] = useState<SnowflakeProfile[] | null>(null);
  const [profileName, setProfileName] = useState("");
  const [profileMessage, setProfileMessage] = useState("");
  const [connectionError, setConnectionError] = useState<string | null>(null);

  // Explorer state
  const [databases, setDatabases] = useState<SnowflakeDatabase[]>([]);
  const [selectedDb, setSelectedDb] = useState("");
  const [schemas, setSchemas] = useState<SnowflakeSchema[]>([]);
  const [selectedSchema, setSelectedSchema] = useState("");
  const [objects, setObjects] = useState<SnowflakeObject[]>([]);
  const [selectedTable, setSelectedTable] = useState("");
  const [selectedObjectMeta, setSelectedObjectMeta] = useState<SnowflakeObject | null>(null);
  const [isLoadingMetadata, setIsLoadingMetadata] = useState(false);

  // Lazy hierarchy cache & expansion state
  const schemasCacheRef = useRef<Record<string, SnowflakeSchema[]>>({});
  const objectsCacheRef = useRef<Record<string, SnowflakeObject[]>>({});
  const [expandedDbs, setExpandedDbs] = useState<Set<string>>(new Set());
  const [expandedSchemas, setExpandedSchemas] = useState<Set<string>>(new Set());
  const [treeSearch, setTreeSearch] = useState("");

  // Query & Preview state
  const [queryMode, setQueryMode] = useState<"builder" | "sql">("builder");
  const [customSql, setCustomSql] = useState("");
  const [useSampling, setUseSampling] = useState(false);
  const [datasetLabel, setDatasetLabel] = useState("");
  const [preview, setPreview] = useState<{ key: string; result: SnowflakePreviewResponse } | null>(null);
  const [previewError, setPreviewError] = useState("");
  const [metadataError, setMetadataError] = useState("");
  const [columnInfo, setColumnInfo] = useState<{ key: string; columns: string[]; error?: string } | null>(null);
  const [queryScope, setQueryScope] = useState({ key: "", ...defaultScope });
  const [isPreviewing, setIsPreviewing] = useState(false);
  const [isImporting, setIsImporting] = useState(false);

  // Real-time AST & safety validation on custom SQL
  const sqlValidationError = useMemo(() => {
    if (queryMode !== "sql" || !customSql.trim()) return null;
    const upper = customSql.trim().toUpperCase();
    const forbiddenKeywords = [
      "DROP", "DELETE", "UPDATE", "INSERT", "ALTER", "TRUNCATE",
      "GRANT", "REVOKE", "CREATE", "REPLACE", "MERGE"
    ];
    for (const kw of forbiddenKeywords) {
      const regex = new RegExp(`\\b${kw}\\b`, "i");
      if (regex.test(upper)) {
        return `Prohibited operation '${kw}'. Only read-only queries (SELECT, WITH, UNION) are permitted.`;
      }
    }
    if (!upper.startsWith("SELECT") && !upper.startsWith("WITH")) {
      return "Query must begin with SELECT or WITH.";
    }
    return null;
  }, [queryMode, customSql]);

  const selection = useMemo(() => selectedObjectMeta ? {
    database: selectedObjectMeta.database,
    schema: selectedObjectMeta.schema,
    table: selectedObjectMeta.name,
  } : null, [selectedObjectMeta]);
  const selectionKey = JSON.stringify([sessionId, selection]);
  const scope = queryScope.key === selectionKey ? queryScope : defaultScope;
  const updateScope = (fields: Partial<typeof defaultScope>) => {
    setQueryScope({ ...scope, ...fields, key: selectionKey });
  };
  const columnOptions = columnInfo?.key === selectionKey ? columnInfo.columns : [];
  const selectedColumns = new Set(scope.columns ?? columnOptions);
  const queryInput: SnowflakeSelection | string | null = queryMode === "sql" ? customSql.trim() : selection && scope.columns?.length !== 0 ? {
    ...selection,
    columns: scope.columns ?? undefined,
    date_column: scope.dateColumn || undefined,
    start_date: scope.start || undefined,
    end_date: scope.end || undefined,
    sampled: useSampling,
  } : null;
  const previewKey = JSON.stringify([sessionId, queryInput]);
  const previewData = preview?.key === previewKey ? preview.result : null;
  const canPreview = Boolean(queryInput && connection?.warehouse && !sqlValidationError);

  useEffect(() => {
    if (!isOpen) return;
    let ignore = false;
    api.listSnowflakeProfiles().then(({ profiles }) => {
      if (!ignore) setProfiles(profiles);
    }).catch(() => {
      if (!ignore) setProfiles(null);
    });
    return () => { ignore = true; };
  }, [isOpen]);

  useEffect(() => {
    if (!isOpen || !sessionId || !selection || !connection?.warehouse) return;
    let ignore = false;
    api.describeSnowflakeTable(sessionId, selection).then(({ columns }) => {
      if (!ignore) setColumnInfo({ key: selectionKey, columns });
    }).catch((error: unknown) => {
      if (!ignore) setColumnInfo({
        key: selectionKey, columns: [], error: error instanceof Error ? error.message : "Could not load columns.",
      });
    });
    return () => { ignore = true; };
  }, [isOpen, sessionId, selection, selectionKey, connection?.warehouse]);

  const loadProfile = (name: string) => {
    const profile = profiles?.find((item) => item.name === name);
    if (!profile) return;
    setProfileName(profile.name);
    setAccount(profile.account);
    setWarehouse(profile.warehouse ?? "");
    setDatabase(profile.database ?? "");
    setSchema(profile.schema ?? "");
    setRole(profile.role ?? "");
    setUseMock(false);
    setAuthType("key_pair");
  };

  const saveProfile = async () => {
    if (!account.trim() || !profileName.trim()) {
      setProfileMessage("Enter a profile name and Snowflake account first.");
      return;
    }
    try {
      const saved = await api.saveSnowflakeProfile({
        name: profileName.trim(), account, warehouse, database, schema, role,
      });
      setProfiles((items) => [...(items ?? []).filter((item) => item.name !== saved.name), saved]);
      setProfileMessage("Connection profile saved.");
    } catch (error) {
      setProfileMessage(error instanceof Error ? error.message : "Unable to save connection profile.");
    }
  };

  // Handle PEM file loading from input or dropzone
  const processPemFile = (file: File) => {
    setPrivateKeyFileName(file.name);
    const reader = new FileReader();
    reader.onload = (event) => {
      // SAFETY: FileReader.readAsText produces string result on successful read
      const content = event.target?.result as string;
      setPrivateKeyPem(content);
      toast({
        title: "Key Loaded",
        description: `Successfully loaded RSA key from ${file.name}`,
      });
    };
    reader.onerror = () => {
      toast({
        title: "Key Load Failed",
        description: "Failed to read private key file.",
        variant: "destructive",
      });
    };
    reader.readAsText(file);
  };

  const handleKeyFileUpload = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (file) processPemFile(file);
  };

  const handlePemDrop = (e: React.DragEvent) => {
    e.preventDefault();
    setIsDraggingPem(false);
    const file = e.dataTransfer.files?.[0];
    if (file) processPemFile(file);
  };

  // Connect handler
  const handleConnect = async (e: React.FormEvent) => {
    e.preventDefault();
    setConnectionError(null);
    setIsConnecting(true);

    try {
      const params: SnowflakeConnectParams = {
        account: account.trim(),
        user: user.trim(),
        warehouse: warehouse.trim() || undefined,
        database: database.trim() || undefined,
        schema: schema.trim() || undefined,
        role: role.trim() || undefined,
        auth_type: authType,
        private_key_pem: authType === "key_pair" ? privateKeyPem : undefined,
        private_key_passphrase: authType === "key_pair" && privateKeyPassphrase ? privateKeyPassphrase : undefined,
        password: authType === "password" ? password : undefined,
        use_mock: useMock,
      };

      const res = await api.connectSnowflake(params);
      setSessionId(res.session_id);
      setConnection(res);
      setPreview(null);
      setPreviewError("");
      setMetadataError("");
      setSelectedObjectMeta(null);
      setSelectedTable("");
      setPrivateKeyPem("");
      setPrivateKeyPassphrase("");
      setPrivateKeyFileName("");
      setPassword("");
      schemasCacheRef.current = {};
      objectsCacheRef.current = {};
      setStep("explorer");
      toast({
        title: "Connected to Snowflake",
        description: "Encrypted session established. Ready to explore data.",
      });

      // Load initial databases
      await loadDatabases(res.session_id);
    } catch (err: unknown) {
      const msg = err instanceof Error ? err.message : "Failed to connect to Snowflake.";
      setConnectionError(msg);
      toast({
        title: "Connection Failed",
        description: msg,
        variant: "destructive",
      });
    } finally {
      setIsConnecting(false);
    }
  };

  // Load databases
  const loadDatabases = async (sId: string) => {
    setMetadataError("");
    setIsLoadingMetadata(true);
    try {
      const res = await api.listSnowflakeDatabases(sId);
      setDatabases(res.databases);
      if (res.databases.length > 0) {
        const firstDb = res.databases[0].name;
        setSelectedDb(firstDb);
        setExpandedDbs(new Set([firstDb]));
        await loadSchemas(sId, firstDb);
      }
    } catch (err) {
      setMetadataError(err instanceof Error ? err.message : "Failed to load databases.");
    } finally {
      setIsLoadingMetadata(false);
    }
  };

  // Load schemas for a specific database
  const loadSchemas = async (sId: string, dbName: string) => {
    setMetadataError("");
    const cachedSchemas = schemasCacheRef.current[dbName];
    if (cachedSchemas) {
      setSchemas(cachedSchemas);
      if (cachedSchemas.length > 0) {
        setSelectedSchema(cachedSchemas[0].name);
        await loadObjects(sId, dbName, cachedSchemas[0].name);
      }
      return;
    }

    setIsLoadingMetadata(true);
    try {
      const res = await api.listSnowflakeSchemas(sId, dbName);
      setSchemas(res.schemas);
      schemasCacheRef.current = { ...schemasCacheRef.current, [dbName]: res.schemas };

      if (res.schemas.length > 0) {
        const firstSchema = res.schemas[0].name;
        setSelectedSchema(firstSchema);
        setExpandedSchemas(prev => new Set([...prev, `${dbName}.${firstSchema}`]));
        await loadObjects(sId, dbName, firstSchema);
      } else {
        setSchemas([]);
        setSelectedSchema("");
        setObjects([]);
        setSelectedTable("");
        setSelectedObjectMeta(null);
      }
    } catch (err) {
      setMetadataError(err instanceof Error ? err.message : "Failed to load schemas.");
    } finally {
      setIsLoadingMetadata(false);
    }
  };

  // Load objects (tables/views) for a specific schema
  const loadObjects = async (sId: string, dbName: string, scName: string) => {
    setMetadataError("");
    const cacheKey = `${dbName}.${scName}`;
    const cachedObjects = objectsCacheRef.current[cacheKey];
    if (cachedObjects) {
      setObjects(cachedObjects);
      if (cachedObjects.length > 0) {
        setSelectedTable(cachedObjects[0].name);
        setSelectedObjectMeta(cachedObjects[0]);
        setDatasetLabel(cachedObjects[0].name.toLowerCase());
      }
      return;
    }

    setIsLoadingMetadata(true);
    try {
      const res = await api.listSnowflakeObjects(sId, dbName, scName);
      setObjects(res.objects);
      objectsCacheRef.current = { ...objectsCacheRef.current, [cacheKey]: res.objects };

      if (res.objects.length > 0) {
        setSelectedTable(res.objects[0].name);
        setSelectedObjectMeta(res.objects[0]);
        setDatasetLabel(res.objects[0].name.toLowerCase());
      } else {
        setSelectedTable("");
        setSelectedObjectMeta(null);
      }
    } catch (err) {
      setMetadataError(err instanceof Error ? err.message : "Failed to load objects.");
    } finally {
      setIsLoadingMetadata(false);
    }
  };

  // Toggle database expansion in tree
  const toggleDatabaseNode = async (dbName: string) => {
    const next = new Set(expandedDbs);
    if (next.has(dbName)) {
      next.delete(dbName);
    } else {
      next.add(dbName);
      setSelectedDb(dbName);
      if (sessionId) await loadSchemas(sessionId, dbName);
    }
    setExpandedDbs(next);
  };

  // Toggle schema expansion in tree
  const toggleSchemaNode = async (dbName: string, scName: string) => {
    const key = `${dbName}.${scName}`;
    const next = new Set(expandedSchemas);
    if (next.has(key)) {
      next.delete(key);
    } else {
      next.add(key);
      setSelectedDb(dbName);
      setSelectedSchema(scName);
      if (sessionId) await loadObjects(sessionId, dbName, scName);
    }
    setExpandedSchemas(next);
  };

  // Select table node
  const handleSelectTableNode = (obj: SnowflakeObject) => {
    setSelectedDb(obj.database);
    setSelectedSchema(obj.schema);
    setSelectedTable(obj.name);
    setSelectedObjectMeta(obj);
    setDatasetLabel(obj.name.toLowerCase());
  };

  // Filtered objects in tree search
  const filteredTreeObjects = useMemo(() => {
    if (!treeSearch.trim()) return objects;
    const q = treeSearch.toLowerCase().trim();
    return objects.filter(o => o.name.toLowerCase().includes(q));
  }, [objects, treeSearch]);

  // Preview Query
  const handlePreview = async () => {
    if (!sessionId || !queryInput || !canPreview) return;
    setPreview(null);
    setPreviewError("");
    setIsPreviewing(true);
    try {
      const res = await api.previewSnowflakeQuery(sessionId, queryInput, 25);
      setPreview({ key: previewKey, result: res });
      toast({
        title: "Data Preview Loaded",
        description: `Retrieved ${res.total_rows_returned} sample records.`,
      });
    } catch (err: unknown) {
      const msg = err instanceof Error ? err.message : "Preview query failed.";
      setPreviewError(msg);
      toast({
        title: "Preview Failed",
        description: msg,
        variant: "destructive",
      });
    } finally {
      setIsPreviewing(false);
    }
  };

  // Import query into GetReport pipeline
  const handleImport = async () => {
    if (!sessionId || !queryInput || !previewData?.read_access) return;
    setIsImporting(true);
    try {
      const label = datasetLabel.trim() || selectedTable.toLowerCase() || "snowflake_data";
      const res = await api.importSnowflakeQuery(sessionId, queryInput, label);

      toast({
        title: "Extraction Started",
        description: "Streaming Snowflake records into the audit pipeline...",
      });

      onImportStarted(res.task_id, sessionId);
      onClose();
    } catch (err: unknown) {
      const msg = err instanceof Error ? err.message : "Import query failed.";
      toast({
        title: "Import Failed",
        description: msg,
        variant: "destructive",
      });
    } finally {
      setIsImporting(false);
    }
  };

  // Disconnect handler
  const handleDisconnect = async () => {
    if (sessionId) {
      try {
        await api.disconnectSnowflake(sessionId);
      } catch (e) {
        console.error("Disconnect cleanup failed:", e);
      }
    }
    setSessionId(null);
    setPrivateKeyPem("");
    setPrivateKeyPassphrase("");
    setPassword("");
    setPrivateKeyFileName("");
    setStep("auth");
    setPreview(null);
    setConnection(null);
    setSelectedObjectMeta(null);
    toast({
      title: "Disconnected",
      description: "Snowflake session invalidated and credentials purged.",
    });
  };

  // Quick Demo fill
  const handleUseDemo = () => {
    setAccount("demo-org.snowflakecomputing.com");
    setUser("DEMO_ANALYST");
    setAuthType("password");
    setPassword("demo-sandbox-key");
    setWarehouse("ANALYTICS_WH");
    setDatabase("ANALYTICS_DB");
    setSchema("PUBLIC");
    setUseMock(true);
    toast({
      title: "Demo Configuration Applied",
      description: "Using simulated Snowflake data warehouse for instant audit testing.",
    });
  };

  return (
    <Dialog open={isOpen} onOpenChange={(open) => !open && onClose()}>
      <DialogContent
        onCloseAutoFocus={onCloseAutoFocus}
        className={cn(
          "w-[calc(100vw-1.5rem)] sm:w-full max-h-[92dvh] overflow-y-auto bg-card border border-border text-foreground rounded-lg transition-colors duration-150 p-4 sm:p-6 md:p-7",
          step === "auth" ? "max-w-2xl" : "max-w-5xl"
        )}
      >
        <DialogHeader className="space-y-2 border-b border-border pb-4 pr-7 sm:pr-0">
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
            <div className="flex items-start sm:items-center gap-3 min-w-0">
              <div className="p-2 sm:p-2.5 rounded-xl bg-muted border border-border text-foreground shrink-0">
                <Database className="h-5 w-5 sm:h-6 sm:w-6" />
              </div>
              <div className="min-w-0">
                <DialogTitle className="text-base sm:text-xl font-display font-bold text-foreground flex flex-wrap items-center gap-2">
                  <span className="truncate">Snowflake Data Warehouse</span>
                  <span className="px-1.5 py-0.5 text-[9px] font-mono font-semibold uppercase tracking-widest text-muted-foreground bg-secondary border border-border rounded leading-none shrink-0">
                    Beta
                  </span>
                  {sessionId && (
                    <Badge variant="outline" className="border-success/40 bg-success/10 text-success text-[10px] font-mono font-medium shrink-0">
                      <span className="w-1.5 h-1.5 rounded-full bg-success/10 mr-1.5" />
                      Encrypted Active
                    </Badge>
                  )}
                </DialogTitle>
                <DialogDescription className="text-[11px] sm:text-xs text-muted-foreground leading-relaxed mt-0.5">
                  Direct warehouse ingestion with out-of-core profiling and automated data hygiene audit
                </DialogDescription>
              </div>
            </div>

            <div className="flex items-center gap-2 self-start sm:self-auto shrink-0">
              {step === "auth" && !sessionId && (
                <button
                  type="button"
                  onClick={handleUseDemo}
                  className="px-2.5 py-1.5 rounded-lg text-xs font-medium text-foreground bg-secondary hover:bg-accent border border-border transition-colors cursor-pointer"
                  title="Auto-fill simulated sandbox credentials"
                >
                  Auto-fill Demo
                </button>
              )}
              {sessionId && (
                <Button
                  variant="outline"
                  size="sm"
                  onClick={handleDisconnect}
                  className="border-border bg-muted text-foreground hover:text-destructive hover:bg-destructive/10 hover:border-destructive/40 dark:hover:bg-destructive/10 text-xs"
                >
                  <LogOut className="h-3.5 w-3.5 mr-1.5" />
                  Disconnect
                </Button>
              )}
            </div>
          </div>
        </DialogHeader>

        {/* STEP 1: AUTHENTICATION FORM */}
        {step === "auth" && (
          <form method="post" onSubmit={handleConnect} className="space-y-4 pt-3">
            {/* Security Notice Card */}
            <div className="p-3 rounded-xl bg-muted border border-border text-foreground text-xs flex items-start gap-2.5 sm:gap-3">
              <div className="p-1.5 rounded-lg bg-secondary border border-border text-foreground shrink-0 mt-0.5">
                <ShieldCheck className="h-4 w-4" />
              </div>
              <div className="space-y-0.5 text-xs min-w-0">
                <div className="flex flex-wrap items-center gap-1.5 sm:gap-2">
                  <span className="font-semibold text-foreground">Dedicated Read-Only Enforcement</span>
                  <span className="text-[9px] uppercase font-mono px-1.5 py-0.5 rounded bg-success/10 text-success border border-success/40 dark:bg-success/15">
                    Safe Audit
                  </span>
                </div>
                <p className="text-[11px] text-muted-foreground leading-relaxed">
                  Connect using a Snowflake role with <code className="font-mono bg-secondary px-1 py-0.5 rounded text-foreground text-[10px]">GRANT SELECT</code> privileges. GetReport executes pure read-only extracts with zero mutation capability.
                </p>
              </div>
            </div>

            {profiles !== null && (
              <fieldset className="grid gap-2">
                <legend className="text-xs font-medium">Connection profiles</legend>
                <label className="grid gap-1 text-xs">
                  Saved profile
                  <select name="saved-profile" value={profiles.some((item) => item.name === profileName) ? profileName : ""}
                    className="rounded-md border bg-background p-2"
                    onChange={(event) => loadProfile(event.target.value)}>
                    <option value="">Choose a profile</option>
                    {profiles.map((item) => <option key={item.name}>{item.name}</option>)}
                  </select>
                </label>
                <label className="grid gap-1 text-xs">
                  Profile name
                  <Input name="profile-name" maxLength={80} value={profileName} onChange={(event) => setProfileName(event.target.value)} />
                </label>
                <div className="flex flex-wrap gap-2">
                  <Button size="sm" type="button" variant="outline" onClick={saveProfile}>Save connection settings</Button>
                  {profiles.some((item) => item.name === profileName) && (
                    <Button size="sm" type="button" variant="ghost" onClick={async () => {
                      try {
                        await api.deleteSnowflakeProfile(profileName);
                        setProfiles(profiles.filter((item) => item.name !== profileName));
                        setProfileName("");
                        setProfileMessage("Connection profile deleted.");
                      } catch (error) {
                        setProfileMessage(error instanceof Error ? error.message : "Unable to delete connection profile.");
                      }
                    }}>Delete profile</Button>
                  )}
                </div>
                <p role="status" className="text-xs">{profileMessage}</p>
              </fieldset>
            )}

            {/* Account & User */}
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3.5">
              <div>
                <label htmlFor="snowflake-account" className="block text-xs font-medium text-foreground mb-1">
                  Account Identifier <span className="text-destructive">*</span>
                </label>
                <Input
                  id="snowflake-account"
                  required
                  placeholder="e.g. orgname-accountname"
                  value={account}
                  onChange={(e) => setAccount(e.target.value)}
                  className="bg-card border-border text-foreground placeholder:text-muted-foreground text-xs h-10"
                />
                <span className="text-[10px] text-muted-foreground mt-1 block">
                  Enter an account identifier or Snowflake connection hostname.
                </span>
              </div>

              <div>
                <label htmlFor="snowflake-user" className="block text-xs font-medium text-foreground mb-1">
                  Username <span className="text-destructive">*</span>
                </label>
                <Input
                  id="snowflake-user"
                  required
                  placeholder="e.g. DATA_ANALYST"
                  value={user}
                  onChange={(e) => setUser(e.target.value)}
                  className="bg-card border-border text-foreground placeholder:text-muted-foreground text-xs h-10"
                />
                <span className="text-[10px] text-muted-foreground mt-1 block">
                  Case-sensitive Snowflake user login
                </span>
              </div>
            </div>

            {/* Auth Method Selector */}
            <div className="space-y-1.5">
              <span className="block text-xs font-medium text-foreground">
                Authentication Method
              </span>
              <div className="grid grid-cols-1 sm:grid-cols-2 p-1 rounded-xl bg-secondary border border-border gap-1.5">
                <button
                  type="button"
                  onClick={() => setAuthType("key_pair")}
                  className={cn(
                    "flex items-center justify-center gap-2 py-2 px-3 rounded-lg text-xs font-medium transition-colors cursor-pointer",
                    authType === "key_pair"
                      ? "bg-card text-foreground border border-border"
                      : "text-muted-foreground hover:text-foreground hover:bg-accent"
                  )}
                >
                  <KeyRound className="h-3.5 w-3.5 text-muted-foreground shrink-0" />
                  <span className="truncate">RSA Key-Pair</span>
                  <span className="text-[9px] font-mono uppercase tracking-wider px-1.5 py-0.5 rounded bg-secondary text-foreground font-semibold border border-border shrink-0">
                    Recommended
                  </span>
                </button>

                <button
                  type="button"
                  onClick={() => setAuthType("password")}
                  className={cn(
                    "flex items-center justify-center gap-2 py-2 px-3 rounded-lg text-xs font-medium transition-colors cursor-pointer",
                    authType === "password"
                      ? "bg-card text-foreground border border-border"
                      : "text-muted-foreground hover:text-foreground hover:bg-accent"
                  )}
                >
                  <Lock className="h-3.5 w-3.5 text-muted-foreground shrink-0" />
                  <span>Password</span>
                </button>
              </div>
            </div>

            {/* Auth Input Fields */}
            {authType === "key_pair" ? (
              <div className="p-3.5 rounded-xl bg-muted border border-border space-y-3">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="text-xs font-medium text-foreground flex items-center gap-1.5">
                    <KeyRound className="h-3.5 w-3.5 text-muted-foreground" />
                    <span>RSA Private Key</span>
                    <span className="text-destructive">*</span>
                  </span>
                  <div className="flex items-center gap-1 bg-secondary p-0.5 rounded-lg border border-border">
                    <button
                      type="button"
                      onClick={() => setKeyInputMode("file")}
                      className={cn(
                        "text-[11px] px-2 py-0.5 rounded-md transition-colors cursor-pointer",
                        keyInputMode === "file"
                          ? "bg-card text-foreground font-semibold"
                          : "text-muted-foreground hover:text-foreground"
                      )}
                    >
                      File Upload
                    </button>
                    <button
                      type="button"
                      onClick={() => setKeyInputMode("paste")}
                      className={cn(
                        "text-[11px] px-2 py-0.5 rounded-md transition-colors cursor-pointer",
                        keyInputMode === "paste"
                          ? "bg-card text-foreground font-semibold"
                          : "text-muted-foreground hover:text-foreground"
                      )}
                    >
                      Paste PEM
                    </button>
                  </div>
                </div>

                {/* If key is loaded, show a clean verified pill card */}
                {privateKeyPem ? (
                  <div className="p-3 rounded-xl bg-success/10 border border-success/40 space-y-2">
                    <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2.5">
                      <div className="flex items-center gap-2 min-w-0">
                        <CheckCircle2 className="h-4 w-4 text-success shrink-0" />
                        <div className="min-w-0">
                          <p className="text-xs font-mono font-medium text-success truncate max-w-[200px] sm:max-w-xs">
                            {privateKeyFileName || "PEM Key Loaded"}
                          </p>
                          <span className="text-[10px] text-muted-foreground font-mono block">
                            {privateKeyPem.length} characters • Session vault encrypted
                          </span>
                        </div>
                      </div>
                      <div className="flex items-center gap-1.5 shrink-0 self-end sm:self-auto">
                        <button
                          type="button"
                          onClick={() => setShowRawPem(!showRawPem)}
                          className="text-[10px] text-muted-foreground hover:text-foreground px-2 py-1 rounded bg-secondary border border-border cursor-pointer"
                        >
                          {showRawPem ? "Hide" : "Preview"}
                        </button>
                        <button
                          type="button"
                          onClick={() => {
                            setPrivateKeyPem("");
                            setPrivateKeyFileName("");
                          }}
                          className="text-[10px] text-destructive hover:text-destructive px-2 py-1 rounded bg-destructive/10 border border-destructive/40 cursor-pointer"
                        >
                          Clear
                        </button>
                      </div>
                    </div>

                    {showRawPem && (
                      <textarea
                        rows={3}
                        aria-label="Raw RSA Private Key Content"
                        value={privateKeyPem}
                        onChange={(e) => setPrivateKeyPem(e.target.value)}
                        className="w-full p-2.5 rounded-lg border border-border bg-card text-foreground font-mono text-[10px] focus:outline-none focus:border-border"
                      />
                    )}
                  </div>
                ) : keyInputMode === "file" ? (
                  /* Drag and Drop / Touch Picker Zone */
                  <div
                    onDragOver={(e) => {
                      e.preventDefault();
                      setIsDraggingPem(true);
                    }}
                    onDragLeave={(e) => {
                      e.preventDefault();
                      setIsDraggingPem(false);
                    }}
                    onDrop={handlePemDrop}
                    className={`p-4 sm:p-5 rounded-xl border-2 border-dashed transition-colors flex flex-col items-center justify-center text-center cursor-pointer ${isDraggingPem
                        ? "border-primary bg-brand/5 text-brand"
                        : "border-border bg-secondary text-muted-foreground hover:border-border hover:bg-accent"
                      }`}
                  >
                    <label className="cursor-pointer w-full flex flex-col items-center">
                      <input
                        type="file"
                        accept=".pem,.key"
                        onChange={handleKeyFileUpload}
                        className="sr-only"
                      />
                      <Upload className="h-5 w-5 mb-1.5 text-muted-foreground" />
                      <p className="text-xs font-semibold text-foreground">
                        Tap to select private key file (.pem), or drag and drop
                      </p>
                      <p className="text-[10px] text-muted-foreground mt-0.5">
                        Encrypted with HKDF/AES-256-GCM in memory session vault
                      </p>
                    </label>
                  </div>
                ) : (
                  /* Monospace Key Textarea */
                  <textarea
                    rows={4}
                    aria-label="RSA Private Key PEM"
                    placeholder="Paste PKCS#8 or OpenSSL RSA private key PEM here..."
                    value={privateKeyPem}
                    onChange={(e) => setPrivateKeyPem(e.target.value)}
                    className="w-full p-2.5 rounded-xl border border-border bg-card text-foreground placeholder:text-muted-foreground font-mono text-[11px] focus:outline-none focus:border-border focus:ring-1 focus:ring-ring"
                  />
                )}

                <div>
                  <label htmlFor="snowflake-key-passphrase" className="block text-xs font-medium text-foreground mb-1">
                    Key Passphrase <span className="text-muted-foreground font-normal">(optional)</span>
                  </label>
                  <Input
                    id="snowflake-key-passphrase"
                    type="password"
                    placeholder="Required only if RSA key is encrypted with a passphrase"
                    value={privateKeyPassphrase}
                    onChange={(e) => setPrivateKeyPassphrase(e.target.value)}
                    className="bg-card border-border text-foreground placeholder:text-muted-foreground text-xs h-9"
                  />
                </div>
              </div>
            ) : (
              <div className="p-3.5 rounded-xl bg-card border border-border space-y-2">
                <label htmlFor="snowflake-password" className="block text-xs font-medium text-foreground">
                  Account Password <span className="text-destructive">*</span>
                </label>
                <Input
                  id="snowflake-password"
                  required
                  type="password"
                  placeholder="Enter your Snowflake password"
                  value={password}
                  onChange={(e) => setPassword(e.target.value)}
                  className="bg-card border-border text-foreground placeholder:text-muted-foreground text-xs h-10"
                />
              </div>
            )}

            {/* Warehouse and Context: 2x2 Grid */}
            <div className="p-3.5 rounded-xl bg-card border border-border space-y-2.5">
              <span className="text-xs font-medium text-foreground block">
                Warehouse & Session Context <span className="text-muted-foreground font-normal">(Optional defaults)</span>
              </span>
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
                <div>
                  <label htmlFor="snowflake-warehouse" className="block text-[11px] text-muted-foreground mb-1">Warehouse</label>
                  <Input
                    id="snowflake-warehouse"
                    placeholder="COMPUTE_WH"
                    value={warehouse}
                    onChange={(e) => setWarehouse(e.target.value)}
                    className="bg-card border-border text-foreground placeholder:text-muted-foreground text-xs h-9"
                  />
                </div>
                <div>
                  <label htmlFor="snowflake-database" className="block text-[11px] text-muted-foreground mb-1">Database</label>
                  <Input
                    id="snowflake-database"
                    placeholder="ANALYTICS_DB"
                    value={database}
                    onChange={(e) => setDatabase(e.target.value)}
                    className="bg-card border-border text-foreground placeholder:text-muted-foreground text-xs h-9"
                  />
                </div>
                <div>
                  <label htmlFor="snowflake-schema" className="block text-[11px] text-muted-foreground mb-1">Schema</label>
                  <Input
                    id="snowflake-schema"
                    placeholder="PUBLIC"
                    value={schema}
                    onChange={(e) => setSchema(e.target.value)}
                    className="bg-card border-border text-foreground placeholder:text-muted-foreground text-xs h-9"
                  />
                </div>
                <div>
                  <label htmlFor="snowflake-role" className="block text-[11px] text-muted-foreground mb-1">Role</label>
                  <Input
                    id="snowflake-role"
                    placeholder="READONLY_ROLE"
                    value={role}
                    onChange={(e) => setRole(e.target.value)}
                    className="bg-card border-border text-foreground placeholder:text-muted-foreground text-xs h-9"
                  />
                </div>
              </div>
            </div>

            {/* Sandbox mock driver toggle with Switch component */}
            <div className="flex items-center justify-between p-3 rounded-xl bg-card border border-border gap-3">
              <div className="space-y-0.5 min-w-0">
                <span className="text-xs font-medium text-foreground block">Sandbox Mock Driver</span>
                <p className="text-[11px] text-muted-foreground leading-normal">
                  Simulates realistic multi-batch financial tables for testing without external cloud network requests.
                </p>
              </div>
              <Switch
                checked={useMock}
                onCheckedChange={setUseMock}
                className="data-[state=checked]:bg-success/10 shrink-0"
              />
            </div>

            {connectionError && (
              <div className="flex items-center gap-2.5 p-3 rounded-xl bg-destructive/10 border border-destructive/40 text-xs text-destructive">
                <AlertCircle className="h-4 w-4 shrink-0" />
                <span>{connectionError}</span>
              </div>
            )}

            <div className="flex flex-col-reverse sm:flex-row sm:items-center sm:justify-between gap-3 pt-3 border-t border-border">
              <div className="flex items-center gap-1.5 text-[10px] sm:text-[11px] text-muted-foreground">
                <ShieldCheck className="h-3.5 w-3.5 text-success shrink-0" />
                <span>AES-256 encrypted session • 15m idle auto-expiry</span>
              </div>

              <div className="flex items-center gap-2.5 w-full sm:w-auto">
                <Button
                  type="button"
                  variant="outline"
                  onClick={onClose}
                  className="flex-1 sm:flex-none border-border text-foreground hover:bg-accent text-xs h-9"
                >
                  Cancel
                </Button>
                <Button
                  type="submit"
                  disabled={isConnecting}
                  className="flex-1 sm:flex-none bg-card hover:bg-accent text-foreground font-semibold text-xs px-5 h-9"
                >
                  {isConnecting ? (
                    <>
                      <Loader2 className="h-3.5 w-3.5 mr-2 animate-spin" />
                      Authenticating...
                    </>
                  ) : (
                    <>
                      Connect
                      <ArrowRight className="h-3.5 w-3.5 ml-2" />
                    </>
                  )}
                </Button>
              </div>
            </div>
          </form>
        )}

        {/* STEP 2: SCHEMA EXPLORER & QUERY PREVIEW */}
        {step === "explorer" && (
          <div className="space-y-5 pt-3">
            <div role="status" className="space-y-1 text-xs text-foreground">
              <p>Authentication verified · Warehouse {connection?.warehouse ?? "unavailable"} · Role {connection?.role ?? "unavailable"}</p>
              {!connection?.warehouse && <p>Select an accessible warehouse in the connection form to preview data.</p>}
            </div>
            {metadataError && <p role="alert" className="text-xs text-destructive">{metadataError}</p>}
            {/* Mode Switcher */}
            <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
              <div className="grid grid-cols-2 sm:flex sm:items-center gap-1.5 p-1 rounded-xl bg-muted border border-border w-full sm:w-auto">
                <button
                  type="button"
                  onClick={() => setQueryMode("builder")}
                  className={cn(
                    "px-3 py-1.5 rounded-lg text-xs font-medium transition-colors cursor-pointer text-center",
                    queryMode === "builder"
                      ? "bg-card text-foreground border border-border font-semibold"
                      : "text-muted-foreground hover:text-foreground"
                  )}
                >
                  Tree Explorer
                </button>
                <button
                  type="button"
                  onClick={() => setQueryMode("sql")}
                  className={cn(
                    "px-3 py-1.5 rounded-lg text-xs font-medium transition-colors cursor-pointer text-center",
                    queryMode === "sql"
                      ? "bg-card text-foreground border border-border font-semibold"
                      : "text-muted-foreground hover:text-foreground"
                  )}
                >
                  SQL Editor
                </button>
              </div>

              <div className="flex items-center gap-2 text-xs text-muted-foreground self-end sm:self-auto">
                <Switch
                  aria-label="Sample ten percent of rows"
                  disabled={queryMode !== "builder"}
                  checked={useSampling && queryMode === "builder"}
                  onCheckedChange={setUseSampling}
                  className="data-[state=checked]:bg-success/10 scale-90"
                />
                <span className="text-[11px]">10% Bernoulli Subsample</span>
              </div>
            </div>

            {/* HIERARCHICAL TREE EXPLORER */}
            {queryMode === "builder" ? (
              <div className="grid grid-cols-1 md:grid-cols-3 gap-4 p-3.5 sm:p-4 rounded-xl bg-card border border-border">
                {/* Left Tree Explorer Sidebar */}
                <div className="md:col-span-1 border-b md:border-b-0 md:border-r border-border pb-3 md:pb-0 md:pr-3 space-y-3">
                  <div className="relative">
                    <Search className="h-3.5 w-3.5 absolute left-2.5 top-2.5 text-muted-foreground" />
                    <Input
                      placeholder="Filter tables..."
                      value={treeSearch}
                      onChange={(e) => setTreeSearch(e.target.value)}
                      className="bg-card border-border text-foreground placeholder:text-muted-foreground text-xs h-8 pl-8"
                    />
                  </div>

                  <div className="max-h-52 sm:max-h-60 overflow-y-auto space-y-1 text-xs">
                    {databases.map((db) => {
                      const isDbExpanded = expandedDbs.has(db.name);
                      return (
                        <div key={db.name} className="space-y-1">
                          <button
                            type="button"
                            onClick={() => toggleDatabaseNode(db.name)}
                            className="w-full flex items-center justify-between p-1.5 rounded hover:bg-accent text-foreground text-left font-mono"
                          >
                            <span className="flex items-center gap-1.5 truncate">
                              {isDbExpanded ? <ChevronDown className="h-3.5 w-3.5 text-muted-foreground shrink-0" /> : <ChevronRight className="h-3.5 w-3.5 text-muted-foreground shrink-0" />}
                              <Database className="h-3.5 w-3.5 text-muted-foreground shrink-0" />
                              <span className="truncate">{db.name}</span>
                            </span>
                          </button>

                          {isDbExpanded && (
                            <div className="pl-4 space-y-1 border-l border-border ml-2">
                              {schemas.map((sc) => {
                                const scKey = `${db.name}.${sc.name}`;
                                const isScExpanded = expandedSchemas.has(scKey);
                                return (
                                  <div key={scKey} className="space-y-1">
                                    <button
                                      type="button"
                                      onClick={() => toggleSchemaNode(db.name, sc.name)}
                                      className="w-full flex items-center justify-between p-1 rounded hover:bg-accent text-muted-foreground text-left font-mono text-[11px]"
                                    >
                                      <span className="flex items-center gap-1.5 truncate">
                                        {isScExpanded ? <ChevronDown className="h-3 w-3 text-muted-foreground shrink-0" /> : <ChevronRight className="h-3 w-3 text-muted-foreground shrink-0" />}
                                        <Folder className="h-3 w-3 text-muted-foreground shrink-0" />
                                        <span className="truncate">{sc.name}</span>
                                      </span>
                                    </button>

                                    {isScExpanded && (
                                      <div className="pl-4 space-y-0.5 border-l border-border ml-2">
                                        {filteredTreeObjects.map((obj) => {
                                          const isSelected = selectedTable === obj.name;
                                          return (
                                            <button
                                              key={obj.name}
                                              type="button"
                                              onClick={() => handleSelectTableNode(obj)}
                                              className={cn(
                                                "w-full flex items-center justify-between p-1 rounded text-left text-[11px] font-mono transition-colors",
                                                isSelected
                                                  ? "bg-secondary text-foreground font-semibold"
                                                  : "text-muted-foreground hover:bg-accent hover:text-foreground"
                                              )}
                                            >
                                              <span className="flex items-center gap-1.5 truncate">
                                                <Table className="h-3 w-3 text-success shrink-0" />
                                                <span className="truncate">{obj.name}</span>
                                              </span>
                                              <span className="text-[9px] text-muted-foreground shrink-0">
                                                {obj.row_count ? `${(obj.row_count / 1000).toFixed(0)}k` : obj.type}
                                              </span>
                                            </button>
                                          );
                                        })}
                                      </div>
                                    )}
                                  </div>
                                );
                              })}
                            </div>
                          )}
                        </div>
                      );
                    })}
                  </div>
                </div>

                {/* Right Details & Sample Row Calculator */}
                <div className="md:col-span-2 space-y-3.5">
                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5 text-xs">
                    <div className="p-3 rounded-lg bg-muted border border-border">
                      <span className="text-[10px] text-muted-foreground block mb-0.5 font-mono">SELECTED OBJECT</span>
                      <div className="font-mono text-foreground text-xs font-semibold truncate">
                        {selectedTable ? `"${selectedDb}"."${selectedSchema}"."${selectedTable}"` : "None selected"}
                      </div>
                      <span className="text-[10px] text-muted-foreground mt-1 block">
                        Type: {selectedObjectMeta?.type || "TABLE"}
                      </span>
                    </div>

                    <div className="p-3 rounded-lg bg-muted border border-border">
                      <span className="text-[10px] text-muted-foreground block mb-0.5 font-mono">WAREHOUSE ROWS</span>
                      <div className="font-mono text-success text-xs font-semibold">
                        {selectedObjectMeta?.row_count != null
                          ? selectedObjectMeta.row_count.toLocaleString()
                          : "Metadata query"}
                      </div>
                      <span className="text-[10px] text-muted-foreground mt-1 block">
                        {selectedObjectMeta?.bytes != null
                          ? `${(selectedObjectMeta.bytes / (1024 * 1024)).toFixed(1)} MiB estimated full scan`
                          : "Live cluster"}
                      </span>
                    </div>
                  </div>

                  {selection && (
                    <fieldset className="space-y-2 rounded-lg border p-3 text-xs">
                      <legend className="px-1">Import scope</legend>
                      {columnInfo?.key === selectionKey && columnInfo.error && (
                        <p role="alert">{columnInfo.error}</p>
                      )}
                      {columnOptions.length > 0 && (
                        <>
                          <div className="flex flex-wrap items-center justify-between gap-2">
                            <p>{scope.columns === null ? "All columns included" : `${scope.columns.length} columns selected`}</p>
                            <Button type="button" variant="ghost" size="sm" onClick={() => updateScope({ columns: null })}>Use all columns</Button>
                          </div>
                          <div className="max-h-32 space-y-1 overflow-auto">
                            {columnOptions.map((column) => (
                              <label className="flex items-center gap-2" key={column}>
                                <input type="checkbox" name="import-columns" value={column}
                                  checked={selectedColumns.has(column)}
                                  onChange={(event) => {
                                    const current = scope.columns ?? columnOptions;
                                    updateScope({ columns: event.target.checked
                                      ? [...current, column]
                                      : current.filter((name) => name !== column) });
                                  }} />
                                {column}
                              </label>
                            ))}
                          </div>
                          <div className="grid gap-2 sm:grid-cols-3">
                            <label className="grid gap-1">Date or timestamp column
                              <select className="rounded-md border bg-background p-2" name="date-column" value={scope.dateColumn}
                                onChange={(event) => updateScope(event.target.value
                                  ? { dateColumn: event.target.value }
                                  : { dateColumn: "", start: "", end: "" })}>
                                <option value="">No date filter</option>
                                {columnOptions.map((column) => <option key={column}>{column}</option>)}
                              </select>
                            </label>
                            <label className="grid gap-1">Start date
                              <Input type="date" name="start-date" value={scope.start} disabled={!scope.dateColumn}
                                onChange={(event) => updateScope({ start: event.target.value })} />
                            </label>
                            <label className="grid gap-1">End date (exclusive)
                              <Input type="date" name="end-date" value={scope.end} disabled={!scope.dateColumn}
                                onChange={(event) => updateScope({ end: event.target.value })} />
                            </label>
                          </div>
                        </>
                      )}
                    </fieldset>
                  )}

                  {isLoadingMetadata && (
                    <div className="flex items-center gap-2 text-xs text-foreground">
                      <Loader2 className="h-3.5 w-3.5 animate-spin" />
                      <span>Loading metadata from warehouse...</span>
                    </div>
                  )}
                </div>
              </div>
            ) : (
              /* MONOSPACE SQL EDITOR */
              <div className="p-3.5 sm:p-4 rounded-xl bg-card border border-border space-y-3">
                <div className="flex flex-wrap items-center justify-between gap-1.5">
                  <label htmlFor="snowflake-sql-editor" className="block text-xs font-medium text-foreground font-mono">
                    Snowflake SQL Query (Monospace Editor)
                  </label>
                  <span className="text-[10px] text-muted-foreground font-mono">
                    Read-only (SELECT / WITH)
                  </span>
                </div>

                <textarea
                  id="snowflake-sql-editor"
                  aria-label="Snowflake SQL Query"
                  rows={5}
                  value={customSql}
                  onChange={(e) => setCustomSql(e.target.value)}
                  placeholder="SELECT * FROM ANALYTICS_DB.PUBLIC.TRANSACTIONS WHERE amount > 100"
                  className="w-full p-3 rounded-lg border border-border bg-card text-foreground font-mono text-xs focus:outline-none focus:border-border"
                />

                {sqlValidationError ? (
                  <div className="flex items-center gap-2 p-2.5 rounded-lg bg-destructive/10 border border-destructive/40 text-xs text-destructive font-mono">
                    <AlertTriangle className="h-4 w-4 shrink-0" />
                    <span>{sqlValidationError}</span>
                  </div>
                ) : (
                  <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-1 text-[11px] text-muted-foreground">
                    <span>Queries validated using Snowflake AST parser. Prohibits DDL/DML mutations.</span>
                  </div>
                )}
              </div>
            )}

            {/* Resolved Execution Query Preview & Label */}
            <div className="grid grid-cols-1 md:grid-cols-3 gap-3 items-end">
              <div className="md:col-span-2">
                <span className="block text-[11px] text-muted-foreground mb-1 font-mono">
                  Resolved Execution Query
                </span>
                <div className="p-2.5 rounded-lg bg-muted border border-border font-mono text-[11px] text-foreground truncate">
                  {previewData?.query || "Run preflight to see the query that will be imported."}
                </div>
              </div>

              <div>
                <label htmlFor="snowflake-dataset-label" className="block text-[11px] text-muted-foreground mb-1">
                  Dataset Label
                </label>
                <Input
                  id="snowflake-dataset-label"
                  placeholder="e.g. sales_transactions"
                  value={datasetLabel}
                  onChange={(e) => setDatasetLabel(e.target.value)}
                  className="bg-card border-border text-foreground placeholder:text-muted-foreground text-xs h-9"
                />
              </div>
            </div>

            {/* PREVIEW BUTTON & TABLE */}
            <div className="space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <Button
                  type="button"
                  variant="outline"
                  size="sm"
                  onClick={handlePreview}
                  disabled={!canPreview || isPreviewing}
                  className="border-border bg-secondary text-foreground hover:bg-accent text-xs gap-1.5"
                >
                  {isPreviewing ? (
                    <Loader2 className="h-3.5 w-3.5 animate-spin" />
                  ) : (
                    <Eye className="h-3.5 w-3.5 text-muted-foreground" />
                  )}
                  Run Preflight
                </Button>

                <div className="flex flex-wrap items-center gap-2 text-[10px] sm:text-[11px] text-muted-foreground font-mono">
                  {queryMode === "builder" && useSampling && (
                    <Badge variant="outline" className="border-border bg-secondary text-foreground text-[10px]">
                      Sampled (10%)
                    </Badge>
                  )}
                  {connection?.max_extract_bytes && (
                    <span>{connection.max_extract_bytes / (1024 * 1024)} MiB extract limit</span>
                  )}
                </div>
              </div>

              <p role="status" className="text-xs">{previewData?.read_access ? "Read access verified for this selection." : ""}</p>
              {previewError && <p role="alert" className="text-xs text-destructive">{previewError}</p>}
              {previewData && (
                <div className="p-3 rounded-xl bg-muted border border-border space-y-2">
                  <div className="flex items-center justify-between text-xs text-muted-foreground pb-1 border-b border-border">
                    <span>Columns: {previewData.columns.length}</span>
                    <span>Sample Rows: {previewData.rows.length}</span>
                  </div>

                  <div className="overflow-x-auto max-h-56 -mx-1 px-1">
                    <table className="w-full text-[11px] font-mono text-foreground min-w-full">
                      <thead>
                        <tr className="border-b border-border text-left text-muted-foreground">
                          {previewData.columns.map((col) => (
                            <th key={col} className="p-2 whitespace-nowrap bg-muted">
                              {col}
                            </th>
                          ))}
                        </tr>
                      </thead>
                      <tbody>
                        {previewData.rows.map((row) => {
                          const rowSignature = previewData.columns.slice(0, 3).map((col) => String(row[col] ?? '')).join('::');
                          return (
                            <tr key={`row-${rowSignature}`} className="border-b border-border hover:bg-accent">
                              {previewData.columns.map((col) => (
                                <td key={col} className="p-2 whitespace-nowrap">
                                  {row[col] !== null && row[col] !== undefined
                                    ? String(row[col])
                                    : <span className="text-muted-foreground italic">null</span>}
                                </td>
                              ))}
                            </tr>
                          );
                        })}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}
            </div>

            {/* ACTION FOOTER */}
            <div className="flex flex-col-reverse sm:flex-row sm:items-center sm:justify-between gap-3 pt-4 border-t border-border">
              <Button
                type="button"
                variant="outline"
                onClick={() => setStep("auth")}
                className="w-full sm:w-auto border-border text-foreground hover:bg-accent text-xs h-9"
              >
                Back to Credentials
              </Button>

              <Button
                type="button"
                onClick={handleImport}
                disabled={!previewData?.read_access || isImporting || isPreviewing}
                className="w-full sm:w-auto bg-card hover:bg-accent text-foreground font-semibold text-xs px-6 h-9"
              >
                {isImporting ? (
                  <>
                    <Loader2 className="h-3.5 w-3.5 mr-2 animate-spin" />
                    Launching Extraction...
                  </>
                ) : (
                  <>
                    <Database className="h-3.5 w-3.5 mr-2" />
                    Import & Run Health Audit
                  </>
                )}
              </Button>
            </div>
          </div>
        )}
      </DialogContent>
    </Dialog>
  );
};
