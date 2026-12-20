import React, { useState, useMemo, useCallback, useRef } from 'react';
import { 
    Check, 
    X, 
    AlertTriangle, 
    AlertCircle, 
    Info, 
    Lock, 
    ArrowRight, 
    Search, 
    Code2, 
    ShieldCheck, 
    Copy, 
    Check as CheckIcon,
    ChevronDown,
    ChevronUp,
    ChevronLeft,
    ChevronRight
} from 'lucide-react';
import { m, AnimatePresence } from 'framer-motion';
import { api } from '@/services/api';
import { cn } from '@/lib/utils';
import {
  Tabs as FilterTabs,
  TabsList as FilterTabsList,
  TabsTrigger as FilterTabsTrigger,
} from '@/components/motion/tabs';
import {
  SaveAllButton,
  AnimatedDeleteButton,
  TactileRowAction,
  ShimmerActionButton,
} from '@/components/ui/button';

// Types
export interface Issue {
    id: string;
    issue_type: string;
    severity: 'critical' | 'high' | 'medium' | 'low';
    column: string | null;
    affected_rows: number;
    affected_pct: number;
    description: string;
    suggested_fix: string;
    fix_code: string;
    status: 'pending' | 'approved' | 'rejected' | 'modified';
    user_note: string;
}

export interface IssueLedgerData {
    issues: Issue[];
    summary: {
        pending: number;
        approved: number;
        rejected: number;
        modified: number;
        total: number;
    };
    locked: boolean;
    locked_at: string | null;
}

export interface IssueLedgerProps {
    taskId: string;
    data: IssueLedgerData;
    onRefresh: () => void | Promise<void>;
    onProceed: () => void;
}

// Severity badge styles with refined luminous dots
const severityConfig = {
    critical: {
        badge: 'bg-destructive/10 text-destructive border-destructive/40',
        dot: 'bg-destructive',
        iconBg: 'bg-destructive/15 border-destructive/40 text-destructive',
    },
    high: {
        badge: 'bg-warning/10 text-warning border-warning/40',
        dot: 'bg-warning',
        iconBg: 'bg-warning/15 border-warning/40 text-warning',
    },
    medium: {
        badge: 'bg-warning/10 text-warning border-warning/40',
        dot: 'bg-warning',
        iconBg: 'bg-warning/15 border-warning/40 text-warning',
    },
    low: {
        badge: 'bg-success/10 text-success border-success/40',
        dot: 'bg-success',
        iconBg: 'bg-success/15 border-success/40 text-success',
    },
};

const ISSUE_LEDGER_TRACKS =
    "lg:grid-cols-[minmax(0,2fr)_minmax(7.5rem,0.8fr)_minmax(0,1.4fr)_minmax(11.5rem,auto)]";

const issueTypeLabels = {
    missing_values: 'Missing Values',
    duplicates: 'Duplicates',
    type_mismatch: 'Type Mismatch',
    outliers: 'Outliers',
    multivariate_anomaly: 'Multivariate Anomaly',
    format_issue: 'Format Issue',
    high_cardinality: 'High Cardinality',
    empty_column: 'Empty Column',
    constant_column: 'Constant Column',
    encoding_issue: 'Encoding Issue',
} satisfies Record<string, string>;

function formatIssueType(type: string): string {
    const matched = Object.entries(issueTypeLabels).find(([key]) => key === type);
    if (matched) {
        return matched[1];
    }
    return type.replace(/_/g, ' ').replace(/\b\w/g, l => l.toUpperCase());
}

export const IssueLedger: React.FC<IssueLedgerProps> = ({
    taskId,
    data,
    onRefresh,
    onProceed
}) => {
    const [loading, setLoading] = useState<string | null>(null);
    const [error, setError] = useState<string | null>(null);
    const [optimisticIssues, setOptimisticIssues] = useState<Issue[] | null>(null);
    const [filterStatus, setFilterStatus] = useState<'all' | 'pending' | 'approved' | 'rejected' | 'modified'>('all');
    const hasSwitchedFilterRef = useRef(false);
    const [searchQuery, setSearchQuery] = useState<string>('');
    const [expandedCodeId, setExpandedCodeId] = useState<string | null>(null);
    const [editingIssueId, setEditingIssueId] = useState<string | null>(null);
    const [editedFixCode, setEditedFixCode] = useState<string>('');
    const [editedNote, setEditedNote] = useState<string>('');
    const [copiedId, setCopiedId] = useState<string | null>(null);
    const [currentPage, setCurrentPage] = useState<number>(1);
    const [pageSize, setPageSize] = useState<number>(15);

    // Sync optimistic state with incoming props
    const issuesList = useMemo(
        () => optimisticIssues ?? data?.issues ?? [],
        [optimisticIssues, data?.issues]
    );

    // Derived summary counts for instant UI reactivity
    const summary = useMemo(() => {
        const approved = issuesList.filter(i => i.status === 'approved').length;
        const rejected = issuesList.filter(i => i.status === 'rejected').length;
        const modified = issuesList.filter(i => i.status === 'modified').length;
        const pending = issuesList.filter(i => i.status === 'pending').length;
        return {
            approved,
            rejected,
            modified,
            pending,
            total: issuesList.length
        };
    }, [issuesList]);

    const reviewedCount = summary.approved + summary.rejected + summary.modified;
    const progressPct = summary.total > 0 ? Math.round((reviewedCount / summary.total) * 100) : 100;
    const hasPending = summary.pending > 0;
    const locked = data?.locked ?? false;

    // Filter issues based on active tab and search query
    const filteredIssues = useMemo(() => {
        return (issuesList || []).filter(issue => {
            // Status tab match
            if (filterStatus !== 'all' && issue.status !== filterStatus) {
                return false;
            }
            // Search query match
            if (searchQuery.trim()) {
                const q = searchQuery.toLowerCase().trim();
                const colMatch = (issue.column || 'all_rows').toLowerCase().includes(q);
                const typeMatch = formatIssueType(issue.issue_type).toLowerCase().includes(q);
                const descMatch = issue.description.toLowerCase().includes(q);
                const fixMatch = issue.suggested_fix.toLowerCase().includes(q);
                return colMatch || typeMatch || descMatch || fixMatch;
            }
            return true;
        });
    }, [issuesList, filterStatus, searchQuery]);

    // Reset current page to 1 when filter or search changes
    React.useEffect(() => {
        setCurrentPage(1);
    }, [filterStatus, searchQuery]);

    const totalPages = Math.max(1, Math.ceil(filteredIssues.length / pageSize));
    const paginatedIssues = useMemo(() => {
        if (pageSize >= filteredIssues.length) return filteredIssues;
        const start = (currentPage - 1) * pageSize;
        return filteredIssues.slice(start, start + pageSize);
    }, [filteredIssues, currentPage, pageSize]);

    // Handle single issue approval
    const handleApprove = async (issueId: string) => {
        setLoading(issueId);
        setError(null);

        const previous = issuesList;
        setOptimisticIssues(prev =>
            (prev || data?.issues || []).map(i => (i.id === issueId ? { ...i, status: /* // SAFETY: literal status narrow */ 'approved' as const } : i))
        );

        try {
            await api.approveIssue(taskId, issueId);
            await onRefresh();
            setOptimisticIssues(null);
        } catch (e) {
            setOptimisticIssues(previous);
            setError(e instanceof Error ? e.message : String(e));
        } finally {
            setLoading(null);
        }
    };

    // Handle single issue rejection
    const handleReject = async (issueId: string) => {
        setLoading(issueId);
        setError(null);

        const previous = issuesList;
        setOptimisticIssues(prev =>
            (prev || data?.issues || []).map(i => (i.id === issueId ? { ...i, status: /* // SAFETY: literal status narrow */ 'rejected' as const } : i))
        );

        try {
            await api.rejectIssue(taskId, issueId);
            await onRefresh();
            setOptimisticIssues(null);
        } catch (e) {
            setOptimisticIssues(previous);
            setError(e instanceof Error ? e.message : String(e));
        } finally {
            setLoading(null);
        }
    };

    // Handle inline issue fix_code modification
    const handleSaveModify = async (issueId: string) => {
        if (!editedFixCode.trim()) {
            setError("Fix code cannot be empty.");
            return;
        }
        setLoading(issueId);
        setError(null);

        const previous = issuesList;
        setOptimisticIssues(prev =>
            (prev || data?.issues || []).map(i => (
                i.id === issueId
                    ? { ...i, fix_code: editedFixCode.trim(), user_note: editedNote.trim() || i.user_note, status: /* // SAFETY: literal status narrow */ 'modified' as const }
                    : i
            ))
        );

        try {
            await api.modifyIssue(taskId, issueId, editedFixCode.trim(), editedNote.trim() || undefined);
            await onRefresh();
            setOptimisticIssues(null);
            setEditingIssueId(null);
            setEditedNote('');
        } catch (e) {
            setOptimisticIssues(previous);
            setError(e instanceof Error ? e.message : String(e));
        } finally {
            setLoading(null);
        }
    };

    // Handle Approve All
    const handleApproveAll = async () => {
        setLoading('approve_all');
        setError(null);

        const previous = issuesList;
        setOptimisticIssues(prev =>
            (prev || data?.issues || []).map(i => (i.status === 'pending' ? { ...i, status: /* // SAFETY: literal status narrow */ 'approved' as const } : i))
        );

        try {
            await api.approveAllIssues(taskId);
            await onRefresh();
            setOptimisticIssues(null);
        } catch (e) {
            setOptimisticIssues(previous);
            setError(e instanceof Error ? e.message : String(e));
        } finally {
            setLoading(null);
        }
    };

    // Handle Reject All
    const handleRejectAll = async () => {
        setLoading('reject_all');
        setError(null);

        const previous = issuesList;
        setOptimisticIssues(prev =>
            (prev || data?.issues || []).map(i => (i.status === 'pending' ? { ...i, status: /* // SAFETY: literal status narrow */ 'rejected' as const } : i))
        );

        try {
            await api.rejectAllIssues(taskId);
            await onRefresh();
            setOptimisticIssues(null);
        } catch (e) {
            setOptimisticIssues(previous);
            setError(e instanceof Error ? e.message : String(e));
        } finally {
            setLoading(null);
        }
    };

    // Handle Lock & Proceed
    const handleLockAndProceed = async () => {
        setLoading('lock');
        setError(null);
        try {
            await api.lockIssues(taskId);
            await onRefresh();
            setOptimisticIssues(null);
            onProceed();
        } catch (e) {
            setError(e instanceof Error ? e.message : String(e));
        } finally {
            setLoading(null);
        }
    };

    // Copy fix code snippet to clipboard
    const handleCopyCode = useCallback((id: string, code: string) => {
        navigator.clipboard.writeText(code);
        setCopiedId(id);
        setTimeout(() => setCopiedId(null), 2000);
    }, []);

    // Empty state: pristine clean dataset
    if (issuesList.length === 0) {
        return (
            <div className="relative rounded-lg p-1.5 sm:p-2 border border-border max-w-2xl mx-auto overflow-hidden duration-300 bg-secondary">
                <div className="relative rounded-md bg-card border border-border p-8 text-center overflow-hidden">
                    <div className="relative z-10 flex flex-col items-center">
                        <div className="w-16 h-16 rounded-lg border border-success/40 flex items-center justify-center mb-5 bg-success/25">
                            <ShieldCheck className="w-8 h-8 text-success" />
                        </div>
                        <span className="px-2.5 py-1 rounded-md text-[10px] font-sans uppercase tracking-[0.2em] font-bold bg-success/10 border border-success/40 text-success mb-3">
                            Dataset Health 100%
                        </span>
                        <h3 className="text-2xl font-sans font-bold text-foreground tracking-[-0.025em]">
                            Data Quality: Pristine
                        </h3>
                        <p className="text-muted-foreground text-sm mt-2 max-w-md mx-auto leading-relaxed font-sans">
                            Every column passed automated verification across completeness, type consistency, and validity. No data fixes are required.
                        </p>
                    </div>

                    <div className="mt-8 grid grid-cols-1 sm:grid-cols-2 gap-3 relative z-10 text-left font-sans">
                        {[
                            { title: 'Completeness', desc: 'Zero missing, masked, or null values detected.' },
                            { title: 'Consistency', desc: 'Uniform data types and aligned formatting.' },
                            { title: 'Uniqueness', desc: 'No duplicate records or redundant keys.' },
                            { title: 'Validity', desc: 'No extreme distribution outliers or anomalies.' }
                        ].map((dim) => (
                            <div key={dim.title} className="bg-muted border border-border rounded-md p-3.5 flex items-start gap-3">
                                <div className="w-6 h-6 rounded-md bg-success/15 border border-success/40 flex items-center justify-center shrink-0 mt-0.5">
                                    <Check className="w-3.5 h-3.5 text-success" />
                                </div>
                                <div>
                                    <h4 className="text-xs font-semibold text-foreground tracking-tight">{dim.title}</h4>
                                    <p className="text-[11px] text-muted-foreground mt-0.5 leading-snug">{dim.desc}</p>
                                </div>
                            </div>
                        ))}
                    </div>

                    <div className="mt-8 flex justify-center relative z-10 font-sans">
                        <button
                            type="button"
                            onClick={onProceed}
                            className="group relative inline-flex items-center gap-2.5 px-8 py-3.5 rounded-md text-sm font-bold bg-primary hover:bg-primary/90 text-primary-foreground border border-primary transition-all duration-200 active:scale-[0.98] cursor-pointer"
                        >
                            <span>Proceed to Analysis</span>
                            <ArrowRight className="w-4 h-4 text-foreground stroke-[2.5] group-hover:translate-x-1 transition-transform" />
                        </button>
                    </div>
                </div>
            </div>
        );
    }

    return (
        <div className="relative rounded-lg p-1.5 sm:p-2 border border-border overflow-hidden duration-300 font-sans bg-secondary">
            <div className="relative rounded-md bg-card border border-border overflow-hidden">
                {/* ─── 1. COMPONENT HEADER ────────────────────────────────────────── */}
                <div className="border-b border-border px-5 sm:px-7 py-5 bg-muted">
                    <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-4">
                        {/* Title & Metadata */}
                        <div className="flex items-start gap-4">
                            <div className="w-12 h-12 rounded-lg border border-warning/40 flex items-center justify-center shrink-0 bg-warning/20">
                                <AlertTriangle className="w-6 h-6 text-warning stroke-[2.2]" />
                            </div>
                            <div>
                                <div className="flex flex-wrap items-center gap-2.5">
                                    <h3 className="text-xl sm:text-2xl font-sans font-bold text-foreground tracking-[-0.025em]">
                                        Issue Ledger
                                    </h3>
                                    <span className="px-2 py-0.5 rounded-md text-[10px] font-sans uppercase tracking-[0.15em] font-semibold bg-secondary border border-border text-foreground">
                                        Data Hygiene Gate
                                    </span>
                                    {locked && (
                                        <span className="px-2 py-0.5 rounded-md text-[10px] font-semibold bg-success/15 border border-success/40 text-success flex items-center gap-1 font-sans">
                                            <Lock className="w-3 h-3 text-success" /> Locked
                                        </span>
                                    )}
                                </div>
                                <p className="text-muted-foreground text-xs sm:text-sm mt-1 font-sans">
                                    Review data fixes, approve automated cleaning operations, and lock dataset before compiling analysis.
                                </p>
                            </div>
                        </div>

                        {/* Top Batch Actions */}
                        {!locked && (
                            <div className="flex flex-wrap items-center gap-2.5 self-start lg:self-center shrink-0">
                                {/* Approve All / Save All Button */}
                                <SaveAllButton
                                    onClick={handleApproveAll}
                                    disabled={loading !== null || !hasPending}
                                    loading={loading === 'approve_all'}
                                    count={summary.pending}
                                    label="Approve All"
                                    title="Approve all remaining pending issues"
                                />

                                {/* Reject All / Delete All Button */}
                                <AnimatedDeleteButton
                                    onClick={handleRejectAll}
                                    disabled={loading !== null || !hasPending}
                                    loading={loading === 'reject_all'}
                                    label="Reject All"
                                    confirmLabel="Reject All?"
                                    confirmRequired={summary.pending > 1}
                                    variant="danger"
                                    className="rounded-md"
                                    title="Reject all remaining pending issues"
                                />
                            </div>
                        )}
                    </div>
                </div>

                {/* ─── 2. TOOLBAR: TABS, SEARCH, AND PROGRESS ─────────────────────────── */}
                <div className="bg-secondary border-b border-border px-5 sm:px-7 py-3">
                    <div className="flex flex-wrap items-center justify-between gap-3">
                        <FilterTabs
                            value={filterStatus}
                            onValueChange={(nextStatus) => {
                                hasSwitchedFilterRef.current = true;
                                setFilterStatus(nextStatus);
                                setCurrentPage(1);
                            }}
                            variant="segment"
                            className="w-full lg:w-auto min-w-0 shrink-0"
                        >
                            <FilterTabsList
                                aria-label="Filter issues by triage status"
                                className="gap-0.5 rounded-md border border-border bg-card p-1"
                            >
                                {([
                                    { key: 'all', label: 'All', ariaLabel: 'All issues', count: summary.total },
                                    { key: 'pending', label: 'Pending', ariaLabel: 'Pending issues', count: summary.pending },
                                    { key: 'approved', label: 'Approved', ariaLabel: 'Approved issues', count: summary.approved },
                                    { key: 'modified', label: 'Modified', ariaLabel: 'Modified issues', count: summary.modified },
                                    { key: 'rejected', label: 'Rejected', ariaLabel: 'Rejected issues', count: summary.rejected },
                                ] as const).map(tab => {
                                    return (
                                        <FilterTabsTrigger
                                            key={tab.key}
                                            value={tab.key}
                                            aria-label={`${tab.ariaLabel} (${tab.count})`}
                                            className="min-h-8 gap-1.5 rounded-[4px] px-2.5 py-1 text-xs font-medium cursor-pointer"
                                        >
                                            <span>{tab.label}</span>
                                            <span className="font-mono text-[11px] font-medium tabular-nums opacity-75">
                                                {tab.count}
                                            </span>
                                        </FilterTabsTrigger>
                                    );
                                })}
                            </FilterTabsList>
                        </FilterTabs>

                        {/* Search & Review Progress Bar */}
                        <div className="flex min-w-[16rem] flex-1 flex-wrap items-center justify-end gap-3 sm:flex-nowrap sm:gap-4">
                            {/* Quick Search */}
                            <div className="relative w-full min-w-0 flex-1">
                                <Search className="w-3.5 h-3.5 absolute left-3 top-1/2 -translate-y-1/2 text-muted-foreground pointer-events-none" />
                                <input
                                    type="text"
                                    value={searchQuery}
                                    onChange={(e) => setSearchQuery(e.target.value)}
                                    placeholder="Filter by column or type..."
                                    aria-label="Filter issues by column or quality rule type"
                                    className="w-full h-9 pl-8 pr-8 text-xs rounded-md bg-card border border-border text-foreground placeholder:text-muted-foreground focus:outline-none focus:border-brand/60 focus:ring-1 focus:ring-brand/30 dark:focus:ring-ring transition-all font-sans"
                                />
                                {searchQuery && (
                                    <button
                                        type="button"
                                        onClick={() => setSearchQuery('')}
                                        aria-label="Clear filter search"
                                        className="absolute right-2.5 top-1/2 -translate-y-1/2 text-muted-foreground hover:text-muted-foreground cursor-pointer"
                                    >
                                        <X className="w-3.5 h-3.5" />
                                    </button>
                                )}
                            </div>

                            {/* Progress Metric */}
                            <div className="hidden sm:flex items-center gap-2.5 text-xs shrink-0">
                                <span className="text-muted-foreground font-sans font-medium text-xs whitespace-nowrap">
                                    Reviewed <strong className="text-foreground font-semibold tabular-nums">{reviewedCount}</strong>/<span className="tabular-nums">{summary.total}</span>
                                </span>
                                <div className="w-24 h-1.5 rounded-sm bg-secondary border border-border overflow-hidden">
                                    <m.div
                                        className={cn(
                                            "h-full rounded-sm transition-all duration-300",
                                            progressPct === 100
                                                ? "bg-success/10"
                                                : "bg-primary dark:bg-success/10"
                                        )}
                                        style={{ width: `${progressPct}%` }}
                                    />
                                </div>
                            </div>
                        </div>
                    </div>
                </div>

                {/* ─── 3. ERROR BANNER ────────────────────────────────────────────── */}
                {error && (
                    <div className="bg-destructive/15 border-b border-destructive/40 px-6 py-3 text-xs font-semibold text-destructive flex items-center gap-2">
                        <AlertCircle className="w-4 h-4 text-destructive shrink-0" />
                        <span>{error}</span>
                    </div>
                )}

                {/* ─── 4. ISSUES LIST (RESPONSIVE NON-SCROLLING GRID) ─────────────── */}
                <div className="max-h-[500px] overflow-x-hidden overflow-y-auto custom-scrollbar divide-y divide-border">
                    {/* Header Columns for Desktop */}
                    <div
                        className={cn(
                            "hidden lg:grid items-center gap-4 px-6 py-3 bg-muted border-b border-border text-[11px] font-sans font-bold text-muted-foreground uppercase tracking-wider sticky top-0 z-10",
                            ISSUE_LEDGER_TRACKS
                        )}
                    >
                        <div className="min-w-0">Issue & Affected Column</div>
                        <div className="min-w-0">Severity & Impact</div>
                        <div className="min-w-0">Suggested Remediation</div>
                        <div className="min-w-0 text-right whitespace-nowrap">Action / Status</div>
                    </div>

                    <div
                        key={filterStatus}
                        className={cn(
                            "divide-y divide-border",
                            hasSwitchedFilterRef.current && "ledger-tab-panel-enter"
                        )}
                    >
                    {filteredIssues.length === 0 ? (
                        <div className="py-12 text-center text-muted-foreground text-xs font-sans">
                            No issues matching current filter.
                        </div>
                    ) : (
                        paginatedIssues.map((issue) => {
                            const sev = severityConfig[issue.severity];
                            const isApproved = issue.status === 'approved';
                            const isModified = issue.status === 'modified';
                            const isRejected = issue.status === 'rejected';
                            const isPending = issue.status === 'pending';
                            const isBusy = loading === issue.id;
                            const isExpanded = expandedCodeId === issue.id;

                            return (
                                <div
                                    key={issue.id}
                                    className={cn(
                                        "px-5 sm:px-6 py-4 hover:bg-accent transition-colors duration-150 group",
                                        isRejected && "opacity-55 bg-muted"
                                    )}
                                >
                                    {/* Desktop Grid Layout */}
                                    <div
                                        className={cn(
                                            "grid grid-cols-1 items-start lg:items-center gap-3.5 lg:gap-4",
                                            ISSUE_LEDGER_TRACKS
                                        )}
                                    >
                                        {/* Column 1: Issue & Column */}
                                        <div className="min-w-0 flex items-start gap-3">
                                            {/* Severity Icon in Squircle */}
                                            <div className={cn(
                                                "w-8 h-8 rounded-xl border flex items-center justify-center shrink-0 mt-0.5 transition-transform group-hover:scale-105",
                                                sev.iconBg
                                            )}>
                                                {issue.severity === 'critical' && <AlertCircle className="w-4 h-4" />}
                                                {issue.severity === 'high' && <AlertTriangle className="w-4 h-4" />}
                                                {issue.severity === 'medium' && <Info className="w-4 h-4" />}
                                                {issue.severity === 'low' && <Check className="w-4 h-4" />}
                                            </div>

                                            <div className="min-w-0 flex-1">
                                                <div className="flex flex-wrap items-center gap-2">
                                                    <span className="font-sans font-semibold text-sm text-foreground tracking-tight">
                                                        {formatIssueType(issue.issue_type)}
                                                    </span>
                                                    {/* Target Column Pill */}
                                                    <code className="text-[11px] font-mono bg-muted text-success border border-border px-2 py-0.5 rounded-md font-semibold">
                                                        {issue.column || 'all_rows'}
                                                    </code>
                                                </div>

                                                <p className="text-xs text-muted-foreground mt-1 leading-relaxed font-sans line-clamp-2">
                                                    {issue.description}
                                                </p>

                                                {/* Code Snippet Expander Toggle */}
                                                {issue.fix_code && (
                                                    <button
                                                        type="button"
                                                        onClick={() => setExpandedCodeId(isExpanded ? null : issue.id)}
                                                        className="mt-1.5 inline-flex items-center gap-1 text-[11px] font-sans font-medium text-muted-foreground hover:text-success transition-colors cursor-pointer"
                                                    >
                                                        <Code2 className="w-3 h-3" />
                                                        <span>{isExpanded ? 'Hide Code' : 'View Polars Code'}</span>
                                                        {isExpanded ? <ChevronUp className="w-3 h-3" /> : <ChevronDown className="w-3 h-3" />}
                                                    </button>
                                                )}
                                            </div>
                                        </div>

                                        {/* Column 2: Severity & Impact */}
                                        <div className="min-w-0 flex flex-row lg:flex-col items-center lg:items-start justify-between lg:justify-center gap-2">
                                            {/* Severity Badge */}
                                            <span className={cn(
                                                "inline-flex items-center gap-1.5 px-2 py-1 rounded-md text-[10px] font-sans font-bold uppercase tracking-[0.15em] border",
                                                sev.badge
                                            )}>
                                                <span className={cn("w-1.5 h-1.5 rounded-[2px]", sev.dot)} />
                                                {issue.severity}
                                            </span>

                                            {/* Impact rows */}
                                            <div className="text-xs text-muted-foreground font-sans">
                                                <strong className="text-foreground font-semibold tabular-nums">{issue.affected_rows.toLocaleString()}</strong> rows
                                                <span className="text-muted-foreground font-mono text-[11px] ml-1">({issue.affected_pct}%)</span>
                                            </div>
                                        </div>

                                        {/* Column 3: Suggested Fix */}
                                        <div className="min-w-0 text-xs text-foreground font-sans leading-relaxed break-words lg:pr-2">
                                            <span className="text-muted-foreground block text-[11px] uppercase font-mono font-semibold tracking-wider lg:hidden mb-1">
                                                Suggested Fix:
                                            </span>
                                            {issue.suggested_fix}
                                        </div>

                                        {/* Column 4: Actions & Status (right aligned) */}
                                        <div className="min-w-0 flex flex-wrap items-center justify-start lg:justify-end gap-2 lg:justify-self-end">
                                            {/* ─── PENDING STATE BUTTONS ─── */}
                                            {!locked && isPending && (
                                                <div className="flex flex-wrap items-center justify-start lg:justify-end gap-2">
                                                    {/* Tactile Approve Button */}
                                                    <TactileRowAction
                                                        actionType="approve"
                                                        onClick={() => handleApprove(issue.id)}
                                                        isBusy={isBusy}
                                                        title="Approve this remediation fix"
                                                    />

                                                    {/* Tactile Reject Button */}
                                                    <TactileRowAction
                                                        actionType="reject"
                                                        onClick={() => handleReject(issue.id)}
                                                        isBusy={isBusy}
                                                        title="Reject this remediation fix"
                                                    />
                                                </div>
                                            )}

                                            {/* ─── APPROVED STATE BADGE ─── */}
                                            {isApproved && (
                                                <div className="flex items-center gap-2">
                                                    <span className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md bg-success/15 border border-success/40 text-success text-xs font-semibold">
                                                        <Check className="w-3.5 h-3.5 stroke-[2.5]" />
                                                        <span>Approved</span>
                                                    </span>
                                                    {!locked && (
                                                        <button
                                                            type="button"
                                                            onClick={() => handleReject(issue.id)}
                                                            disabled={loading !== null}
                                                            className="text-[11px] text-muted-foreground hover:text-foreground underline transition-colors cursor-pointer"
                                                            title="Change decision to Reject"
                                                        >
                                                            Change
                                                        </button>
                                                    )}
                                                </div>
                                            )}

                                            {/* ─── MODIFIED STATE BADGE ─── */}
                                            {isModified && (
                                                <div className="flex items-center gap-2">
                                                    <span className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md bg-brand/15 border border-brand/40 text-brand text-xs font-semibold">
                                                        <Code2 className="w-3.5 h-3.5 stroke-[2.2]" />
                                                        <span>Modified</span>
                                                    </span>
                                                    {!locked && (
                                                        <button
                                                            type="button"
                                                            onClick={() => handleReject(issue.id)}
                                                            disabled={loading !== null}
                                                            className="text-[11px] text-muted-foreground hover:text-foreground underline transition-colors cursor-pointer"
                                                            title="Change decision to Reject"
                                                        >
                                                            Reject
                                                        </button>
                                                    )}
                                                </div>
                                            )}

                                            {/* ─── REJECTED STATE BADGE ─── */}
                                            {isRejected && (
                                                <div className="flex items-center gap-2">
                                                    <span className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md bg-secondary border border-border text-muted-foreground text-xs font-medium">
                                                        <X className="w-3.5 h-3.5 stroke-[2.5]" />
                                                        <span>Rejected</span>
                                                    </span>
                                                    {!locked && (
                                                        <button
                                                            type="button"
                                                            onClick={() => handleApprove(issue.id)}
                                                            disabled={loading !== null}
                                                            className="text-[11px] text-muted-foreground hover:text-success underline transition-colors cursor-pointer"
                                                            title="Change decision to Approve"
                                                        >
                                                            Approve
                                                        </button>
                                                    )}
                                                </div>
                                            )}

                                            {/* Locked Non-Pending Status */}
                                            {locked && isPending && (
                                                <span className="text-xs text-muted-foreground font-mono">Pending (Locked)</span>
                                            )}
                                        </div>
                                    </div>

                                    {/* Expandable Polars Fix Code Drawer */}
                                    <AnimatePresence>
                                        {isExpanded && issue.fix_code && (
                                            <m.div
                                                initial={{ opacity: 0, scaleY: 0.95 }}
                                                animate={{ opacity: 1, scaleY: 1 }}
                                                exit={{ opacity: 0, scaleY: 0.95 }}
                                                style={{ transformOrigin: "top" }}
                                                transition={{ duration: 0.2 }}
                                                className="overflow-hidden mt-3"
                                            >
                                                <div className="p-3 rounded-xl bg-muted border border-border space-y-2.5">
                                                    <div className="flex items-center justify-between gap-3">
                                                        <div className="flex items-center gap-2.5 overflow-x-auto custom-scrollbar flex-1 font-mono text-xs text-success">
                                                            <span className="text-muted-foreground select-none"># Polars Transformation</span>
                                                            <code className="text-foreground">{issue.fix_code}</code>
                                                        </div>
                                                        <div className="flex items-center gap-1.5 shrink-0">
                                                            {!locked && (
                                                                <button
                                                                    type="button"
                                                                    onClick={() => {
                                                                        if (editingIssueId === issue.id) {
                                                                            setEditingIssueId(null);
                                                                        } else {
                                                                            setEditingIssueId(issue.id);
                                                                            setEditedFixCode(issue.fix_code);
                                                                            setEditedNote(issue.user_note || '');
                                                                        }
                                                                    }}
                                                                    className="px-2.5 py-1 rounded-lg text-[11px] font-sans font-medium bg-brand/10 hover:bg-brand/20 text-brand border border-brand/40 transition-colors cursor-pointer"
                                                                >
                                                                    {editingIssueId === issue.id ? 'Cancel Edit' : 'Edit Fix'}
                                                                </button>
                                                            )}
                                                            <button
                                                                type="button"
                                                                onClick={() => handleCopyCode(issue.id, issue.fix_code)}
                                                                className="px-2.5 py-1 rounded-lg text-[11px] font-sans font-medium bg-secondary hover:bg-accent text-foreground border border-border flex items-center gap-1.5 transition-colors shrink-0 cursor-pointer"
                                                            >
                                                                {copiedId === issue.id ? (
                                                                    <>
                                                                        <CheckIcon className="w-3 h-3 text-success" />
                                                                        <span className="text-success">Copied</span>
                                                                    </>
                                                                ) : (
                                                                    <>
                                                                        <Copy className="w-3 h-3" />
                                                                        <span>Copy</span>
                                                                    </>
                                                                )}
                                                            </button>
                                                        </div>
                                                    </div>

                                                    {editingIssueId === issue.id && !locked && (
                                                        <div className="pt-2 border-t border-border space-y-2">
                                                            <textarea
                                                                value={editedFixCode}
                                                                onChange={(e) => setEditedFixCode(e.target.value)}
                                                                rows={2}
                                                                aria-label="Custom Polars remediation code"
                                                                className="w-full p-2 rounded-lg text-xs font-mono bg-card border border-border text-foreground focus:outline-none focus:border-brand/40"
                                                            />
                                                            <div className="flex flex-col sm:flex-row gap-2">
                                                                <input
                                                                    type="text"
                                                                    value={editedNote}
                                                                    onChange={(e) => setEditedNote(e.target.value)}
                                                                    placeholder="Optional review note..."
                                                                    aria-label="Modification note"
                                                                    className="flex-1 px-2.5 py-1 rounded-lg text-xs bg-card border border-border text-foreground focus:outline-none focus:border-brand/40"
                                                                />
                                                                <button
                                                                    type="button"
                                                                    disabled={isBusy || !editedFixCode.trim()}
                                                                    onClick={() => void handleSaveModify(issue.id)}
                                                                    className="px-3 py-1 rounded-lg text-xs font-semibold bg-brand hover:bg-brand text-foreground disabled:opacity-50 cursor-pointer shrink-0"
                                                                >
                                                                    {isBusy ? 'Saving...' : 'Save Modification'}
                                                                </button>
                                                            </div>
                                                        </div>
                                                    )}
                                                </div>
                                            </m.div>
                                        )}
                                    </AnimatePresence>
                                </div>
                            );
                        })
                    )}
                    </div>
                </div>

                {/* ─── 4.5 PAGINATION CONTROLS ────────────────────────────────────── */}
                {filteredIssues.length > 0 && (
                    <div className="bg-muted border-t border-border px-5 sm:px-7 py-2.5 flex flex-wrap items-center justify-between gap-3 text-xs font-sans text-muted-foreground">
                        <div className="flex items-center gap-2">
                            <span>
                                Showing <strong className="text-foreground font-semibold tabular-nums">
                                    {Math.min(filteredIssues.length, (currentPage - 1) * pageSize + 1)}–{Math.min(filteredIssues.length, currentPage * pageSize)}
                                </strong> of <strong className="text-foreground font-semibold tabular-nums">{filteredIssues.length}</strong> issues
                            </span>
                            <div className="hidden sm:flex items-center gap-1.5 ml-3">
                                <span className="text-[11px] text-muted-foreground">Per page:</span>
                                {[15, 30, 50, 100].map(size => (
                                    <button
                                        key={size}
                                        type="button"
                                        onClick={() => { setPageSize(size); setCurrentPage(1); }}
                                        className={cn(
                                            "px-2 py-0.5 rounded text-[11px] font-semibold transition-colors cursor-pointer",
                                            pageSize === size
                                                ? "bg-secondary text-foreground"
                                                : "text-muted-foreground hover:text-foreground"
                                        )}
                                    >
                                        {size}
                                    </button>
                                ))}
                            </div>
                        </div>

                        {totalPages > 1 && (
                            <div className="flex items-center gap-1.5 ml-auto">
                                <button
                                    type="button"
                                    onClick={() => setCurrentPage(p => Math.max(1, p - 1))}
                                    disabled={currentPage === 1}
                                    className="p-1 rounded-lg border border-border hover:bg-accent disabled:opacity-40 disabled:cursor-not-allowed transition-colors cursor-pointer"
                                    aria-label="Previous page"
                                >
                                    <ChevronLeft className="w-4 h-4" />
                                </button>
                                <span className="px-2 text-xs font-medium tabular-nums text-foreground">
                                    Page {currentPage} of {totalPages}
                                </span>
                                <button
                                    type="button"
                                    onClick={() => setCurrentPage(p => Math.min(totalPages, p + 1))}
                                    disabled={currentPage === totalPages}
                                    className="p-1 rounded-lg border border-border hover:bg-accent disabled:opacity-40 disabled:cursor-not-allowed transition-colors cursor-pointer"
                                    aria-label="Next page"
                                >
                                    <ChevronRight className="w-4 h-4" />
                                </button>
                            </div>
                        )}
                    </div>
                )}

                {/* ─── 5. FOOTER & PRIMARY PROCEED ACTION ───────────────────────────── */}
                <div className="bg-muted border-t border-border px-5 sm:px-7 py-4">
                    <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
                        {/* Status Alert Indicator */}
                        <div className="flex items-center gap-3">
                            {hasPending ? (
                                <div className="inline-flex items-center gap-2.5 px-3.5 py-2 rounded-md bg-warning/10 border border-warning/40 text-warning text-xs sm:text-sm font-medium">
                                    <div className="w-2 h-2 rounded-[2px] bg-warning animate-pulse" />
                                    <span>
                                        <strong className="text-foreground font-semibold">{summary.pending}</strong> issue(s) pending review before locking dataset.
                                    </span>
                                </div>
                            ) : (
                                <div className="inline-flex items-center gap-2.5 px-3.5 py-2 rounded-md bg-secondary border border-border text-foreground dark:bg-success/10 dark:border-success/40 dark:text-success text-xs sm:text-sm font-medium">
                                    <ShieldCheck className="w-4 h-4 text-success" />
                                    <span>All issues reviewed! Dataset is ready to be locked and analyzed.</span>
                                </div>
                            )}
                        </div>

                        {/* Primary Lock & Proceed CTA */}
                        <div>
                            {hasPending || locked ? (
                                <div
                                    className="inline-flex items-center gap-2.5 px-6 py-2.5 rounded-md text-xs sm:text-sm font-semibold bg-secondary text-muted-foreground border border-border cursor-not-allowed select-none"
                                    title="All pending issues must be approved or rejected before proceeding"
                                >
                                    <div className="w-5 h-5 rounded-md bg-secondary flex items-center justify-center text-muted-foreground">
                                        <Lock className="w-3.5 h-3.5" />
                                    </div>
                                    <span>Lock & Proceed</span>
                                    <span className="font-mono text-[11px] text-muted-foreground">
                                        ({summary.pending} pending)
                                    </span>
                                </div>
                            ) : (
                                <ShimmerActionButton
                                    onClick={handleLockAndProceed}
                                    disabled={loading !== null}
                                    loading={loading === 'lock'}
                                    trailingIcon={
                                        <span className="cta-arrow-badge flex h-5 w-5 items-center justify-center rounded-[4px] bg-card text-brand transition-transform duration-200 group-hover:translate-x-0.5 shrink-0">
                                            <ArrowRight className="!h-3 !w-3 stroke-[3] text-brand" />
                                        </span>
                                    }
                                >
                                    <span>Lock & Proceed to Analysis</span>
                                </ShimmerActionButton>
                            )}
                        </div>
                    </div>
                </div>
            </div>
        </div>
    );
};

export default IssueLedger;
