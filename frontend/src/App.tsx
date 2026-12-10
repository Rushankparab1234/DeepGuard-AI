import { useEffect, useMemo, useState, type ChangeEvent, type DragEvent, type FormEvent } from "react";

type TokenResponse = { access_token: string; token_type: string };
type User = { id: number; email: string; created_at: string };
type Analysis = {
  id: number;
  user_id: number;
  title: string;
  file_name: string;
  file_hash: string;
  status: string;
  result_json?: Record<string, unknown>;
  created_at: string;
  updated_at: string;
};
type AnalysisList = { items: Analysis[]; total: number; page: number; page_size: number };
type Page = "dashboard" | "history" | "account" | "report";
type AuthView = "login" | "register";
type IconName =
  | "grid" | "history" | "account" | "logout" | "menu" | "close" | "upload"
  | "video" | "check" | "clock" | "alert" | "search" | "trash" | "eye"
  | "eye-off" | "arrow" | "refresh" | "chevron-left" | "chevron-right";

const API_URL = (import.meta.env.VITE_API_URL || "").replace(/\/$/, "");

function Icon({ name, size = 18 }: { name: IconName; size?: number }) {
  const paths: Record<IconName, JSX.Element> = {
    grid: <><rect x="3" y="3" width="7" height="7" rx="1"/><rect x="14" y="3" width="7" height="7" rx="1"/><rect x="3" y="14" width="7" height="7" rx="1"/><rect x="14" y="14" width="7" height="7" rx="1"/></>,
    history: <><path d="M3 12a9 9 0 1 0 3-6.7"/><path d="M3 4v5h5"/><path d="M12 7v5l3 2"/></>,
    account: <><circle cx="12" cy="8" r="4"/><path d="M4 21a8 8 0 0 1 16 0"/></>,
    logout: <><path d="M10 4H5a2 2 0 0 0-2 2v12a2 2 0 0 0 2 2h5"/><path d="m17 8 4 4-4 4"/><path d="M21 12H9"/></>,
    menu: <><path d="M4 6h16M4 12h16M4 18h16"/></>,
    close: <><path d="m6 6 12 12M18 6 6 18"/></>,
    upload: <><path d="M12 16V4"/><path d="m7 9 5-5 5 5"/><path d="M4 15v4a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-4"/></>,
    video: <><rect x="3" y="6" width="13" height="12" rx="2"/><path d="m16 10 5-3v10l-5-3z"/></>,
    check: <><circle cx="12" cy="12" r="9"/><path d="m8 12 3 3 5-6"/></>,
    clock: <><circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/></>,
    alert: <><path d="M10.3 3.7 2.6 17a2 2 0 0 0 1.7 3h15.4a2 2 0 0 0 1.7-3L13.7 3.7a2 2 0 0 0-3.4 0z"/><path d="M12 9v4M12 17h.01"/></>,
    search: <><circle cx="11" cy="11" r="7"/><path d="m20 20-4-4"/></>,
    trash: <><path d="M3 6h18M8 6V3h8v3M6 6l1 15h10l1-15M10 10v7M14 10v7"/></>,
    eye: <><path d="M2 12s4-6 10-6 10 6 10 6-4 6-10 6S2 12 2 12z"/><circle cx="12" cy="12" r="2.5"/></>,
    "eye-off": <><path d="M3 3l18 18M10.6 6.2A9.8 9.8 0 0 1 12 6c6 0 10 6 10 6a17 17 0 0 1-2.2 2.8M6.1 6.1C3.4 8 2 12 2 12s4 6 10 6c1.2 0 2.3-.2 3.3-.6"/></>,
    arrow: <><path d="M5 12h14M14 7l5 5-5 5"/></>,
    refresh: <><path d="M20 6v5h-5"/><path d="M18.2 17A8 8 0 1 1 20 11"/></>,
    "chevron-left": <path d="m15 18-6-6 6-6"/>,
    "chevron-right": <path d="m9 18 6-6-6-6"/>,
  };
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      {paths[name]}
    </svg>
  );
}

function BrandMark() {
  return (
    <div className="brand-mark" aria-hidden="true">
      <svg viewBox="0 0 34 34" width="34" height="34">
        <path d="M17 3 29 8v7c0 7.5-4.8 13.2-12 16-7.2-2.8-12-8.5-12-16V8l12-5Z" fill="none" stroke="currentColor" strokeWidth="2"/>
        <path d="m11 17 4 4 8-9" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round"/>
      </svg>
    </div>
  );
}

function AuthLoading() {
  return (
    <div className="auth-page">
      <div className="auth-card auth-loading"><BrandMark /><div className="skeleton wide" /><div className="skeleton" /></div>
    </div>
  );
}

function AuthPage(props: {
  authView: AuthView; setAuthView: (value: AuthView) => void;
  email: string; setEmail: (value: string) => void;
  password: string; setPassword: (value: string) => void;
  showPassword: boolean; setShowPassword: (value: boolean) => void;
  statusMessage: string; authLoading: boolean;
  onLogin: (event?: FormEvent) => void; onRegister: (event: FormEvent) => void;
}) {
  return (
    <div className="auth-page">
      <div className="auth-visual" aria-hidden="true">
        <BrandMark />
        <p className="eyebrow">AI forensic workspace</p>
        <h2>Investigate media.<br/><span>Make evidence clearer.</span></h2>
        <div className="auth-visual-grid">
          <div><strong>Media analysis</strong><span>Container and frame validation</span></div>
          <div><strong>Protected access</strong><span>User-scoped investigations</span></div>
        </div>
      </div>
      <section className="auth-card" aria-labelledby="auth-title">
        <div className="auth-mobile-brand"><BrandMark /><strong>DeepGuard AI</strong></div>
        <p className="eyebrow">{props.authView === "login" ? "Welcome back" : "Create investigator account"}</p>
        <h1 id="auth-title">{props.authView === "login" ? "Sign in to DeepGuard" : "Start investigating"}</h1>
        <div className="auth-tabs" role="tablist" aria-label="Authentication">
          <button role="tab" aria-selected={props.authView === "login"} className={props.authView === "login" ? "active" : ""} onClick={() => props.setAuthView("login")}>Sign in</button>
          <button role="tab" aria-selected={props.authView === "register"} className={props.authView === "register" ? "active" : ""} onClick={() => props.setAuthView("register")}>Create account</button>
        </div>
        <form className="auth-form" onSubmit={(event) => props.authView === "login" ? props.onLogin(event) : props.onRegister(event)}>
          <label>Email address
            <input type="email" value={props.email} onChange={(event) => props.setEmail(event.target.value)} autoComplete="email" required placeholder="name@company.com" />
          </label>
          <label>Password
            <div className="password-field">
              <input type={props.showPassword ? "text" : "password"} value={props.password} onChange={(event) => props.setPassword(event.target.value)} autoComplete={props.authView === "login" ? "current-password" : "new-password"} minLength={6} required placeholder="At least 6 characters" />
              <button type="button" onClick={() => props.setShowPassword(!props.showPassword)} aria-label={props.showPassword ? "Hide password" : "Show password"}>
                <Icon name={props.showPassword ? "eye-off" : "eye"} />
              </button>
            </div>
          </label>
          <button className="primary-button" type="submit" disabled={props.authLoading}>
            {props.authLoading ? <><span className="spinner" /> Please wait...</> : props.authView === "login" ? "Sign in" : "Create account"}
          </button>
        </form>
        {props.statusMessage && <p className={`auth-message ${props.statusMessage.toLowerCase().includes("invalid") || props.statusMessage.toLowerCase().includes("failed") ? "error" : ""}`}>{props.statusMessage}</p>}
      </section>
    </div>
  );
}

function NavButton({ active, icon, label, collapsed, onClick }: { active: boolean; icon: IconName; label: string; collapsed: boolean; onClick: () => void }) {
  return <button className={active ? "active" : ""} onClick={onClick} title={collapsed ? label : undefined} aria-current={active ? "page" : undefined}><Icon name={icon} /><span>{label}</span></button>;
}

function StatCard({ label, value, icon, tone }: { label: string; value: number; icon: IconName; tone: string }) {
  return (
    <article className={`metric-card tone-${tone}`}>
      <div className="metric-heading"><span>{label}</span><div className="metric-icon"><Icon name={icon} /></div></div>
      <strong>{value}</strong>
    </article>
  );
}

function UploadPanel(props: {
  title: string; setTitle: (value: string) => void; selectedFile: File | null;
  setSelectedFile: (file: File | undefined) => void; removeFile: () => void;
  uploadLoading: boolean; uploadProgress: number; uploadMessage: string;
  dragActive: boolean; setDragActive: (value: boolean) => void;
  onDrop: (event: DragEvent<HTMLDivElement>) => void; onSubmit: (event: FormEvent) => void;
}) {
  const fileInputId = "video-upload";
  return (
    <article className="panel upload-panel">
      <div className="section-heading">
        <div><p className="eyebrow">New investigation</p><h2>Analyze a video</h2></div>
        <span className="secure-label">Secure upload</span>
      </div>
      <form className="upload-form" onSubmit={props.onSubmit}>
        <label>Analysis title
          <input value={props.title} onChange={(event) => props.setTitle(event.target.value)} maxLength={255} />
        </label>
        <div
          className={`file-drop ${props.dragActive ? "drag-active" : ""} ${props.selectedFile ? "has-file" : ""}`}
          onDragEnter={(event) => { event.preventDefault(); props.setDragActive(true); }}
          onDragOver={(event) => event.preventDefault()}
          onDragLeave={() => props.setDragActive(false)}
          onDrop={props.onDrop}
        >
          <input id={fileInputId} type="file" accept=".mp4,.mov,.avi,.mkv,.webm" onChange={(event: ChangeEvent<HTMLInputElement>) => props.setSelectedFile(event.target.files?.[0])} />
          {props.selectedFile ? (
            <div className="selected-file">
              <div className="file-icon"><Icon name="video" size={22} /></div>
              <div><strong>{props.selectedFile.name}</strong><span>{formatFileSize(props.selectedFile.size)}</span></div>
              <button type="button" onClick={props.removeFile} aria-label="Remove selected file"><Icon name="close" /></button>
            </div>
          ) : (
            <label htmlFor={fileInputId} className="drop-content">
              <span className="upload-icon"><Icon name="upload" size={24} /></span>
              <strong>Drop a video here</strong>
              <span>or <b>browse files</b></span>
              <small>MP4, MOV, AVI, MKV or WebM · Maximum 250 MB</small>
            </label>
          )}
        </div>
        {props.uploadLoading && (
          <div className="upload-progress" role="progressbar" aria-valuemin={0} aria-valuemax={100} aria-valuenow={props.uploadProgress}>
            <div><span>Uploading</span><strong>{props.uploadProgress}%</strong></div>
            <span className="progress-track"><span style={{ width: `${props.uploadProgress}%` }} /></span>
          </div>
        )}
        <button className="primary-button start-button" type="submit" disabled={props.uploadLoading}>
          {props.uploadLoading ? <><span className="spinner" /> Starting analysis...</> : <><Icon name="arrow" /> Start Analysis</>}
        </button>
        {props.uploadMessage && <p className={`notice ${props.uploadMessage.toLowerCase().includes("unable") || props.uploadMessage.toLowerCase().includes("exceeds") || props.uploadMessage.toLowerCase().includes("choose") ? "error" : ""}`}>{props.uploadMessage}</p>}
      </form>
    </article>
  );
}

function formatFileSize(size: number) {
  if (size < 1024 * 1024) return `${(size / 1024).toFixed(1)} KB`;
  return `${(size / 1024 / 1024).toFixed(1)} MB`;
}

function StatusBadge({ status }: { status: string }) {
  return <span className={`status-pill ${statusClass(status)}`}><span className="status-dot" />{titleCase(status)}</span>;
}

function RecentAnalyses({ analyses, loading, error, onView, onDelete, onViewAll }: {
  analyses: Analysis[]; loading: boolean; error: string;
  onView: (id: number) => void; onDelete: (analysis: Analysis) => void; onViewAll: () => void;
}) {
  return (
    <article className="panel recent-panel">
      <div className="section-heading">
        <div><p className="eyebrow">Latest activity</p><h2>Recent Analyses</h2></div>
        <button className="text-button" onClick={onViewAll}>View all <Icon name="arrow" /></button>
      </div>
      {loading ? <div className="activity-skeleton"><div className="skeleton-row" /><div className="skeleton-row" /><div className="skeleton-row" /></div>
        : error ? <EmptyState icon="alert" title="Could not load activity" detail={error} />
        : analyses.length === 0 ? <EmptyState icon="history" title="No investigations yet" detail="Upload a video to begin your first analysis." />
        : <div className="history-list">{analyses.map((analysis) => (
            <article className="history-card" key={analysis.id}>
              <div className="history-main"><div className="history-icon"><Icon name="video" /></div><div><h3>{analysis.title}</h3><p>{analysis.file_name}</p><small>{formatDate(analysis.created_at)}</small></div></div>
              <div className="history-actions"><StatusBadge status={analysis.status} /><button className="icon-action" onClick={() => onView(analysis.id)} aria-label={`Open report ${analysis.id}`} title="Open report"><Icon name="arrow" /></button></div>
            </article>
          ))}</div>}
    </article>
  );
}

function EmptyState({ icon, title, detail }: { icon: IconName; title: string; detail: string }) {
  return <div className="empty-state"><div className="empty-icon"><Icon name={icon} size={22} /></div><strong>{title}</strong><p>{detail}</p></div>;
}

function HistoryPage(props: {
  analyses: Analysis[]; loading: boolean; error: string; search: string;
  setSearch: (value: string) => void; status: string; setStatus: (value: string) => void;
  sort: string; setSort: (value: string) => void; page: number; total: number; pageSize: number;
  onRefresh: () => void; onPageChange: (page: number) => void;
  onView: (id: number) => void; onDelete: (analysis: Analysis) => void;
}) {
  const totalPages = Math.max(1, Math.ceil(props.total / props.pageSize));
  return (
    <section className="panel history-page">
      <div className="history-toolbar">
        <div className="search-field"><Icon name="search" /><input value={props.search} onChange={(event) => props.setSearch(event.target.value)} placeholder="Search title or filename" aria-label="Search analyses" /></div>
        <div className="filter-controls">
          <label>Status<select value={props.status} onChange={(event) => props.setStatus(event.target.value)}><option value="all">All statuses</option><option value="completed">Completed</option><option value="processing">Processing</option><option value="failed">Failed / unavailable</option></select></label>
          <label>Sort<select value={props.sort} onChange={(event) => props.setSort(event.target.value)}><option value="newest">Newest first</option><option value="oldest">Oldest first</option><option value="title">Title A-Z</option></select></label>
          <button className="icon-button" onClick={props.onRefresh} disabled={props.loading} aria-label="Refresh analysis history"><Icon name="refresh" /></button>
        </div>
      </div>
      {props.loading ? <div className="activity-skeleton"><div className="skeleton-row" /><div className="skeleton-row" /><div className="skeleton-row" /></div>
        : props.error ? <EmptyState icon="alert" title="History unavailable" detail={props.error} />
        : props.analyses.length === 0 ? <EmptyState icon="history" title="No matching investigations" detail="Adjust your search or filters, or start a new video analysis." />
        : <div className="analysis-table" role="table" aria-label="Analysis records">
            <div className="table-header" role="row"><span>Investigation</span><span>Submitted</span><span>Status</span><span>Actions</span></div>
            {props.analyses.map((analysis) => (
              <div className="table-row" role="row" key={analysis.id}>
                <div className="table-investigation"><div className="history-icon"><Icon name="video" /></div><div><strong>{analysis.title}</strong><span>{analysis.file_name}</span></div></div>
                <div className="table-date"><strong>{formatDate(analysis.created_at)}</strong><span>#{analysis.id}</span></div>
                <StatusBadge status={analysis.status} />
                <div className="table-actions"><button className="secondary-button" onClick={() => props.onView(analysis.id)}>Open report</button><button className="icon-action danger" disabled={["queued", "pending", "validating", "processing", "aggregating"].includes(analysis.status)} onClick={() => props.onDelete(analysis)} aria-label={`Delete analysis ${analysis.id}`}><Icon name="trash" /></button></div>
              </div>
            ))}
          </div>}
      <div className="pagination">
        <span>{props.total === 0 ? 0 : ((props.page - 1) * props.pageSize) + 1}–{Math.min(props.page * props.pageSize, props.total)} of {props.total}</span>
        <div><button className="icon-button" disabled={props.page <= 1} onClick={() => props.onPageChange(props.page - 1)} aria-label="Previous page"><Icon name="chevron-left" /></button><strong>{props.page} / {totalPages}</strong><button className="icon-button" disabled={props.page >= totalPages} onClick={() => props.onPageChange(props.page + 1)} aria-label="Next page"><Icon name="chevron-right" /></button></div>
      </div>
    </section>
  );
}

function AccountPage({ user, onLogout }: { user: User; onLogout: () => void }) {
  return (
    <section className="panel account-panel">
      <div className="account-avatar">{user.email.slice(0, 1).toUpperCase()}</div>
      <div className="account-main"><p className="eyebrow">Authenticated account</p><h2>{user.email}</h2><dl><div><dt>User ID</dt><dd>{user.id}</dd></div><div><dt>Member since</dt><dd>{formatDate(user.created_at)}</dd></div><div><dt>Session</dt><dd>JWT authenticated</dd></div></dl></div>
      <button className="logout-button account-logout" onClick={onLogout}><Icon name="logout" /> Sign out</button>
    </section>
  );
}

function AnalysisReport({ analysis, report, loading, error, onBack, onDelete }: {
  analysis: Analysis | null; report: Record<string, unknown> | null; loading: boolean;
  error: string; onBack: () => void; onDelete: () => void;
}) {
  if (loading) return <section className="panel report-panel"><div className="report-loading"><div className="skeleton wide" /><div className="report-skeleton-grid"><div className="skeleton" /><div className="skeleton" /><div className="skeleton" /><div className="skeleton" /></div></div></section>;
  if (error) return <section className="panel report-panel"><button className="text-button" onClick={onBack}>← Back to history</button><EmptyState icon="alert" title="Report unavailable" detail={error} /></section>;
  if (!analysis) return <section className="panel report-panel"><button className="text-button" onClick={onBack}>← Back to history</button><EmptyState icon="history" title="No analysis selected" detail="Return to history and choose an investigation." /></section>;

  const validation = getNestedRecord(report?.validation);
  const preprocessing = getNestedRecord(report?.preprocessing);
  const detection = getNestedRecord(report?.detection);
  const warnings = Array.isArray(preprocessing?.errors) ? preprocessing.errors.filter((item): item is string => typeof item === "string") : [];
  const modelVersion = typeof detection?.model_version === "string" ? detection.model_version : typeof report?.model_version === "string" ? report.model_version : null;
  const detectionStatus = typeof report?.detection_status === "string" ? report.detection_status : typeof detection?.status === "string" ? detection.status : "not_run";
  const classification = typeof detection?.classification === "string" ? detection.classification : null;
  const authenticScore = typeof detection?.authentic_score === "number" ? detection.authentic_score : undefined;
  const manipulatedScore = typeof detection?.manipulated_score === "number" ? detection.manipulated_score : typeof getNestedRecord(detection?.aggregates)?.mean === "number" ? getNestedRecord(detection?.aggregates)?.mean as number : undefined;
  const frameCount = typeof detection?.frame_count === "number" ? detection.frame_count : typeof getNestedRecord(report?.preprocessing)?.frame_count === "number" ? getNestedRecord(report?.preprocessing)?.frame_count as number : null;
  const faceCount = typeof detection?.face_count === "number" ? detection.face_count : typeof getNestedRecord(report?.preprocessing)?.face_count === "number" ? getNestedRecord(report?.preprocessing)?.face_count as number : null;
  const faceCrops = typeof detection?.face_crops_analyzed === "number" ? detection.face_crops_analyzed : null;
  const processingDuration = typeof report?.processing_duration_seconds === "number" ? report.processing_duration_seconds : null;
  const failureReason = typeof report?.failure_reason === "string" ? report.failure_reason : "";

  return (
    <section className="panel report-panel">
      <div className="report-toolbar"><button className="text-button" onClick={onBack}>← Back to history</button><button className="delete-button" disabled={["queued", "pending", "validating", "processing", "aggregating"].includes(analysis.status)} onClick={onDelete}><Icon name="trash" /> Delete analysis</button></div>
      <div className="report-header">
        <div><p className="eyebrow">Analysis #{analysis.id}</p><h2>{analysis.title}</h2><p className="filename">{analysis.file_name}</p></div>
        <StatusBadge status={analysis.status} />
      </div>

      {["queued", "pending", "validating", "processing", "aggregating"].includes(analysis.status) && <div className="processing-notice"><span className="spinner blue" /><div><strong>Processing in progress</strong><p>The report refreshes automatically as this investigation advances.</p></div></div>}
      {analysis.status === "no_faces_detected" && <div className="model-unavailable"><Icon name="alert" /><div><strong>No faces detected</strong><p>YuNet produced no valid face crops, so no deepfake classification or confidence score was generated.</p></div></div>}
      {analysis.status === "detection_unavailable" && <div className="model-unavailable"><Icon name="alert" /><div><strong>Face detection unavailable</strong><p>The YuNet detector could not be loaded or used for this analysis.</p></div></div>}
      {analysis.status === "model_unavailable" && <div className="model-unavailable"><Icon name="alert" /><div><strong>Classification unavailable</strong><p>No compatible trained checkpoint was available. No prediction was fabricated.</p></div></div>}
      {analysis.status === "failed" && failureReason && <div className="failure-notice"><Icon name="alert" /><div><strong>Processing failed</strong><p>{failureReason}</p></div></div>}

      {detectionStatus === "completed" && (
        <div className="result-summary">
          <div><p className="eyebrow">AI assessment</p><h3>{classification ? titleCase(classification) : "Classification unavailable"}</h3><span className="uncalibrated-label">Uncalibrated experimental output</span></div>
          <div className="result-scores">
            {typeof authenticScore === "number" && <div><span>Authentic score</span><strong>{(authenticScore * 100).toFixed(1)}%</strong></div>}
            {typeof manipulatedScore === "number" && <div><span>Manipulated score</span><strong>{(manipulatedScore * 100).toFixed(1)}%</strong></div>}
          </div>
        </div>
      )}

      <div className="report-grid">
        <ReportField label="Validation" value={titleCase(typeof report?.validation_status === "string" ? report.validation_status : "not_started")} />
        <ReportField label="Preprocessing" value={titleCase(typeof report?.preprocessing_status === "string" ? report.preprocessing_status : "not_started")} />
        <ReportField label="Detection" value={titleCase(detectionStatus)} />
        <ReportField label="Model version" value={modelVersion || "Not available"} />
        <ReportField label="Frames sampled" value={frameCount ?? "Unknown"} />
        <ReportField label="Faces detected" value={faceCount ?? "Unknown"} />
        <ReportField label="Face crops analyzed" value={faceCrops ?? "Unknown"} />
        <ReportField label="Processing duration" value={processingDuration !== null ? `${processingDuration.toFixed(2)} s` : "Unknown"} />
      </div>

      {validation && Object.keys(validation).length > 0 && <div className="report-meta"><span>Container: {String(validation.container || "Unknown")}</span><span>Duration: {typeof validation.duration_seconds === "number" ? `${validation.duration_seconds.toFixed(2)} s` : "Unknown"}</span><span>Resolution: {typeof validation.width === "number" && typeof validation.height === "number" ? `${validation.width}×${validation.height}` : "Unknown"}</span></div>}
      {warnings.length > 0 && <div className="warning-list"><strong>Processing warnings</strong><ul>{warnings.map((warning) => <li key={warning}>{warning}</li>)}</ul></div>}
      <div className="responsible-disclaimer"><Icon name="alert" /><p><strong>AI-generated assessment.</strong> This result is not definitive forensic evidence and should be reviewed alongside other evidence. Model scores are not calibrated probabilities.</p></div>
      <details className="technical-details"><summary>Technical details</summary><pre>{JSON.stringify(report || analysis.result_json || {}, null, 2)}</pre></details>
    </section>
  );
}

function ReportField({ label, value }: { label: string; value: string | number }) {
  return <article className="report-field"><span>{label}</span><strong>{value}</strong></article>;
}

export default App;

function formatDate(value?: string) {
  if (!value) return "Unknown";
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? "Unknown" : date.toLocaleString();
}

function titleCase(value: string) {
  if (!value) return "Unknown";
  return value.replace(/_/g, " ").replace(/\b\w/g, (letter) => letter.toUpperCase());
}

function statusClass(status: string) {
  if (status === "completed") return "status-complete";
  if (["failed", "model_unavailable", "no_faces_detected", "detection_unavailable"].includes(status)) return "status-failed";
  if (["queued", "pending", "validating", "processing", "aggregating"].includes(status)) return "status-processing";
  return "status-default";
}

function getNestedRecord(value: unknown): Record<string, unknown> | undefined {
  return value && typeof value === "object" ? value as Record<string, unknown> : undefined;
}

function App() {
  const [token, setToken] = useState(() => localStorage.getItem("deepguard-token") || "");
  const [authView, setAuthView] = useState<AuthView>("login");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [showPassword, setShowPassword] = useState(false);
  const [statusMessage, setStatusMessage] = useState("");
  const [authLoading, setAuthLoading] = useState(false);
  const [user, setUser] = useState<User | null>(null);
  const [authChecking, setAuthChecking] = useState(Boolean(token));

  const [page, setPage] = useState<Page>("dashboard");
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false);
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);
  const [analyses, setAnalyses] = useState<Analysis[]>([]);
  const [historyLoading, setHistoryLoading] = useState(false);
  const [historyError, setHistoryError] = useState("");
  const [historyPage, setHistoryPage] = useState(1);
  const [historyTotal, setHistoryTotal] = useState(0);
  const [historySearch, setHistorySearch] = useState("");
  const [historyStatus, setHistoryStatus] = useState("all");
  const [historySort, setHistorySort] = useState("newest");
  const [title, setTitle] = useState("Media analysis");
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [uploadLoading, setUploadLoading] = useState(false);
  const [uploadProgress, setUploadProgress] = useState(0);
  const [uploadMessage, setUploadMessage] = useState("");
  const [dragActive, setDragActive] = useState(false);

  const [selectedAnalysis, setSelectedAnalysis] = useState<Analysis | null>(null);
  const [selectedReport, setSelectedReport] = useState<Record<string, unknown> | null>(null);
  const [reportLoading, setReportLoading] = useState(false);
  const [reportError, setReportError] = useState("");

  const authenticated = useMemo(() => Boolean(token && user), [token, user]);
  const processingStatuses = useMemo(() => ["queued", "pending", "validating", "processing", "aggregating"], []);

  function authHeaders(activeToken = token) {
    return { Authorization: `Bearer ${activeToken}` };
  }

  function expireSession() {
    localStorage.removeItem("deepguard-token");
    setToken("");
    setUser(null);
    setAnalyses([]);
    setHistoryTotal(0);
    setHistoryError("");
    setSelectedAnalysis(null);
    setSelectedReport(null);
    setReportError("");
    setPage("dashboard");
    setStatusMessage("Your session expired. Please sign in again.");
  }

  async function readError(response: Response, fallback: string) {
    try {
      const payload = await response.json();
      if (typeof payload.detail === "string") return payload.detail;
      if (Array.isArray(payload.detail) && payload.detail[0]?.msg) return payload.detail[0].msg;
    } catch {
      // Preserve a safe generic message for non-JSON responses.
    }
    return fallback;
  }

  async function loadAccount(activeToken = token) {
    const response = await fetch(`${API_URL}/api/v1/auth/users/me`, { headers: authHeaders(activeToken) });
    if (!response.ok) {
      if (response.status === 401) expireSession();
      else setStatusMessage(await readError(response, "Unable to verify your account."));
      setAuthChecking(false);
      return false;
    }
    setUser(await response.json());
    setAuthChecking(false);
    return true;
  }

  async function loadAnalyses(activeToken = token, targetPage = 1): Promise<boolean> {
    setHistoryLoading(true);
    setHistoryError("");
    try {
      const response = await fetch(`${API_URL}/api/v1/analyses?page=${targetPage}&page_size=20`, {
        headers: authHeaders(activeToken),
      });
      if (!response.ok) {
        if (response.status === 401) {
          expireSession();
          return false;
        }
        setHistoryError(await readError(response, "Unable to load analysis history."));
        setAnalyses([]);
        return true;
      }
      const payload = await response.json() as AnalysisList;
      setAnalyses(payload.items || []);
      setHistoryTotal(payload.total);
      setHistoryPage(payload.page);
      return true;
    } catch {
      setHistoryError("Unable to connect to the DeepGuard API.");
      setAnalyses([]);
      return true;
    } finally {
      setHistoryLoading(false);
    }
  }

  useEffect(() => {
    if (!token) {
      setAuthChecking(false);
      return;
    }
    void loadAccount(token).then((valid) => {
      if (valid) void loadAnalyses(token, 1);
    }).catch(() => {
      setAuthChecking(false);
      setStatusMessage("Unable to connect to the DeepGuard API.");
    });
  }, []);

  useEffect(() => {
    if (!authenticated) return;
    if (page === "history") void loadAnalyses(token, historyPage);
    else if (page !== "report") void loadAnalyses(token, 1);
  }, [page]);

  useEffect(() => {
    if (page !== "report" || !selectedAnalysis || !processingStatuses.includes(selectedAnalysis.status)) return;
    let inFlight = false;
    const timer = window.setInterval(() => {
      if (inFlight) return;
      inFlight = true;
      void openReport(selectedAnalysis.id).finally(() => {
        inFlight = false;
      });
    }, 2000);
    return () => window.clearInterval(timer);
  }, [page, selectedAnalysis?.id, selectedAnalysis?.status]);

  async function handleLogin(event?: FormEvent) {
    event?.preventDefault();
    setAuthLoading(true);
    setStatusMessage("");
    try {
      const response = await fetch(`${API_URL}/api/v1/auth/login`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ email, password }),
      });
      if (!response.ok) {
        setStatusMessage(await readError(response, "Login failed."));
        return;
      }
      const payload = await response.json() as TokenResponse;
      setPassword("");
      const accountVerified = await loadAccount(payload.access_token);
      if (!accountVerified) return;
      localStorage.setItem("deepguard-token", payload.access_token);
      setToken(payload.access_token);
      const canContinue = await loadAnalyses(payload.access_token, 1);
      if (!canContinue) return;
      setPage("dashboard");
    } catch {
      setStatusMessage("Unable to connect to the DeepGuard API.");
    } finally {
      setAuthLoading(false);
    }
  }

  async function handleRegister(event: FormEvent) {
    event.preventDefault();
    setAuthLoading(true);
    setStatusMessage("");
    try {
      const response = await fetch(`${API_URL}/api/v1/auth/register`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ email, password }),
      });
      if (!response.ok) {
        setStatusMessage(await readError(response, "Registration failed."));
        return;
      }
      setStatusMessage(
        "If registration can be completed, sign in with your credentials. If you already have an account, use your existing credentials.",
      );
      setAuthView("login");
    } catch {
      setStatusMessage("Unable to connect to the DeepGuard API.");
    } finally {
      setAuthLoading(false);
    }
  }

  function logout() {
    localStorage.removeItem("deepguard-token");
    setToken("");
    setUser(null);
    setAnalyses([]);
    setSelectedAnalysis(null);
    setSelectedReport(null);
    setPage("dashboard");
    setPassword("");
    setStatusMessage("Signed out.");
  }

  function uploadWithProgress(formData: FormData): Promise<Analysis> {
    return new Promise((resolve, reject) => {
      const request = new XMLHttpRequest();
      request.open("POST", `${API_URL}/api/v1/analyses`);
      request.setRequestHeader("Authorization", `Bearer ${token}`);
      request.upload.onprogress = (event) => {
        if (event.lengthComputable) setUploadProgress(Math.round((event.loaded / event.total) * 100));
      };
      request.onload = () => {
        if (request.status >= 200 && request.status < 300) {
          try {
            resolve(JSON.parse(request.responseText) as Analysis);
          } catch {
            reject(new Error("The server returned an invalid analysis response."));
          }
        } else {
          if (request.status === 401) expireSession();
          try {
            const payload = JSON.parse(request.responseText);
            reject(new Error(typeof payload.detail === "string" ? payload.detail : "Unable to start analysis."));
          } catch {
            reject(new Error("Unable to start analysis."));
          }
        }
      };
      request.onerror = () => reject(new Error("Unable to connect to the DeepGuard API."));
      request.send(formData);
    });
  }

  async function handleSubmit(event: FormEvent) {
    event.preventDefault();
    if (!selectedFile) {
      setUploadMessage("Choose a video file first.");
      return;
    }
    if (selectedFile.size > 250 * 1024 * 1024) {
      setUploadMessage("This file exceeds the 250 MB upload limit.");
      return;
    }
    setUploadLoading(true);
    setUploadProgress(0);
    setUploadMessage("");
    try {
      const formData = new FormData();
      formData.append("file", selectedFile, selectedFile.name);
      formData.append("title", title);
      const analysis = await uploadWithProgress(formData);
      setUploadMessage(`Analysis #${analysis.id} was created successfully.`);
      setSelectedFile(null);
      setTitle("Media analysis");
      const canContinue = await loadAnalyses(token, 1);
      if (!canContinue) return;
      await openReport(analysis.id);
    } catch (error) {
      setUploadMessage(error instanceof Error ? error.message : "Unable to start analysis.");
    } finally {
      setUploadLoading(false);
      setUploadProgress(0);
    }
  }

  function handleFileSelection(file: File | undefined) {
    if (!file) return;
    setUploadMessage("");
    setSelectedFile(file);
  }

  function handleDrop(event: DragEvent<HTMLDivElement>) {
    event.preventDefault();
    setDragActive(false);
    handleFileSelection(event.dataTransfer.files[0]);
  }

  async function openReport(analysisId: number) {
    setPage("report");
    setReportLoading(true);
    setReportError("");
    setSelectedReport(null);
    try {
      const detail = await fetch(`${API_URL}/api/v1/analyses/${analysisId}`, { headers: authHeaders() });
      if (!detail.ok) {
        if (detail.status === 401) {
          expireSession();
          return;
        }
        setReportError(await readError(detail, "Unable to load analysis."));
        setSelectedAnalysis(null);
        return;
      }
      const analysis = await detail.json() as Analysis;
      setSelectedAnalysis(analysis);
      const report = await fetch(`${API_URL}/api/v1/analyses/${analysisId}/report`, { headers: authHeaders() });
      if (report.status === 202) {
        setSelectedReport(null);
        return;
      }
      if (!report.ok) {
        if (report.status === 401) {
          expireSession();
          return;
        }
        setReportError(await readError(report, "Unable to load report."));
        return;
      }
      setSelectedReport(await report.json());
    } catch {
      setReportError("Unable to connect to the DeepGuard API.");
    } finally {
      setReportLoading(false);
    }
  }

  async function deleteAnalysis(analysis: Analysis) {
    if (!window.confirm(`Delete analysis #${analysis.id} "${analysis.title}"?`)) return;
    try {
      const response = await fetch(`${API_URL}/api/v1/analyses/${analysis.id}`, {
        method: "DELETE",
        headers: authHeaders(),
      });
      if (!response.ok) {
        if (response.status === 401) {
          expireSession();
          return;
        }
        setHistoryError(await readError(response, "Unable to delete analysis."));
        return;
      }
      if (selectedAnalysis?.id === analysis.id) {
        setSelectedAnalysis(null);
        setSelectedReport(null);
        setPage("history");
      }
      await loadAnalyses(token, historyPage);
    } catch {
      setHistoryError("Unable to connect to the DeepGuard API.");
    }
  }

  const overview = useMemo(() => ({
    total: historyTotal,
    completed: analyses.filter((item) => item.status === "completed").length,
    processing: analyses.filter((item) => processingStatuses.includes(item.status)).length,
    failed: analyses.filter((item) => ["failed", "model_unavailable", "no_faces_detected", "detection_unavailable"].includes(item.status)).length,
  }), [analyses, historyTotal, processingStatuses]);

  const filteredAnalyses = useMemo(() => {
    const query = historySearch.trim().toLowerCase();
    let items = analyses.filter((item) => {
      const matchesQuery = !query || item.title.toLowerCase().includes(query) || item.file_name.toLowerCase().includes(query);
      const matchesStatus = historyStatus === "all"
        || (historyStatus === "processing" && processingStatuses.includes(item.status))
        || item.status === historyStatus;
      return matchesQuery && matchesStatus;
    });
    items = [...items].sort((a, b) => {
      if (historySort === "oldest") return new Date(a.created_at).getTime() - new Date(b.created_at).getTime();
      if (historySort === "title") return a.title.localeCompare(b.title);
      return new Date(b.created_at).getTime() - new Date(a.created_at).getTime();
    });
    return items;
  }, [analyses, historySearch, historyStatus, historySort, processingStatuses]);

  if (authChecking) return <AuthLoading />;
  if (!authenticated) {
    return (
      <AuthPage
        authView={authView}
        setAuthView={setAuthView}
        email={email}
        setEmail={setEmail}
        password={password}
        setPassword={setPassword}
        showPassword={showPassword}
        setShowPassword={setShowPassword}
        statusMessage={statusMessage}
        authLoading={authLoading}
        onLogin={handleLogin}
        onRegister={handleRegister}
      />
    );
  }
  if (!user) return <AuthLoading />;

  const navigate = (nextPage: Page) => {
    setMobileMenuOpen(false);
    setPage(nextPage);
  };

  return (
    <div className={`app-shell ${sidebarCollapsed ? "sidebar-collapsed" : ""}`}>
      {mobileMenuOpen && <button className="drawer-backdrop" aria-label="Close navigation" onClick={() => setMobileMenuOpen(false)} />}
      <aside className={`sidebar ${mobileMenuOpen ? "mobile-open" : ""}`} aria-label="Primary navigation">
        <div className="sidebar-brand">
          <BrandMark />
          <div className="brand-copy">
            <strong>DeepGuard <span>AI</span></strong>
            <small>Forensic Intelligence</small>
          </div>
          <button className="collapse-button" onClick={() => setSidebarCollapsed((value) => !value)} aria-label={sidebarCollapsed ? "Expand sidebar" : "Collapse sidebar"}>
            <Icon name={sidebarCollapsed ? "chevron-right" : "chevron-left"} />
          </button>
        </div>
        <nav className="nav-list">
          <NavButton active={page === "dashboard"} icon="grid" label="Dashboard" collapsed={sidebarCollapsed} onClick={() => navigate("dashboard")} />
          <NavButton active={page === "history"} icon="history" label="Analysis History" collapsed={sidebarCollapsed} onClick={() => navigate("history")} />
          <NavButton active={page === "account"} icon="account" label="Account" collapsed={sidebarCollapsed} onClick={() => navigate("account")} />
        </nav>
        <div className="sidebar-footer">
          <div className="sidebar-user">
            <div className="avatar">{user.email.slice(0, 1).toUpperCase()}</div>
            <div className="brand-copy">
              <strong>{user.email}</strong>
              <small>Authenticated</small>
            </div>
          </div>
          <button className="sidebar-logout" onClick={logout} title="Sign out">
            <Icon name="logout" />
            <span>Sign out</span>
          </button>
        </div>
      </aside>

      <main className="main-content">
        <header className="topbar">
          <div className="topbar-title">
            <button className="mobile-menu-button" onClick={() => setMobileMenuOpen(true)} aria-label="Open navigation">
              <Icon name="menu" />
            </button>
            <div>
              <p className="eyebrow">{page === "dashboard" ? "Investigation workspace" : "DeepGuard intelligence"}</p>
              <h1>{page === "dashboard" ? "Dashboard" : page === "history" ? "Analysis History" : page === "account" ? "Account" : "Analysis Report"}</h1>
            </div>
          </div>
          <button className="profile-button" onClick={() => navigate("account")} aria-label="Open account">
            <span className="avatar">{user.email.slice(0, 1).toUpperCase()}</span>
            <span className="profile-copy"><strong>{user.email}</strong><small>Active session</small></span>
          </button>
        </header>

        {page === "dashboard" && (
          <>
            <section className="overview-grid" aria-label="Analysis summary">
              <StatCard label="Total Analyses" value={overview.total} icon="grid" tone="blue" />
              <StatCard label="Completed" value={overview.completed} icon="check" tone="green" />
              <StatCard label="Processing" value={overview.processing} icon="clock" tone="cyan" />
              <StatCard label="Failed / Unavailable" value={overview.failed} icon="alert" tone="red" />
            </section>
            <section className="dashboard-grid">
              <UploadPanel
                title={title}
                setTitle={setTitle}
                selectedFile={selectedFile}
                setSelectedFile={handleFileSelection}
                removeFile={() => setSelectedFile(null)}
                uploadLoading={uploadLoading}
                uploadProgress={uploadProgress}
                uploadMessage={uploadMessage}
                dragActive={dragActive}
                setDragActive={setDragActive}
                onDrop={handleDrop}
                onSubmit={handleSubmit}
              />
              <RecentAnalyses analyses={analyses.slice(0, 5)} loading={historyLoading} error={historyError} onView={openReport} onDelete={deleteAnalysis} onViewAll={() => navigate("history")} />
            </section>
          </>
        )}

        {page === "history" && (
          <HistoryPage
            analyses={filteredAnalyses}
            loading={historyLoading}
            error={historyError}
            search={historySearch}
            setSearch={setHistorySearch}
            status={historyStatus}
            setStatus={setHistoryStatus}
            sort={historySort}
            setSort={setHistorySort}
            page={historyPage}
            total={historyTotal}
            pageSize={20}
            onRefresh={() => void loadAnalyses(token, historyPage)}
            onPageChange={(next) => void loadAnalyses(token, next)}
            onView={openReport}
            onDelete={deleteAnalysis}
          />
        )}

        {page === "account" && <AccountPage user={user} onLogout={logout} />}
        {page === "report" && (
          <AnalysisReport
            analysis={selectedAnalysis}
            report={selectedReport}
            loading={reportLoading}
            error={reportError}
            onBack={() => navigate("history")}
            onDelete={() => selectedAnalysis && void deleteAnalysis(selectedAnalysis)}
          />
        )}
      </main>
    </div>
  );
}
