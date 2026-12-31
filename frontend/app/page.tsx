
"use client";

import { useMemo, useRef, useState } from "react";
import {
  Activity,
  ArrowRight,
  BarChart3,
  CheckCircle2,
  FileImage,
  FolderOpen,
  Gauge,
  Layers3,
  ScanSearch,
  ShieldCheck,
  Sparkles,
  UploadCloud,
  AlertTriangle,
  X,
  Database,
  Download,
  Image as ImageIcon,
} from "lucide-react";

const API = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";
const MAX_IMAGES = 100;
const MAX_UPLOAD_BYTES = 200 * 1024 * 1024;
const IMAGE_FILE_PATTERN = /\.(jpg|jpeg|png|webp|bmp|gif|tiff|tif)$/i;

type Audit = any;

const nav = [
  "Overview",
  "Image quality",
  "Duplicates",
  "Resolution",
  "Class distribution",
  "Annotations",
  "Clean Dataset",
];

function saveDownload(name: string, content: string, type: string) {
  const blob = new Blob([content], { type });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");

  link.href = url;
  link.download = name;
  link.click();

  URL.revokeObjectURL(url);
}

function Metric({ label, value, sub, icon: Icon }: any) {
  return (
    <div className="group rounded-2xl border border-[#263b52] bg-[#101f33] p-5 transition-all duration-300 hover:border-[#00c2d7]/50 hover:bg-[#14263b]">
      <div className="flex items-center justify-between">
        <span className="text-sm font-medium text-slate-400">{label}</span>

        <div className="rounded-xl border border-[#00c2d7]/20 bg-[#00c2d7]/10 p-2.5">
          <Icon size={19} className="text-[#00c2d7]" />
        </div>
      </div>

      <div className="mt-5 text-3xl font-bold tracking-tight text-white">
        {value ?? 0}
      </div>

      <div className="mt-2 text-xs text-slate-400">{sub}</div>
    </div>
  );
}

function Panel({ children, className = "" }: any) {
  return (
    <div
      className={`rounded-2xl border border-[#263b52] bg-[#101f33] p-5 text-slate-100 ${className}`}
    >
      {children}
    </div>
  );
}

export default function Home() {
  const input = useRef<HTMLInputElement>(null);

  const [files, setFiles] = useState<File[]>([]);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [audit, setAudit] = useState<Audit>(null);
  const [tab, setTab] = useState("Overview");
  const [exporting, setExporting] = useState(false);
  const [exportError, setExportError] = useState("");
  const [dragging, setDragging] = useState(false);

  const size = useMemo(
    () => files.reduce((a, f) => a + f.size, 0),
    [files]
  );

  function select(list: FileList | null, fromDrop = false) {
    if (!list) return;

    const allFiles = Array.from(list);

    const chosen = allFiles.filter((f) => {
      const relativePath = (f as any).webkitRelativePath;

      if (relativePath) return true;

      if (fromDrop) {
        return (
          f.type.startsWith("image/") ||
          /\.(jpg|jpeg|png|webp|bmp|gif|tiff|tif)$/i.test(f.name)
        );
      }

      return false;
    });

    if (!chosen.length) {
      setError("No supported image files found. Please select an image dataset folder.");
      return;
    }

    const imageCount = chosen.filter((file) =>
      IMAGE_FILE_PATTERN.test(file.name)
    ).length;

    if (imageCount > MAX_IMAGES) {
      setError(`Dataset limit exceeded. You can upload a maximum of ${MAX_IMAGES} images.`);
      return;
    }

    const totalBytes = chosen.reduce((total, file) => total + file.size, 0);
    if (totalBytes > MAX_UPLOAD_BYTES) {
      setError("Dataset size limit exceeded. Maximum upload size is 200 MB.");
      return;
    }

    setFiles(chosen);
    setAudit(null);
    setError("");
    setExportError("");
  }

  async function run() {
    if (!files.length) {
      setError("Choose a dataset folder first.");
      return;
    }

    const imageCount = files.filter((file) =>
      IMAGE_FILE_PATTERN.test(file.name)
    ).length;

    if (imageCount > MAX_IMAGES || size > MAX_UPLOAD_BYTES) {
      setError("Dataset limit exceeded. Maximum 100 images and 200 MB are allowed.");
      return;
    }

    setBusy(true);
    setError("");
    setAudit(null);

    try {
      const data = new FormData();

      files.forEach((f) => {
        data.append("files", f, f.name);
        data.append(
          "relative_paths",
          (f as any).webkitRelativePath || f.name
        );
      });

      const res = await fetch(`${API}/api/audit`, {
        method: "POST",
        body: data,
      });

      const json = await res.json();

      if (!res.ok) {
        throw new Error(json.detail || "Audit failed");
      }

      setAudit(json);
      setTab("Overview");
    } catch (e) {
      setError(
        e instanceof Error
          ? e.message
          : "Could not connect to the MLReady backend."
      );
    } finally {
      setBusy(false);
    }
  }

  const q = audit?.quality;
  const r = audit?.resolution_analysis;
  const d = audit?.duplicate_detection;
  const cleaning = audit?.cleaning_summary;

  async function exportCleaned() {
    if (!audit?.audit_id) return;

    setExporting(true);
    setExportError("");

    try {
      const res = await fetch(`${API}/api/clean-dataset`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ audit_id: audit.audit_id }),
      });

      if (!res.ok) {
        let message = "Could not create cleaned dataset.";

        try {
          const body = await res.json();
          message = body.detail || message;
        } catch {}

        throw new Error(message);
      }

      const blob = await res.blob();
      const url = URL.createObjectURL(blob);
      const link = document.createElement("a");

      link.href = url;
      link.download = "MLReady_Cleaned_Dataset.zip";
      link.click();

      URL.revokeObjectURL(url);
    } catch (e) {
      setExportError(
        e instanceof Error ? e.message : "Export failed."
      );
    } finally {
      setExporting(false);
    }
  }

  return (
    <main className="grid-bg min-h-screen bg-[#071426] text-slate-100">
      <div className="mx-auto flex min-h-screen max-w-[1500px]">

        {/* SIDEBAR */}
        <aside className="hidden w-64 shrink-0 border-r border-[#263b52] bg-[#0a1729] p-6 lg:block">
          <div className="flex items-center gap-3">
            <div className="rounded-xl bg-[#00c2d7] p-2.5 text-[#071426]">
              <Sparkles size={20} />
            </div>

            <div>
              <b className="text-lg text-white">MLReady</b>
              <div className="text-[10px] uppercase tracking-[.2em] text-slate-500">
                Dataset intelligence
              </div>
            </div>
          </div>

          <p className="mt-12 text-[10px] uppercase tracking-[.2em] text-slate-500">
            Workspace
          </p>

          <div className="mt-4 space-y-1">
            {nav.map((n, i) => (
              <button
                key={n}
                onClick={() => setTab(n)}
                className={`w-full rounded-xl px-3 py-3 text-left text-sm transition-all ${
                  tab === n
                    ? "border border-[#00c2d7]/20 bg-[#00c2d7]/10 font-semibold text-[#00c2d7]"
                    : "text-slate-400 hover:bg-white/5 hover:text-white"
                }`}
              >
                {["◈", "◎", "◇", "▦", "▤", "✓", "⇩"][i]}
                {"　"}
                {n}
              </button>
            ))}
          </div>

          <div className="mt-12 rounded-2xl border border-[#00c2d7]/20 bg-[#00c2d7]/5 p-4">
            <div className="text-xs font-semibold tracking-wide text-[#00c2d7]">
              ONE-CLICK AUDIT
            </div>
            <p className="mt-2 text-xs leading-5 text-slate-400">
              All applicable image checks from one folder selection.
            </p>
          </div>

          <div className="mt-20 text-xs text-slate-500">
            MLReady · v2.0
          </div>
        </aside>

        {/* MAIN CONTENT */}
        <section className="min-w-0 flex-1 px-5 py-7 sm:px-8 lg:px-10">

          {/* HEADER */}
          <header className="flex flex-wrap items-center justify-between gap-4 border-b border-[#263b52] pb-6">
            <div>
              <div className="text-xs uppercase tracking-[.2em] text-[#00c2d7]">
                Dataset workspace
              </div>

              <h1 className="mt-2 text-3xl font-bold tracking-tight text-white">
                Image dataset audit
              </h1>

              <p className="mt-2 text-sm text-slate-400">
                Understand dataset quality before your next model training run.
              </p>
            </div>

            <div className="flex items-center gap-2 rounded-full border border-emerald-400/20 bg-emerald-400/5 px-3 py-2 text-xs text-emerald-300">
              <span className="h-2 w-2 rounded-full bg-emerald-400" />
              Audit engine ready
            </div>
          </header>

          {/* UPLOAD AND COVERAGE */}
          <div className="mt-7 grid gap-6 xl:grid-cols-[1.1fr_.9fr]">

            {/* UPLOAD CARD */}
            <div className="rounded-3xl border border-[#263b52] bg-[#101f33] p-6">
              <div className="flex items-center gap-2 font-semibold text-white">
                <FolderOpen size={19} className="text-[#00c2d7]" />
                Select dataset folder
              </div>

              <p className="mt-2 text-sm leading-6 text-slate-400">
                Choose or drop your dataset folder. MLReady preserves its directory
                structure and automatically identifies classification, YOLO or
                unstructured image collections.
              </p>

              <p className="mt-3 text-xs font-medium text-[#00c2d7]">
                You can upload a dataset with a maximum of 100 images and 200 MB.
              </p>

              {/* DRAG AND DROP AREA */}
              <div
                onDragOver={(e) => {
                  e.preventDefault();
                  setDragging(true);
                }}
                onDragLeave={(e) => {
                  e.preventDefault();
                  setDragging(false);
                }}
                onDrop={(e) => {
                  e.preventDefault();
                  setDragging(false);
                  select(e.dataTransfer.files, true);
                }}
                className={`mt-6 rounded-2xl border border-dashed p-9 text-center transition-all duration-300 ${
                  dragging
                    ? "border-[#00c2d7] bg-[#00c2d7]/10 scale-[1.01]"
                    : "border-[#00c2d7]/40 bg-[#0b1a2c] hover:border-[#00c2d7] hover:bg-[#10243a]"
                }`}
              >
                <div className="mx-auto flex h-14 w-14 items-center justify-center rounded-2xl border border-[#00c2d7]/20 bg-[#00c2d7]/10">
                  <UploadCloud size={28} className="text-[#00c2d7]" />
                </div>

                <div className="mt-4 text-base font-semibold text-white">
                  {files.length
                    ? `${files.filter((file) => IMAGE_FILE_PATTERN.test(file.name)).length.toLocaleString()} images selected`
                    : dragging
                    ? "Drop your dataset here"
                    : "Drag & drop your dataset"}
                </div>

                <div className="mt-2 text-xs text-slate-400">
                  {files.length
                    ? `${files.filter((file) => IMAGE_FILE_PATTERN.test(file.name)).length} images · ${(size / 1048576).toFixed(1)} MB selected`
                    : "Or browse and select your complete dataset folder"}
                </div>

                <button
                  onClick={() => input.current?.click()}
                  disabled={busy}
                  className="mt-6 rounded-xl bg-[#00c2d7] px-6 py-3 text-sm font-bold text-[#071426] shadow-lg shadow-[#00c2d7]/10 transition-all hover:bg-[#35d5e5] hover:shadow-[#00c2d7]/20 disabled:opacity-50"
                >
                  <FolderOpen size={16} className="mr-2 inline" />
                  Browse folder
                </button>

                <input
                  ref={input}
                  type="file"
                  multiple
                  className="hidden"
                  {...({ webkitdirectory: "", directory: "" } as any)}
                  onChange={(e) => select(e.target.files)}
                />

                <p className="mt-4 text-[11px] text-slate-500">
                  JPG · JPEG · PNG · WEBP · BMP · GIF · TIFF
                </p>
              </div>

              {files.length > 0 && (
                <div className="mt-4 flex items-center justify-between rounded-xl border border-[#263b52] bg-[#0b1a2c] p-3 text-xs">
                  <div className="flex min-w-0 items-center gap-2">
                    <Database size={15} className="shrink-0 text-[#00c2d7]" />
                    <span className="truncate text-slate-300">
                      {(files[0] as any).webkitRelativePath?.split("/")[0] ||
                        "Dropped dataset"}
                    </span>
                  </div>

                  <button
                    onClick={() => {
                      setFiles([]);
                      if (input.current) input.current.value = "";
                      setAudit(null);
                      setError("");
                      setExportError("");
                    }}
                    className="ml-3 flex items-center gap-1 text-slate-400 hover:text-rose-300"
                  >
                    <X size={14} />
                    Clear
                  </button>
                </div>
              )}

              {error && (
                <div className="mt-4 rounded-xl border border-rose-500/30 bg-rose-500/10 p-3 text-sm text-rose-300">
                  <AlertTriangle size={16} className="mr-2 inline" />
                  {error}
                </div>
              )}

              <button
                disabled={!files.length || busy}
                onClick={run}
                className="mt-5 w-full rounded-xl bg-gradient-to-r from-[#00aabd] to-[#00c2d7] px-5 py-3.5 text-sm font-bold text-[#071426] shadow-lg shadow-[#00c2d7]/10 transition-all hover:brightness-110 disabled:cursor-not-allowed disabled:opacity-40"
              >
                {busy ? (
                  <>
                    <Activity size={16} className="mr-2 inline animate-pulse" />
                    Auditing dataset...
                  </>
                ) : (
                  <>
                    Run complete audit
                    <ArrowRight size={16} className="ml-2 inline" />
                  </>
                )}
              </button>

              {/* AUDIT PROGRESS */}
              {busy && (
                <div className="mt-5 rounded-xl border border-[#00c2d7]/20 bg-[#0b1a2c] p-4">
                  <div className="flex items-center gap-3">
                    <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-xl bg-[#00c2d7]/10">
                      <Activity
                        size={19}
                        className="animate-pulse text-[#00c2d7]"
                      />
                    </div>

                    <div>
                      <p className="text-sm font-semibold text-white">
                        Audit in progress
                      </p>
                      <p className="mt-1 text-xs text-slate-400">
                        Sending dataset and waiting for audit results...
                      </p>
                    </div>
                  </div>

                  <div className="mt-4 h-2 overflow-hidden rounded-full bg-[#263b52]">
                    <div className="h-full w-1/3 animate-[progress_1.5s_ease-in-out_infinite] rounded-full bg-gradient-to-r from-[#00aabd] to-[#35d5e5]" />
                  </div>

                  <div className="mt-3 flex items-center justify-between text-[10px] text-slate-500">
                    <span>Processing dataset</span>
                    <span>Please wait...</span>
                  </div>

                  <p className="mt-3 text-[11px] text-slate-500">
                    Please keep this page open while the audit runs.
                  </p>
                </div>
              )}
            </div>

            {/* AUDIT COVERAGE */}
            <div className="space-y-4">
              <Panel>
                <div className="flex items-center justify-between">
                  <b className="text-white">Audit coverage</b>
                  <ShieldCheck className="text-[#00c2d7]" />
                </div>

                {[
                  {
                    n: "Image quality",
                    s: "Blur, brightness, contrast and corrupt files",
                    I: ScanSearch,
                  },
                  {
                    n: "Duplicate detection",
                    s: "Exact pixel-identical images only",
                    I: Layers3,
                  },
                  {
                    n: "Resolution analysis",
                    s: "Dimensions, orientation and small-image review",
                    I: FileImage,
                  },
                  {
                    n: "Dataset structure",
                    s: "Classification folders and YOLO layouts",
                    I: BarChart3,
                  },
                ].map((x) => (
                  <div key={x.n} className="mt-6 flex gap-3">
                    <x.I size={19} className="shrink-0 text-[#00c2d7]" />

                    <div>
                      <div className="text-sm font-medium text-white">
                        {x.n}
                      </div>
                      <div className="mt-1 text-xs text-slate-400">
                        {x.s}
                      </div>
                    </div>

                    <CheckCircle2
                      size={16}
                      className="ml-auto shrink-0 text-emerald-400"
                    />
                  </div>
                ))}
              </Panel>

              <div className="rounded-2xl border border-emerald-400/20 bg-emerald-400/[.04] p-5">
                <div className="flex items-center gap-2">
                  <ShieldCheck size={17} className="text-emerald-300" />
                  <b className="text-sm text-emerald-200">Safe by design</b>
                </div>

                <p className="mt-2 text-xs leading-5 text-slate-400">
                  The backend analyzes a temporary copy. Original dataset files
                  are never modified.
                </p>
              </div>
            </div>
          </div>

          {/* AUDIT RESULTS */}
          {audit && (
            <div className="mt-10 space-y-6">

              {/* RESULTS HEADER */}
              <div className="flex flex-wrap items-end justify-between gap-3">
                <div>
                  <div className="text-xs uppercase tracking-[.2em] text-[#00c2d7]">
                    Audit completed
                  </div>

                  <h2 className="mt-2 text-2xl font-bold text-white">
                    {audit.dataset_root_name}
                  </h2>

                  <p className="mt-1 text-xs text-slate-400">
                    {audit.dataset_format} dataset · {audit.total_size_mb} MB
                  </p>
                </div>

                <div className="flex flex-wrap gap-2">
                  <button
                    onClick={() =>
                      saveDownload(
                        "mlready-audit.json",
                        JSON.stringify(audit, null, 2),
                        "application/json"
                      )
                    }
                    className="rounded-lg border border-[#263b52] px-3 py-2 text-xs text-slate-300 transition hover:border-[#00c2d7]/40 hover:bg-white/5"
                  >
                    <Download size={14} className="mr-1 inline" />
                    Export JSON
                  </button>

                  <button
                    onClick={() => {
                      const cols = [
                        "relative_path",
                        "resolution",
                        "status",
                        "issues",
                      ];

                      const rows = (q?.results || []).map((x: any) =>
                        cols
                          .map((c) =>
                            JSON.stringify(
                              c === "issues"
                                ? (x[c] || []).join("; ")
                                : (x[c] ?? "")
                            )
                          )
                          .join(",")
                      );

                      saveDownload(
                        "mlready-image-quality.csv",
                        [cols.join(","), ...rows].join("\n"),
                        "text/csv"
                      );
                    }}
                    className="rounded-lg border border-[#263b52] px-3 py-2 text-xs text-slate-300 transition hover:border-[#00c2d7]/40 hover:bg-white/5"
                  >
                    <Download size={14} className="mr-1 inline" />
                    Export CSV
                  </button>

                  <span className="rounded-full border border-emerald-400/20 bg-emerald-400/5 px-3 py-2 text-xs text-emerald-300">
                    Original data unchanged
                  </span>
                </div>
              </div>

              {/* FOUR KPI CARDS */}
              <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
                <Metric
                  label="Total Images"
                  value={audit.total_images ?? 0}
                  sub="Supported image files"
                  icon={FileImage}
                />

                <Metric
                  label="Exact Duplicates"
                  value={cleaning?.exact_duplicate_extra_files ?? d?.exact_duplicate_extra_files ?? 0}
                  sub="Extra identical copies detected"
                  icon={Layers3}
                />

                <Metric
                  label="Blurry Images"
                  value={cleaning?.clearly_blurry_images ?? 0}
                  sub="Clearly blurry images detected"
                  icon={ImageIcon}
                />

                <Metric
                  label="Clean Images"
                  value={q?.clean_images ?? cleaning?.images_to_keep ?? 0}
                  sub="Images passing quality checks"
                  icon={CheckCircle2}
                />
              </div>

              {/* TABS */}
              <div className="flex flex-wrap gap-2 border-b border-[#263b52] pb-3">
                {nav.map((n) => (
                  <button
                    key={n}
                    onClick={() => setTab(n)}
                    className={`rounded-xl px-4 py-2.5 text-xs font-medium transition-all ${
                      tab === n
                        ? "bg-[#00c2d7] font-bold text-[#071426]"
                        : "border border-[#263b52] text-slate-400 hover:border-[#00c2d7]/40 hover:text-white"
                    }`}
                  >
                    {n}
                  </button>
                ))}
              </div>

              {/* OVERVIEW */}
              {tab === "Overview" && (
                <div className="grid gap-4 lg:grid-cols-2">
                  <Panel>
                    <b className="text-white">Image health</b>

                    <div className="mt-5 grid grid-cols-3 gap-2">
                      {[
                        ["Clean", q?.clean_images ?? 0, "text-emerald-300"],
                        ["Flagged", q?.flagged_images ?? 0, "text-amber-300"],
                        ["Corrupted", q?.corrupted_images ?? 0, "text-rose-300"],
                      ].map((x: any) => (
                        <div
                          key={x[0]}
                          className="rounded-xl border border-[#263b52] bg-[#0b1a2c] p-3"
                        >
                          <div className={`text-2xl font-bold ${x[2]}`}>
                            {x[1]}
                          </div>
                          <div className="mt-1 text-xs text-slate-400">
                            {x[0]}
                          </div>
                        </div>
                      ))}
                    </div>

                    {Object.entries(q?.issue_counts || {}).map(([k, v]: any) => (
                      <div
                        key={k}
                        className="mt-3 flex justify-between border-b border-[#263b52] py-2 text-xs text-slate-400"
                      >
                        <span>{k.replaceAll("_", " ")}</span>
                        <b className="text-white">{v}</b>
                      </div>
                    ))}
                  </Panel>

                  <Panel>
                    <b className="text-white">File formats</b>

                    {Object.entries(audit.extension_distribution || {}).map(
                      ([k, v]: any) => (
                        <div key={k} className="mt-5">
                          <div className="flex justify-between text-xs">
                            <span className="text-slate-300">{k}</span>
                            <span className="text-slate-400">{v}</span>
                          </div>

                          <div className="mt-2 h-2 rounded-full bg-[#263b52]">
                            <div
                              className="h-2 rounded-full bg-[#00c2d7]"
                              style={{
                                width: `${
                                  audit.total_images
                                    ? (100 * v) / audit.total_images
                                    : 0
                                }%`,
                              }}
                            />
                          </div>
                        </div>
                      )
                    )}
                  </Panel>
                </div>
              )}

              {/* IMAGE QUALITY */}
              {tab === "Image quality" && (
                <Panel className="overflow-hidden p-0">
                  <div className="p-5">
                    <b className="text-white">Image quality results</b>
                    <p className="mt-1 text-xs text-slate-400">
                      First 200 records shown.
                    </p>
                  </div>

                  <div className="overflow-x-auto">
                    <table className="w-full text-left text-xs">
                      <thead className="bg-[#0b1a2c] text-slate-400">
                        <tr>
                          <th className="p-3">File</th>
                          <th className="p-3">Dimensions</th>
                          <th className="p-3">Status</th>
                          <th className="p-3">Issues</th>
                        </tr>
                      </thead>

                      <tbody>
                        {(q?.results || []).slice(0, 200).map((x: any, i: number) => (
                          <tr
                            key={i}
                            className="border-t border-[#263b52] hover:bg-white/[.02]"
                          >
                            <td className="max-w-xs truncate p-3 text-slate-300">
                              {x.relative_path}
                            </td>
                            <td className="p-3 text-slate-400">
                              {x.resolution || "Unreadable"}
                            </td>
                            <td className="p-3 text-slate-300">
                              {x.status}
                            </td>
                            <td className="p-3 text-slate-400">
                              {(x.issues || []).join(", ") || "—"}
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </Panel>
              )}

              {/* DUPLICATES */}
              {tab === "Duplicates" && (
                <Panel>
                  <b className="text-white">Duplicate detection</b>

                  <p className="mt-2 text-xs leading-5 text-slate-400">
                    Only exact visual duplicates are detected. Images are
                    compared using their decoded pixels, so file metadata or
                    encoding differences do not hide identical pixel content.
                  </p>

                  <div className="mt-5 grid grid-cols-2 gap-3">
                    <div className="rounded-xl border border-[#263b52] bg-[#0b1a2c] p-4">
                      <div className="text-2xl font-bold text-white">
                        {d?.exact_duplicate_group_count ?? 0}
                      </div>
                      <div className="mt-1 text-xs text-slate-400">
                        Exact duplicate groups
                      </div>
                    </div>

                    <div className="rounded-xl border border-[#263b52] bg-[#0b1a2c] p-4">
                      <div className="text-2xl font-bold text-white">
                        {d?.exact_duplicate_extra_files ?? 0}
                      </div>
                      <div className="mt-1 text-xs text-slate-400">
                        Extra copies
                      </div>
                    </div>
                  </div>

                  {(d?.exact_duplicate_groups || [])
                    .slice(0, 50)
                    .map((x: any, i: number) => (
                      <p
                        key={i}
                        className="mt-3 rounded-lg border border-[#263b52] bg-[#0b1a2c] p-3 text-xs text-slate-400"
                      >
                        {(x.files || []).join(" · ")}
                      </p>
                    ))}
                </Panel>
              )}

              {/* RESOLUTION */}
              {tab === "Resolution" && (
                <Panel>
                  <b className="text-white">Resolution analysis</b>

                  <p className="mt-2 text-xs text-slate-400">{r?.note}</p>

                  <div className="mt-5 grid gap-3 sm:grid-cols-3">
                    {[
                      ["Measured", r?.images_measured ?? 0],
                      ["Small-image candidates", r?.small_image_review_candidates ?? 0],
                      ["Aspect groups", Object.keys(r?.orientation_counts || {}).length],
                    ].map((x) => (
                      <div
                        key={x[0]}
                        className="rounded-xl border border-[#263b52] bg-[#0b1a2c] p-4"
                      >
                        <div className="text-2xl font-bold text-white">
                          {x[1]}
                        </div>
                        <div className="mt-1 text-xs text-slate-400">
                          {x[0]}
                        </div>
                      </div>
                    ))}
                  </div>

                  <div className="mt-5 grid grid-cols-2 gap-3">
                    {[
                      ["Width", r?.min_width, r?.average_width, r?.max_width],
                      ["Height", r?.min_height, r?.average_height, r?.max_height],
                    ].map((x) => (
                      <div
                        key={x[0]}
                        className="rounded-xl border border-[#263b52] p-4"
                      >
                        <b className="text-white">{x[0]}</b>
                        <p className="mt-2 text-xs leading-5 text-slate-400">
                          Min {x[1] ?? "—"} · Avg {x[2] ?? "—"} · Max {x[3] ?? "—"} px
                        </p>
                      </div>
                    ))}
                  </div>

                  {(r?.common_resolutions || []).map((x: any) => (
                    <div
                      key={x.resolution}
                      className="mt-3 flex justify-between border-b border-[#263b52] py-2 text-xs text-slate-400"
                    >
                      <span>{x.resolution}</span>
                      <span className="text-white">{x.count}</span>
                    </div>
                  ))}
                </Panel>
              )}

              {/* CLASS DISTRIBUTION */}
              {tab === "Class distribution" && (
                <Panel>
                  <b className="text-white">Class distribution</b>

                  {audit.class_distribution?.available ? (
                    Object.entries(audit.class_distribution.splits || {}).map(
                      ([s, classes]: any) => (
                        <div key={s} className="mt-4">
                          <div className="text-xs uppercase tracking-wider text-[#00c2d7]">
                            {s}
                          </div>

                          {Object.entries(classes || {}).map(
                            ([name, count]: any) => (
                              <div
                                key={name}
                                className="mt-2 flex justify-between border-b border-[#263b52] py-2 text-xs text-slate-300"
                              >
                                <span>{name}</span>
                                <span>{count}</span>
                              </div>
                            )
                          )}
                        </div>
                      )
                    )
                  ) : (
                    <p className="mt-3 text-sm text-slate-400">
                      Not applicable: {audit.class_distribution?.reason || "No class distribution data available."}
                    </p>
                  )}
                </Panel>
              )}

              {/* ANNOTATIONS */}
              {tab === "Annotations" && (
                <Panel>
                  <b className="text-white">YOLO annotation validation</b>

                  {audit.annotation_validation ? (
                    <div className="mt-4 grid grid-cols-2 gap-3 sm:grid-cols-4">
                      {Object.entries(
                        audit.annotation_validation.summary || {}
                      ).map(([k, v]: any) => (
                        <div
                          key={k}
                          className="rounded-xl border border-[#263b52] bg-[#0b1a2c] p-3"
                        >
                          <div className="text-xl font-bold text-white">
                            {v}
                          </div>
                          <div className="mt-1 text-xs text-slate-400">
                            {k.replaceAll("_", " ")}
                          </div>
                        </div>
                      ))}
                    </div>
                  ) : (
                    <p className="mt-3 text-sm text-slate-400">
                      Not applicable. This check runs automatically for YOLO
                      datasets.
                    </p>
                  )}
                </Panel>
              )}

              {/* CLEAN DATASET */}
              {tab === "Clean Dataset" && (
                <Panel className="p-6">
                  <div>
                    <b className="text-lg text-white">
                      Download cleaned dataset
                    </b>

                    <p className="mt-2 text-sm leading-6 text-slate-400">
                      MLReady automatically creates a separate cleaned copy.
                      No image previews or manual file selection.
                    </p>
                  </div>

                  <div className="mt-6 grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
                    {[
                      [
                        cleaning?.exact_duplicate_extra_files ?? 0,
                        "Extra exact duplicates",
                      ],
                      [
                        cleaning?.clearly_blurry_images ?? 0,
                        "Clearly blurry images",
                      ],
                      [
                        cleaning?.corrupted_images ?? 0,
                        "Corrupted images",
                      ],
                      [
                        cleaning?.images_to_keep ?? 0,
                        "Images expected to remain",
                      ],
                    ].map((x: any) => (
                      <div
                        key={x[1]}
                        className="rounded-xl border border-[#263b52] bg-[#0b1a2c] p-4"
                      >
                        <div className="text-2xl font-bold text-white">
                          {x[0]}
                        </div>
                        <div className="mt-2 text-xs text-slate-400">
                          {x[1]}
                        </div>
                      </div>
                    ))}
                  </div>

                  <div className="mt-5 rounded-xl border border-[#263b52] bg-[#0b1a2c] p-4">
                    <div className="text-sm font-semibold text-white">
                      Cleaning rules
                    </div>

                    <ul className="mt-3 space-y-2 text-xs leading-5 text-slate-400">
                      <li>• Keep one copy from each exact-pixel duplicate group.</li>
                      <li>• Exclude additional exact duplicate copies.</li>
                      <li>• Exclude only conservatively detected clear-blur images.</li>
                      <li>• Exclude corrupted or unreadable images.</li>
                      <li>• Preserve folder structure and matching YOLO labels.</li>
                    </ul>
                  </div>

                  {exportError && (
                    <p className="mt-3 text-sm text-rose-300">
                      {exportError}
                    </p>
                  )}

                  <button
                    disabled={exporting}
                    onClick={exportCleaned}
                    className="mt-5 inline-flex items-center gap-2 rounded-xl bg-[#00c2d7] px-5 py-3 text-sm font-bold text-[#071426] transition hover:bg-[#35d5e5] disabled:opacity-50"
                  >
                    {exporting
                      ? "Creating cleaned ZIP..."
                      : "Download cleaned dataset ZIP"}
                    <ArrowRight size={16} />
                  </button>

                  <p className="mt-3 text-[11px] text-slate-500">
                    The original dataset is never modified. Cleaning decisions
                    are recorded in the ZIP audit log.
                  </p>
                </Panel>
              )}
            </div>
          )}

          {/* FOOTER */}
          <footer className="mt-12 border-t border-[#263b52] py-5 text-center text-[11px] text-slate-500">
            MLReady · Image Dataset Quality & Readiness · Original datasets are
            not modified
          </footer>
        </section>
      </div>
    </main>
  );
}
