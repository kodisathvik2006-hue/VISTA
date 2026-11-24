/**
 * ZoneDrawingCanvas — Interactive polygon zone drawing overlay for NEUROVISION.
 *
 * Renders a canvas on top of the video preview frame. The investigator clicks
 * to place polygon vertices, double-clicks (or presses Enter) to close the
 * polygon, and can undo the last vertex, edit/rename an existing zone, delete a
 * zone, or clear all.
 *
 * COORDINATE CONTRACT
 * -------------------
 * All points stored externally are **normalized** (0.0–1.0) relative to the
 * actual video frame dimensions (width × height), not the canvas DOM element.
 *
 * The canvas DOM element may be smaller than the video frame (object-contain
 * letterboxing). The component detects the actual rendered image bounds inside
 * the letterbox and maps mouse positions to frame-relative normalized coords.
 *
 * Example: a 1920×1080 frame shown in a 640×360 canvas.
 *   • A click at canvas (320, 180) maps to frame (960, 540) → normalized (0.5, 0.5)
 *
 * Zone type colors:
 *   restricted  → red   #ef4444
 *   observation → cyan  #22d3ee
 *   entry       → green #22c55e
 *   exit        → amber #f59e0b
 */

import { useCallback, useEffect, useRef, useState } from "react";
import type { ZonePolygon } from "../types/api";

// ─── Types ───────────────────────────────────────────────────────────────────

export type ZoneType = "restricted" | "observation" | "entry" | "exit";

export interface DrawnZone {
  zone_id: string;
  name: string;
  zone_type: ZoneType;
  /** Normalized [0..1] points [[x,y], ...] */
  points: [number, number][];
  is_restricted: boolean;
}

interface InProgressZone {
  points: [number, number][]; // normalized
  pointerNorm: [number, number] | null; // cursor position (for live preview)
}

const ZONE_COLORS: Record<ZoneType, { stroke: string; fill: string; badgeBg: string; badgeText: string }> = {
  restricted: { stroke: "#ef4444", fill: "rgba(239,68,68,0.20)", badgeBg: "bg-red-500/15", badgeText: "text-red-400" },
  observation: { stroke: "#22d3ee", fill: "rgba(34,211,238,0.15)", badgeBg: "bg-cyan-500/15", badgeText: "text-cyan-400" },
  entry: { stroke: "#22c55e", fill: "rgba(34,197,94,0.18)", badgeBg: "bg-green-500/15", badgeText: "text-green-400" },
  exit: { stroke: "#f59e0b", fill: "rgba(245,158,11,0.18)", badgeBg: "bg-amber-500/15", badgeText: "text-amber-400" },
};

const ZONE_TYPE_LABELS: Record<ZoneType, string> = {
  restricted: "Restricted Zone",
  observation: "Observation Zone",
  entry: "Entry Zone",
  exit: "Exit Zone",
};

function zoneToPolygon(z: DrawnZone): ZonePolygon {
  return {
    zone_id: z.zone_id,
    name: z.name,
    points: z.points,
    is_restricted: z.is_restricted,
  };
}

// ─── Coordinate Helpers ───────────────────────────────────────────────────────

/** Returns the actual rendered image bounds within an object-contain container. */
function getImageBoundsInCanvas(
  canvasW: number,
  canvasH: number,
  videoW: number,
  videoH: number,
): { imgX: number; imgY: number; imgW: number; imgH: number } {
  const videoAspect = videoW / videoH;
  const canvasAspect = canvasW / canvasH;
  let imgW: number, imgH: number, imgX: number, imgY: number;
  if (videoAspect > canvasAspect) {
    // Video is wider than canvas → letterbox bars top/bottom
    imgW = canvasW;
    imgH = canvasW / videoAspect;
    imgX = 0;
    imgY = (canvasH - imgH) / 2;
  } else {
    // Video is taller than canvas → pillarbox bars left/right
    imgH = canvasH;
    imgW = canvasH * videoAspect;
    imgX = (canvasW - imgW) / 2;
    imgY = 0;
  }
  return { imgX, imgY, imgW, imgH };
}

/** Convert canvas physical pixel (cx, cy) → normalized frame coords [0..1]. Returns null if outside image. */
function canvasToNorm(
  cx: number,
  cy: number,
  bounds: ReturnType<typeof getImageBoundsInCanvas>,
): [number, number] | null {
  const { imgX, imgY, imgW, imgH } = bounds;
  const relX = cx - imgX;
  const relY = cy - imgY;
  if (relX < 0 || relY < 0 || relX > imgW || relY > imgH) return null;
  return [
    Math.max(0, Math.min(1, relX / imgW)),
    Math.max(0, Math.min(1, relY / imgH)),
  ];
}

/** Convert normalized [0..1] → canvas physical pixel coords. */
function normToCanvas(
  nx: number,
  ny: number,
  bounds: ReturnType<typeof getImageBoundsInCanvas>,
): [number, number] {
  return [bounds.imgX + nx * bounds.imgW, bounds.imgY + ny * bounds.imgH];
}

let _zoneIdCounter = 1;
function nextZoneId(): string {
  return `zone_${Date.now()}_${_zoneIdCounter++}`;
}

// ─── Main Component ───────────────────────────────────────────────────────────

interface ZoneDrawingCanvasProps {
  /** URL of the preview image (frame 0) */
  previewSrc: string;
  /** Actual video frame width in pixels */
  videoWidth: number;
  /** Actual video frame height in pixels */
  videoHeight: number;
  /** Called whenever the list of finished zones changes */
  onZonesChange: (zones: ZonePolygon[]) => void;
}

export default function ZoneDrawingCanvas({
  previewSrc,
  videoWidth,
  videoHeight,
  onZonesChange,
}: ZoneDrawingCanvasProps) {
  const containerRef = useRef<HTMLDivElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const imgRef = useRef<HTMLImageElement | null>(null);
  const imgLoadedRef = useRef(false);

  const [finishedZones, setFinishedZones] = useState<DrawnZone[]>([]);
  const [inProgress, setInProgress] = useState<InProgressZone | null>(null);
  const [isDrawing, setIsDrawing] = useState(false);

  // New-zone form state
  const [newZoneName, setNewZoneName] = useState("");
  const [newZoneType, setNewZoneType] = useState<ZoneType>("restricted");
  const [pendingPoints, setPendingPoints] = useState<[number, number][]>([]);
  const [confirmingZone, setConfirmingZone] = useState(false); // show save form
  const [validationMsg, setValidationMsg] = useState<string | null>(null);
  const [clearConfirm, setClearConfirm] = useState(false);

  // Editing existing zone state
  const [editingZoneId, setEditingZoneId] = useState<string | null>(null);
  const [editZoneName, setEditZoneName] = useState("");
  const [editZoneType, setEditZoneType] = useState<ZoneType>("restricted");
  const [hoveredZoneId, setHoveredZoneId] = useState<string | null>(null);

  // ── notify parent whenever finished zones change ──────────────────────────
  useEffect(() => {
    onZonesChange(finishedZones.map(zoneToPolygon));
  }, [finishedZones, onZonesChange]);

  // ── Load image and store ref ──────────────────────────────────────────────
  useEffect(() => {
    imgLoadedRef.current = false;
    const img = new Image();
    img.onload = () => {
      imgRef.current = img;
      imgLoadedRef.current = true;
      redraw();
    };
    img.src = previewSrc;
  }, [previewSrc]);

  // ── Canvas resize observer ────────────────────────────────────────────────
  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const obs = new ResizeObserver(() => redraw());
    obs.observe(el);
    return () => obs.disconnect();
  }, []);

  // ── Redraw whenever relevant state changes ────────────────────────────────
  useEffect(() => {
    redraw();
  }, [finishedZones, inProgress, hoveredZoneId, editingZoneId]);

  function getBounds(): ReturnType<typeof getImageBoundsInCanvas> | null {
    const canvas = canvasRef.current;
    if (!canvas) return null;
    return getImageBoundsInCanvas(
      canvas.width,
      canvas.height,
      videoWidth,
      videoHeight,
    );
  }

  function redraw() {
    const canvas = canvasRef.current;
    const ctx = canvas?.getContext("2d");
    if (!canvas || !ctx) return;

    // Sync canvas buffer size to DOM container client size
    const container = containerRef.current;
    if (container) {
      canvas.width = container.clientWidth;
      canvas.height = container.clientHeight;
    }

    ctx.clearRect(0, 0, canvas.width, canvas.height);

    // Draw background video preview frame
    if (imgRef.current && imgLoadedRef.current) {
      const b = getImageBoundsInCanvas(
        canvas.width,
        canvas.height,
        videoWidth,
        videoHeight,
      );
      ctx.drawImage(imgRef.current, b.imgX, b.imgY, b.imgW, b.imgH);
    }

    const bounds = getBounds();
    if (!bounds) return;

    // Draw finished zones
    for (const zone of finishedZones) {
      if (zone.points.length < 3) continue;
      const colors = ZONE_COLORS[zone.zone_type];
      const isFocused = zone.zone_id === hoveredZoneId || zone.zone_id === editingZoneId;
      const canvasPts = zone.points.map(([nx, ny]) =>
        normToCanvas(nx, ny, bounds),
      );

      ctx.beginPath();
      ctx.moveTo(canvasPts[0][0], canvasPts[0][1]);
      for (let i = 1; i < canvasPts.length; i++) {
        ctx.lineTo(canvasPts[i][0], canvasPts[i][1]);
      }
      ctx.closePath();

      ctx.fillStyle = isFocused ? colors.fill.replace("0.1", "0.35").replace("0.2", "0.4") : colors.fill;
      ctx.fill();

      ctx.strokeStyle = colors.stroke;
      ctx.lineWidth = isFocused ? 3 : 2;
      ctx.stroke();

      // Draw vertex markers on hover/edit
      if (isFocused) {
        for (const [cpx, cpy] of canvasPts) {
          ctx.beginPath();
          ctx.arc(cpx, cpy, 4, 0, Math.PI * 2);
          ctx.fillStyle = colors.stroke;
          ctx.fill();
          ctx.strokeStyle = "#ffffff";
          ctx.lineWidth = 1;
          ctx.stroke();
        }
      }

      // Zone name label at polygon centroid
      const cx = canvasPts.reduce((s, p) => s + p[0], 0) / canvasPts.length;
      const cy = canvasPts.reduce((s, p) => s + p[1], 0) / canvasPts.length;

      ctx.font = "bold 11px 'IBM Plex Sans', monospace";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";

      // Shadow stroke for clarity over complex video backgrounds
      ctx.strokeStyle = "rgba(0,0,0,0.8)";
      ctx.lineWidth = 3;
      ctx.strokeText(zone.name, cx, cy);

      ctx.fillStyle = isFocused ? "#ffffff" : colors.stroke;
      ctx.fillText(zone.name, cx, cy);
    }

    // Draw in-progress polygon
    if (inProgress && inProgress.points.length > 0) {
      const pts = inProgress.points.map(([nx, ny]) =>
        normToCanvas(nx, ny, bounds),
      );

      ctx.beginPath();
      ctx.moveTo(pts[0][0], pts[0][1]);
      for (let i = 1; i < pts.length; i++) {
        ctx.lineTo(pts[i][0], pts[i][1]);
      }

      // Live cursor preview line
      if (inProgress.pointerNorm) {
        const [px, py] = normToCanvas(
          inProgress.pointerNorm[0],
          inProgress.pointerNorm[1],
          bounds,
        );
        ctx.lineTo(px, py);
      }

      ctx.strokeStyle = "#facc15";
      ctx.lineWidth = 2;
      ctx.setLineDash([6, 3]);
      ctx.stroke();
      ctx.setLineDash([]);

      // Draw vertex circles
      for (const [cpx, cpy] of pts) {
        ctx.beginPath();
        ctx.arc(cpx, cpy, 5, 0, Math.PI * 2);
        ctx.fillStyle = "#facc15";
        ctx.fill();
        ctx.strokeStyle = "#000000";
        ctx.lineWidth = 1;
        ctx.stroke();
      }

      // Snap indicator on first point (hint for polygon closure)
      if (pts.length >= 3 && inProgress.pointerNorm) {
        const [fp0, fp1] = pts[0];
        const [pp0, pp1] = normToCanvas(
          inProgress.pointerNorm[0],
          inProgress.pointerNorm[1],
          bounds,
        );
        const dist = Math.hypot(fp0 - pp0, fp1 - pp1);
        if (dist < 18) {
          ctx.beginPath();
          ctx.arc(fp0, fp1, 10, 0, Math.PI * 2);
          ctx.strokeStyle = "#22c55e";
          ctx.lineWidth = 2;
          ctx.stroke();
        }
      }
    }
  }

  // ── Pointer event helpers ─────────────────────────────────────────────────

  function getCanvasPoint(e: React.MouseEvent<HTMLCanvasElement>): [number, number] {
    const canvas = canvasRef.current!;
    const rect = canvas.getBoundingClientRect();
    const scaleX = canvas.width / rect.width;
    const scaleY = canvas.height / rect.height;
    return [
      (e.clientX - rect.left) * scaleX,
      (e.clientY - rect.top) * scaleY,
    ];
  }

  function handleCanvasMouseMove(e: React.MouseEvent<HTMLCanvasElement>) {
    if (!isDrawing || !inProgress) return;
    const bounds = getBounds();
    if (!bounds) return;
    const [cx, cy] = getCanvasPoint(e);
    const norm = canvasToNorm(cx, cy, bounds);
    setInProgress((prev) =>
      prev ? { ...prev, pointerNorm: norm } : prev,
    );
  }

  function handleCanvasClick(e: React.MouseEvent<HTMLCanvasElement>) {
    if (!isDrawing) return;
    const bounds = getBounds();
    if (!bounds) return;
    const [cx, cy] = getCanvasPoint(e);
    const norm = canvasToNorm(cx, cy, bounds);
    if (!norm) return;

    // Check snap-to-close: if cursor near first point and we already have ≥3 pts
    const currentPts = inProgress?.points ?? [];
    if (currentPts.length >= 3) {
      const [fp0, fp1] = normToCanvas(
        currentPts[0][0],
        currentPts[0][1],
        bounds,
      );
      const dist = Math.hypot(fp0 - cx, fp1 - cy);
      if (dist < 18) {
        closePolygon();
        return;
      }
    }

    setInProgress((prev) => ({
      points: [...(prev?.points ?? []), norm],
      pointerNorm: norm,
    }));
  }

  function handleCanvasDblClick() {
    if (!isDrawing) return;
    closePolygon();
  }

  function closePolygon() {
    const pts = inProgress?.points ?? [];
    if (pts.length < 3) {
      setValidationMsg("⚠ A polygon requires at least 3 vertices. Keep clicking on the frame to add more points.");
      return;
    }
    setValidationMsg(null);
    setPendingPoints(pts);
    setIsDrawing(false);
    setInProgress(null);
    setConfirmingZone(true);
    setNewZoneName(`Zone ${finishedZones.length + 1}`);
  }

  function handleConfirmZone() {
    const name = newZoneName.trim();
    if (!name) {
      setValidationMsg("⚠ Zone name cannot be empty.");
      return;
    }
    if (pendingPoints.length < 3) {
      setValidationMsg("⚠ Polygon has fewer than 3 vertices.");
      return;
    }
    setValidationMsg(null);
    const zone: DrawnZone = {
      zone_id: nextZoneId(),
      name,
      zone_type: newZoneType,
      points: pendingPoints,
      is_restricted: newZoneType === "restricted",
    };
    setFinishedZones((prev) => [...prev, zone]);
    setConfirmingZone(false);
    setPendingPoints([]);
    setNewZoneName("");
  }

  function handleDiscardPending() {
    setConfirmingZone(false);
    setPendingPoints([]);
    setValidationMsg(null);
  }

  function handleStartDrawing() {
    if (confirmingZone) return;
    setIsDrawing(true);
    setInProgress({ points: [], pointerNorm: null });
    setValidationMsg(null);
  }

  function handleUndoLastPoint() {
    if (!inProgress || inProgress.points.length === 0) return;
    setInProgress((prev) =>
      prev
        ? { ...prev, points: prev.points.slice(0, -1) }
        : prev,
    );
  }

  function handleCancelDrawing() {
    setIsDrawing(false);
    setInProgress(null);
    setValidationMsg(null);
  }

  function handleDeleteZone(zoneId: string) {
    setFinishedZones((prev) => prev.filter((z) => z.zone_id !== zoneId));
    if (editingZoneId === zoneId) {
      setEditingZoneId(null);
    }
  }

  function handleClearAll() {
    if (!clearConfirm) {
      setClearConfirm(true);
      return;
    }
    setFinishedZones([]);
    setInProgress(null);
    setIsDrawing(false);
    setConfirmingZone(false);
    setPendingPoints([]);
    setEditingZoneId(null);
    setClearConfirm(false);
    setValidationMsg(null);
  }

  // Editing methods
  function handleStartEditZone(zone: DrawnZone) {
    setEditingZoneId(zone.zone_id);
    setEditZoneName(zone.name);
    setEditZoneType(zone.zone_type);
    setValidationMsg(null);
  }

  function handleSaveEditZone() {
    if (!editingZoneId) return;
    const trimmed = editZoneName.trim();
    if (!trimmed) {
      setValidationMsg("⚠ Zone name cannot be empty.");
      return;
    }
    setFinishedZones((prev) =>
      prev.map((z) =>
        z.zone_id === editingZoneId
          ? {
              ...z,
              name: trimmed,
              zone_type: editZoneType,
              is_restricted: editZoneType === "restricted",
            }
          : z,
      ),
    );
    setEditingZoneId(null);
    setValidationMsg(null);
  }

  function handleCancelEditZone() {
    setEditingZoneId(null);
    setValidationMsg(null);
  }

  const handleKeyDown = useCallback(
    (e: KeyboardEvent) => {
      if (e.key === "Enter" && isDrawing) closePolygon();
      if (e.key === "Escape") {
        handleCancelDrawing();
        setConfirmingZone(false);
        setPendingPoints([]);
        setEditingZoneId(null);
      }
      if ((e.key === "z" || e.key === "Z") && (e.ctrlKey || e.metaKey) && isDrawing) {
        e.preventDefault();
        handleUndoLastPoint();
      }
    },
    [isDrawing, inProgress],
  );

  useEffect(() => {
    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [handleKeyDown]);

  // ── Render ────────────────────────────────────────────────────────────────

  return (
    <div className="space-y-4">
      {/* Action Toolbar */}
      <div className="flex flex-wrap items-center gap-2">
        {!isDrawing && !confirmingZone && (
          <button
            type="button"
            onClick={handleStartDrawing}
            className="rounded-lg bg-accent-500 px-4 py-2 text-xs font-bold text-ink-950 hover:bg-accent-400 transition shadow-sm"
          >
            + Draw Zone
          </button>
        )}
        {isDrawing && (
          <>
            <span className="text-xs text-yellow-400 font-mono animate-pulse">
              🖊 Drawing Zone… ({inProgress?.points.length ?? 0} vertices)
            </span>
            <button
              type="button"
              onClick={handleUndoLastPoint}
              disabled={!inProgress || inProgress.points.length === 0}
              className="rounded-lg border border-white/10 bg-ink-800 px-3 py-2 text-xs text-slate-300 hover:bg-white/10 disabled:opacity-40 transition"
            >
              ↩ Undo Last Point
            </button>
            <button
              type="button"
              onClick={closePolygon}
              disabled={!inProgress || inProgress.points.length < 3}
              className="rounded-lg border border-green-500/40 bg-green-500/10 px-3 py-2 text-xs text-green-300 hover:bg-green-500/20 disabled:opacity-40 transition font-medium"
            >
              ✓ Complete Polygon
            </button>
            <button
              type="button"
              onClick={handleCancelDrawing}
              className="rounded-lg border border-red-500/30 bg-red-500/10 px-3 py-2 text-xs text-red-300 hover:bg-red-500/20 transition"
            >
              ✕ Cancel
            </button>
          </>
        )}
        {finishedZones.length > 0 && !isDrawing && !confirmingZone && (
          <button
            type="button"
            onClick={handleClearAll}
            className={`ml-auto rounded-lg border px-3 py-2 text-xs transition ${
              clearConfirm
                ? "border-red-400 bg-red-500/20 text-red-200 font-bold"
                : "border-white/10 bg-ink-800 text-slate-400 hover:text-red-300 hover:border-red-500/30"
            }`}
          >
            {clearConfirm ? "⚠ Confirm Clear All?" : "Clear All Zones"}
          </button>
        )}
        {clearConfirm && (
          <button
            type="button"
            onClick={() => setClearConfirm(false)}
            className="rounded-lg border border-white/10 bg-ink-800 px-3 py-2 text-xs text-slate-400 hover:text-white transition"
          >
            Cancel
          </button>
        )}
      </div>

      {/* Drawing Instructions Banner */}
      {isDrawing && (
        <div className="rounded-lg border border-yellow-500/30 bg-yellow-500/10 px-3 py-2 text-xs text-yellow-200">
          <span className="font-semibold">Drawing Instructions:</span> Click on the frame below to place vertices.
          Double-click or click near the start point (●) to close. Key shortcuts: <kbd className="font-mono bg-black/30 px-1 rounded">Enter</kbd> to complete, <kbd className="font-mono bg-black/30 px-1 rounded">Ctrl+Z</kbd> to undo, <kbd className="font-mono bg-black/30 px-1 rounded">Esc</kbd> to cancel.
        </div>
      )}

      {/* Empty State Banner */}
      {!isDrawing && !confirmingZone && finishedZones.length === 0 && (
        <div className="rounded-lg border border-white/10 bg-ink-800/60 px-3 py-2 text-xs text-slate-400">
          ℹ No custom zones configured. Click <strong className="text-white">+ Draw Zone</strong> above to draw surveillance polygons on the frame.
          If no zones are drawn, the backend applies the default fallback zone (Restricted Zone Alpha in the lower quadrant).
        </div>
      )}

      {/* Validation Message */}
      {validationMsg && (
        <div className="rounded-lg border border-red-500/40 bg-red-500/10 px-3 py-2 text-xs text-red-300">
          {validationMsg}
        </div>
      )}

      {/* Interactive Video Preview Canvas */}
      <div
        ref={containerRef}
        className="relative w-full overflow-hidden rounded-xl border border-white/10 bg-black"
        style={{ aspectRatio: `${videoWidth}/${videoHeight}`, maxHeight: "380px" }}
      >
        <canvas
          ref={canvasRef}
          className={`absolute inset-0 w-full h-full ${isDrawing ? "cursor-crosshair" : "cursor-default"}`}
          onClick={handleCanvasClick}
          onMouseMove={handleCanvasMouseMove}
          onDoubleClick={handleCanvasDblClick}
        />
        <div className="absolute top-2 left-2 bg-ink-950/80 border border-white/10 rounded px-2 py-1 text-[11px] text-slate-300 font-mono pointer-events-none">
          {videoWidth}×{videoHeight} frame · {finishedZones.length} configured zone{finishedZones.length !== 1 ? "s" : ""}
        </div>
      </div>

      {/* Zone Confirmation Form (After Completing Polygon) */}
      {confirmingZone && (
        <div className="rounded-xl border border-accent-500/40 bg-ink-900 p-4 space-y-4">
          <p className="text-sm font-semibold text-white">
            Name &amp; Classify New Zone ({pendingPoints.length} vertices)
          </p>
          <div className="grid gap-4 sm:grid-cols-2">
            <div>
              <label className="text-xs uppercase tracking-wide text-slate-400">Zone Name</label>
              <input
                type="text"
                value={newZoneName}
                onChange={(e) => setNewZoneName(e.target.value)}
                onKeyDown={(e) => { if (e.key === "Enter") handleConfirmZone(); }}
                autoFocus
                placeholder="e.g. Restricted Loading Dock"
                className="mt-1.5 w-full rounded-lg bg-ink-800 border border-white/10 px-3 py-2 text-sm text-white placeholder-slate-500"
              />
            </div>
            <div>
              <label className="text-xs uppercase tracking-wide text-slate-400">Zone Type</label>
              <select
                value={newZoneType}
                onChange={(e) => setNewZoneType(e.target.value as ZoneType)}
                className="mt-1.5 w-full rounded-lg bg-ink-800 border border-white/10 px-3 py-2 text-sm text-white"
              >
                <option value="restricted">Restricted Zone (flags unauthorized entries)</option>
                <option value="observation">Observation Zone (monitors loitering &amp; stops)</option>
                <option value="entry">Entry Zone (monitors inbound perimeter crossing)</option>
                <option value="exit">Exit Zone (monitors outbound perimeter crossing)</option>
              </select>
            </div>
          </div>
          <div className="flex gap-3">
            <button
              type="button"
              onClick={handleConfirmZone}
              className="rounded-lg bg-accent-500 px-4 py-2 text-xs font-bold text-ink-950 hover:bg-accent-400 transition"
            >
              ✓ Save Zone
            </button>
            <button
              type="button"
              onClick={handleDiscardPending}
              className="rounded-lg border border-white/10 bg-ink-800 px-4 py-2 text-xs text-slate-400 hover:text-white transition"
            >
              Discard
            </button>
          </div>
        </div>
      )}

      {/* Configured Zones List */}
      {finishedZones.length > 0 && (
        <div className="space-y-2">
          <p className="text-xs uppercase tracking-wide text-slate-400 font-medium">
            Configured Zones ({finishedZones.length})
          </p>
          {finishedZones.map((zone) => {
            const colors = ZONE_COLORS[zone.zone_type];
            const isEditing = editingZoneId === zone.zone_id;

            if (isEditing) {
              return (
                <div
                  key={zone.zone_id}
                  className="rounded-lg border border-accent-500/50 bg-ink-900 p-3 space-y-3"
                >
                  <p className="text-xs font-semibold text-accent-400">Editing Zone</p>
                  <div className="grid gap-3 sm:grid-cols-2">
                    <input
                      type="text"
                      value={editZoneName}
                      onChange={(e) => setEditZoneName(e.target.value)}
                      onKeyDown={(e) => { if (e.key === "Enter") handleSaveEditZone(); }}
                      className="rounded-lg bg-ink-800 border border-white/10 px-3 py-1.5 text-xs text-white"
                      placeholder="Zone name"
                    />
                    <select
                      value={editZoneType}
                      onChange={(e) => setEditZoneType(e.target.value as ZoneType)}
                      className="rounded-lg bg-ink-800 border border-white/10 px-3 py-1.5 text-xs text-white"
                    >
                      <option value="restricted">Restricted Zone</option>
                      <option value="observation">Observation Zone</option>
                      <option value="entry">Entry Zone</option>
                      <option value="exit">Exit Zone</option>
                    </select>
                  </div>
                  <div className="flex gap-2">
                    <button
                      type="button"
                      onClick={handleSaveEditZone}
                      className="rounded bg-accent-500 px-3 py-1 text-xs font-bold text-ink-950 hover:bg-accent-400 transition"
                    >
                      Save Changes
                    </button>
                    <button
                      type="button"
                      onClick={handleCancelEditZone}
                      className="rounded border border-white/10 bg-ink-800 px-3 py-1 text-xs text-slate-400 hover:text-white transition"
                    >
                      Cancel
                    </button>
                  </div>
                </div>
              );
            }

            return (
              <div
                key={zone.zone_id}
                onMouseEnter={() => setHoveredZoneId(zone.zone_id)}
                onMouseLeave={() => setHoveredZoneId(null)}
                className={`flex items-center justify-between rounded-lg border px-4 py-3 transition ${
                  hoveredZoneId === zone.zone_id
                    ? "border-accent-400/50 bg-ink-800/90 shadow-sm"
                    : "border-white/10 bg-ink-800/60"
                }`}
              >
                <div className="flex items-center gap-3">
                  <span
                    className="inline-block h-3.5 w-3.5 rounded-sm flex-shrink-0"
                    style={{ backgroundColor: colors.stroke }}
                  />
                  <div>
                    <div className="flex items-center gap-2">
                      <p className="text-sm font-semibold text-white">{zone.name}</p>
                      <span className={`rounded px-1.5 py-0.5 text-[10px] font-medium uppercase ${colors.badgeBg} ${colors.badgeText}`}>
                        {ZONE_TYPE_LABELS[zone.zone_type]}
                      </span>
                    </div>
                    <p className="text-xs text-slate-400 mt-0.5">
                      {zone.points.length} vertices ·{" "}
                      {zone.is_restricted ? (
                        <span className="text-red-400">Restricted Perimeter</span>
                      ) : (
                        <span className="text-cyan-400">Monitored Area</span>
                      )}
                    </p>
                  </div>
                </div>
                <div className="flex items-center gap-2">
                  <button
                    type="button"
                    onClick={() => handleStartEditZone(zone)}
                    className="rounded border border-white/10 bg-ink-800 px-2.5 py-1 text-xs text-slate-300 hover:bg-white/10 transition"
                  >
                    Edit
                  </button>
                  <button
                    type="button"
                    onClick={() => handleDeleteZone(zone.zone_id)}
                    className="rounded border border-red-500/20 bg-red-500/10 px-2.5 py-1 text-xs text-red-400 hover:bg-red-500/20 transition"
                  >
                    Delete
                  </button>
                </div>
              </div>
            );
          })}
        </div>
      )}

      {/* Normalized Coordinate Telemetry Readout */}
      {finishedZones.length > 0 && (
        <details className="text-xs">
          <summary className="cursor-pointer text-slate-500 hover:text-slate-300 transition">
            View Normalized Coordinates Payload ({finishedZones.length} polygon{finishedZones.length !== 1 ? "s" : ""})
          </summary>
          <pre className="mt-2 overflow-x-auto rounded-lg bg-ink-950 p-3 text-slate-400 text-[11px] font-mono border border-white/5">
            {JSON.stringify(
              finishedZones.map((z) => ({
                zone_id: z.zone_id,
                name: z.name,
                is_restricted: z.is_restricted,
                points: z.points.map(([x, y]) => [+x.toFixed(4), +y.toFixed(4)]),
              })),
              null,
              2,
            )}
          </pre>
        </details>
      )}
    </div>
  );
}
