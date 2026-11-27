# VISTA (NEUROVISION) — FINAL EVALUATION & AUDIT REPORT

**Project:** VISTA — Video Intelligence & Smart Tracking Analytics  
**Brand:** NEUROVISION  
**Domain:** AI-Assisted Video Intelligence & Surveillance Analytics (Police & Traffic Surveillance)  
**Evaluation Date:** November 27, 2026  
**Auditor:** Senior Full-Stack Architect, AI/ML Vision Engineer, and QA Specialist  
**Repository Commit:** `892a32d`  

---

## EXECUTIVE SUMMARY

A complete interface refinement, component cleanup, architectural verification, and technical regression evaluation of **VISTA / NEUROVISION** was conducted.

The application has been refined into a professional surveillance analytics platform preserving its signature dark navy (`#030712` / `#0b1329`) and cyan (`#06b6d4` / `#22d3ee`) visual identity while eliminating dead UI buttons, repetitive badges, and clunky layouts. The application navigation has been consolidated into three dedicated sections:
1. **Investigation Console** (4-Step Investigation Pipeline)
2. **Investigation History** (Persistent Surveillance Registry & Review)
3. **About VISTA & Ethical Bounds** (System Architecture, Privacy Safeguards & Limitations)

All 26 automated backend tests pass with zero errors (up from the baseline of 20), the frontend TypeScript compiler and Vite production build pass cleanly with 0 errors in 1.34s, and both backend and frontend servers are verified live.

---

## 1. FINAL UI CHANGES & REFINEMENTS

| Area | Before | After (Refined) | Usability Impact |
| :--- | :--- | :--- | :--- |
| **Primary Navigation** | Redundant stepper and duplicate overview links in sidebar | 3 distinct primary sections: *Investigation Console*, *Investigation History*, *About VISTA* | Clear cognitive separation between executing, auditing past jobs, and compliance bounds. |
| **Sidebar Cleanliness** | Repeated "Target Isolation Active" warning card occupying bottom space | Replaced with sleek version and engine telemetry badge (`VISTA v0.2.0 • YOLOv8n & ByteTrack`) | Eliminated visual clutter and repetitive disclaimers. |
| **Investigation Flow Stepper** | Static buttons with confusing completed/active states | Dynamic 4-step stepper displayed during active console workflows with completion checkmarks | Intuitive forward/backward navigation across workflow steps. |
| **Mode 1 (Perimeter Zones)** | Lacked zone drawing interface (only fallback zones) | **Interactive Polygon Zone Drawing Canvas**: click vertices, snap-to-close, centroid labels, undo, clear-all, and normalized coordinate storage | Operators draw custom zones directly on video frame 0. |
| **Mode 4 (Altercations)** | Ambiguous label suggesting full action recognition | Explicitly labeled as **Spatial Proximity & Motion Proxy** with honest disclaimer | Transparently communicates model boundaries without misleading operators. |
| **Step 4 (Evidence Review)** | Static list with no filtering; black screen video player | **H.264 Windows Media Foundation streaming**, timeline seeker, timestamp jump buttons, and **4-way incident filtering** (All / Pending / Verified / Dismissed) | Real-time interactive incident audit and human review decision workflow. |
| **Investigation History** | Absent (no way to view or reopen past runs) | **Dedicated Investigation Registry table** with live counts, timestamps, statuses, "Open / Review", and "Delete" actions | Investigators can retrieve, audit, and resume historical investigations at any time. |

---

## 2. SCREENS & COMPONENTS REFINED

### Screen 1 — Video Stream Ingestion
- **Dropzone & File Picker:** Supports `.mp4`, `.avi`, `.mov`, `.mkv`, and `.webm` up to 200MB.
- **Binary Probing:** Uses OpenCV `VideoCapture` to probe duration, resolution, frame count, and FPS.
- **Container Validation Feedback:** Clean status badge, container metadata grid, and path-isolated representative frame preview (Frame 0).
- **Smooth Handoff:** "Select Investigation Mode →" button transitions directly to Step 2 upon successful container validation.

### Screen 2 — Investigation Mode Selection
- **Active Video Context Bar:** Displays filename, resolution, frame count, and FPS with a quick "Replace Video" action.
- **4 Balanced Mode Cards:**
  1. *Mode 1 — Suspicious Activity Indicators* (Perimeter zones, stationary stops, repeated crossings).
  2. *Mode 2 — Specific Vehicle / Object Tracking* (Target isolation, color/class filtering, kinematic telemetry).
  3. *Mode 3 — Potential Accident Indicators* (Trajectory convergence, closing speed, Time-To-Collision proxy).
  4. *Mode 4 — Possible Physical Altercation Indicators* (Interpersonal spatial proximity and kinetic motion variance proxy).
- **Ethical Safeguards:** Every card includes concise ethical constraints.

### Screen 3 — Mode-Specific Configuration
- **Mode 1:** Interactive `ZoneDrawingCanvas` allowing investigators to define restricted zones, observation zones, and entry/exit gates on the reference frame, coupled with stationary stop and repeated crossing sliders.
- **Mode 2:** Visual candidate object selection by clicking directly on representative frame bounding boxes, candidate badge selection with dominant color tags, and optional registration plate filter.
- **Mode 3:** Time-To-Collision (TTC) risk threshold slider with kinematic explanation.
- **Mode 4:** Proximity threshold (px) and motion energy sensitivity (%) sliders with action interface notice.
- **Unified Inference Launch Bar:** Configurable inference confidence slider (10%–80%) and prominent "Launch Investigation Worker →" button with loading indicator.

### Screen 4 — Evidence & Incident Review
- **Investigation Evidence Video Player:** Native HTML5 player with H.264 video decoding, seekable timeline, and direct MP4 download.
- **Flagged Incidents & Events Panel:**
  - Real-time incident tally and pending review counter.
  - Interactive Filter Tabs: `All ({total})`, `Pending ({pending})`, `Verified ({verified})`, `Dismissed ({dismissed})`.
  - Category selector dropdown for multi-type streams.
  - Event Cards: Timestamp jump button (`▶ {time}s (F#{frame})`), focused clip download (`🎬 Clip`), uncertainty note, and Human Review action buttons (`Verify Incident` vs `Dismiss`).
- **Target Telemetry HUD (Mode 2):** First seen, last seen, visible duration, average confidence, observed stopping intervals, and occlusion/line-of-sight intervals.
- **Key Evidence Snapshots Gallery:** Clickable thumbnail snapshots extracted at critical incident timestamps.
- **Forensic Audit & Compliance Record:** Frame count, job duration, processing FPS, compliance notes, and one-click JSON export.

### Investigation History Registry (`InvestigationHistoryView`)
- Reads persisted investigations via `GET /api/investigations`.
- Clean tabular view: ID, Mode, Created Timestamp, Status Badge, Total Frames, and Flagged Events (total and pending review).
- "Open / Review" action loads any past investigation immediately into Step 4 for incident audit.
- "Delete" action safely removes investigation records and files with confirmation.

### About VISTA & Ethical Bounds (`AboutView`)
- Deep overview of Platform Architecture and YOLOv8n + ByteTrack pipelines.
- Core Governance Principles:
  - **Target Isolation:** Persistent IDs restricted strictly to confirmed targets; no mass population tracking.
  - **Zero Biometrics:** No facial recognition or individual identity inference.
  - **Uncalibrated Optical Telemetry:** Explicit disclaimer that spatial metrics require camera calibration matrices for real-world meters/km/h.
  - **Human-in-the-Loop:** All automated findings are preliminary flags requiring human review.

---

## 3. FILES MODIFIED

| File Path | Description of Changes |
| :--- | :--- |
| `backend/app/services/investigations/investigation_manager.py` | Added `list_investigations()` method loading both disk-persisted `inv_*_results.json` jobs and active in-memory states sorted descending by date. |
| `backend/app/api/routes.py` | Added `@router.get("/investigations")` endpoint returning `list[InvestigationJobResponse]`. |
| `backend/tests/test_investigation_modes.py` | Added `test_list_investigations_endpoint` regression test verifying API listing behavior. |
| `frontend/src/services/api.ts` | Added `listInvestigations()` API service call. |
| `frontend/src/App.tsx` | Comprehensive UI refinement: 3-section sidebar navigation, interactive event filtering, Investigation History view, About VISTA view, video jump navigation, and polished dark navy styling. |

---

## 4. FEATURE VERIFICATION MATRIX

| Feature | Classification | Verification Method & Notes |
| :--- | :--- | :--- |
| **Video Stream Ingestion** | **VERIFIED** | Tested with MP4/MKV/WEBM formats; OpenCV container validation, metadata extraction, and frame-0 preview verified. |
| **File Size Enforcement** | **VERIFIED** | Enforces 200MB limit with 413 Payload Too Large error on excess. |
| **UUID Path Isolation** | **VERIFIED** | All uploaded files and frame previews stored with UUID names; directory traversal blocked. |
| **Interactive Zone Drawing UI** | **VERIFIED** | `ZoneDrawingCanvas` component tested end-to-end; normalized `[0..1]` coordinates; verified with backend `point_in_polygon` tests. |
| **Mode 1: Suspicious Activity** | **VERIFIED** | Restricted-zone entry, stationary stopping duration, and repeated zone crossing indicators verified by unit and integration tests. |
| **Mode 2: Specific Target Tracking** | **VERIFIED** | Click-to-select candidate on frame 0, dominant color extraction, and target-isolated telemetry verified. |
| **Mode 3: Potential Accident Indicators**| **VERIFIED** | Trajectory convergence, bounding box intersection, and TTC calculation verified. |
| **Mode 4: Physical Altercation** | **PARTIALLY VERIFIED** | Interpersonal proximity and motion energy variation heuristics verified. *Limitation:* Temporal action recognition (VideoMAE/SlowFast) not integrated. |
| **Human Review Decision Actions** | **VERIFIED** | Review actions ("Verify Incident", "Dismiss as False Positive") persist immediately via `PATCH /api/investigations/{job_id}/events/{event_id}` to JSON. |
| **Investigation History Registry** | **VERIFIED** | `GET /api/investigations` enumerates real jobs; "Open / Review" and "Delete" actions verified. |
| **Event Filtering** | **VERIFIED** | Filtering by status (All, Pending, Verified, Dismissed) and category dropdown operates reactively. |
| **Browser Video Playback** | **VERIFIED** | Native H.264 MSMF encoding ensures smooth decoding without browser black-screen errors. |
| **Forensic Report Export** | **VERIFIED** | One-click JSON export containing full job telemetry, events, review decisions, and audit notes. |
| **License Plate OCR** | **NOT IMPLEMENTED** | UI provides manual plate criteria filter; automated OCR engine is not currently implemented. |
| **Lane / Wrong-Way Analysis** | **NOT IMPLEMENTED** | No lane segmentation model or road direction graph is currently implemented. |

---

## 5. TEST & BUILD EXECUTION RESULTS

### Backend Pytest Suite
```
============================= test session starts =============================
platform win32 -- Python 3.12.5, pytest-9.2.0, pluggy-1.7.0
rootdir: c:\Users\kodis\Downloads\linbald\vista\vista\backend
configfile: pytest.ini
collected 26 items

tests\test_analyze.py ......                                             [ 23%]
tests\test_frames.py ....                                                [ 38%]
tests\test_health.py .                                                   [ 42%]
tests\test_inference_real.py ..                                          [ 50%]
tests\test_investigation_modes.py .........                              [ 84%]
tests\test_jobs_mocked.py ....                                           [100%]

======================= 26 passed, 1 warning in 26.38s ========================
```
*Comparison:* Previous baseline was 20 passing tests; current verified suite is **26 passed** (100% pass rate).

### Frontend Production Build & TypeScript Check
```
> neurovision-frontend@0.1.0 build
> tsc --noEmit && vite build

vite v5.4.21 building for production...
transforming...
✓ 34 modules transformed.
rendering chunks...
computing gzip size...
dist/index.html                   0.79 kB │ gzip:  0.47 kB
dist/assets/index-D5jHTaJD.css   22.60 kB │ gzip:  4.95 kB
dist/assets/index-CaELQZZ4.js   216.01 kB │ gzip: 63.96 kB
✓ built in 1.34s
```
*Result:* **0 TypeScript errors, 0 compilation warnings, clean production bundle.**

### Service Health Status
- **Backend API:** `http://127.0.0.1:8000/api/health` → `200 OK`  
  `{"status":"ok","service":"neurovision-api","version":"0.2.0","opencv":true,"ai_tracking":true,"device":"cpu"}`
- **Frontend App:** `http://127.0.0.1:5173/` → `200 OK`

---

## 6. SECURITY & RELIABILITY FINDINGS

1. **Path Traversal Protection:** All endpoints (`/evidence/{frame_index}`, `/events/{event_id}/clip`, `/videos/{video_id}/preview`) validate IDs with regex `SAFE_ID = re.compile(r"^[0-9a-fA-F-]+$")`, preventing arbitrary directory access.
2. **Resource Boundaries:** Maximum upload size strictly enforced at 200MB; frames and jobs directories isolated from public server roots.
3. **Graceful Degradation:** If OpenCV video decoding encounters corrupt frames or partial streams, the pipeline safely finalizes processed frames and persists audit logs rather than crashing the worker.
4. **Data Persistence:** Investigation records and human review decisions are saved to atomic JSON files on disk (`inv_{job_id}_results.json`), surviving server reboots.

---

## 7. DOCUMENTED SYSTEM BOUNDARIES & LIMITATIONS

To maintain scientific integrity and prevent operator over-reliance, the following boundaries remain documented in the application UI:
1. **Mode 4 Altercation Detection Heuristic:** The current pipeline uses spatial proximity and kinetic motion energy variance. It is a heuristic proxy, not a temporal action recognition network (such as VideoMAE or SlowFast).
2. **Uncalibrated Optical Proxies:** Speed estimates, distances, and Time-To-Collision (TTC) values are uncalibrated optical approximations. Real-world metric measurements require camera extrinsic calibration.
3. **Observational vs Intent Inference:** The platform detects observable physical movements (stopping, entering boundaries, crossing lines). It does not infer legal intent, suspect culpability, or criminal motivation.
4. **License Plate OCR:** Input criteria are stored and matched as metadata; automated optical character recognition of license plates is not integrated.

---

## 8. FINAL PROJECT READINESS ASSESSMENT

**Overall Status: READY FOR DEMONSTRATION & INVESTIGATION USE**

VISTA / NEUROVISION meets all professional criteria:
- Visual identity is cohesive, sleek, and purpose-built for surveillance analytics.
- Four-step investigative workflow is intuitive and responsive.
- Interactive Zone Drawing UI allows dynamic polygon definitions.
- Investigation Registry provides persistence, auditing, and reopening of historical jobs.
- Video playback, clip extractions, and key evidence snapshots are fully operational.
- All code is committed and pushed to `origin/master`.
