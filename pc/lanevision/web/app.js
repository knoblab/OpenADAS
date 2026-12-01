import { ForwardSceneRenderer } from "/static/scene3d.js";
import { drawArOverlay } from "/static/ar_overlay.js";

const glCanvas = document.getElementById("gl-canvas");
const arCanvas = document.getElementById("ar-canvas");
const stage = document.getElementById("viewport-stage");
const pipBox = document.getElementById("pip-box");
const pipImg = document.getElementById("pip-img");

const speedValue = document.getElementById("speed-value");
const holdBadge = document.getElementById("hold-badge");
const leadBadge = document.getElementById("lead-badge");
const leadText = document.getElementById("lead-text");
const interBadge = document.getElementById("inter-badge");
const interDot = document.getElementById("inter-dot");
const interText = document.getElementById("inter-text");
const tlBadge = document.getElementById("tl-badge");
const tlText = document.getElementById("tl-text");
const laneStrip = document.getElementById("lane-strip");
const lcBadge = document.getElementById("lc-badge");
const lcText = document.getElementById("lc-text");
const mergeBadge = document.getElementById("merge-badge");
const mergeText = document.getElementById("merge-text");
const ruralBadge = document.getElementById("rural-badge");
let lastLaneStripKey = "";
const sourceLabel = document.getElementById("source-label");
const connDot = document.getElementById("conn-dot");
const diagPill = document.getElementById("diag-pill");
const videoBar = document.getElementById("video-bar");
const videoSeek = document.getElementById("video-seek");
const videoTime = document.getElementById("video-time");
const btnPlayPause = document.getElementById("btn-play-pause");

const renderer = new ForwardSceneRenderer(glCanvas);
let latestSnap = null;
let viewMode = "3d"; // "3d" | "ar" | "split"
let showPip = true;
let theme = "day";
let showDiag = true;
let isSeeking = false;

// 30 FPS Render Loop (cuts Intel Iris Xe iGPU contention with OpenVINO by 50%)
let lastRenderMs = 0;
let lastJpegB64 = null;
function frameLoop(now) {
  if (!document.hidden && (now - lastRenderMs) >= 31) {
    lastRenderMs = now;
    if (viewMode === "3d" || viewMode === "split") {
      renderer.render();
    }
    if (viewMode === "ar" || viewMode === "split") {
      drawArOverlay(arCanvas, pipImg, latestSnap, true);
    }
  }
  requestAnimationFrame(frameLoop);
}
requestAnimationFrame(frameLoop);

let sceneWs = null;
function sendViewState() {
  if (sceneWs && sceneWs.readyState === 1) {
    sceneWs.send(JSON.stringify({ view: viewMode, pip: showPip }));
  }
}

// WebSocket Scene Stream
function connectSceneWs() {
  const proto = location.protocol === "https:" ? "wss:" : "ws:";
  const ws = new WebSocket(`${proto}//${location.host}/ws/scene`);
  sceneWs = ws;
  ws.onopen = () => {
    connDot.classList.remove("warn");
    sendViewState();
  };
  ws.onclose = () => {
    connDot.classList.add("warn");
    setTimeout(connectSceneWs, 1200);
  };
  ws.onmessage = (ev) => {
    const data = JSON.parse(ev.data);
    const snap = data.snapshot;
    latestSnap = snap;
    renderer.pushSnapshot(snap);

    if (data.frame_jpeg_b64) {
      if (data.frame_jpeg_b64 !== lastJpegB64) {
        lastJpegB64 = data.frame_jpeg_b64;
        pipImg.src = `data:image/jpeg;base64,${data.frame_jpeg_b64}`;
      }
      pipBox.classList.toggle("hidden", !showPip || viewMode === "ar");
    } else {
      lastJpegB64 = null;
      pipBox.classList.add("hidden");
    }

    // HUD updates
    speedValue.textContent = Math.round(snap.speed.speed_kmh).toString();
    holdBadge.classList.toggle("visible", Boolean(snap.speed.is_hold));

    if (snap.lead_distance_m !== null && snap.lead_distance_m !== undefined) {
      leadBadge.className = `lead-badge visible ${snap.lead_proximity}`;
      leadText.textContent = `LEAD ${snap.lead_distance_m.toFixed(1)} m`;
    } else {
      leadBadge.className = "lead-badge";
    }

    const inter = snap.intersection;
    if (inter && inter.is_intersection) {
      interBadge.className = "lead-badge visible CAUTION";
      const distStr = inter.distance_m ? ` · ${inter.distance_m.toFixed(0)}m` : "";
      interText.textContent = `${inter.intersection_type.replace("_", " ")}${distStr}`;
      if (inter.traffic_light_color && inter.traffic_light_color !== "NONE") {
        interDot.style.display = "inline-block";
        interDot.style.background =
          inter.traffic_light_color === "RED" ? "#EF4444" :
          inter.traffic_light_color === "YELLOW" ? "#F59E0B" : "#10B981";
      } else {
        interDot.style.display = "none";
      }
    } else {
      interBadge.className = "lead-badge";
    }

    const tlColor = inter && inter.traffic_light_color ? inter.traffic_light_color : "NONE";
    if (tlColor !== "NONE") {
      tlBadge.className = `tl-badge visible ${tlColor}`;
      tlText.textContent = tlColor === "RED" ? "STOP" : tlColor === "YELLOW" ? "CAUTION" : "GO";
    } else {
      tlBadge.className = "tl-badge";
    }

    if (snap.ego_lane_change && snap.ego_lane_change !== "NONE") {
      lcBadge.className = "lead-badge visible";
      lcText.textContent = snap.ego_lane_change === "LEFT" ? "← LANE CHANGE" : "LANE CHANGE →";
    } else {
      lcBadge.className = "lead-badge";
    }
    ruralBadge.className = snap.is_unmarked_road ? "lead-badge visible" : "lead-badge";

    const rs = snap.road_state;
    const mAlert = rs && rs.merge_alert ? rs.merge_alert : "NONE";
    if (mAlert !== "NONE") {
      mergeBadge.className = "lead-badge visible CAUTION";
      mergeText.textContent =
        mAlert === "MERGE_RIGHT" ? "MERGE →" :
        mAlert === "MERGE_LEFT" ? "← MERGE" :
        mAlert === "SPLIT_RIGHT" ? "SPLIT →" : "← SPLIT";
    } else {
      mergeBadge.className = "lead-badge";
    }
    const stripKey = rs && !snap.is_unmarked_road && rs.total_ego_lanes > 0
      ? `${rs.total_ego_lanes}:${rs.ego_lane_index}:${rs.has_center_line}`
      : "hidden";
    if (stripKey !== lastLaneStripKey) {
      lastLaneStripKey = stripKey;
      if (stripKey === "hidden") {
        laneStrip.className = "lane-strip";
        laneStrip.innerHTML = "";
      } else {
        laneStrip.className = `lane-strip visible${rs.has_center_line ? " has-center" : ""}`;
        let html = "";
        for (let i = 1; i <= rs.total_ego_lanes; i++) {
          html += `<span class="lane-cell${i === rs.ego_lane_index ? " active" : ""}">${i}</span>`;
        }
        laneStrip.innerHTML = html;
      }
    }

    const srcMap = {
      idle: "IDLE — READY",
      demo: "DEMO HIGHWAY",
      video: "VIDEO FILE",
      webcam: "WEBCAM LIVE",
      usb_phone: data.phone_connected ? "USB PHONE LIVE" : "USB PHONE (WAITING)",
    };
    sourceLabel.textContent = srcMap[snap.diagnostics.active_source] || snap.diagnostics.active_source.toUpperCase();

    const d = snap.diagnostics;
    diagPill.textContent = `${d.pipeline_fps.toFixed(0)} FPS · YOLO ${d.yolo_ms.toFixed(1)}ms · Lane ${d.lane_ms.toFixed(1)}ms · ${d.backend}`;
    if (snap.calibration) {
      if (calAutoCal.checked) {
        calHorizon.value = snap.calibration.horizon_ratio.toFixed(2);
        document.getElementById("cal-horizon-val").textContent = snap.calibration.horizon_ratio.toFixed(2);
        calHeight.value = snap.calibration.mount_height_m.toFixed(2);
        document.getElementById("cal-height-val").textContent = snap.calibration.mount_height_m.toFixed(2);
        calHfov.value = Math.round(snap.calibration.hfov_deg);
        calHfovVal.textContent = `${Math.round(snap.calibration.hfov_deg)}°`;
      }
      if (calAutoHood.checked) {
        calHood.value = snap.calibration.hood_cutoff_ratio.toFixed(2);
        calHoodVal.textContent =
          snap.calibration.hood_cutoff_ratio < 0.96
            ? `Auto (${snap.calibration.hood_cutoff_ratio.toFixed(2)})`
            : "Auto (None)";
      }
    }

    if (data.video && data.video.loaded) {
      videoBar.classList.add("visible");
      if (!isSeeking) {
        videoSeek.value = Math.round(data.video.progress * 1000);
      }
      btnPlayPause.textContent = data.video.playing ? "Pause" : "Play";
      const fmt = (s) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;
      videoTime.textContent = `${fmt(data.video.current_s)} / ${fmt(data.video.duration_s)}`;
    } else {
      videoBar.classList.remove("visible");
    }
  };
}
connectSceneWs();

// View mode dock
document.querySelectorAll(".dock-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".dock-btn").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    viewMode = btn.dataset.view;
    stage.className = `viewport-stage ${viewMode === "ar" ? "ar-mode" : viewMode === "split" ? "split-mode" : ""}`;
    sendViewState();
  });
});

pipBox.addEventListener("click", () => {
  document.querySelector('.dock-btn[data-view="ar"]').click();
});

document.getElementById("btn-pip").addEventListener("click", (e) => {
  showPip = !showPip;
  e.target.classList.toggle("active", showPip);
  sendViewState();
});

document.getElementById("btn-theme").addEventListener("click", (e) => {
  theme = theme === "day" ? "night" : "day";
  document.body.classList.toggle("night", theme === "night");
  renderer.setTheme(theme);
  e.target.textContent = theme === "day" ? "Day" : "Night";
});

document.getElementById("btn-diag").addEventListener("click", (e) => {
  showDiag = !showDiag;
  diagPill.classList.toggle("hidden", !showDiag);
  e.target.classList.toggle("active", showDiag);
});

const drawer = document.getElementById("drawer");
document.getElementById("btn-drawer").addEventListener("click", () => {
  drawer.classList.toggle("open");
});

// Source controls
async function postJson(url, body) {
  const res = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  return res.json();
}

document.getElementById("src-idle").addEventListener("click", () => postJson("/api/source", { mode: "idle" }));
document.getElementById("src-webcam").addEventListener("click", async () => {
  const res = await postJson("/api/source", { mode: "webcam", camera_index: 0 });
  if (!res.ok) alert(res.error || "No webcam found");
});
const btnProfAcc = document.getElementById("prof-accurate");
const btnProfFast = document.getElementById("prof-fast");
btnProfAcc.addEventListener("click", async () => {
  await postJson("/api/model-profile", { profile: "accurate" });
  btnProfAcc.className = "primary-btn";
  btnProfFast.className = "secondary-btn";
});
btnProfFast.addEventListener("click", async () => {
  await postJson("/api/model-profile", { profile: "fast" });
  btnProfFast.className = "primary-btn";
  btnProfAcc.className = "secondary-btn";
});

// Video upload
const dropZone = document.getElementById("drop-zone");
const fileInput = document.getElementById("video-file-input");
const videoStatus = document.getElementById("video-status");

async function uploadVideoFile(file) {
  videoStatus.textContent = `Uploading ${file.name}...`;
  const fd = new FormData();
  fd.append("file", file);
  const res = await fetch("/api/upload-video", { method: "POST", body: fd });
  const data = await res.json();
  if (data.ok) {
    videoStatus.textContent = `Playing: ${data.video.filename} (${data.video.duration_s}s)`;
    drawer.classList.remove("open");
  } else {
    videoStatus.textContent = `Upload failed`;
  }
}

dropZone.addEventListener("click", () => fileInput.click());
fileInput.addEventListener("change", () => {
  if (fileInput.files.length > 0) uploadVideoFile(fileInput.files[0]);
});
dropZone.addEventListener("dragover", (e) => { e.preventDefault(); dropZone.classList.add("drag"); });
dropZone.addEventListener("dragleave", () => dropZone.classList.remove("drag"));
dropZone.addEventListener("drop", (e) => {
  e.preventDefault();
  dropZone.classList.remove("drag");
  if (e.dataTransfer.files.length > 0) uploadVideoFile(e.dataTransfer.files[0]);
});

btnPlayPause.addEventListener("click", () => postJson("/api/video/control", { action: "toggle" }));
videoSeek.addEventListener("mousedown", () => { isSeeking = true; });
videoSeek.addEventListener("mouseup", () => {
  isSeeking = false;
  postJson("/api/video/control", { seek_ratio: Number(videoSeek.value) / 1000 });
});

// ADB USB Phone
const adbStatus = document.getElementById("adb-status");
document.getElementById("btn-adb-check").addEventListener("click", async () => {
  const r = await (await fetch("/api/adb/status")).json();
  if (!r.adb_available) {
    adbStatus.textContent = r.error;
  } else if (r.devices.length === 0) {
    adbStatus.textContent = "No USB Android device detected.";
  } else {
    adbStatus.textContent = r.devices.map((d) => `${d.serial} (${d.state}) ${d.model}`).join(", ");
  }
});

document.getElementById("btn-adb-connect").addEventListener("click", async () => {
  const r = await postJson("/api/adb/connect", { port: Number(location.port || 8000), launch_browser: true });
  adbStatus.textContent = r.message || "Done";
  if (r.ok) drawer.classList.remove("open");
});

// Calibration sliders
const calAutoCal = document.getElementById("cal-auto-cal");
const calHfov = document.getElementById("cal-hfov");
const calHfovVal = document.getElementById("cal-hfov-val");
const calHorizon = document.getElementById("cal-horizon");
const calHeight = document.getElementById("cal-height");
const calSpeed = document.getElementById("cal-speed");
const calAutoHood = document.getElementById("cal-auto-hood");
const calHood = document.getElementById("cal-hood");
const calHoodVal = document.getElementById("cal-hood-val");

function sendCal(extra = {}) {
  document.getElementById("cal-horizon-val").textContent = Number(calHorizon.value).toFixed(2);
  document.getElementById("cal-height-val").textContent = Number(calHeight.value).toFixed(2);
  calHfovVal.textContent = `${calHfov.value}°`;
  document.getElementById("cal-speed-val").textContent = `${calSpeed.value} km/h`;
  postJson("/api/calibration", {
    horizon_ratio: Number(calHorizon.value),
    mount_height_m: Number(calHeight.value),
    hfov_deg: Number(calHfov.value),
    auto_calibrate: calAutoCal.checked,
    auto_hood_mask: calAutoHood.checked,
    ...extra,
  });
}
calAutoCal.addEventListener("change", () => sendCal({ auto_calibrate: calAutoCal.checked }));
calHfov.addEventListener("input", () => sendCal());
document.getElementById("hfov-70").addEventListener("click", () => { calHfov.value = "70"; sendCal(); });
document.getElementById("hfov-108").addEventListener("click", () => { calHfov.value = "108"; sendCal(); });
document.getElementById("hfov-155").addEventListener("click", () => { calHfov.value = "155"; sendCal(); });
calHorizon.addEventListener("input", () => { calAutoCal.checked = false; sendCal({ auto_calibrate: false }); });
calHeight.addEventListener("input", () => { calAutoCal.checked = false; sendCal({ auto_calibrate: false }); });
calSpeed.addEventListener("input", () => sendCal({ manual_speed_kmh: Number(calSpeed.value) }));
calAutoHood.addEventListener("change", () => {
  calHood.disabled = calAutoHood.checked;
  if (calAutoHood.checked) {
    calHoodVal.textContent = "Auto";
    sendCal({ auto_hood_mask: true });
  } else {
    calHoodVal.textContent = Number(calHood.value).toFixed(2);
    sendCal({ auto_hood_mask: false, hood_cutoff_ratio: Number(calHood.value) });
  }
});
calHood.addEventListener("input", () => {
  calHoodVal.textContent = Number(calHood.value).toFixed(2);
  sendCal({ auto_hood_mask: false, hood_cutoff_ratio: Number(calHood.value) });
});
document.getElementById("btn-speed-auto").addEventListener("click", () => sendCal({ clear_manual_speed: true }));
