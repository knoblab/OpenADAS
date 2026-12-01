/**
 * 2D AR Camera Overlay Canvas Renderer
 * Draws drivable polygon, fitted lane splines, and forward vehicle boxes + meter distances.
 */

export function drawArOverlay(canvas, imgEl, snapshot, showHorizon = false) {
  const ctx = canvas.getContext("2d");
  const w = canvas.clientWidth;
  const h = canvas.clientHeight;
  if (w === 0 || h === 0) return;
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }
  ctx.clearRect(0, 0, w, h);

  if (imgEl && imgEl.complete && imgEl.naturalWidth > 0) {
    ctx.drawImage(imgEl, 0, 0, w, h);
  } else {
    ctx.fillStyle = "#11161F";
    ctx.fillRect(0, 0, w, h);
  }

  if (!snapshot) return;

  // 1. Drivable area polygon
  if (snapshot.drivable_polygon && snapshot.drivable_polygon.length >= 3) {
    ctx.beginPath();
    snapshot.drivable_polygon.forEach(([u, v], idx) => {
      if (idx === 0) ctx.moveTo(u * w, v * h);
      else ctx.lineTo(u * w, v * h);
    });
    ctx.closePath();
    ctx.fillStyle = "rgba(45, 127, 249, 0.18)";
    ctx.fill();
  }

  // 1b. Blue Ego Driving Lane Corridor
  const egoL = (snapshot.lanes || []).find((l) => l.slot === "EGO_LEFT");
  const egoR = (snapshot.lanes || []).find((l) => l.slot === "EGO_RIGHT");
  if (egoL && egoR && (egoL.image_points || []).length >= 2 && (egoR.image_points || []).length >= 2) {
    const lPts = [...egoL.image_points].sort((a, b) => a[1] - b[1]);
    const rPts = [...egoR.image_points].sort((a, b) => b[1] - a[1]);
    ctx.beginPath();
    lPts.forEach(([u, v], idx) => {
      if (idx === 0) ctx.moveTo(u * w, v * h);
      else ctx.lineTo(u * w, v * h);
    });
    rPts.forEach(([u, v]) => ctx.lineTo(u * w, v * h));
    ctx.closePath();
    ctx.fillStyle = "rgba(45, 127, 249, 0.24)";
    ctx.fill();
  }

  // 2. Lane splines
  for (const lane of snapshot.lanes || []) {
    const pts = lane.image_points || [];
    if (pts.length < 2) continue;
    ctx.beginPath();
    pts.forEach(([u, v], idx) => {
      if (idx === 0) ctx.moveTo(u * w, v * h);
      else ctx.lineTo(u * w, v * h);
    });
    ctx.lineWidth = lane.slot.startsWith("EGO") ? 4 : 2.5;
    ctx.setLineDash(lane.style === "DASHED" ? [12, 10] : []);
    ctx.strokeStyle = lane.color === "YELLOW" ? "#F2C94C" : "#4DA3FF";
    ctx.stroke();
  }
  ctx.setLineDash([]);

  // 3. Vehicle 2D boxes & distances
  ctx.font = "600 12px Inter, system-ui, sans-serif";
  for (const v of snapshot.vehicles || []) {
    if (!v.box2d) continue;
    const x1 = v.box2d.x1 * w;
    const y1 = v.box2d.y1 * h;
    const bw = (v.box2d.x2 - v.box2d.x1) * w;
    const bh = (v.box2d.y2 - v.box2d.y1) * h;

    let color = "#38BDF8";
    if (v.proximity === "WARNING") color = "#EF4444";
    else if (v.proximity === "CAUTION") color = "#F59E0B";
    else if (v.is_lead) color = "#2D7FF9";

    ctx.strokeStyle = color;
    ctx.lineWidth = v.is_lead ? 2.5 : 1.5;
    ctx.strokeRect(x1, y1, bw, bh);

    const label = `${v.vehicle_type} ${v.z_m.toFixed(1)}m`;
    const tw = ctx.measureText(label).width + 10;
    ctx.fillStyle = color;
    ctx.fillRect(x1, Math.max(0, y1 - 20), tw, 20);
    ctx.fillStyle = "#FFFFFF";
    ctx.fillText(label, x1 + 5, Math.max(14, y1 - 6));
  }

  // 3b. Traffic lights & Intersection stop-line
  const inter = snapshot.intersection;
  if (inter) {
    for (const tl of inter.traffic_lights || []) {
      const x1 = tl.x1 * w, y1 = tl.y1 * h;
      const bw = (tl.x2 - tl.x1) * w, bh = (tl.y2 - tl.y1) * h;
      const tlCol = tl.color === "RED" ? "#EF4444" : tl.color === "YELLOW" ? "#F59E0B" : tl.color === "GREEN" ? "#10B981" : "#94A3B8";
      ctx.strokeStyle = tlCol;
      ctx.lineWidth = 2;
      ctx.strokeRect(x1, y1, bw, bh);
      ctx.fillStyle = tlCol;
      ctx.fillRect(x1, Math.max(0, y1 - 18), 54, 18);
      ctx.fillStyle = "#FFFFFF";
      ctx.fillText(`TL ${tl.color}`, x1 + 4, Math.max(13, y1 - 5));
    }
    if (inter.stop_line_v) {
      const sy = inter.stop_line_v * h;
      ctx.strokeStyle = "#F59E0B";
      ctx.lineWidth = 3;
      ctx.beginPath();
      ctx.moveTo(w * 0.25, sy);
      ctx.lineTo(w * 0.75, sy);
      ctx.stroke();
    }
  }

  // 4. Optional horizon calibration guide & Auto Hood Mask shading
  if (showHorizon && snapshot.calibration) {
    const hy = snapshot.calibration.horizon_ratio * h;
    ctx.strokeStyle = "#22C55E";
    ctx.lineWidth = 2;
    ctx.setLineDash([8, 6]);
    ctx.beginPath();
    ctx.moveTo(0, hy);
    ctx.lineTo(w, hy);
    ctx.stroke();
    ctx.setLineDash([]);
  }

  if (snapshot.calibration && snapshot.calibration.hood_cutoff_ratio < 0.96) {
    const cy = snapshot.calibration.hood_cutoff_ratio * h;
    ctx.fillStyle = "rgba(13, 17, 23, 0.42)";
    ctx.fillRect(0, cy, w, h - cy);
    ctx.strokeStyle = "#94A3B8";
    ctx.lineWidth = 1.5;
    ctx.setLineDash([6, 6]);
    ctx.beginPath();
    ctx.moveTo(0, cy);
    ctx.lineTo(w, cy);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.font = "600 11px Inter, system-ui, sans-serif";
    ctx.fillStyle = "rgba(243, 246, 250, 0.85)";
    ctx.fillText(
      snapshot.calibration.auto_hood_mask ? "AUTO HOOD MASK (IGNORED)" : "MANUAL HOOD MASK (IGNORED)",
      12,
      Math.min(h - 8, cy + 16)
    );
  }
}
