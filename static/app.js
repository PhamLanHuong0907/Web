/* SmartTrip AI — Frontend Controller (PA3 ALNS+ALS & PA5 GPS Dynamic ALS) */

const DAY_COLORS = ["#0f766e", "#2563eb", "#ea580c", "#7c3aed", "#db2777", "#0891b2", "#65a30d"];

const state = {
  presets: {},
  weatherEvents: {},
  categories: [],
  depot: null,
  endDepot: null,
  useDiffEndDepot: false,
  pois: [],          // each item has { ...poi, selected: true }
  categoryScores: {},
  solution: null,
  scheduleWeather: [],
  poiWeather: [],
  poiWeatherTitle: "",
  selectedDayFilter: "ALL",
  rightView: "schedule", // "schedule" | "sched_weather" | "poi_weather"
  // GPS & Auto-Sync state
  gpsWatchId: null,
  gpsLat: null,
  gpsLon: null,
  lastSyncedGps: null,
  hasCenteredOnGps: false,
  mapPickTarget: null, // null | "gps" | "start_depot" | "end_depot"
  autoSyncTimer: null,
  // Visit lifecycle & Schedule Drift tracking
  visitedPoiIds: new Set(),
  visitingPoiId: null,
  skippedPoiIds: new Set(),
  // Leaflet layers
  map: null,
  routeLayer: null,
  poiLayer: null,
  navLayer: null,
  gpsMarker: null,
};

const $ = (id) => document.getElementById(id);

function showToast(msg, ms = 3200) {
  const el = $("toast");
  el.textContent = msg;
  el.classList.remove("hidden");
  clearTimeout(el._t);
  el._t = setTimeout(() => el.classList.add("hidden"), ms);
}

function setLoading(show, text = "Đang tối ưu lịch trình...") {
  $("loading-text").textContent = text;
  $("loading-overlay").classList.toggle("hidden", !show);
}

function minToHHMM(m) {
  const hh = Math.floor(m / 60) % 24;
  const mm = Math.floor(m % 60);
  return `${String(hh).padStart(2, "0")}:${String(mm).padStart(2, "0")}`;
}

function haversineMeters(lat1, lon1, lat2, lon2) {
  const R = 6371000;
  const toRad = (d) => (d * Math.PI) / 180;
  const dLat = toRad(lat2 - lat1);
  const dLon = toRad(lon2 - lon1);
  const a =
    Math.sin(dLat / 2) ** 2 +
    Math.cos(toRad(lat1)) * Math.cos(toRad(lat2)) * Math.sin(dLon / 2) ** 2;
  return 2 * R * Math.asin(Math.sqrt(a));
}

// =============================================================================
// INIT MAP & APP
// =============================================================================
function initMap() {
  state.map = L.map("map").setView([21.0285, 105.8542], 13);
  L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", {
    attribution: "&copy; OpenStreetMap contributors",
    maxZoom: 19,
  }).addTo(state.map);

  state.routeLayer = L.layerGroup().addTo(state.map);
  state.poiLayer = L.layerGroup().addTo(state.map);
  state.navLayer = L.layerGroup().addTo(state.map);

  state.map.on("click", (e) => {
    if (!state.mapPickTarget) return;
    const { lat, lng } = e.latlng;
    const target = state.mapPickTarget;
    setMapPickMode(null);
    if (target === "gps") {
      setGpsPosition(lat, lng, "Chọn trên bản đồ");
      showToast("Đã cập nhật vị trí GPS mô phỏng trên bản đồ!");
    } else if (target === "start_depot") {
      state.depot = {
        ...state.depot,
        name: `Khách sạn bắt đầu (${lat.toFixed(4)}, ${lng.toFixed(4)})`,
        lat,
        lon: lng,
      };
      renderDepot();
      if (!state.solution) renderCandidateMarkers();
      showToast("Đã đặt Khách sạn bắt đầu tại vị trí bạn chọn!");
    } else if (target === "end_depot") {
      state.endDepot = {
        ...(state.endDepot || state.depot),
        name: `Khách sạn kết thúc (${lat.toFixed(4)}, ${lng.toFixed(4)})`,
        lat,
        lon: lng,
      };
      renderDepot();
      if (!state.solution) renderCandidateMarkers();
      showToast("Đã đặt Khách sạn kết thúc tại vị trí bạn chọn!");
    }
  });
}

async function initApp() {
  initMap();
  bindEvents();
  setLoading(true, "Đang tải dữ liệu khởi tạo...");
  try {
    const resp = await fetch("/api/presets");
    const data = await resp.json();
    state.presets = data.presets;
    state.categories = data.categories;
    state.weatherEvents = data.weather_events;

    const todayIso = data.default_start_date;
    $("inp-start-date").min = todayIso;
    $("inp-end-date").min = todayIso;
    $("inp-start-date").value = todayIso;
    $("inp-end-date").value = data.default_end_date;

    // Populate preset selector
    const selPreset = $("sel-preset");
    selPreset.innerHTML = "";
    Object.entries(state.presets).forEach(([key, val]) => {
      const opt = document.createElement("option");
      opt.value = key;
      opt.textContent = val.label;
      selPreset.appendChild(opt);
    });

    // Start live system clock
    startLiveClock();

    // Build preference sliders
    buildPreferenceSliders();

    // Load default Hanoi preset
    loadPreset("hanoi");

    // Tự động nhận vị trí GPS của người dùng ngay khi mở trang
    autoDetectInitialGps();
  } catch (err) {
    showToast("Lỗi khởi tạo dữ liệu: " + err.message, 5000);
  } finally {
    setLoading(false);
  }
}

function loadPreset(key) {
  const preset = state.presets[key];
  if (!preset) return;
  state.depot = { ...preset.depot };
  state.endDepot = null;
  state.useDiffEndDepot = false;
  $("chk-diff-end-depot").checked = false;
  $("end-depot-box").classList.add("hidden");
  state.pois = preset.pois.map((p) => ({ ...p, selected: true }));
  state.solution = null;
  clearNavigation();
  $("nav-bar").classList.add("hidden");
  $("diff-banner").classList.add("hidden");
  renderDepot();
  renderPoiList();
  renderCandidateMarkers();
  state.map.setView([state.depot.lat, state.depot.lon], key === "danang" ? 11 : 13);
}

// =============================================================================
// RENDER SIDEBAR (DEPOT, POIS, SLIDERS)
// =============================================================================
function renderDepot() {
  if (!state.depot) return;
  $("depot-name").textContent = state.depot.name;
  $("depot-coords").textContent = `${state.depot.lat.toFixed(5)}, ${state.depot.lon.toFixed(5)}`;
  if (state.endDepot) {
    $("end-depot-name").textContent = state.endDepot.name;
    $("end-depot-coords").textContent = `${state.endDepot.lat.toFixed(5)}, ${state.endDepot.lon.toFixed(5)}`;
  } else {
    $("end-depot-name").textContent = "Chưa chọn (dùng điểm bắt đầu)";
    $("end-depot-coords").textContent = "—";
  }
}

function renderPoiList() {
  const list = $("poi-list");
  list.innerHTML = "";
  const selectedCount = state.pois.filter((p) => p.selected).length;
  $("poi-count-label").textContent = `Đã chọn ${selectedCount} / ${state.pois.length} điểm`;

  state.pois.forEach((poi, idx) => {
    const item = document.createElement("div");
    item.className = "poi-item" + (poi.selected ? " selected" : "");
    item.innerHTML = `
      <input type="checkbox" ${poi.selected ? "checked" : ""} data-idx="${idx}" />
      <div class="poi-body">
        <div class="poi-top">
          <div class="poi-name" title="${poi.name}">${poi.name}</div>
          <div style="display:flex;align-items:center;gap:4px;">
            <button class="btn-mini" data-wf-idx="${idx}" title="Xem dự báo thời tiết riêng của điểm này">🌦</button>
            <span class="badge badge-${poi.environment}" data-env-idx="${idx}" title="Bấm để đổi môi trường">${poi.environment}</span>
            <button class="btn-del-poi" data-del-idx="${idx}" title="Xóa điểm này">×</button>
          </div>
        </div>
        <div class="poi-meta">
          <span>🕒 ${minToHHMM(poi.open_time)}–${minToHHMM(poi.close_time)}</span>
          <span style="display:inline-flex;align-items:center;gap:3px;">
            ⏱ <input type="number" class="poi-dur-input" data-min-idx="${idx}" min="10" max="480" step="5" value="${poi.min_duration}" title="Thời lượng lưu trú tối thiểu (phút)" />–<input type="number" class="poi-dur-input" data-max-idx="${idx}" min="15" max="600" step="5" value="${poi.max_duration}" title="Thời lượng lưu trú tối đa (phút)" />p
          </span>
          <span>⭐ ${poi.gmaps_rating.toFixed(1)}</span>
        </div>
      </div>
    `;
    list.appendChild(item);
  });

  list.querySelectorAll('input[type="checkbox"]').forEach((cb) => {
    cb.addEventListener("change", (e) => {
      const idx = Number(e.target.dataset.idx);
      state.pois[idx].selected = e.target.checked;
      renderPoiList();
      if (!state.solution) renderCandidateMarkers();
    });
  });

  list.querySelectorAll("[data-env-idx]").forEach((badge) => {
    badge.addEventListener("click", (e) => {
      const idx = Number(e.target.dataset.envIdx);
      const order = ["Outdoor", "Mixed", "Indoor"];
      const next = order[(order.indexOf(state.pois[idx].environment) + 1) % 3];
      state.pois[idx].environment = next;
      renderPoiList();
    });
  });

  list.querySelectorAll("[data-wf-idx]").forEach((btn) => {
    btn.addEventListener("click", (e) => {
      const idx = Number(e.target.dataset.wfIdx);
      const p = state.pois[idx];
      if (p) fetchAndShowPoiWeather([p], `${p.name} (${p.environment})`);
    });
  });

  list.querySelectorAll("[data-del-idx]").forEach((btn) => {
    btn.addEventListener("click", (e) => {
      const idx = Number(e.target.dataset.delIdx);
      state.pois.splice(idx, 1);
      renderPoiList();
      if (!state.solution) renderCandidateMarkers();
    });
  });

  list.querySelectorAll("[data-min-idx]").forEach((inp) => {
    inp.addEventListener("change", (e) => {
      const idx = Number(e.target.dataset.minIdx);
      const val = Math.max(10, parseFloat(e.target.value) || 30);
      state.pois[idx].min_duration = val;
      if (state.pois[idx].max_duration < val) {
        state.pois[idx].max_duration = val + 30;
        renderPoiList();
      }
    });
  });

  list.querySelectorAll("[data-max-idx]").forEach((inp) => {
    inp.addEventListener("change", (e) => {
      const idx = Number(e.target.dataset.maxIdx);
      const minV = state.pois[idx].min_duration || 30;
      const val = Math.max(minV, parseFloat(e.target.value) || minV + 30);
      state.pois[idx].max_duration = val;
      e.target.value = val;
    });
  });
}

function buildPreferenceSliders() {
  const container = $("pref-sliders");
  container.innerHTML = "";
  const defaults = {
    "Nhà hàng / Ẩm thực": 7.5,
    "Công viên / Thiên nhiên": 8.0,
    "Bảo tàng / Di tích": 7.5,
    "Mua sắm / TTTM": 5.5,
    "Giải trí / Vui chơi": 7.0,
    "Cảnh quan / Check-in": 8.5,
    "Tôn giáo / Đền chùa": 6.5,
  };
  state.categories.forEach((cat) => {
    const val = defaults[cat] ?? 7.0;
    state.categoryScores[cat] = val;
    const row = document.createElement("div");
    row.className = "slider-row";
    row.innerHTML = `
      <div class="slider-head">
        <span>${cat}</span>
        <strong id="val-${cat}">${val.toFixed(1)}</strong>
      </div>
      <input type="range" min="0" max="10" step="0.5" value="${val}" data-cat="${cat}" />
    `;
    container.appendChild(row);
  });

  container.querySelectorAll('input[type="range"]').forEach((rng) => {
    rng.addEventListener("input", (e) => {
      const cat = e.target.dataset.cat;
      const v = parseFloat(e.target.value);
      state.categoryScores[cat] = v;
      document.getElementById(`val-${cat}`).textContent = v.toFixed(1);
    });
  });
}

// =============================================================================
// MAP RENDERING
// =============================================================================
function renderCandidateMarkers() {
  state.routeLayer.clearLayers();
  state.poiLayer.clearLayers();
  if (!state.depot) return;

  L.marker([state.depot.lat, state.depot.lon], {
    icon: L.divIcon({
      className: "",
      html: `<div style="background:#0f172a;color:#fff;padding:3px 7px;border-radius:8px;font-size:11px;font-weight:700;white-space:nowrap;border:2px solid #fff;box-shadow:0 2px 6px rgba(0,0,0,0.3);">🏨 Điểm xuất phát</div>`,
      iconAnchor: [45, 14],
    }),
  }).addTo(state.poiLayer);

  state.pois.forEach((p) => {
    if (!p.selected) return;
    const col = p.environment === "Outdoor" ? "#16a34a" : p.environment === "Indoor" ? "#2563eb" : "#d97706";
    L.circleMarker([p.lat, p.lon], {
      radius: 7, fillColor: col, color: "#fff", weight: 2, fillOpacity: 0.9,
    })
      .bindPopup(`<strong>${p.name}</strong><br/>Môi trường: ${p.environment}<br/>Giờ mở: ${minToHHMM(p.open_time)}–${minToHHMM(p.close_time)}`)
      .addTo(state.poiLayer);
  });
}

function renderSolutionOnMap(sol) {
  state.routeLayer.clearLayers();
  state.poiLayer.clearLayers();

  const bounds = [];
  L.marker([sol.depot.lat, sol.depot.lon], {
    icon: L.divIcon({
      className: "",
      html: `<div style="background:#0f172a;color:#fff;padding:3px 8px;border-radius:8px;font-size:11px;font-weight:700;white-space:nowrap;border:2px solid #fff;box-shadow:0 2px 8px rgba(0,0,0,0.3);">🏨 Bắt đầu: ${sol.depot.name}</div>`,
      iconAnchor: [55, 14],
    }),
  }).addTo(state.poiLayer);
  bounds.push([sol.depot.lat, sol.depot.lon]);

  if (
    sol.end_depot &&
    (Math.abs(sol.end_depot.lat - sol.depot.lat) > 1e-4 || Math.abs(sol.end_depot.lon - sol.depot.lon) > 1e-4)
  ) {
    L.marker([sol.end_depot.lat, sol.end_depot.lon], {
      icon: L.divIcon({
        className: "",
        html: `<div style="background:#ea580c;color:#fff;padding:3px 8px;border-radius:8px;font-size:11px;font-weight:700;white-space:nowrap;border:2px solid #fff;box-shadow:0 2px 8px rgba(0,0,0,0.3);">🏁 Kết thúc: ${sol.end_depot.name}</div>`,
        iconAnchor: [55, 14],
      }),
    }).addTo(state.poiLayer);
    bounds.push([sol.end_depot.lat, sol.end_depot.lon]);
  }

  sol.days.forEach((day) => {
    if (state.selectedDayFilter !== "ALL" && Number(state.selectedDayFilter) !== day.day_number) {
      return;
    }
    const color = DAY_COLORS[day.day_idx % DAY_COLORS.length];
    if (day.road_coords && day.road_coords.length > 1) {
      L.polyline(day.road_coords, { color, weight: 4.2, opacity: 0.85 }).addTo(state.routeLayer);
    }

    day.visits.forEach((v, idx) => {
      bounds.push([v.lat, v.lon]);
      const lockTxt = v.locked ? "🔒 " : "";
      const icon = L.divIcon({
        className: "",
        html: `<div style="width:26px;height:26px;border-radius:50%;background:${color};color:#fff;border:2px solid #fff;font-size:11px;font-weight:700;display:grid;place-items:center;box-shadow:0 2px 6px rgba(0,0,0,0.35);">${idx + 1}</div>`,
        iconSize: [26, 26],
        iconAnchor: [13, 13],
      });
      L.marker([v.lat, v.lon], { icon })
        .bindPopup(`
          <strong>${lockTxt}Ngày ${day.day_number} • #${idx + 1}: ${v.poi_name}</strong><br/>
          Môi trường: ${v.environment}<br/>
          Giờ: ${v.start_str} – ${v.depart_str} (${v.duration_min}p)<br/>
          Thời tiết W: <strong>${v.avg_weather.toFixed(2)}</strong> | Trải nghiệm: <strong>${v.experience.toFixed(1)}</strong>
        `)
        .addTo(state.poiLayer);
    });
  });

  if (bounds.length > 1) {
    state.map.fitBounds(bounds, { padding: [36, 36] });
  }
}

// =============================================================================
// RENDER KPI & TIMELINE
// =============================================================================
function renderSolution(sol) {
  state.solution = sol;
  const s = sol.summary;
  $("kpi-z1").textContent = s.z1.toFixed(1);
  $("kpi-z2").textContent = `${s.z2.toFixed(1)} km`;
  $("kpi-z3").textContent = `${s.z3.toFixed(0)} phút`;
  $("kpi-w").textContent = s.avg_weather.toFixed(2);
  $("kpi-poi").textContent = `${s.visited_count}/${s.total_pois}`;
  $("kpi-algo").textContent = sol.algo_name.includes("PA5") ? "PA5: Dynamic ALS" : "PA3: ALNS + ALS";

  $("map-meta").textContent =
    `Thời gian giải: ${s.runtime_sec}s | Định tuyến: ${sol.routing_source} | Thời tiết: ${sol.weather_source}`;

  // Dynamic Diff Banner
  const banner = $("diff-banner");
  if (sol.diff_info) {
    const d = sol.diff_info;
    const dr = d.drift_report || {};
    let driftLine = "";
    const modeTag =
      dr.reopt_mode === "keep_next" && dr.anchored_next_poi
        ? `🚗 <strong>Chế độ giữ điểm sắp tới (${dr.anchored_next_poi})</strong> — đã cập nhật giờ đến, thời lượng &amp; các điểm phía sau`
        : dr.reopt_mode === "full_gps"
        ? `🛰 <strong>Chế độ tính lại toàn bộ theo GPS hiện tại</strong>`
        : "";
    if (dr.drift_type === "overstay") {
      driftLine = `⚠️ <strong>Xử lý chơi lố giờ (+${dr.drift_min}p tại ${dr.drift_poi_name || "POI"})</strong> · Tiếp nối từ ${dr.resume_time_str}`;
    } else if (dr.drift_type === "late_arrival") {
      driftLine = `⚠️ <strong>Xử lý đến muộn (+${dr.drift_min}p tới ${dr.drift_poi_name || "POI"})</strong> · Định tuyến lại từ ${dr.resume_from_gps ? "vị trí GPS hiện tại" : "điểm trước"} lúc ${dr.resume_time_str}`;
    } else if (dr.drift_type === "early_finish") {
      driftLine = `✨ <strong>Hoàn thành sớm (-${dr.drift_min}p tại ${dr.drift_poi_name || "POI"})</strong> · Đã tận dụng quỹ thời gian dư từ ${dr.resume_time_str}`;
    }
    const reschedTxt =
      dr.rescheduled_to_next_days && dr.rescheduled_to_next_days.length
        ? ` · Đẩy sang ngày sau: <b>${dr.rescheduled_to_next_days.join(", ")}</b>`
        : "";
    const remTxt = d.removed_pois.length ? `Gỡ: <b>${d.removed_pois.join(", ")}</b>` : "Không gỡ điểm nào";
    const addTxt = d.added_pois.length ? `Thay thế/Thêm mới: <b>${d.added_pois.join(", ")}</b>` : "";
    banner.innerHTML = `
      <div>
        <strong>⚡ Đã tái tối ưu động (PA5):</strong> ${d.event_summary} · Khóa cứng <strong>${d.locked_count}</strong> điểm đã đi.
        ${modeTag ? "<br/>" + modeTag : ""}
        ${driftLine ? "<br/>" + driftLine + reschedTxt : ""}
        <br/>${remTxt}${addTxt ? " · " + addTxt : ""}
      </div>
      <div>
        ΔZ₁: <strong>${d.delta_z1 >= 0 ? "+" : ""}${d.delta_z1}</strong> ·
        ΔZ₂: <strong>${d.delta_z2 >= 0 ? "+" : ""}${d.delta_z2} km</strong> ·
        ΔW̄: <strong>${d.delta_w >= 0 ? "+" : ""}${d.delta_w}</strong>
      </div>
    `;
    banner.classList.remove("hidden");
  } else {
    banner.classList.add("hidden");
  }

  // Day filter pills
  const pills = $("day-pills");
  pills.innerHTML = "";
  const allBtn = document.createElement("button");
  allBtn.className = "day-pill" + (state.selectedDayFilter === "ALL" ? " active" : "");
  allBtn.textContent = "Tất cả";
  allBtn.onclick = () => {
    state.selectedDayFilter = "ALL";
    renderSolution(sol);
  };
  pills.appendChild(allBtn);

  sol.days.forEach((day) => {
    const b = document.createElement("button");
    b.className = "day-pill" + (Number(state.selectedDayFilter) === day.day_number ? " active" : "");
    b.textContent = `Ngày ${day.day_number}`;
    b.onclick = () => {
      state.selectedDayFilter = String(day.day_number);
      renderSolution(sol);
    };
    pills.appendChild(b);
  });

  // Timeline cards
  const body = $("timeline-body");
  body.innerHTML = "";
  const endDep = sol.end_depot || sol.depot;
  sol.days.forEach((day) => {
    if (state.selectedDayFilter !== "ALL" && Number(state.selectedDayFilter) !== day.day_number) return;
    const color = DAY_COLORS[day.day_idx % DAY_COLORS.length];
    const sec = document.createElement("div");
    sec.className = "day-section";

    // Tạo link Google Maps cho toàn bộ ngày
    let dayGmapsHtml = "";
    if (day.visits.length) {
      const origin = `${sol.depot.lat},${sol.depot.lon}`;
      const dest = `${endDep.lat},${endDep.lon}`;
      const wps = day.visits.map((v) => `${v.lat},${v.lon}`).join("|");
      const gUrl = `https://www.google.com/maps/dir/?api=1&origin=${encodeURIComponent(origin)}&destination=${encodeURIComponent(dest)}&waypoints=${encodeURIComponent(wps)}&travelmode=driving`;
      dayGmapsHtml = `<a href="${gUrl}" target="_blank" rel="noopener" style="color:#fff;text-decoration:underline;font-size:11px;margin-left:8px;">🗺 Cả ngày</a>`;
    }

    sec.innerHTML = `
      <div class="day-section-head" style="background:${color};">
        <span>Ngày ${day.day_number} (${day.day_date}) • ${day.visits.length} điểm</span>
        <span>${day.depart_str} → ${day.return_str} · ${day.z2.toFixed(1)} km${dayGmapsHtml}</span>
      </div>
    `;

    if (!day.visits.length) {
      sec.innerHTML += `<div class="visit-card muted-sm">Không có điểm tham quan trong ngày này.</div>`;
    } else {
      day.visits.forEach((v, idx) => {
        const wCls = v.avg_weather >= 0.8 ? "w-good" : v.avg_weather >= 0.55 ? "w-mid" : "w-bad";
        const wIcon = getWeatherIcon(v.weather_desc, v.weather_rain_mm_h, v.avg_weather, v.weather_main);
        const navOrigin =
          state.gpsLat !== null ? `${state.gpsLat},${state.gpsLon}` : `${sol.depot.lat},${sol.depot.lon}`;
        const gNavUrl = `https://www.google.com/maps/dir/?api=1&origin=${encodeURIComponent(navOrigin)}&destination=${v.lat},${v.lon}&travelmode=driving`;

        const isCompleted = state.visitedPoiIds.has(v.poi_id) || v.status === "completed";
        const isVisiting = !isCompleted && (state.visitingPoiId === v.poi_id || v.status === "visiting");
        const effNow = getEffectiveNow();
        const isToday = effNow.phase === "during" && effNow.dayIdx === day.day_idx;
        let driftChip = "";
        let isDriftWarn = false;
        if (isToday && isVisiting && effNow.timeMin > v.depart_min + 2) {
          const overM = Math.round(effNow.timeMin - v.depart_min);
          driftChip = `<span class="status-chip status-drift">⚠️ Lố giờ rời +${overM}p</span>`;
          isDriftWarn = true;
        } else if (isToday && !isCompleted && !isVisiting && effNow.timeMin >= v.start_min + 2) {
          const lateM = Math.round(effNow.timeMin - v.start_min);
          driftChip = `<span class="status-chip status-drift">⚠️ Chưa đến (+${lateM}p)</span>`;
          isDriftWarn = true;
        }

        const statusChip = isCompleted
          ? '<span class="status-chip status-completed">✅ Đã hoàn thành</span>'
          : isVisiting
          ? '<span class="status-chip status-visiting">📍 Đang tham quan</span>'
          : v.locked
          ? '<span class="lock-chip">🔒 Đã khóa</span>'
          : "";

        const card = document.createElement("div");
        card.className =
          "visit-card" +
          (isCompleted ? " completed" : isVisiting ? " visiting" : v.locked ? " locked" : "") +
          (isDriftWarn ? " drift-warn" : "");
        card.innerHTML = `
          <div class="visit-num" style="background:${isCompleted ? "#16a34a" : isVisiting ? "#2563eb" : color};">${isCompleted ? "✓" : idx + 1}</div>
          <div class="visit-info">
            <div class="visit-title">
              <span>${v.poi_name}</span>
              <span class="badge badge-${v.environment}">${v.environment}</span>
              ${statusChip}
              ${driftChip}
            </div>
            <div class="visit-time">
              Đến ${v.arrival_str}${v.wait_min > 0 ? ` (chờ ${v.wait_min}p)` : ""} · Tham quan <strong>${v.start_str}–${v.depart_str}</strong> (${v.duration_min}p)
            </div>
            <div class="visit-metrics">
              <span class="w-chip ${wCls}">${wIcon} W = ${v.avg_weather.toFixed(2)}${v.environment !== "Indoor" && v.avg_condition !== undefined ? ` · ${v.condition_label || ""} (C=${Number(v.avg_condition).toFixed(2)})` : ""}</span>
              <span>✨ +${v.experience.toFixed(1)} điểm</span>
              <span>🚗 ${v.travel_dist_km.toFixed(1)} km (${v.travel_time_min.toFixed(0)}p)</span>
            </div>
            <div class="visit-actions">
              ${
                !isCompleted
                  ? `${!isVisiting ? `<button class="btn-mini btn-mini-checkin" data-checkin="${v.poi_id}">📍 Đã đến</button>` : ""}
                     <button class="btn-mini btn-mini-done" data-done="${v.poi_id}">✅ Đã xong</button>
                     <button class="btn-mini btn-mini-skip" data-skip="${v.poi_id}">⏭ Bỏ qua</button>`
                  : ""
              }
              <button class="btn-mini btn-mini-nav" data-nav-lat="${v.lat}" data-nav-lon="${v.lon}" data-nav-name="${v.poi_name}">🧭 Dẫn đường</button>
              <a class="btn-mini" href="${gNavUrl}" target="_blank" rel="noopener">🗺 Google Maps</a>
            </div>
          </div>
        `;
        card.querySelector("[data-nav-lat]").addEventListener("click", () => {
          navigateToTarget(v.lat, v.lon, v.poi_name);
        });
        const btnIn = card.querySelector("[data-checkin]");
        if (btnIn) {
          btnIn.addEventListener("click", () => markPoiVisiting(v.poi_id, v.poi_name));
        }
        const btnDone = card.querySelector("[data-done]");
        if (btnDone) {
          btnDone.addEventListener("click", () => markPoiCompleted(v.poi_id, v.poi_name));
        }
        const btnSkip = card.querySelector("[data-skip]");
        if (btnSkip) {
          btnSkip.addEventListener("click", () => markPoiSkipped(v.poi_id, v.poi_name));
        }
        sec.appendChild(card);
      });
      const retCard = document.createElement("div");
      retCard.className = "visit-card muted-sm";
      retCard.innerHTML = `🏁 Kết thúc tại <strong>${endDep.name}</strong> lúc <strong>${day.return_str}</strong> (chặng về ${day.return_dist_km.toFixed(1)} km)`;
      sec.appendChild(retCard);
    }
    body.appendChild(sec);
  });

  $("nav-bar").classList.remove("hidden");
  state.scheduleWeather = sol.schedule_weather || [];
  renderScheduleWeather(state.scheduleWeather);
  if (!state.poiWeather.length && sol.poi_weather) {
    state.poiWeather = sol.poi_weather;
    state.poiWeatherTitle = "Tất cả điểm đến đã chọn";
    renderPoiWeather(state.poiWeather, state.poiWeatherTitle);
  }
  renderSolutionOnMap(sol);
  updateGpsNearestDisplay();
  checkScheduleDrift();
}

function renderDayPillsFromDays(days) {
  const pills = $("day-pills");
  if (!days || !days.length) return;
  pills.innerHTML = "";
  const allBtn = document.createElement("button");
  allBtn.className = "day-pill" + (state.selectedDayFilter === "ALL" ? " active" : "");
  allBtn.textContent = "Tất cả";
  allBtn.onclick = () => {
    state.selectedDayFilter = "ALL";
    refreshRightPanels();
  };
  pills.appendChild(allBtn);

  days.forEach((day) => {
    const b = document.createElement("button");
    b.className = "day-pill" + (Number(state.selectedDayFilter) === day.day_number ? " active" : "");
    b.textContent = `Ngày ${day.day_number}`;
    b.onclick = () => {
      state.selectedDayFilter = String(day.day_number);
      refreshRightPanels();
    };
    pills.appendChild(b);
  });
}

function refreshRightPanels() {
  if (state.solution) {
    renderSolution(state.solution);
  }
  if (state.poiWeather.length) {
    if (!state.solution) renderDayPillsFromDays(state.poiWeather);
    renderPoiWeather(state.poiWeather, state.poiWeatherTitle);
  }
}

function getWeatherIcon(desc, rainMmH, wVal, weatherMain) {
  const txt = ((desc || "") + " " + (weatherMain || "")).toLowerCase();
  const rain = Number(rainMmH || 0);
  if (txt.includes("thunder") || txt.includes("dông") || txt.includes("bão") || txt.includes("storm") || rain >= 10) {
    return "⛈️";
  }
  if (rain >= 5 || txt.includes("mưa to") || txt.includes("mưa lớn") || txt.includes("heavy rain")) {
    return "⛈️";
  }
  if (rain >= 0.5) {
    return "🌧️";
  }
  if (rain > 0.0 || txt.includes("rain") || txt.includes("drizzle") || txt.includes("mưa") || txt.includes("phùn")) {
    return "🌦️";
  }
  if (txt.includes("fog") || txt.includes("mist") || txt.includes("haze") || txt.includes("sương")) {
    return "🌫️";
  }
  if (
    txt.includes("u ám") ||
    txt.includes("mây đen") ||
    txt.includes("overcast") ||
    txt.includes("nhiều mây") ||
    txt.includes("broken clouds")
  ) {
    return "☁️";
  }
  if (txt.includes("cloud") || txt.includes("mây")) {
    return "⛅";
  }
  if (txt.includes("clear") || txt.includes("quang") || txt.includes("nắng")) {
    return "☀️";
  }
  return (wVal ?? 1.0) >= 0.8 ? "☀️" : (wVal ?? 1.0) >= 0.55 ? "⛅" : "🌧️";
}

function _renderSlotsStrip(slots) {
  return (slots || [])
    .map((sl) => {
      const wv = sl.w_val ?? 1.0;
      const cv = sl.c_val ?? 1.0;
      const cls = wv >= 0.8 && cv >= 0.85 ? "wf-slot-good" : wv >= 0.55 && cv >= 0.70 ? "wf-slot-mid" : "wf-slot-bad";
      const activeCls = sl.is_visit_slot ? " wf-slot-active" : "";
      const icon = getWeatherIcon(sl.weather_desc, sl.rain_mm_h, wv, sl.weather_main);
      return `
        <div class="wf-slot ${cls}${activeCls}" title="${sl.condition_label || sl.weather_desc || ""}">
          <div class="wf-time">${sl.time_str}${sl.is_visit_slot ? " ★" : ""}</div>
          <div class="wf-icon">${icon}</div>
          <div class="wf-temp">${sl.temp_c !== null ? sl.temp_c + "°C" : "—"}</div>
          <div class="wf-sub">🌧 ${Number(sl.rain_mm_h || 0).toFixed(2)} mm/h</div>
          <div class="wf-sub">💨 ${sl.wind_ms !== null ? sl.wind_ms : "—"} m/s</div>
          <div class="wf-sub"><strong>W=${wv.toFixed(2)}</strong>${cv < 1.0 ? ` · C=${cv.toFixed(2)}` : ""}</div>
        </div>
      `;
    })
    .join("");
}

function renderScheduleWeather(days) {
  const box = $("sched-weather-body");
  box.innerHTML = "";
  if (!days || !days.length) {
    box.innerHTML = `<div class="empty-state"><p class="muted-sm">Bấm <strong>✨ Lập lịch tối ưu (PA3)</strong> để xem thời tiết từng điểm theo đúng lịch trình.</p></div>`;
    return;
  }

  days.forEach((day) => {
    if (state.selectedDayFilter !== "ALL" && Number(state.selectedDayFilter) !== day.day_number) return;
    const color = DAY_COLORS[day.day_idx % DAY_COLORS.length];
    const dayHead = document.createElement("div");
    dayHead.className = "day-section-head";
    dayHead.style.background = color;
    dayHead.style.borderRadius = "8px";
    dayHead.innerHTML = `<span>🗓 Thời tiết Lịch trình — Ngày ${day.day_number} (${day.day_date})</span><span>${day.visits.length} điểm</span>`;
    box.appendChild(dayHead);

    if (!day.visits.length) {
      box.innerHTML += `<div class="wf-area-card" style="padding:10px;" class="muted-sm">Không có điểm tham quan trong ngày này.</div>`;
      return;
    }

    day.visits.forEach((v) => {
      const card = document.createElement("div");
      card.className = "wf-area-card";
      const wCls = v.avg_weather >= 0.8 ? "w-good" : v.avg_weather >= 0.55 ? "w-mid" : "w-bad";
      const wIcon = getWeatherIcon(v.visit_desc, v.visit_rain_mm_h, v.avg_weather, v.visit_weather_main);
      card.innerHTML = `
        <div class="wf-area-head">
          <span><strong style="color:${color};">#${v.order}</strong> ${v.poi_name} <span class="badge badge-${v.environment}">${v.environment}</span></span>
          <span class="muted-xs">🕒 ${v.start_str}–${v.depart_str}</span>
        </div>
        <div class="wf-visit-summary">
          <span class="w-chip ${wCls}">${wIcon} Khi tham quan: W = ${v.avg_weather.toFixed(2)}${v.environment !== "Indoor" && v.avg_condition !== undefined ? ` · C = ${Number(v.avg_condition).toFixed(2)}` : ""}</span>
          <span>🌡 ${v.visit_temp_c !== null ? v.visit_temp_c + "°C" : "—"}</span>
          <span>🌧 ${Number(v.visit_rain_mm_h || 0).toFixed(2)} mm/h</span>
          <span>💨 ${v.visit_wind_ms !== null ? v.visit_wind_ms + " m/s" : "—"}</span>
          <span class="muted-xs">(${v.visit_desc})</span>
        </div>
        <div class="wf-slots">${_renderSlotsStrip(v.slots) || '<div class="muted-sm">Không có bản ghi khung giờ.</div>'}</div>
      `;
      box.appendChild(card);
    });
  });
}

function renderPoiWeather(days, highlightTitle = "") {
  const wfBody = $("poi-weather-body");
  wfBody.innerHTML = "";
  if (!days || !days.length) {
    wfBody.innerHTML = `<div class="empty-state"><p class="muted-sm">Bấm biểu tượng <strong>🌦</strong> trên bất kỳ điểm đến nào để xem dự báo thời tiết riêng.</p></div>`;
    return;
  }

  if (highlightTitle) {
    const note = document.createElement("div");
    note.className = "diff-banner";
    note.style.marginBottom = "4px";
    note.innerHTML = `<span>🌦 <strong>Dự báo riêng của POI:</strong> ${highlightTitle}</span>`;
    wfBody.appendChild(note);
  }

  days.forEach((day) => {
    if (state.selectedDayFilter !== "ALL" && Number(state.selectedDayFilter) !== day.day_number) return;
    const color = DAY_COLORS[day.day_idx % DAY_COLORS.length];
    const dayHead = document.createElement("div");
    dayHead.className = "day-section-head";
    dayHead.style.background = color;
    dayHead.style.borderRadius = "8px";
    dayHead.innerHTML = `<span>🌦 Ngày ${day.day_number} (${day.day_date})</span><span>${day.pois.length} POI</span>`;
    wfBody.appendChild(dayHead);

    day.pois.forEach((p) => {
      const card = document.createElement("div");
      card.className = "wf-area-card";
      card.innerHTML = `
        <div class="wf-area-head">
          <span>📍 ${p.poi_name} <span class="badge badge-${p.environment}">${p.environment}</span></span>
          <span class="muted-xs">${p.lat}, ${p.lon}</span>
        </div>
        <div class="wf-slots">${_renderSlotsStrip(p.slots) || '<div class="muted-sm">Không có bản ghi khung giờ.</div>'}</div>
      `;
      wfBody.appendChild(card);
    });
  });
}

function switchRightView(viewName) {
  state.rightView = viewName;
  document.querySelectorAll(".rview-btn").forEach((b) => {
    b.classList.toggle("active", b.dataset.rview === viewName);
  });
  $("timeline-body").classList.toggle("hidden", viewName !== "schedule");
  $("sched-weather-body").classList.toggle("hidden", viewName !== "sched_weather");
  $("poi-weather-body").classList.toggle("hidden", viewName !== "poi_weather");
}

async function fetchAndShowPoiWeather(poisToPreview, highlightTitle = "") {
  if (!poisToPreview || !poisToPreview.length) return;
  switchRightView("poi_weather");
  $("poi-weather-body").innerHTML = `<div class="empty-state"><p class="muted-sm">Đang tải dự báo thời tiết theo khung giờ...</p></div>`;
  try {
    const resp = await fetch("/api/poi-weather", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        pois: poisToPreview,
        start_date: $("inp-start-date").value,
        end_date: $("inp-end-date").value,
        day_start_hour: parseFloat($("inp-day-start").value) || 8.0,
        day_end_hour: parseFloat($("inp-day-end").value) || 20.0,
      }),
    });
    const data = await resp.json();
    state.poiWeather = data.poi_weather || [];
    state.poiWeatherTitle = highlightTitle;
    state.selectedDayFilter = "ALL";
    if (!state.solution) renderDayPillsFromDays(state.poiWeather);
    renderPoiWeather(state.poiWeather, highlightTitle);
  } catch (err) {
    showToast("Không tải được dự báo thời tiết POI: " + err.message);
  }
}

// =============================================================================
// GPS TRACKING & SIMULATION
// =============================================================================
function setGpsPosition(lat, lon, sourceLabel = "GPS") {
  state.gpsLat = lat;
  state.gpsLon = lon;
  $("gps-latlon").textContent = `${lat.toFixed(5)}, ${lon.toFixed(5)} (${sourceLabel})`;
  $("gps-dot").className = "dot dot-on";
  $("gps-status-text").textContent = "GPS: Đã định vị";
  $("btn-recenter-gps").classList.remove("hidden");

  if (!state.gpsMarker) {
    state.gpsMarker = L.marker([lat, lon], {
      icon: L.divIcon({ className: "gps-pulse", iconSize: [16, 16], iconAnchor: [8, 8] }),
      zIndexOffset: 1000,
    })
      .bindPopup("📍 Vị trí GPS hiện tại của bạn")
      .addTo(state.map);
  } else {
    state.gpsMarker.setLatLng([lat, lon]);
  }
  updateGpsNearestDisplay();
  handleGpsGeofence(lat, lon);
  checkScheduleDrift();
}

function getEffectiveNow() {
  const useSim = $("chk-sim-time") && $("chk-sim-time").checked;
  if (useSim) {
    const dVal = Math.max(1, parseInt($("inp-sim-day").value, 10) || 1);
    const tStr = ($("inp-sim-time").value || "11:00").trim();
    const [hh, mm] = tStr.split(":").map((x) => parseInt(x, 10) || 0);
    return { dayIdx: dVal - 1, rawDiff: dVal - 1, phase: "during", timeMin: hh * 60 + mm, timeStr: tStr, isSim: true };
  }
  const now = new Date();
  let startIso = null;
  if (state.solution && state.solution.days && state.solution.days.length) {
    const d0 = state.solution.days[0];
    if (d0.day_date_iso) {
      startIso = d0.day_date_iso;
    } else if (d0.day_date && d0.day_date.includes("/")) {
      const [dd, mm, yyyy] = d0.day_date.split("/");
      if (yyyy && mm && dd) startIso = `${yyyy}-${mm.padStart(2, "0")}-${dd.padStart(2, "0")}`;
    }
  }
  if (!startIso && $("inp-start-date") && $("inp-start-date").value) {
    startIso = $("inp-start-date").value;
  }

  let rawDiff = 0;
  let dayIdx = 0;
  let phase = "during";
  if (startIso) {
    const startD = new Date(startIso + "T00:00:00");
    const todayD = new Date(now.getFullYear(), now.getMonth(), now.getDate());
    rawDiff = Math.round((todayD - startD) / 86400000);
    const maxD = state.solution && state.solution.days ? state.solution.days.length - 1 : 0;
    if (rawDiff < 0) {
      phase = "before";
      dayIdx = -1;
    } else if (rawDiff > maxD) {
      phase = "after";
      dayIdx = maxD + 1;
    } else {
      phase = "during";
      dayIdx = rawDiff;
    }
  }
  const hh = String(now.getHours()).padStart(2, "0");
  const mm = String(now.getMinutes()).padStart(2, "0");
  return { dayIdx, rawDiff, phase, timeMin: now.getHours() * 60 + now.getMinutes(), timeStr: `${hh}:${mm}`, isSim: false };
}

function handleGpsGeofence(lat, lon) {
  if (!state.solution) return;
  const eff = getEffectiveNow();
  if (eff.phase !== "during") return;
  const day = state.solution.days[eff.dayIdx];
  if (!day) return;

  if (state.visitingPoiId !== null) {
    const curV = day.visits.find((v) => v.poi_id === state.visitingPoiId);
    if (curV && haversineMeters(lat, lon, curV.lat, curV.lon) > 350) {
      state.visitedPoiIds.add(curV.poi_id);
      state.visitingPoiId = null;
      showToast(`✅ GPS phát hiện bạn đã rời "${curV.poi_name}" — tự động đánh dấu Đã hoàn thành!`, 3500);
      renderSolution(state.solution);
    }
  }

  for (const v of day.visits) {
    if (state.visitedPoiIds.has(v.poi_id) || state.visitingPoiId === v.poi_id) continue;
    if (haversineMeters(lat, lon, v.lat, v.lon) <= 250) {
      state.visitingPoiId = v.poi_id;
      showToast(`📍 GPS phát hiện bạn đã tới "${v.poi_name}" — đánh dấu Đang tham quan!`, 3500);
      renderSolution(state.solution);
      break;
    }
  }
}

function markPoiVisiting(poiId, poiName) {
  state.visitedPoiIds.delete(poiId);
  state.skippedPoiIds.delete(poiId);
  state.visitingPoiId = poiId;
  showToast(`📍 Đã đánh dấu Đang tham quan "${poiName}"!`);
  if (state.solution) renderSolution(state.solution);
}

function markPoiCompleted(poiId, poiName) {
  state.visitedPoiIds.add(poiId);
  if (state.visitingPoiId === poiId) state.visitingPoiId = null;
  showToast(`✅ Đã hoàn thành "${poiName}" — đang cập nhật phần lịch trình còn lại bằng PA5...`);
  if (state.solution) {
    renderSolution(state.solution);
    runDynamicPA5(false);
  }
}

function markPoiSkipped(poiId, poiName) {
  state.skippedPoiIds.add(poiId);
  state.visitedPoiIds.delete(poiId);
  if (state.visitingPoiId === poiId) state.visitingPoiId = null;
  showToast(`⏭ Đã bỏ qua "${poiName}" — PA5 đang tối ưu bù lịch trình...`);
  if (state.solution) runDynamicPA5(false);
}

function checkScheduleDrift() {
  const banner = $("drift-banner");
  const elDone = $("trip-completed-count");
  const elVis = $("trip-visiting-name");
  const elStat = $("trip-drift-status");

  if (!state.solution) {
    if (banner) banner.classList.add("hidden");
    return;
  }

  const eff = getEffectiveNow();
  const visitingObj =
    state.visitingPoiId !== null
      ? state.solution.days.flatMap((d) => d.visits).find((v) => v.poi_id === state.visitingPoiId)
      : null;

  if (elDone) elDone.textContent = `${state.visitedPoiIds.size} điểm`;
  if (elVis) elVis.textContent = visitingObj ? visitingObj.poi_name : "Chưa check-in";

  if (eff.phase === "before") {
    const daysLeft = Math.abs(eff.rawDiff);
    const startDateLabel = state.solution.days[0] ? state.solution.days[0].day_date : "";
    if (elStat) {
      elStat.textContent = `🗓️ Chuyến đi chưa bắt đầu (còn ${daysLeft} ngày — khởi hành ${startDateLabel})`;
    }
    if (banner) banner.classList.add("hidden");
    return;
  }
  if (eff.phase === "after") {
    if (elStat) elStat.textContent = "🏁 Chuyến đi đã kết thúc";
    if (banner) banner.classList.add("hidden");
    return;
  }

  const day = state.solution.days[eff.dayIdx];

  if (!day || !day.visits.length) {
    if (elStat) elStat.textContent = "🟢 Đúng tiến độ";
    if (banner) banner.classList.add("hidden");
    return;
  }

  let alertHtml = "";
  let severe = false;
  let anchorIdForKeep = null;

  if (visitingObj && eff.timeMin > visitingObj.depart_min + 2) {
    const overM = Math.round(eff.timeMin - visitingObj.depart_min);
    severe = overM >= 15;
    const nextAfter = day.visits.find(
      (v) => !state.visitedPoiIds.has(v.poi_id) && v.poi_id !== state.visitingPoiId
    );
    anchorIdForKeep = nextAfter ? nextAfter.poi_id : null;
    if (elStat) elStat.textContent = `🟠 Lố giờ rời +${overM}p tại ${visitingObj.poi_name}`;
    alertHtml = `
      <div>
        <strong>⚠️ Vị trí / Thời gian chưa khớp lịch trình (Lố giờ +${overM} phút):</strong>
        Bạn vẫn đang ở <b>${visitingObj.poi_name}</b> (lịch rời ${visitingObj.depart_str}, hiện tại ${eff.timeStr}). Bạn có muốn tính lại toàn bộ lịch trình còn lại không?
      </div>
      <div class="drift-actions">
        <button class="btn btn-sm btn-accent" id="btn-drift-yes">✅ Có — Tính lại toàn bộ</button>
        ${
          nextAfter
            ? `<button class="btn btn-sm btn-primary" id="btn-drift-no">🚗 Không — Giữ "${nextAfter.poi_name}", đẩy giờ điểm sau</button>`
            : ""
        }
      </div>
    `;
  } else {
    const nextPending = day.visits.find(
      (v) => !state.visitedPoiIds.has(v.poi_id) && v.poi_id !== state.visitingPoiId
    );
    if (nextPending) {
      let etaMin = eff.timeMin;
      let distNote = "";
      if (state.gpsLat !== null && state.gpsLon !== null) {
        const dM = haversineMeters(state.gpsLat, state.gpsLon, nextPending.lat, nextPending.lon);
        const travelMin = Math.round(((dM / 1000.0) * 1.28 / 28.0) * 60.0);
        etaMin = eff.timeMin + travelMin;
        distNote = ` (cách ${dM < 1000 ? Math.round(dM) + "m" : (dM / 1000).toFixed(1) + "km"}, đi ~${travelMin}p)`;
      }
      if (etaMin > nextPending.start_min + 5 || eff.timeMin >= nextPending.start_min + 2) {
        const lateM = Math.round(Math.max(etaMin - nextPending.start_min, eff.timeMin - nextPending.start_min));
        severe = lateM >= 15;
        anchorIdForKeep = nextPending.poi_id;
        if (elStat) elStat.textContent = `🔴 Trễ giờ đến +${lateM}p tới ${nextPending.poi_name}`;
        alertHtml = `
          <div>
            <strong>⚠️ Vị trí hiện tại chưa khớp với lịch trình (Trễ ~${lateM} phút):</strong>
            Lịch <b>${nextPending.start_str}</b> đến <b>${nextPending.poi_name}</b>, nhưng lúc ${eff.timeStr} bạn vẫn chưa tới${distNote}. Bạn có muốn cập nhật lại toàn bộ theo GPS không?
          </div>
          <div class="drift-actions">
            <button class="btn btn-sm btn-accent" id="btn-drift-yes">✅ Có — Tính lại toàn bộ từ GPS</button>
            <button class="btn btn-sm btn-primary" id="btn-drift-no">🚗 Không — Đang tới "${nextPending.poi_name}" (tính lại giờ &amp; điểm sau)</button>
          </div>
        `;
      } else {
        if (elStat) elStat.textContent = `🟢 Đúng tiến độ (tiếp theo: ${nextPending.poi_name} lúc ${nextPending.start_str})`;
      }
    } else {
      if (elStat) elStat.textContent = "🟢 Đã hoàn thành toàn bộ điểm trong ngày!";
    }
  }

  if (alertHtml && banner) {
    banner.innerHTML = alertHtml;
    banner.classList.toggle("drift-severe", severe);
    banner.classList.remove("hidden");
    const btnYes = $("btn-drift-yes");
    if (btnYes) btnYes.onclick = () => runDynamicPA5(false, "full_gps", null);
    const btnNo = $("btn-drift-no");
    if (btnNo) btnNo.onclick = () => runDynamicPA5(false, "keep_next", anchorIdForKeep);
  } else if (banner) {
    banner.classList.add("hidden");
  }
}

function showDynamicConfirmModal({ title, bodyHtml, yesLabel, noLabel, onYes, onNo }) {
  const modal = $("confirm-modal");
  $("confirm-modal-title").textContent = title;
  $("confirm-modal-body").innerHTML = bodyHtml;
  const btnYes = $("btn-confirm-yes");
  const btnNo = $("btn-confirm-no");
  const btnCancel = $("btn-confirm-cancel");

  btnYes.textContent = yesLabel || "✅ Có — Tính lại toàn bộ theo GPS";
  btnNo.textContent = noLabel || "🚗 Không — Giữ điểm gần nhất, tính lại giờ & điểm sau";
  btnNo.classList.toggle("hidden", !onNo);

  const close = () => modal.classList.add("hidden");
  btnYes.onclick = () => {
    close();
    if (onYes) onYes();
  };
  btnNo.onclick = () => {
    close();
    if (onNo) onNo();
  };
  btnCancel.onclick = close;
  modal.classList.remove("hidden");
}

async function checkAndPromptDynamicUpdate(isAuto = false) {
  if (!state.solution) {
    if (!isAuto) showToast("Hãy bấm '✨ Lập lịch tối ưu (PA3)' trước rồi mới kiểm tra PA5!", 4000);
    return;
  }
  const useSim = $("chk-sim-time") && $("chk-sim-time").checked;
  const nowLocal = new Date();
  const clientDateIso = `${nowLocal.getFullYear()}-${String(nowLocal.getMonth() + 1).padStart(2, "0")}-${String(nowLocal.getDate()).padStart(2, "0")}`;
  const clientTimeMin = nowLocal.getHours() * 60 + nowLocal.getMinutes();
  const payload = {
    gps_lat: state.gpsLat,
    gps_lon: state.gpsLon,
    auto_trigger: Boolean(isAuto),
    visited_poi_ids: Array.from(state.visitedPoiIds),
    visiting_poi_id: state.visitingPoiId,
    skipped_poi_ids: Array.from(state.skippedPoiIds),
    sim_time_str: useSim ? ($("inp-sim-time").value || null) : null,
    sim_day_idx: useSim ? Math.max(0, (parseInt($("inp-sim-day").value, 10) || 1) - 1) : null,
    client_date: clientDateIso,
    client_time_min: clientTimeMin,
  };

  try {
    const resp = await fetch("/api/check-alerts", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const info = await resp.json();
    if (info.live_weather) renderLiveWeatherCard(info.live_weather);

    const futureAlertList = (info.affected_future_pois || [])
      .map(
        (p) =>
          `<li><strong>${p.poi_name}</strong> (${p.environment} · Ngày ${p.day_number}, ${p.time_range}` +
          `${p.in_progress ? ` · <span style="color:#d97706;font-weight:700;">Đang tham quan${p.bad_at_str ? `, xấu lúc ${p.bad_at_str}` : ""}</span>` : ""}): ` +
          `<em>${p.new_desc}</em> (${Number(p.new_rain_mm_h || 0).toFixed(2)} mm/h) · ` +
          `W: <b>${p.w_old} → ${p.w_new}</b>${p.c_new < p.c_old ? `, C: <b>${p.c_old} → ${p.c_new}</b>` : ""}</li>`
      )
      .join("");
    const futureAlertHtml = futureAlertList
      ? `<div style="margin-top:8px;"><strong>🌩️ Dự báo các điểm phía sau vừa chuyển xấu:</strong><ul style="margin:4px 0 0 18px;font-size:12.5px;">${futureAlertList}</ul></div>`
      : "";

    if (info.gps_mismatch) {
      const poiName = info.mismatch_poi_name || "điểm sắp tới";
      const weatherNote = info.weather_changed
        ? `<br/><br/>🌧️ <strong>Đồng thời thời tiết hiện tại có biến động:</strong> ${info.weather_event} (${info.live_weather.rain_mm_h} mm/h, gió ${info.live_weather.wind_ms} m/s).`
        : "";
      showDynamicConfirmModal({
        title: "⚠️ Vị trí hiện tại chưa khớp với lịch trình",
        bodyHtml: `
          <div>${info.mismatch_detail}${weatherNote}${futureAlertHtml}</div>
          <div style="margin-top:10px;"><strong>Bạn có muốn cập nhật lại toàn bộ lịch trình theo vị trí GPS &amp; dự báo mới nhất không?</strong></div>
          <ul style="margin:6px 0 0 18px;font-size:12.5px;color:#475569;">
            <li><strong>Chọn Có:</strong> PA5 tính lại toàn bộ lịch trình còn lại dựa theo tọa độ GPS và dự báo mới nhất của tất cả POI.</li>
            <li><strong>Chọn Không:</strong> Hiểu là bạn đang tới <b>${poiName}</b> — hệ thống giữ điểm này, cập nhật lại giờ đến, thời lượng lưu trú và tính lại các điểm phía sau.</li>
          </ul>
        `,
        yesLabel: "✅ Có — Tính lại toàn bộ theo GPS & dự báo mới",
        noLabel: `🚗 Không — Giữ "${poiName}", tính lại giờ & điểm sau`,
        onYes: () => runDynamicPA5(false, "full_gps", null),
        onNo: () => runDynamicPA5(false, "keep_next", info.mismatch_poi_id),
      });
      return;
    }

    if (info.forecast_changed || info.weather_changed) {
      const eff = getEffectiveNow();
      const day = state.solution.days[eff.dayIdx];
      const nextV = day ? day.visits.find((v) => !state.visitedPoiIds.has(v.poi_id) && v.poi_id !== state.visitingPoiId) : null;
      const liveNote = info.weather_changed
        ? `<div>Thời tiết thực tế tại vị trí hiện tại: <strong>${info.weather_event}</strong> (${info.live_weather.temp_c}°C, mưa ${info.live_weather.rain_mm_h} mm/h, gió ${info.live_weather.wind_ms} m/s).</div>`
        : `<div>Đã cập nhật dự báo mới nhất cho toàn bộ <strong>${info.forecast_pois_checked || state.pois.length} POI</strong> lúc ${info.forecast_checked_at || ""}.</div>`;
      showDynamicConfirmModal({
        title: info.forecast_changed ? "🌩️ Dự báo thời tiết điểm phía sau chuyển xấu" : "🌧️ Thời tiết có sự thay đổi",
        bodyHtml: `
          ${liveNote}
          ${futureAlertHtml}
          <div style="margin-top:10px;"><strong>Bạn có muốn PA5 cập nhật lại lịch trình ưu tiên hợp lý hơn theo dự báo mới không?</strong></div>
        `,
        yesLabel: "✅ Có — Cập nhật lại lịch trình (PA5)",
        noLabel: nextV ? `🚗 Không — Giữ "${nextV.poi_name}", chỉ tính lại phía sau` : null,
        onYes: () => runDynamicPA5(false, "full_gps", null),
        onNo: nextV ? () => runDynamicPA5(false, "keep_next", nextV.poi_id) : null,
      });
      return;
    }

    // Nếu không có biến động bất thường:
    if (!isAuto) {
      runDynamicPA5(false, "full_gps", null);
    }
  } catch (err) {
    if (!isAuto) runDynamicPA5(false, "full_gps", null);
  }
}

function updateGpsNearestDisplay() {
  if (state.gpsLat === null || !state.pois.length) return;
  let best = null;
  let bestM = Infinity;
  state.pois.forEach((p) => {
    const d = haversineMeters(state.gpsLat, state.gpsLon, p.lat, p.lon);
    if (d < bestM) {
      bestM = d;
      best = p;
    }
  });
  if (best) {
    const distStr = bestM < 1000 ? `${Math.round(bestM)} m` : `${(bestM / 1000).toFixed(2)} km`;
    $("gps-nearest").textContent = `${best.name} (cách ${distStr})`;
  }
}

function toggleLiveGps() {
  if (state.gpsWatchId !== null) {
    navigator.geolocation.clearWatch(state.gpsWatchId);
    state.gpsWatchId = null;
    $("btn-gps-toggle").textContent = "📍 Bật theo dõi GPS trực tiếp";
    $("gps-dot").className = "dot dot-off";
    $("gps-status-text").textContent = "GPS: Tắt";
    showToast("Đã tắt theo dõi GPS trực tiếp.");
    return;
  }

  if (!navigator.geolocation) {
    showToast("Trình duyệt không hỗ trợ GPS. Hãy dùng nút chọn vị trí trên bản đồ.", 4500);
    return;
  }

  $("gps-status-text").textContent = "GPS: Đang dò...";
  state.gpsWatchId = navigator.geolocation.watchPosition(
    (pos) => {
      const lat = pos.coords.latitude;
      const lon = pos.coords.longitude;
      setGpsPosition(lat, lon, "GPS thực");
      $("btn-gps-toggle").textContent = "⏹ Tắt theo dõi GPS trực tiếp";
      // Chỉ tự đưa bản đồ về GPS duy nhất 1 lần đầu tiên; không ép panTo lặp lại để người dùng kéo bản đồ tự do!
      if (!state.hasCenteredOnGps) {
        state.hasCenteredOnGps = true;
        state.map.panTo([lat, lon]);
      }

      // Nếu đang bật tự động cập nhật & di chuyển > 300m, tự gọi PA5 đồng bộ thời tiết + lịch trình
      if ($("chk-auto-sync").checked && state.solution) {
        const moved =
          !state.lastSyncedGps ||
          haversineMeters(state.lastSyncedGps.lat, state.lastSyncedGps.lon, lat, lon) >= 300;
        if (moved) {
          state.lastSyncedGps = { lat, lon };
          checkAndPromptDynamicUpdate(true);
        }
      }
    },
    (err) => {
      showToast("Không lấy được GPS trình duyệt (" + err.message + "). Bạn có thể click chọn trên bản đồ.", 4500);
      $("gps-status-text").textContent = "GPS: Lỗi quyền";
      state.gpsWatchId = null;
    },
    { enableHighAccuracy: true, maximumAge: 5000, timeout: 10000 }
  );
}

function autoDetectInitialGps() {
  if (!navigator.geolocation) return;
  navigator.geolocation.getCurrentPosition(
    (pos) => {
      const lat = pos.coords.latitude;
      const lon = pos.coords.longitude;
      setGpsPosition(lat, lon, "GPS tự động");
      // Nếu vị trí GPS của người dùng nằm trong bán kính 80km so với khu vực POI đang chọn -> tự động đặt làm điểm xuất phát!
      if (state.depot && haversineMeters(lat, lon, state.depot.lat, state.depot.lon) <= 80000) {
        state.depot = {
          ...state.depot,
          name: "Vị trí hiện tại của bạn (GPS)",
          lat,
          lon,
        };
        renderDepot();
        renderCandidateMarkers();
        showToast("📍 Đã tự động nhận vị trí GPS của bạn làm điểm xuất phát!", 4000);
      } else {
        showToast("📍 Đã nhận vị trí GPS của bạn!", 3000);
      }
    },
    () => {
      // Người dùng từ chối hoặc thiết bị không hỗ trợ -> giữ nguyên depot mặc định
    },
    { enableHighAccuracy: true, timeout: 8000, maximumAge: 30000 }
  );
}

function setMapPickMode(target) {
  state.mapPickTarget = target;
  const hint = $("map-hint");
  if (!target) {
    hint.classList.add("hidden");
    $("btn-gps-pick").textContent = "🗺 Chọn vị trí GPS bằng cách click bản đồ";
    return;
  }
  const labels = {
    gps: "🖱️ Click lên bản đồ để đặt vị trí GPS mô phỏng",
    start_depot: "🖱️ Click lên bản đồ để chọn Khách sạn / Điểm bắt đầu",
    end_depot: "🖱️ Click lên bản đồ để chọn Khách sạn / Điểm kết thúc",
  };
  hint.textContent = labels[target] || "";
  hint.classList.remove("hidden");
  $("btn-gps-pick").textContent =
    target === "gps" ? "❌ Hủy chọn GPS trên bản đồ" : "🗺 Chọn vị trí GPS bằng cách click bản đồ";
}

async function navigateToTarget(toLat, toLon, targetName) {
  const fromLat = state.gpsLat !== null ? state.gpsLat : state.depot ? state.depot.lat : null;
  const fromLon = state.gpsLon !== null ? state.gpsLon : state.depot ? state.depot.lon : null;
  if (fromLat === null || fromLon === null) {
    showToast("Chưa có tọa độ xuất phát để dẫn đường!");
    return;
  }
  const originLabel = state.gpsLat !== null ? "Vị trí GPS của bạn" : state.depot.name;
  try {
    const resp = await fetch(
      `/api/route-nav?from_lat=${fromLat}&from_lon=${fromLon}&to_lat=${toLat}&to_lon=${toLon}`
    );
    const data = await resp.json();
    state.navLayer.clearLayers();
    L.polyline(data.coords, {
      color: "#2563eb",
      weight: 6,
      opacity: 0.9,
      dashArray: "10, 8",
    }).addTo(state.navLayer);
    state.map.fitBounds(data.coords, { padding: [45, 45] });

    $("nav-target-text").innerHTML = `Từ <strong>${originLabel}</strong> → <strong>${targetName}</strong>: <strong>${data.distance_km} km</strong> (~${data.duration_min} phút)`;
    const gUrl = `https://www.google.com/maps/dir/?api=1&origin=${fromLat},${fromLon}&destination=${toLat},${toLon}&travelmode=driving`;
    $("link-nav-gmaps").href = gUrl;
    $("link-nav-gmaps").classList.remove("hidden");
    $("btn-nav-clear").classList.remove("hidden");
    showToast(`🧭 Đang dẫn đường tới "${targetName}" (${data.distance_km} km, ~${data.duration_min}p)`);
  } catch (err) {
    showToast("Không vẽ được tuyến dẫn đường: " + err.message);
  }
}

function clearNavigation() {
  if (state.navLayer) state.navLayer.clearLayers();
  $("nav-target-text").textContent = "Chọn một điểm trong lịch trình để bắt đầu dẫn đường từ vị trí GPS của bạn.";
  $("link-nav-gmaps").classList.add("hidden");
  $("btn-nav-clear").classList.add("hidden");
}

function navigateToNextStop() {
  if (!state.solution) return;
  for (const day of state.solution.days) {
    for (const v of day.visits) {
      if (!v.locked) {
        navigateToTarget(v.lat, v.lon, v.poi_name);
        return;
      }
    }
  }
  const endDep = state.solution.end_depot || state.solution.depot;
  navigateToTarget(endDep.lat, endDep.lon, endDep.name);
}

function startLiveClock() {
  const tick = () => {
    const now = new Date();
    const el = $("live-clock");
    if (el) {
      el.textContent = now.toLocaleTimeString("vi-VN") + " • " + now.toLocaleDateString("vi-VN");
    }
  };
  tick();
  setInterval(tick, 1000);
}

function renderLiveWeatherCard(lw) {
  const box = $("live-weather-box");
  if (!box || !lw) return;
  const lwIcon = getWeatherIcon(lw.weather_desc, lw.rain_mm_h, 1.0, lw.weather_main);
  box.innerHTML = `
    <div><strong>Trạng thái:</strong> ${lwIcon} ${lw.weather_desc} (${lw.weather_main})</div>
    <div><strong>Nhiệt độ:</strong> ${lw.temp_c}°C (Cảm giác ${lw.feels_like_c}°C) · <strong>Ẩm:</strong> ${lw.humidity}%</div>
    <div><strong>Mưa:</strong> ${Number(lw.rain_mm_h || 0).toFixed(2)} mm/h · <strong>Gió:</strong> ${lw.wind_ms} m/s</div>
    <div class="muted-xs">Nguồn: ${lw.source} · Lúc ${lw.fetched_at}</div>
  `;
}

function setupAutoSyncTimer() {
  if (state.autoSyncTimer) {
    clearInterval(state.autoSyncTimer);
    state.autoSyncTimer = null;
  }
  const enabled = $("chk-auto-sync").checked;
  if (!enabled) {
    showToast("Đã tắt chế độ tự động đồng bộ thời tiết.");
    return;
  }
  const mins = Math.max(1, Math.min(120, parseInt($("inp-auto-interval-min")?.value, 10) || 5));
  const ms = mins * 60000;
  state.autoSyncTimer = setInterval(() => {
    if (state.solution) {
      checkAndPromptDynamicUpdate(true);
    }
  }, ms);
  showToast(`Đã bật tự động kiểm tra GPS & dự báo tất cả POI mỗi ${mins} phút!`);
}

// =============================================================================
// API CALLS: SEARCH, PA3 PLAN, PA5 DYNAMIC UPDATE
// =============================================================================
async function runSearchPoi() {
  const q = $("inp-search").value.trim();
  if (q.length < 2) return;
  const box = $("search-results");
  box.innerHTML = `<div class="search-item muted-sm">Đang tìm kiếm trên OpenStreetMap...</div>`;
  box.classList.remove("hidden");
  try {
    const center = state.depot || (state.map ? { lat: state.map.getCenter().lat, lon: state.map.getCenter().lng } : null);
    const bias = center ? `&lat=${center.lat.toFixed(4)}&lon=${center.lon.toFixed(4)}` : "";
    const resp = await fetch(`/api/search-poi?q=${encodeURIComponent(q)}${bias}`);
    const data = await resp.json();
    box.innerHTML = "";
    if (!data.results.length) {
      box.innerHTML = `<div class="search-item muted-sm">Không tìm thấy địa điểm phù hợp.</div>`;
      return;
    }
    data.results.forEach((item) => {
      const row = document.createElement("div");
      row.className = "search-item";
      row.innerHTML = `
        <div class="search-item-top">
          <div style="min-width:0;">
            <div class="search-item-name">${item.name}</div>
            <div class="search-item-addr" title="${item.address}">${item.address}</div>
          </div>
          <div style="display:flex;gap:4px;flex-shrink:0;">
            <button class="btn btn-sm btn-outline btn-wf-preview" title="Xem dự báo thời tiết điểm này">🌦</button>
            <button class="btn btn-sm btn-primary btn-add-poi">+ Thêm</button>
          </div>
        </div>
        <div class="search-item-dur">
          <span>⏱ Lưu trú (phút): Tối thiểu</span>
          <input type="number" class="inp-s-min" min="10" max="480" step="5" value="${item.min_duration || 45}" />
          <span>Tối đa</span>
          <input type="number" class="inp-s-max" min="15" max="600" step="5" value="${item.max_duration || 120}" />
        </div>
      `;
      row.querySelector(".btn-wf-preview").onclick = () => {
        fetchAndShowPoiWeather([item], item.name);
      };
      row.querySelector(".btn-add-poi").onclick = () => {
        const minD = Math.max(10, parseFloat(row.querySelector(".inp-s-min").value) || 45);
        const maxD = Math.max(minD, parseFloat(row.querySelector(".inp-s-max").value) || 120);
        const added = { ...item, id: state.pois.length + 1, min_duration: minD, max_duration: maxD, selected: true };
        state.pois.unshift(added);
        renderPoiList();
        renderCandidateMarkers();
        state.map.setView([item.lat, item.lon], 14);
        box.classList.add("hidden");
        $("inp-search").value = "";
        showToast(`Đã thêm "${item.name}" (${minD}–${maxD}p) — đang tải đánh giá & dự báo thời tiết!`);
        fetchAndShowPoiWeather([added], `${added.name} (${added.environment}, ${minD}–${maxD}p)`);
        // Tự động làm giàu dữ liệu đánh giá Google Maps (SerpAPI Q_i) & shelter từ backend
        fetch("/api/poi-enrich", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(added),
        })
          .then((r) => (r.ok ? r.json() : null))
          .then((info) => {
            if (!info) return;
            added.quality_score = info.quality_score;
            added.gmaps_rating = info.gmaps_rating;
            added.gmaps_reviews = info.gmaps_reviews;
            added.shelter_count = info.shelter_count;
            renderPoiList();
          })
          .catch(() => {});
      };
      box.appendChild(row);
    });
  } catch (err) {
    box.innerHTML = `<div class="search-item muted-sm">Lỗi tìm kiếm: ${err.message}</div>`;
  }
}

async function runSearchHotel(isEnd = false) {
  const inp = isEnd ? $("inp-end-hotel-search") : $("inp-hotel-search");
  const box = isEnd ? $("end-hotel-search-results") : $("hotel-search-results");
  const q = inp.value.trim();
  if (q.length < 2) return;
  box.innerHTML = `<div class="search-item muted-sm">Đang tìm khách sạn / địa điểm...</div>`;
  box.classList.remove("hidden");
  try {
    const center = state.depot || (state.map ? { lat: state.map.getCenter().lat, lon: state.map.getCenter().lng } : null);
    const bias = center ? `&lat=${center.lat.toFixed(4)}&lon=${center.lon.toFixed(4)}` : "";
    const resp = await fetch(`/api/search-poi?q=${encodeURIComponent(q)}${bias}`);
    const data = await resp.json();
    box.innerHTML = "";
    if (!data.results.length) {
      box.innerHTML = `<div class="search-item muted-sm">Không tìm thấy địa điểm.</div>`;
      return;
    }
    data.results.forEach((item) => {
      const row = document.createElement("div");
      row.className = "search-item";
      row.innerHTML = `
        <div style="min-width:0;">
          <div class="search-item-name">${item.name}</div>
          <div class="search-item-addr" title="${item.address}">${item.address}</div>
        </div>
        <button class="btn btn-sm btn-primary">Chọn</button>
      `;
      row.querySelector("button").onclick = () => {
        const picked = { ...item, id: 0 };
        if (isEnd) {
          state.endDepot = picked;
          showToast(`Đã chọn khách sạn kết thúc: "${item.name}"`);
        } else {
          state.depot = picked;
          showToast(`Đã chọn khách sạn bắt đầu: "${item.name}"`);
        }
        renderDepot();
        if (!state.solution) renderCandidateMarkers();
        state.map.setView([item.lat, item.lon], 14);
        box.classList.add("hidden");
        inp.value = "";
      };
      box.appendChild(row);
    });
  } catch (err) {
    box.innerHTML = `<div class="search-item muted-sm">Lỗi tìm kiếm: ${err.message}</div>`;
  }
}

async function runPlanPA3() {
  const selectedPois = state.pois.filter((p) => p.selected);
  if (!selectedPois.length) {
    showToast("Vui lòng chọn ít nhất 1 điểm tham quan (POI)!");
    return;
  }

  // Kiểm tra không cho lập lịch ngày trong quá khứ
  const todayIso = new Date().toISOString().slice(0, 10);
  if ($("inp-start-date").value < todayIso) {
    $("inp-start-date").value = todayIso;
    showToast("Không thể lập lịch ngày trong quá khứ — đã tự động chuyển về hôm nay!", 4000);
  }
  if ($("inp-end-date").value < $("inp-start-date").value) {
    $("inp-end-date").value = $("inp-start-date").value;
  }

  setLoading(true, "Đang lấy dữ liệu đường đi, dự báo thời tiết theo giờ và tối ưu bằng PA3 (ALNS + ALS)...");
  try {
    const nowLocal = new Date();
    const clientDateIso = `${nowLocal.getFullYear()}-${String(nowLocal.getMonth() + 1).padStart(2, "0")}-${String(nowLocal.getDate()).padStart(2, "0")}`;
    const clientTimeMin = nowLocal.getHours() * 60 + nowLocal.getMinutes();
    const payload = {
      depot: state.depot,
      end_depot: state.useDiffEndDepot && state.endDepot ? state.endDepot : null,
      pois: selectedPois,
      start_date: $("inp-start-date").value,
      end_date: $("inp-end-date").value,
      day_start_hour: parseFloat($("inp-day-start").value) || 8.0,
      day_end_hour: parseFloat($("inp-day-end").value) || 20.0,
      category_scores: state.categoryScores,
      lambda_1: parseFloat($("inp-l1").value) || 0.5,
      lambda_2: parseFloat($("inp-l2").value) || 0.3,
      lambda_3: parseFloat($("inp-l3").value) || 0.2,
      time_limit_sec: parseFloat($("inp-time-limit").value) || 4.0,
      client_date: clientDateIso,
      client_time_min: clientTimeMin,
    };

    const resp = await fetch("/api/plan", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.detail || "Lỗi máy chủ");

    state.selectedDayFilter = "ALL";
    state.visitedPoiIds = new Set();
    state.visitingPoiId = null;
    state.skippedPoiIds = new Set();
    renderSolution(data);
    showToast(`Hoàn tất lập lịch PA3: ${data.summary.visited_count} điểm, Z₁ = ${data.summary.z1.toFixed(1)}!`);
  } catch (err) {
    showToast("Lỗi lập lịch PA3: " + err.message, 5000);
  } finally {
    setLoading(false);
  }
}

async function runDynamicPA5(isAuto = false, reoptMode = "full_gps", anchorNextPoiId = null) {
  if (!state.solution) {
    if (!isAuto) showToast("Hãy bấm '✨ Lập lịch tối ưu (PA3)' trước rồi mới làm mới PA5!", 4000);
    return;
  }

  if (!isAuto) {
    const modeDesc =
      reoptMode === "keep_next"
        ? "Đang giữ điểm sắp tới, tính lại giờ đến, thời lượng lưu trú & các điểm phía sau (PA5)..."
        : "Đang tải thời tiết trực tuyến & tính lại toàn bộ lịch trình còn lại theo GPS (PA5)...";
    setLoading(true, modeDesc);
  }
  try {
    const useSim = $("chk-sim-time") && $("chk-sim-time").checked;
    const nowLocal = new Date();
    const clientDateIso = `${nowLocal.getFullYear()}-${String(nowLocal.getMonth() + 1).padStart(2, "0")}-${String(nowLocal.getDate()).padStart(2, "0")}`;
    const clientTimeMin = nowLocal.getHours() * 60 + nowLocal.getMinutes();
    const payload = {
      gps_lat: state.gpsLat,
      gps_lon: state.gpsLon,
      auto_trigger: Boolean(isAuto),
      time_limit_sec: 2.0,
      visited_poi_ids: Array.from(state.visitedPoiIds),
      visiting_poi_id: state.visitingPoiId,
      skipped_poi_ids: Array.from(state.skippedPoiIds),
      sim_time_str: useSim ? ($("inp-sim-time").value || null) : null,
      sim_day_idx: useSim ? Math.max(0, (parseInt($("inp-sim-day").value, 10) || 1) - 1) : null,
      reopt_mode: reoptMode,
      anchor_next_poi_id: anchorNextPoiId,
      client_date: clientDateIso,
      client_time_min: clientTimeMin,
    };

    const resp = await fetch("/api/dynamic-update", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.detail || "Lỗi cập nhật động");

    renderSolution(data);
    if (data.diff_info && data.diff_info.live_weather) {
      renderLiveWeatherCard(data.diff_info.live_weather);
    }
    if (data.gps_info && data.gps_info.arrived_at_poi) {
      showToast(`GPS tại "${data.gps_info.arrived_at_poi}" — đã đồng bộ thời tiết & cập nhật PA5!`, 4500);
    } else {
      showToast(
        isAuto
          ? "Tự động đồng bộ thời tiết trực tuyến & cập nhật lịch trình PA5!"
          : "Đã làm mới thời tiết trực tuyến & tái tối ưu hành trình (PA5)!",
        3800
      );
    }
  } catch (err) {
    if (!isAuto) showToast("Lỗi cập nhật động PA5: " + err.message, 5000);
  } finally {
    if (!isAuto) setLoading(false);
  }
}

// =============================================================================
// EVENT BINDINGS
// =============================================================================
function bindEvents() {
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      $(btn.dataset.tab).classList.add("active");
    });
  });

  $("sel-preset").addEventListener("change", (e) => loadPreset(e.target.value));
  $("btn-plan-main").addEventListener("click", runPlanPA3);
  $("btn-dynamic-update").addEventListener("click", () => checkAndPromptDynamicUpdate(false));
  $("chk-auto-sync").addEventListener("change", setupAutoSyncTimer);
  const inpAutoMin = $("inp-auto-interval-min");
  if (inpAutoMin) {
    inpAutoMin.addEventListener("change", () => {
      if ($("chk-auto-sync").checked) setupAutoSyncTimer();
    });
  }
  if ($("chk-sim-time")) {
    $("chk-sim-time").addEventListener("change", () => {
      $("sim-time-box").classList.toggle("hidden", !$("chk-sim-time").checked);
      if (state.solution) renderSolution(state.solution);
    });
    $("inp-sim-day").addEventListener("change", () => {
      if (state.solution) renderSolution(state.solution);
    });
    $("inp-sim-time").addEventListener("change", () => {
      if (state.solution) renderSolution(state.solution);
    });
  }
  setInterval(() => {
    if (state.solution) checkScheduleDrift();
  }, 15000);
  $("btn-search").addEventListener("click", runSearchPoi);
  $("inp-search").addEventListener("keydown", (e) => {
    if (e.key === "Enter") runSearchPoi();
  });

  $("btn-select-all").addEventListener("click", () => {
    state.pois.forEach((p) => (p.selected = true));
    renderPoiList();
    if (!state.solution) renderCandidateMarkers();
  });
  $("btn-clear-all").addEventListener("click", () => {
    state.pois.forEach((p) => (p.selected = false));
    renderPoiList();
    if (!state.solution) renderCandidateMarkers();
  });

  $("btn-gps-quick").addEventListener("click", toggleLiveGps);
  $("btn-gps-toggle").addEventListener("click", toggleLiveGps);
  $("btn-recenter-gps").addEventListener("click", () => {
    if (state.gpsLat !== null && state.gpsLon !== null) {
      state.map.setView([state.gpsLat, state.gpsLon], 15);
    }
  });
  $("btn-gps-pick").addEventListener("click", () =>
    setMapPickMode(state.mapPickTarget === "gps" ? null : "gps")
  );
  $("btn-depot-pick-map").addEventListener("click", () => setMapPickMode("start_depot"));
  $("btn-end-depot-pick-map").addEventListener("click", () => setMapPickMode("end_depot"));
  $("btn-hotel-search").addEventListener("click", () => runSearchHotel(false));
  $("inp-hotel-search").addEventListener("keydown", (e) => {
    if (e.key === "Enter") runSearchHotel(false);
  });
  $("btn-end-hotel-search").addEventListener("click", () => runSearchHotel(true));
  $("inp-end-hotel-search").addEventListener("keydown", (e) => {
    if (e.key === "Enter") runSearchHotel(true);
  });
  $("chk-diff-end-depot").addEventListener("change", (e) => {
    state.useDiffEndDepot = e.target.checked;
    $("end-depot-box").classList.toggle("hidden", !state.useDiffEndDepot);
  });
  $("btn-depot-from-gps").addEventListener("click", () => {
    if (state.gpsLat === null) {
      showToast("Chưa có vị trí GPS — hãy bật GPS hoặc chọn trên bản đồ trước.");
      return;
    }
    state.depot = {
      ...state.depot,
      name: "Vị trí hiện tại (GPS)",
      lat: state.gpsLat,
      lon: state.gpsLon,
    };
    renderDepot();
    renderCandidateMarkers();
    showToast("Đã đặt điểm bắt đầu tại vị trí GPS của bạn!");
  });
  $("btn-end-depot-from-gps").addEventListener("click", () => {
    if (state.gpsLat === null) {
      showToast("Chưa có vị trí GPS — hãy bật GPS hoặc chọn trên bản đồ trước.");
      return;
    }
    state.endDepot = {
      ...(state.endDepot || state.depot),
      name: "Vị trí hiện tại (GPS)",
      lat: state.gpsLat,
      lon: state.gpsLon,
    };
    renderDepot();
    renderCandidateMarkers();
    showToast("Đã đặt điểm kết thúc tại vị trí GPS của bạn!");
  });

  // Right view toggle: Schedule vs Schedule Weather vs Individual POI Weather
  document.querySelectorAll(".rview-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const targetView = btn.dataset.rview;
      switchRightView(targetView);
      if (targetView === "poi_weather" && (!state.poiWeather || !state.poiWeather.length)) {
        const sel = state.pois.filter((p) => p.selected);
        if (sel.length) fetchAndShowPoiWeather(sel, "Tất cả điểm đến đã chọn");
      }
    });
  });

  // Navigation bar actions
  $("btn-nav-next").addEventListener("click", navigateToNextStop);
  $("btn-nav-clear").addEventListener("click", clearNavigation);

  // Chặn chọn ngày quá khứ trên input date
  $("inp-start-date").addEventListener("change", (e) => {
    const todayIso = new Date().toISOString().slice(0, 10);
    if (e.target.value < todayIso) {
      e.target.value = todayIso;
      showToast("Không thể chọn ngày trong quá khứ!");
    }
    $("inp-end-date").min = e.target.value;
    if ($("inp-end-date").value < e.target.value) {
      $("inp-end-date").value = e.target.value;
    }
  });



  document.querySelectorAll(".style-pills .pill").forEach((pill) => {
    pill.addEventListener("click", () => {
      document.querySelectorAll(".style-pills .pill").forEach((p) => p.classList.remove("active"));
      pill.classList.add("active");
      $("inp-l1").value = pill.dataset.l1;
      $("inp-l2").value = pill.dataset.l2;
      $("inp-l3").value = pill.dataset.l3;
    });
  });
}

document.addEventListener("DOMContentLoaded", initApp);
