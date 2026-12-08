/* HealthVision AI — Client Controller */

const state = {
  activeScreen: "home",
  statsPeriod: "weekly",
  selectedMeal: "Snacks",
  scannedFood: null, // food row from SQLite or AI estimate
  portionGrams: 100,
  cameraStream: null,
  dashboard: null,
  chatHistory: [],
};

const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => document.querySelectorAll(sel);

function showToast(msg) {
  const toast = $("#toast");
  $("#toast-message").textContent = msg;
  toast.classList.remove("hidden");
  clearTimeout(showToast._timer);
  showToast._timer = setTimeout(() => toast.classList.add("hidden"), 2800);
}

function formatReadableDate(isoStr) {
  const d = new Date(`${isoStr}T12:00:00`);
  return d.toLocaleDateString("en-US", { weekday: "short", day: "2-digit", month: "short", year: "numeric" });
}

/* ==================== NAVIGATION ==================== */
function switchScreen(name) {
  state.activeScreen = name;
  $$(".screen").forEach((el) => el.classList.toggle("active", el.id === `screen-${name}`));
  $$(".nav-item").forEach((btn) => btn.classList.toggle("active", btn.dataset.screen === name));

  if (name === "home") loadDashboard();
  if (name === "statistics") loadStatistics();
  if (name === "profile") loadProfile();
  if (name !== "scanner") stopCamera();
}

/* ==================== SCREEN 1: HOME ==================== */
async function loadDashboard() {
  try {
    const res = await fetch("/api/dashboard");
    const data = await res.json();
    state.dashboard = data;
    renderHome(data);
  } catch (err) {
    console.error("Failed to load dashboard:", err);
  }
}

function renderHome(data) {
  const { user, summary, planned_meals, notifications } = data;

  $("#home-date-label").textContent = formatReadableDate(summary.date);
  $("#home-kcal-consumed").textContent = summary.calories;
  $("#home-kcal-target").textContent = user.tinta_calorii;

  const pct = Math.min(100, Math.round((summary.calories / user.tinta_calorii) * 100));
  $("#home-kcal-bar").style.width = `${pct}%`;
  const rem = Math.max(0, user.tinta_calorii - summary.calories);
  $("#home-kcal-remaining").textContent = `${rem} kcal remaining`;
  $("#home-kcal-percent").textContent = `${pct}%`;

  // Macros
  $("#home-carbs-val").textContent = `${summary.carbs}g`;
  $("#home-carbs-target").textContent = `of ${user.tinta_carbohidrati}g`;
  $("#home-carbs-bar").style.width = `${Math.min(100, (summary.carbs / user.tinta_carbohidrati) * 100)}%`;

  $("#home-proteins-val").textContent = `${summary.proteins}g`;
  $("#home-proteins-target").textContent = `of ${user.tinta_proteine}g`;
  $("#home-proteins-bar").style.width = `${Math.min(100, (summary.proteins / user.tinta_proteine) * 100)}%`;

  $("#home-fats-val").textContent = `${summary.fats}g`;
  $("#home-fats-target").textContent = `of ${user.tinta_grasimi}g`;
  $("#home-fats-bar").style.width = `${Math.min(100, (summary.fats / user.tinta_grasimi) * 100)}%`;

  // Water
  $("#home-water-val").textContent = summary.water_ml;
  $("#home-water-target").textContent = user.tinta_apa_ml;
  $("#home-water-bar").style.width = `${Math.min(100, (summary.water_ml / user.tinta_apa_ml) * 100)}%`;

  // Planned Meals 2x2 Grid
  const grid = $("#planned-meals-grid");
  grid.innerHTML = "";
  planned_meals.forEach((pm) => {
    const card = document.createElement("article");
    card.className = "meal-card";
    card.innerHTML = `
      <div class="meal-card-top">
        <img src="${pm.image}" alt="${pm.meal}" class="meal-thumb" />
        <button class="meal-add-btn" data-meal="${pm.meal}" title="Quick add to ${pm.meal}" aria-label="Add food to ${pm.meal}">+</button>
      </div>
      <div>
        <div class="meal-name">${pm.meal}</div>
        <div class="meal-kcal-line"><strong>${pm.logged_kcal}</strong> / ${pm.recommended_kcal} kcal</div>
      </div>
    `;
    card.querySelector(".meal-add-btn").addEventListener("click", () => openManualModal(pm.meal));
    grid.appendChild(card);
  });

  // Today's Logged Foods
  const logList = $("#home-log-list");
  $("#home-log-count").textContent = `${summary.entries.length} ${summary.entries.length === 1 ? "item" : "items"}`;
  if (!summary.entries.length) {
    logList.innerHTML = `<p class="empty-hint">No meals logged yet today. Tap + or Scanner to add.</p>`;
  } else {
    logList.innerHTML = "";
    summary.entries.forEach((entry) => {
      const row = document.createElement("div");
      row.className = "log-row";
      row.innerHTML = `
        <div class="log-row-info">
          <strong>${entry.food_name}</strong>
          <span>${entry.meal} &middot; ${entry.grams}g &middot; C ${entry.carbs}g &middot; P ${entry.proteins}g &middot; F ${entry.fats}g</span>
        </div>
        <div class="log-row-right">
          <span class="log-row-kcal">${entry.calories} kcal</span>
          <button class="delete-entry-btn" title="Remove entry" aria-label="Delete ${entry.food_name}">&times;</button>
        </div>
      `;
      row.querySelector(".delete-entry-btn").addEventListener("click", () => deleteJournalEntry(entry.id));
      logList.appendChild(row);
    });
  }

  // Notifications
  const notifList = $("#notif-list");
  notifList.innerHTML = "";
  notifications.forEach((n) => {
    const item = document.createElement("div");
    item.className = `notif-item ${n.type === "warm" ? "warm" : ""}`;
    item.innerHTML = `<strong>${n.title}</strong><span>${n.message}</span>`;
    notifList.appendChild(item);
  });
}

async function updateWater(deltaMl) {
  try {
    const res = await fetch("/api/water", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ delta_ml: deltaMl }),
    });
    const data = await res.json();
    $("#home-water-val").textContent = data.water_ml;
    $("#home-water-bar").style.width = `${Math.min(100, (data.water_ml / data.target_ml) * 100)}%`;
    showToast(`Water updated: ${data.water_ml} ml`);
  } catch (err) {
    console.error(err);
  }
}

async function deleteJournalEntry(entryId) {
  await fetch(`/api/journal/${entryId}`, { method: "DELETE" });
  showToast("Entry removed");
  loadDashboard();
}

/* ==================== SCREEN 2: SCANNER ==================== */
function setScanningState(isScanning) {
  $("#vf-scan-overlay").classList.toggle("hidden", !isScanning);
}

function showPreviewImage(src) {
  const img = $("#scanner-preview-img");
  img.src = src;
  img.classList.remove("hidden");
  $("#camera-video").classList.add("hidden");
  $("#vf-placeholder").classList.add("hidden");
}

function recalcScannedMacros() {
  const food = state.scannedFood;
  if (!food) return;

  const factor = state.portionGrams / 100.0;
  $("#scan-calc-kcal").textContent = Math.round(food.calorii_100g * factor);
  $("#scan-calc-carbs").textContent = `${(food.carbohidrati_100g * factor).toFixed(1)}g`;
  $("#scan-calc-proteins").textContent = `${(food.proteine_100g * factor).toFixed(1)}g`;
  $("#scan-calc-fats").textContent = `${(food.grasimi_100g * factor).toFixed(1)}g`;
}

function applyScanResponse(data) {
  const resolvedFood = data.food || data.ai_nutrition || null;
  state.scannedFood = resolvedFood;

  let engineLabel = "On-device AI";
  if (data.engine.includes("Groq")) engineLabel = "AI Vision";
  $("#scanner-engine-pill").textContent = engineLabel;
  $("#scan-confidence-badge").textContent = `${data.confidence}% confidence`;

  const altRow = $("#scan-alt-chips");
  if (!resolvedFood) {
    $("#scan-category-badge").textContent = "Not in SQLite yet";
    $("#scan-food-name").textContent = `${data.predicted_food} (add nutrition to DB)`;
    $("#scan-calc-kcal").textContent = "0";
    $("#scan-calc-carbs").textContent = "0g";
    $("#scan-calc-proteins").textContent = "0g";
    $("#scan-calc-fats").textContent = "0g";
    $("#btn-save-scan").disabled = true;
    altRow.classList.add("hidden");
    const cfName = $("#cf-name");
    if (cfName) cfName.value = data.predicted_food;
    return;
  }

  $("#scan-category-badge").textContent = data.found_in_db
    ? resolvedFood.categorie
    : `${resolvedFood.categorie} · AI Est.`;
  $("#scan-food-name").textContent = resolvedFood.nume;
  $("#btn-save-scan").disabled = false;

  if (data.estimated_grams) {
    setPortionGrams(data.estimated_grams);
  }

  // Alternative chips
  if (data.alternatives && data.alternatives.length > 1) {
    altRow.innerHTML = "";
    altRow.classList.remove("hidden");
    data.alternatives.forEach((alt) => {
      const chip = document.createElement("button");
      chip.type = "button";
      chip.className = "alt-chip";
      chip.textContent = `${alt.food.nume} (${alt.confidence}%)`;
      chip.addEventListener("click", () => {
        state.scannedFood = alt.food;
        $("#scan-food-name").textContent = alt.food.nume;
        $("#scan-confidence-badge").textContent = `${alt.confidence}% confidence`;
        $("#scan-category-badge").textContent = alt.food.categorie;
        recalcScannedMacros();
      });
      altRow.appendChild(chip);
    });
  } else {
    altRow.classList.add("hidden");
  }

  recalcScannedMacros();
}

async function scanUploadedFile(file) {
  stopCamera();
  const objectUrl = URL.createObjectURL(file);
  showPreviewImage(objectUrl);
  setScanningState(true);

  try {
    const formData = new FormData();
    formData.append("image", file);
    const res = await fetch("/api/scan", { method: "POST", body: formData });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "Scan failed");
    applyScanResponse(data);
    const detectedName = data.food?.nume || data.ai_nutrition?.nume || data.predicted_food;
    showToast(`Detected: ${detectedName}`);
  } catch (err) {
    showToast(err.message);
  } finally {
    setScanningState(false);
  }
}

async function scanSample(sampleName) {
  stopCamera();
  showPreviewImage(`/static/samples/${sampleName}`);
  setScanningState(true);

  try {
    const res = await fetch("/api/scan", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ sample: sampleName }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "Sample scan failed");
    applyScanResponse(data);
    const detectedName = data.food?.nume || data.ai_nutrition?.nume || data.predicted_food;
    showToast(`Detected: ${detectedName}`);
  } catch (err) {
    showToast(err.message);
  } finally {
    setScanningState(false);
  }
}

async function toggleLiveCamera() {
  if (state.cameraStream) {
    stopCamera();
    return;
  }
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    showToast("Camera not available in this browser — upload a photo instead.");
    return;
  }
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "environment" } });
    state.cameraStream = stream;
    const video = $("#camera-video");
    video.srcObject = stream;
    video.classList.remove("hidden");
    $("#scanner-preview-img").classList.add("hidden");
    $("#vf-placeholder").classList.add("hidden");
    $("#btn-capture-frame").classList.remove("hidden");
    $("#btn-live-camera-text").textContent = "Stop Camera";
  } catch (err) {
    showToast("Camera permission denied or unavailable.");
  }
}

function stopCamera() {
  if (state.cameraStream) {
    state.cameraStream.getTracks().forEach((t) => t.stop());
    state.cameraStream = null;
  }
  $("#camera-video").classList.add("hidden");
  $("#btn-capture-frame").classList.add("hidden");
  $("#btn-live-camera-text").textContent = "Live Camera";
}

function captureCameraFrame() {
  const video = $("#camera-video");
  if (!video.videoWidth) return;
  const canvas = document.createElement("canvas");
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
  canvas.getContext("2d").drawImage(video, 0, 0);
  canvas.toBlob((blob) => {
    if (blob) {
      const file = new File([blob], "camera_capture.jpg", { type: "image/jpeg" });
      scanUploadedFile(file);
    }
  }, "image/jpeg", 0.9);
}

function setPortionGrams(grams) {
  const clean = Math.max(10, Math.min(1500, Number(grams) || 100));
  state.portionGrams = clean;
  $("#portion-grams-input").value = clean;
  $("#portion-slider").value = Math.min(500, clean);
  $$(".preset-chip").forEach((c) => c.classList.toggle("active", Number(c.dataset.grams) === clean));
  recalcScannedMacros();
}

async function saveScannedToJournal() {
  if (!state.scannedFood) return;
  try {
    const bodyPayload = {
      gramaj_portie: state.portionGrams,
      masa: state.selectedMeal,
    };
    if (state.scannedFood.id) {
      bodyPayload.id_aliment = state.scannedFood.id;
    } else {
      bodyPayload.food_data = state.scannedFood;
    }

    const res = await fetch("/api/journal", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(bodyPayload),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "Save failed");
    if (data.id_aliment) state.scannedFood.id = data.id_aliment;
    showToast(`Saved ${state.scannedFood.nume} (${state.portionGrams}g) to ${state.selectedMeal}`);
    loadDashboard();
  } catch (err) {
    showToast(err.message);
  }
}

/* ==================== MANUAL FOOD MODAL ==================== */
async function openManualModal(meal = "Snacks") {
  $("#manual-meal-select").value = meal;
  $("#manual-food-modal").classList.remove("hidden");
  await searchFoodsCatalog("");
}

function closeManualModal() {
  $("#manual-food-modal").classList.add("hidden");
}

async function searchFoodsCatalog(query) {
  const res = await fetch(`/api/foods?q=${encodeURIComponent(query)}`);
  const data = await res.json();
  const list = $("#food-catalog-list");
  list.innerHTML = "";

  if (!data.foods.length) {
    list.innerHTML = `<p class="empty-hint">No matching foods found. Try creating one below.</p>`;
    return;
  }

  data.foods.forEach((food) => {
    const item = document.createElement("div");
    item.className = "catalog-item";
    item.innerHTML = `
      <div>
        <strong>${food.nume}</strong>
        <span>${food.calorii_100g} kcal &middot; C ${food.carbohidrati_100g}g &middot; P ${food.proteine_100g}g &middot; F ${food.grasimi_100g}g / 100g</span>
      </div>
      <button type="button" class="catalog-add-btn">+ Add</button>
    `;
    item.querySelector(".catalog-add-btn").addEventListener("click", async () => {
      const grams = Math.max(10, Number($("#manual-grams-input").value) || 100);
      const meal = $("#manual-meal-select").value;
      const saveRes = await fetch("/api/journal", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ id_aliment: food.id, gramaj_portie: grams, masa: meal }),
      });
      if (saveRes.ok) {
        closeManualModal();
        showToast(`Added ${food.nume} (${grams}g) to ${meal}`);
        loadDashboard();
        if (state.activeScreen === "statistics") loadStatistics();
      }
    });
    list.appendChild(item);
  });
}

/* ==================== SCREEN 3: STATISTICS ==================== */
async function loadStatistics() {
  try {
    const res = await fetch(`/api/statistics?period=${state.statsPeriod}`);
    const data = await res.json();
    renderStatistics(data);
  } catch (err) {
    console.error("Failed to load statistics:", err);
  }
}

function renderStatistics(data) {
  $("#stats-today-kcal").textContent = data.today_calories;
  $("#stats-target-badge").textContent = `Target: ${data.target_calories} kcal`;
  $("#chart-target-label").textContent = `Target: ${data.target_calories} kcal`;
  $("#stats-avg-text").textContent = `Period average: ${data.average_calories} kcal / day`;
  $("#chart-title").textContent = data.period === "yearly" ? "Yearly Monthly Averages" : "Weekly Calorie Intake";

  const chartWrap = $("#bar-chart-wrap");
  chartWrap.innerHTML = "";

  const maxSeries = Math.max(...data.chart.map((c) => c.calories), data.target_calories, 500);
  const usableHeight = 142; // px height inside chart area

  // Target guide line in Silver
  const targetPx = Math.round((data.target_calories / maxSeries) * usableHeight);
  const guide = document.createElement("div");
  guide.className = "target-guide-line";
  guide.style.bottom = `${24 + targetPx}px`;
  chartWrap.appendChild(guide);

  data.chart.forEach((pt) => {
    const barPx = pt.calories > 0 ? Math.max(6, Math.round((pt.calories / maxSeries) * usableHeight)) : 4;
    const isHighlight = pt.is_today || pt.is_current;
    const isOver = pt.calories > data.target_calories;

    const col = document.createElement("div");
    col.className = `chart-col ${isHighlight ? "highlight" : ""} ${isOver ? "over" : ""}`;
    col.innerHTML = `
      <span class="chart-bar-val">${pt.calories > 0 ? pt.calories : ""}</span>
      <div class="chart-bar" style="height: ${barPx}px" title="${pt.full_label || pt.label}: ${pt.calories} kcal"></div>
      <span class="chart-label">${pt.label}</span>
    `;
    chartWrap.appendChild(col);
  });

  // Details Summary History
  const histEl = $("#stats-history-list");
  histEl.innerHTML = "";
  if (!data.history.length) {
    histEl.innerHTML = `<article class="card"><p class="empty-hint">No meals logged yet. Scan a food or add one manually to see your history.</p></article>`;
    return;
  }
  data.history.forEach((day) => {
    const card = document.createElement("article");
    card.className = "history-card";
    card.innerHTML = `
      <div class="history-head">
        <span class="history-date">${day.display_date}</span>
        <span class="history-total">${day.total_kcal} kcal</span>
      </div>
      <div class="history-meals-grid">
        <div class="history-meal-pill"><span>Breakfast</span><strong>${day.Breakfast}</strong></div>
        <div class="history-meal-pill"><span>Lunch</span><strong>${day.Lunch}</strong></div>
        <div class="history-meal-pill"><span>Dinner</span><strong>${day.Dinner}</strong></div>
        <div class="history-meal-pill"><span>Snacks</span><strong>${day.Snacks}</strong></div>
      </div>
    `;
    histEl.appendChild(card);
  });
}

/* ==================== SCREEN 4: AI CHAT ==================== */
function appendChatBubble(text, sender, modelLabel = "") {
  const box = $("#chat-messages");
  const bubble = document.createElement("div");
  bubble.className = `chat-bubble ${sender}`;
  if (sender === "ai") {
    const senderEl = document.createElement("span");
    senderEl.className = "chat-sender";
    senderEl.textContent = modelLabel ? `HealthVision AI · ${modelLabel}` : "HealthVision AI";
    const pEl = document.createElement("p");
    pEl.style.whiteSpace = "pre-wrap";
    pEl.textContent = text;
    bubble.appendChild(senderEl);
    bubble.appendChild(pEl);
  } else {
    bubble.textContent = text;
  }
  box.appendChild(bubble);
  box.scrollTop = box.scrollHeight;
  return bubble;
}

async function sendChatMessage(message) {
  const clean = message.trim();
  if (!clean) return;
  appendChatBubble(clean, "user");
  $("#chat-input").value = "";

  const typingBubble = appendChatBubble("Thinking...", "ai");
  try {
    const res = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message: clean, history: state.chatHistory }),
    });
    const data = await res.json();
    typingBubble.remove();
    appendChatBubble(data.reply, "ai", data.model || "");
    state.chatHistory.push({ role: "user", content: clean });
    state.chatHistory.push({ role: "assistant", content: data.reply });
    if (state.chatHistory.length > 10) state.chatHistory = state.chatHistory.slice(-10);
  } catch (err) {
    typingBubble.remove();
    appendChatBubble("Connection error. Please try again.", "ai");
  }
}

/* ==================== SCREEN 5: PROFILE ==================== */
/* Picking a fitness goal fills in the daily targets that fit it. */
const GOAL_PRESETS = {
  "Lose Weight": { kcal: 1600, water: 2500, carbs: 150, proteins: 130, fats: 55 },
  "Lean & Toned": { kcal: 1800, water: 2500, carbs: 180, proteins: 140, fats: 60 },
  "Balanced Nutrition": { kcal: 2000, water: 2000, carbs: 250, proteins: 140, fats: 65 },
  "Maintain Weight": { kcal: 2200, water: 2500, carbs: 250, proteins: 150, fats: 70 },
  "High Protein": { kcal: 2100, water: 2500, carbs: 150, proteins: 190, fats: 70 },
  "Build Muscle": { kcal: 2600, water: 3000, carbs: 300, proteins: 180, fats: 80 },
  "Athletic Performance": { kcal: 3000, water: 3500, carbs: 350, proteins: 190, fats: 90 },
  "Keto / Low Carb": { kcal: 1900, water: 2500, carbs: 30, proteins: 130, fats: 145 },
};

function applyGoalPreset(goal) {
  const preset = GOAL_PRESETS[goal];
  if (!preset) return;
  $("#prof-kcal").value = preset.kcal;
  $("#prof-water").value = preset.water;
  $("#prof-carbs").value = preset.carbs;
  $("#prof-proteins").value = preset.proteins;
  $("#prof-fats").value = preset.fats;
}

async function loadProfile() {
  const res = await fetch("/api/profile");
  const { user } = await res.json();
  const initials = user.nume
    .split(" ")
    .map((p) => p[0])
    .join("")
    .slice(0, 2)
    .toUpperCase();

  $("#profile-initials").textContent = initials || "HV";
  $("#profile-display-name").textContent = user.nume;
  $("#profile-display-goal").textContent = user.obiectiv;
  $("#prof-name").value = user.nume;
  const goalSelect = $("#prof-goal");
  if (user.obiectiv && !GOAL_PRESETS[user.obiectiv]) {
    const extraOption = document.createElement("option");
    extraOption.value = user.obiectiv;
    extraOption.textContent = user.obiectiv;
    goalSelect.appendChild(extraOption);
  }
  goalSelect.value = user.obiectiv;
  $("#prof-kcal").value = user.tinta_calorii;
  $("#prof-water").value = user.tinta_apa_ml;
  $("#prof-carbs").value = user.tinta_carbohidrati;
  $("#prof-proteins").value = user.tinta_proteine;
  $("#prof-fats").value = user.tinta_grasimi;
}

/* ==================== INIT & LISTENERS ==================== */
document.addEventListener("DOMContentLoaded", () => {
  // Bottom Nav
  $$(".nav-item").forEach((btn) => {
    btn.addEventListener("click", () => switchScreen(btn.dataset.screen));
  });

  // Notifications Drawer
  $("#btn-notifications").addEventListener("click", () => {
    $("#notif-drawer").classList.toggle("hidden");
  });
  $("#btn-close-notif").addEventListener("click", () => {
    $("#notif-drawer").classList.add("hidden");
  });

  // Home Water & Shortcut
  $("#btn-water-minus").addEventListener("click", () => updateWater(-250));
  $("#btn-water-plus").addEventListener("click", () => updateWater(250));
  $("#btn-go-scanner-shortcut").addEventListener("click", () => switchScreen("scanner"));

  // Scanner Events
  $("#food-file-input").addEventListener("change", (e) => {
    const file = e.target.files[0];
    if (file) scanUploadedFile(file);
  });
  $$(".sample-chip").forEach((chip) => {
    chip.addEventListener("click", () => scanSample(chip.dataset.sample));
  });
  $("#btn-live-camera").addEventListener("click", toggleLiveCamera);
  $("#btn-capture-frame").addEventListener("click", captureCameraFrame);

  $("#portion-slider").addEventListener("input", (e) => setPortionGrams(e.target.value));
  $("#portion-grams-input").addEventListener("input", (e) => setPortionGrams(e.target.value));
  $$(".preset-chip").forEach((chip) => {
    chip.addEventListener("click", () => setPortionGrams(chip.dataset.grams));
  });

  $$("#scan-meal-selector .meal-pill").forEach((pill) => {
    pill.addEventListener("click", () => {
      state.selectedMeal = pill.dataset.meal;
      $$("#scan-meal-selector .meal-pill").forEach((p) => p.classList.toggle("active", p === pill));
    });
  });

  $("#btn-add-manual").addEventListener("click", () => openManualModal(state.selectedMeal));
  $("#btn-save-scan").addEventListener("click", saveScannedToJournal);

  // Manual Modal
  $("#btn-close-manual-modal").addEventListener("click", closeManualModal);
  $("#manual-food-modal").addEventListener("click", (e) => {
    if (e.target.id === "manual-food-modal") closeManualModal();
  });
  $("#food-search-input").addEventListener("input", (e) => searchFoodsCatalog(e.target.value));
  $("#custom-food-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const res = await fetch("/api/foods", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        nume: $("#cf-name").value,
        calorii_100g: $("#cf-kcal").value,
        carbohidrati_100g: $("#cf-carbs").value,
        proteine_100g: $("#cf-prot").value,
        grasimi_100g: $("#cf-fats").value,
      }),
    });
    if (res.ok) {
      e.target.reset();
      showToast("Custom food added to SQLite");
      searchFoodsCatalog($("#food-search-input").value);
    }
  });

  // Statistics Period Switcher
  $$(".seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.statsPeriod = btn.dataset.period;
      $$(".seg-btn").forEach((b) => {
        b.classList.toggle("active", b === btn);
        b.setAttribute("aria-selected", b === btn ? "true" : "false");
      });
      loadStatistics();
    });
  });

  // AI Chat
  $("#chat-form").addEventListener("submit", (e) => {
    e.preventDefault();
    sendChatMessage($("#chat-input").value);
  });
  $$(".prompt-chip").forEach((chip) => {
    chip.addEventListener("click", () => sendChatMessage(chip.dataset.prompt));
  });

  // Fitness goal presets fill in the daily targets
  $("#prof-goal").addEventListener("change", (e) => applyGoalPreset(e.target.value));

  // Profile Form
  $("#profile-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const res = await fetch("/api/profile", {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        nume: $("#prof-name").value,
        obiectiv: $("#prof-goal").value,
        tinta_calorii: $("#prof-kcal").value,
        tinta_apa_ml: $("#prof-water").value,
        tinta_carbohidrati: $("#prof-carbs").value,
        tinta_proteine: $("#prof-proteins").value,
        tinta_grasimi: $("#prof-fats").value,
      }),
    });
    if (res.ok) {
      showToast("Daily targets updated");
      loadProfile();
    }
  });

  // Initial load
  loadDashboard();
});
