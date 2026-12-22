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
  lastScan: null,
  scanSeq: 0, // increments per scan so late answers from an older tap are dropped
  scanAbort: null, // lets a new tap cancel the request that is still running
  scanConfidence: null, // confidence of the prediction that will be saved with the entry
  scanModel: "", // model/engine name stored next to the confidence
};

const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => document.querySelectorAll(sel);

/* ==================== I18N ==================== */
const I18N = {
  en: {
    "app.title": "HealthVision AI — Smart Food Recognition & Nutrition",
    "lang.switch": "Change language",
    "nav.home": "Home", "nav.statistics": "Statistics", "nav.scanner": "Scanner", "nav.chat": "AI Chat", "nav.profile": "Profile",
    "meal.Breakfast": "Breakfast", "meal.Lunch": "Lunch", "meal.Dinner": "Dinner", "meal.Snacks": "Snacks",
    "home.progress": "Daily Progress",
    "home.remaining": "{n} kcal remaining",
    "macro.carbs": "Carbs", "macro.proteins": "Proteins", "macro.fats": "Fats",
    "macro.of": "of {n}g",
    "water.title": "Log Water Intake",
    "water.minus": "Decrease water by 250ml", "water.plus": "Increase water by 250ml",
    "planned.title": "Planned Meals", "planned.scan": "Scan Food →",
    "log.title": "Today's Log", "log.count": "{n} items", "log.countOne": "1 item",
    "log.empty": "No meals logged yet today. Tap + or Scanner to add.",
    "log.remove": "Remove entry", "log.confidence": "AI {n}%",
    "scanner.title": "AI Food Scanner", "scanner.ready": "AI Scanner Ready",
    "scanner.hintTitle": "Upload or capture a food photo",
    "scanner.hintSub": "Try the Apple demo below or pick any image",
    "scanner.analyzing": "Analyzing with Vision AI...",
    "scanner.upload": "Upload Photo", "scanner.live": "Live Camera", "scanner.stop": "Stop Camera", "scanner.capture": "Capture",
    "scanner.quickTest": "Quick test:", "scanner.samplePizza": "Pizza", "scanner.samplePancakes": "Pancakes", "scanner.sampleSalad": "Greek Salad", "scanner.sampleSteak": "Steak",
    "scanner.waiting": "Waiting for scan", "scanner.dbBadge": "Database",
    "scanner.top3": "Top 3 AI predictions", "scanner.threshold": "Threshold {n}%",
    "scanner.lowConfidence": "Low confidence ({n}% is below the {t}% threshold). Check the top 3 suggestions and pick the right food.",
    "scanner.engineModel": "MobileNetV2 · Food-101", "scanner.pick": "Tap a suggestion to use it",
    "scanner.scanning": "Scanning…",
    "scanner.selectMeal": "Select or upload a meal",
    "scanner.confidence": "{n}% confidence",
    "scanner.notInDb": "Not in database yet",
    "scanner.addToDb": "{name} (add nutrition to DB)",
    "scanner.aiEst": "AI est.",
    "scanner.portion": "Portion Weight Adjustment",
    "scanner.addManual": "+ Add Food Manually",
    "scanner.save": "Save to Daily Log",
    "scanner.detected": "Detected: {name}",
    "scanner.engineLocal": "On-device AI", "scanner.engineVision": "AI Vision",
    "scanner.cameraUnavailable": "Camera not available in this browser — upload a photo instead.",
    "scanner.cameraDenied": "Camera permission denied or unavailable.",
    "scanner.saved": "Saved {name} ({g}g) to {meal}",
    "stats.title": "Statistics", "stats.weekly": "Weekly", "stats.yearly": "Yearly",
    "stats.todayIntake": "Today's Intake", "stats.target": "Target: {n} kcal",
    "stats.avg": "Period average: {n} kcal / day",
    "stats.weeklyTitle": "Weekly Calorie Intake", "stats.yearlyTitle": "Yearly Monthly Averages",
    "stats.details": "Details Summary", "stats.byMeal": "By meal", "stats.avgConf": "Avg. model confidence {n}%",
    "stats.empty": "No meals logged yet. Scan a food or add one manually to see your history.",
    "chat.title": "AI Nutrition Coach",
    "chat.sub": "Grounded in your real-time intake & goals",
    "chat.welcome": "Hello! I can analyze your logged meals, remaining calorie budget, macro balance, and water intake. How can I help today?",
    "chat.placeholder": "Ask about calories, macros, or meal ideas...",
    "chat.send": "Send", "chat.thinking": "Thinking...",
    "chat.error": "Connection error. Please try again.",
    "chat.proteinChip": "Protein gap", "chat.proteinPrompt": "How much protein do I still need today?",
    "chat.dinnerChip": "Dinner idea", "chat.dinnerPrompt": "Suggest a balanced dinner for my remaining calories",
    "chat.waterChip": "Hydration check", "chat.waterPrompt": "How is my water intake today?",
    "profile.title": "Profile & Goals", "profile.targets": "Daily Nutrition Targets",
    "profile.name": "Full Name", "profile.goal": "Fitness Goal",
    "profile.goalHint": "Changing the goal fills in the daily targets below.",
    "profile.kcal": "Calorie Target (kcal)", "profile.water": "Water Target (ml)",
    "profile.carbs": "Carbs (g)", "profile.proteins": "Proteins (g)", "profile.fats": "Fats (g)",
    "profile.save": "Save Targets", "profile.saved": "Daily targets updated",
    "goal.Lose Weight": "Lose Weight",
    "goal.Lean & Toned": "Lean & Toned (Recomposition)",
    "goal.Balanced Nutrition": "Balanced Nutrition",
    "goal.Maintain Weight": "Maintain Weight",
    "goal.High Protein": "High Protein",
    "goal.Build Muscle": "Build Muscle",
    "goal.Athletic Performance": "Athletic Performance",
    "goal.Keto / Low Carb": "Keto / Low Carb",
    "notif.waterTitle": "Hydration reminder", "notif.waterMsg": "Drink {n} ml more to hit your daily water goal.",
    "notif.kcalTitle": "Daily calorie budget", "notif.kcalMsg": "You have {n} kcal remaining today. Try scanning your next meal!",
    "notif.overTitle": "Calorie target reached", "notif.overMsg": "You have reached your daily calorie target. Choose lighter snacks if hungry.",
    "modal.title": "Add Food Manually", "modal.sub": "Search the nutrition catalog or create a custom food",
    "modal.search": "Search food (e.g., Apple, Salmon, Oatmeal)...",
    "modal.portion": "Portion weight (g):",
    "modal.custom": "+ Create custom food in database",
    "modal.foodName": "Food name (e.g. Protein Shake)",
    "modal.kcal": "Kcal / 100g", "modal.carbs": "Carbs g / 100g", "modal.proteins": "Proteins g / 100g", "modal.fats": "Fats g / 100g",
    "modal.addCatalog": "Add to Catalog", "modal.add": "+ Add",
    "modal.empty": "No matching foods found. Try creating one below.",
    "modal.added": "Custom food added to database",
    "toast.water": "Water updated: {n} ml", "toast.entryRemoved": "Entry removed",
  },
  ro: {
    "app.title": "HealthVision AI — Recunoaștere alimentară și nutriție inteligentă",
    "lang.switch": "Schimbă limba",
    "nav.home": "Acasă", "nav.statistics": "Statistici", "nav.scanner": "Scanner", "nav.chat": "Chat AI", "nav.profile": "Profil",
    "meal.Breakfast": "Mic dejun", "meal.Lunch": "Prânz", "meal.Dinner": "Cină", "meal.Snacks": "Gustări",
    "home.progress": "Progres zilnic",
    "home.remaining": "{n} kcal rămase",
    "macro.carbs": "Carbohidrați", "macro.proteins": "Proteine", "macro.fats": "Grăsimi",
    "macro.of": "din {n}g",
    "water.title": "Consum de apă",
    "water.minus": "Scade apa cu 250 ml", "water.plus": "Crește apa cu 250 ml",
    "planned.title": "Mese planificate", "planned.scan": "Scanează mâncare →",
    "log.title": "Jurnalul de azi", "log.count": "{n} elemente", "log.countOne": "1 element",
    "log.empty": "Nicio masă înregistrată azi. Apasă + sau Scanner pentru a adăuga.",
    "log.remove": "Șterge înregistrarea", "log.confidence": "AI {n}%",
    "scanner.title": "Scanner AI de mâncare", "scanner.ready": "Scanner AI pregătit",
    "scanner.hintTitle": "Încarcă sau fotografiază mâncarea",
    "scanner.hintSub": "Încearcă demo-ul cu măr sau alege orice imagine",
    "scanner.analyzing": "Se analizează cu AI...",
    "scanner.upload": "Încarcă poză", "scanner.live": "Cameră live", "scanner.stop": "Oprește camera", "scanner.capture": "Captează",
    "scanner.quickTest": "Test rapid:", "scanner.samplePizza": "Pizza", "scanner.samplePancakes": "Clătite", "scanner.sampleSalad": "Salată grecească", "scanner.sampleSteak": "Friptură",
    "scanner.waiting": "Așteaptă scanarea", "scanner.dbBadge": "Bază de date",
    "scanner.top3": "Top 3 predicții AI", "scanner.threshold": "Prag {n}%",
    "scanner.lowConfidence": "Încredere mică ({n}% este sub pragul de {t}%). Verifică cele 3 sugestii și alege alimentul corect.",
    "scanner.engineModel": "MobileNetV2 · Food-101", "scanner.pick": "Apasă o sugestie pentru a o folosi",
    "scanner.scanning": "Se scanează…",
    "scanner.selectMeal": "Selectează sau încarcă o masă",
    "scanner.confidence": "{n}% încredere",
    "scanner.notInDb": "Încă nu e în baza de date",
    "scanner.addToDb": "{name} (adaugă nutriție în bază)",
    "scanner.aiEst": "estimare AI",
    "scanner.portion": "Ajustare gramaj",
    "scanner.addManual": "+ Adaugă aliment manual",
    "scanner.save": "Salvează în jurnal",
    "scanner.detected": "Detectat: {name}",
    "scanner.engineLocal": "AI local", "scanner.engineVision": "Viziune AI",
    "scanner.cameraUnavailable": "Camera nu e disponibilă în acest browser — încarcă o poză.",
    "scanner.cameraDenied": "Permisiunea pentru cameră a fost refuzată sau camera nu e disponibilă.",
    "scanner.saved": "{name} ({g}g) salvat la {meal}",
    "stats.title": "Statistici", "stats.weekly": "Săptămânal", "stats.yearly": "Anual",
    "stats.todayIntake": "Consum azi", "stats.target": "Țintă: {n} kcal",
    "stats.avg": "Media perioadei: {n} kcal / zi",
    "stats.weeklyTitle": "Calorii pe săptămână", "stats.yearlyTitle": "Medii lunare pe an",
    "stats.details": "Rezumat detaliat", "stats.byMeal": "Pe mese", "stats.avgConf": "Încredere medie model {n}%",
    "stats.empty": "Nicio masă înregistrată. Scanează un aliment sau adaugă-l manual pentru a vedea istoricul.",
    "chat.title": "Coach nutrițional AI",
    "chat.sub": "Bazat pe consumul și obiectivele tale reale",
    "chat.welcome": "Salut! Pot analiza mesele înregistrate, bugetul de calorii rămas, echilibrul macro și consumul de apă. Cu ce te pot ajuta azi?",
    "chat.placeholder": "Întreabă despre calorii, macro sau idei de mese...",
    "chat.send": "Trimite", "chat.thinking": "Se gândește...",
    "chat.error": "Eroare de conexiune. Încearcă din nou.",
    "chat.proteinChip": "Proteine lipsă", "chat.proteinPrompt": "Câtă proteină mai am nevoie azi?",
    "chat.dinnerChip": "Idee de cină", "chat.dinnerPrompt": "Sugerează o cină echilibrată pentru caloriile rămase",
    "chat.waterChip": "Hidratare", "chat.waterPrompt": "Cum e consumul meu de apă azi?",
    "profile.title": "Profil și obiective", "profile.targets": "Ținte nutriționale zilnice",
    "profile.name": "Nume complet", "profile.goal": "Obiectiv fitness",
    "profile.goalHint": "Schimbarea obiectivului completează automat țintele de mai jos.",
    "profile.kcal": "Țintă calorii (kcal)", "profile.water": "Țintă apă (ml)",
    "profile.carbs": "Carbohidrați (g)", "profile.proteins": "Proteine (g)", "profile.fats": "Grăsimi (g)",
    "profile.save": "Salvează țintele", "profile.saved": "Țintele au fost actualizate",
    "goal.Lose Weight": "Slăbire",
    "goal.Lean & Toned": "Slăbire & tonifiere",
    "goal.Balanced Nutrition": "Nutriție echilibrată",
    "goal.Maintain Weight": "Menținere greutate",
    "goal.High Protein": "Bogat în proteine",
    "goal.Build Muscle": "Masă musculară",
    "goal.Athletic Performance": "Performanță sportivă",
    "goal.Keto / Low Carb": "Keto / low-carb",
    "notif.waterTitle": "Reamintire hidratare", "notif.waterMsg": "Mai bea {n} ml ca să ajungi la ținta zilnică de apă.",
    "notif.kcalTitle": "Buget caloric zilnic", "notif.kcalMsg": "Ai {n} kcal rămase azi. Încearcă să scanezi următoarea masă!",
    "notif.overTitle": "Ținta calorică atinsă", "notif.overMsg": "Ai atins ținta de calorii pentru azi. Alege gustări mai ușoare dacă ți-e foame.",
    "modal.title": "Adaugă aliment manual", "modal.sub": "Caută în catalogul nutrițional sau creează un aliment",
    "modal.search": "Caută aliment (ex. măr, somon, ovăz)...",
    "modal.portion": "Gramaj (g):",
    "modal.custom": "+ Creează aliment personalizat",
    "modal.foodName": "Nume aliment (ex. Shake proteic)",
    "modal.kcal": "Kcal / 100g", "modal.carbs": "Carbohidrați g / 100g", "modal.proteins": "Proteine g / 100g", "modal.fats": "Grăsimi g / 100g",
    "modal.addCatalog": "Adaugă în catalog", "modal.add": "+ Adaugă",
    "modal.empty": "Niciun aliment găsit. Creează unul mai jos.",
    "modal.added": "Aliment adăugat în baza de date",
    "toast.water": "Apă actualizată: {n} ml", "toast.entryRemoved": "Înregistrare ștearsă",
  },
};

let LANG = "en";

function t(key, vars) {
  const dict = I18N[LANG] || I18N.en;
  let text = dict[key] ?? I18N.en[key] ?? key;
  if (vars) {
    Object.keys(vars).forEach((name) => {
      text = text.split(`{${name}}`).join(String(vars[name]));
    });
  }
  return text;
}

function mealLabel(meal) {
  return t(`meal.${meal}`);
}

function goalLabel(goal) {
  return t(`goal.${goal}`);
}

function locale() {
  return LANG === "ro" ? "ro-RO" : "en-US";
}

function applyLanguage(lang, options = {}) {
  const { rerender = true } = options;
  LANG = I18N[lang] ? lang : "en";
  try { localStorage.setItem("hv-lang", LANG); } catch (err) { /* private mode */ }
  document.documentElement.lang = LANG;
  document.title = t("app.title");

  $$("[data-i18n]").forEach((el) => { el.textContent = t(el.dataset.i18n); });
  $$("[data-i18n-placeholder]").forEach((el) => { el.placeholder = t(el.dataset.i18nPlaceholder); });
  $$("[data-i18n-aria]").forEach((el) => { el.setAttribute("aria-label", t(el.dataset.i18nAria)); });
  $$("[data-i18n-title]").forEach((el) => { el.title = t(el.dataset.i18nTitle); });
  $$("#prof-goal option").forEach((option) => { option.textContent = goalLabel(option.value); });
  $$("#manual-meal-select option").forEach((option) => { option.textContent = mealLabel(option.value); });
  $$("#scan-meal-selector .meal-pill").forEach((pill) => { pill.textContent = mealLabel(pill.dataset.meal); });
  $$(".prompt-chip").forEach((chip) => {
    if (chip.dataset.i18n) chip.textContent = t(chip.dataset.i18n);
    if (chip.dataset.promptI18n) chip.dataset.prompt = t(chip.dataset.promptI18n);
  });

  const langBtn = $("#btn-lang");
  if (langBtn) {
    langBtn.textContent = LANG.toUpperCase();
    langBtn.title = t("lang.switch");
    langBtn.setAttribute("aria-label", t("lang.switch"));
  }
  const cameraLabel = $("#btn-live-camera-text");
  if (cameraLabel) cameraLabel.textContent = state.cameraStream ? t("scanner.stop") : t("scanner.live");

  if (state.lastScan) {
    applyScanResponse(state.lastScan);
  } else {
    resetScanCard();
  }

  if (rerender) {
    loadDashboard();
    if (state.activeScreen === "statistics") loadStatistics();
    if (state.activeScreen === "profile") loadProfile();
  }
}

function toggleLanguage() {
  applyLanguage(LANG === "ro" ? "en" : "ro");
}

function resetScanCard() {
  $("#scan-confidence-badge").textContent = t("scanner.waiting");
  $("#scan-category-badge").textContent = t("scanner.dbBadge");
  $("#scan-food-name").textContent = t("scanner.selectMeal");
}

function showToast(msg) {
  const toast = $("#toast");
  $("#toast-message").textContent = msg;
  toast.classList.remove("hidden");
  clearTimeout(showToast._timer);
  showToast._timer = setTimeout(() => toast.classList.add("hidden"), 2800);
}

function formatReadableDate(isoStr) {
  const d = new Date(`${isoStr}T12:00:00`);
  return d.toLocaleDateString(locale(), { weekday: "short", day: "2-digit", month: "short", year: "numeric" });
}

function chartLabel(point, period) {
  if (period === "yearly") {
    const months = Array.from({ length: 12 }, (_, i) =>
      new Date(2020, i, 1).toLocaleDateString(locale(), { month: "short" })
    );
    return months[(point.month || 1) - 1];
  }
  if (point.date) {
    return new Date(`${point.date}T12:00:00`).toLocaleDateString(locale(), { weekday: "short" });
  }
  return point.label;
}

function chartTooltip(point, period) {
  const when = point.date
    ? new Date(`${point.date}T12:00:00`).toLocaleDateString(locale(), { weekday: "long", day: "2-digit", month: "short", year: "numeric" })
    : chartLabel(point, period);
  return `${when}: ${point.calories} kcal`;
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
  $("#home-kcal-remaining").textContent = t("home.remaining", { n: rem });
  $("#home-kcal-percent").textContent = `${pct}%`;

  // Macros
  $("#home-carbs-val").textContent = `${summary.carbs}g`;
  $("#home-carbs-target").textContent = t("macro.of", { n: user.tinta_carbohidrati });
  $("#home-carbs-bar").style.width = `${Math.min(100, (summary.carbs / user.tinta_carbohidrati) * 100)}%`;

  $("#home-proteins-val").textContent = `${summary.proteins}g`;
  $("#home-proteins-target").textContent = t("macro.of", { n: user.tinta_proteine });
  $("#home-proteins-bar").style.width = `${Math.min(100, (summary.proteins / user.tinta_proteine) * 100)}%`;

  $("#home-fats-val").textContent = `${summary.fats}g`;
  $("#home-fats-target").textContent = t("macro.of", { n: user.tinta_grasimi });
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
        <img src="${pm.image}" alt="${mealLabel(pm.meal)}" class="meal-thumb" />
        <button class="meal-add-btn" data-meal="${pm.meal}" title="${mealLabel(pm.meal)}" aria-label="${mealLabel(pm.meal)}">+</button>
      </div>
      <div>
        <div class="meal-name">${mealLabel(pm.meal)}</div>
        <div class="meal-kcal-line"><strong>${pm.logged_kcal}</strong> / ${pm.recommended_kcal} kcal</div>
      </div>
    `;
    card.querySelector(".meal-add-btn").addEventListener("click", () => openManualModal(pm.meal));
    grid.appendChild(card);
  });

  // Today's Logged Foods
  const logList = $("#home-log-list");
  $("#home-log-count").textContent = summary.entries.length === 1
    ? t("log.countOne")
    : t("log.count", { n: summary.entries.length });
  if (!summary.entries.length) {
    logList.innerHTML = `<p class="empty-hint">${t("log.empty")}</p>`;
  } else {
    logList.innerHTML = "";
    summary.entries.forEach((entry) => {
      const row = document.createElement("div");
      row.className = "log-row";
      row.innerHTML = `
        <div class="log-row-info">
          <strong>${entry.food_name}</strong>
          <span>${mealLabel(entry.meal)} &middot; ${entry.grams}g &middot; C ${entry.carbs}g &middot; P ${entry.proteins}g &middot; F ${entry.fats}g${entry.confidence != null ? ` &middot; <em class="log-conf">${t("log.confidence", { n: entry.confidence })}</em>` : ""}</span>
        </div>
        <div class="log-row-right">
          <span class="log-row-kcal">${entry.calories} kcal</span>
          <button class="delete-entry-btn" title="${t("log.remove")}" aria-label="${t("log.remove")} ${entry.food_name}">&times;</button>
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
    let title = n.title;
    let message = n.message;
    if (n.id === "water") {
      title = t("notif.waterTitle");
      message = t("notif.waterMsg", { n: Math.max(0, user.tinta_apa_ml - summary.water_ml) });
    } else if (n.id === "kcal") {
      title = t("notif.kcalTitle");
      message = t("notif.kcalMsg", { n: rem });
    } else if (n.id === "kcal_over") {
      title = t("notif.overTitle");
      message = t("notif.overMsg");
    }
    item.innerHTML = `<strong>${title}</strong><span>${message}</span>`;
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
    showToast(t("toast.water", { n: data.water_ml }));
  } catch (err) {
    console.error(err);
  }
}

async function deleteJournalEntry(entryId) {
  await fetch(`/api/journal/${entryId}`, { method: "DELETE" });
  showToast(t("toast.entryRemoved"));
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

function renderTop3(data) {
  const box = $("#scan-alt-chips");
  const rows = data.top3 || [];
  const alternatives = data.alternatives || [];
  if (!rows.length) {
    box.classList.add("hidden");
    box.innerHTML = "";
    return;
  }
  const threshold = Math.round(data.threshold || 60);
  box.innerHTML = `<div class="top3-head"><span>${t("scanner.top3")}</span><span class="top3-threshold">${t("scanner.threshold", { n: threshold })}</span></div>`;
  rows.forEach((pred) => {
    const alt = alternatives[pred.rank - 1];
    const rowFood = pred.food || (alt && alt.food) || null;
    const item = document.createElement("button");
    item.type = "button";
    item.className = `top3-row${pred.rank === 1 ? " active" : ""}`;
    item.disabled = !rowFood;
    item.innerHTML = `
      <span class="top3-rank">${pred.rank}</span>
      <span class="top3-name">${rowFood ? rowFood.nume : pred.food_name}</span>
      <span class="top3-bar"><span style="width:${Math.max(2, Math.min(100, pred.confidence))}%"></span></span>
      <span class="top3-pct">${pred.confidence < 1 ? "<1" : pred.confidence}%</span>`;
    if (rowFood) {
      item.addEventListener("click", () => {
        $$("#scan-alt-chips .top3-row").forEach((el) => el.classList.toggle("active", el === item));
        state.scannedFood = rowFood;
        state.scanConfidence = pred.confidence;
        $("#scan-food-name").textContent = rowFood.nume;
        $("#scan-confidence-badge").textContent = t("scanner.confidence", { n: pred.confidence });
        $("#scan-category-badge").textContent = rowFood.categorie;
        const warnEl = $("#scan-warning");
        if (pred.confidence < threshold) {
          warnEl.textContent = t("scanner.lowConfidence", { n: pred.confidence, t: threshold });
          warnEl.classList.remove("hidden");
        } else {
          warnEl.classList.add("hidden");
          warnEl.textContent = "";
        }
        recalcScannedMacros();
      });
    }
    box.appendChild(item);
  });
  box.classList.remove("hidden");
}

function applyScanResponse(data) {
  const resolvedFood = data.food || data.ai_nutrition || null;
  state.scannedFood = resolvedFood;
  state.lastScan = data;
  state.scanConfidence = data.confidence;
  state.scanModel = data.engine || "";

  let engineLabel = t("scanner.engineLocal");
  if (data.engine.includes("Groq")) engineLabel = t("scanner.engineVision");
  else if (/Food-101|MobileNetV2/i.test(data.engine)) engineLabel = t("scanner.engineModel");
  $("#scanner-engine-pill").textContent = engineLabel;
  $("#scan-confidence-badge").textContent = t("scanner.confidence", { n: data.confidence });

  // Confidence threshold: flag low-confidence predictions
  const warnEl = $("#scan-warning");
  if (data.accepted === false) {
    warnEl.textContent = t("scanner.lowConfidence", { n: data.confidence, t: Math.round(data.threshold || 60) });
    warnEl.classList.remove("hidden");
  } else {
    warnEl.classList.add("hidden");
    warnEl.textContent = "";
  }

  renderTop3(data);

  if (!resolvedFood) {
    $("#scan-category-badge").textContent = t("scanner.notInDb");
    $("#scan-food-name").textContent = t("scanner.addToDb", { name: data.predicted_food });
    $("#scan-calc-kcal").textContent = "0";
    $("#scan-calc-carbs").textContent = "0g";
    $("#scan-calc-proteins").textContent = "0g";
    $("#scan-calc-fats").textContent = "0g";
    $("#btn-save-scan").disabled = true;
    const cfName = $("#cf-name");
    if (cfName) cfName.value = data.predicted_food;
    return;
  }

  $("#scan-category-badge").textContent = data.found_in_db
    ? resolvedFood.categorie
    : `${resolvedFood.categorie} · ${t("scanner.aiEst")}`;
  $("#scan-food-name").textContent = resolvedFood.nume;
  $("#btn-save-scan").disabled = false;

  if (data.estimated_grams) {
    setPortionGrams(data.estimated_grams);
  }

  recalcScannedMacros();
}

function beginScan() {
  // Clear the previous result before the request goes out: the card used to keep
  // showing the food detected by the last scan until the new answer arrived, and
  // a slow answer could overwrite a newer tap.
  state.scanSeq += 1;
  state.scannedFood = null;
  state.lastScan = null;
  state.scanConfidence = null;
  state.scanModel = "";
  $("#scan-food-name").textContent = t("scanner.scanning");
  $("#scan-confidence-badge").textContent = t("scanner.scanning");
  $("#scan-category-badge").textContent = t("scanner.dbBadge");
  const altRow = $("#scan-alt-chips");
  altRow.innerHTML = "";
  altRow.classList.add("hidden");
  const warnEl = $("#scan-warning");
  warnEl.classList.add("hidden");
  warnEl.textContent = "";
  $("#scan-calc-kcal").textContent = "—";
  $("#scan-calc-carbs").textContent = "—";
  $("#scan-calc-proteins").textContent = "—";
  $("#scan-calc-fats").textContent = "—";
  $("#btn-save-scan").disabled = true;
  setScanningState(true);
  return state.scanSeq;
}

async function scanUploadedFile(file) {
  stopCamera();
  const scanId = beginScan();
  state.scanAbort?.abort();
  const controller = new AbortController();
  state.scanAbort = controller;
  const objectUrl = URL.createObjectURL(file);
  showPreviewImage(objectUrl);

  try {
    const formData = new FormData();
    formData.append("image", file);
    const res = await fetch("/api/scan", {
      method: "POST",
      body: formData,
      signal: controller.signal,
    });
    const data = await res.json();
    if (scanId !== state.scanSeq) return; // a newer scan already replaced this one
    if (!res.ok) throw new Error(data.error || "Scan failed");
    applyScanResponse(data);
    const detectedName = data.food?.nume || data.ai_nutrition?.nume || data.predicted_food;
    showToast(t("scanner.detected", { name: detectedName }));
  } catch (err) {
    if (err.name !== "AbortError" && scanId === state.scanSeq) showToast(err.message);
  } finally {
    if (scanId === state.scanSeq) setScanningState(false);
  }
}

async function scanSample(sampleName) {
  stopCamera();
  const scanId = beginScan();
  state.scanAbort?.abort();
  const controller = new AbortController();
  state.scanAbort = controller;
  showPreviewImage(`/static/samples/${sampleName}`);

  try {
    const res = await fetch("/api/scan", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ sample: sampleName }),
      signal: controller.signal,
    });
    const data = await res.json();
    if (scanId !== state.scanSeq) return; // a newer scan already replaced this one
    if (!res.ok) throw new Error(data.error || "Sample scan failed");
    applyScanResponse(data);
    const detectedName = data.food?.nume || data.ai_nutrition?.nume || data.predicted_food;
    showToast(t("scanner.detected", { name: detectedName }));
  } catch (err) {
    if (err.name !== "AbortError" && scanId === state.scanSeq) showToast(err.message);
  } finally {
    if (scanId === state.scanSeq) setScanningState(false);
  }
}

async function toggleLiveCamera() {
  if (state.cameraStream) {
    stopCamera();
    return;
  }
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    showToast(t("scanner.cameraUnavailable"));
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
    $("#btn-live-camera-text").textContent = t("scanner.stop");
  } catch (err) {
    showToast(t("scanner.cameraDenied"));
  }
}

function stopCamera() {
  if (state.cameraStream) {
    state.cameraStream.getTracks().forEach((t) => t.stop());
    state.cameraStream = null;
  }
  $("#camera-video").classList.add("hidden");
  $("#btn-capture-frame").classList.add("hidden");
  $("#btn-live-camera-text").textContent = t("scanner.live");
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
    if (state.scanConfidence != null) {
      bodyPayload.incredere = state.scanConfidence;
      bodyPayload.model_ai = state.scanModel;
    }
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
    showToast(t("scanner.saved", { name: state.scannedFood.nume, g: state.portionGrams, meal: mealLabel(state.selectedMeal) }));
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
    list.innerHTML = `<p class="empty-hint">${t("modal.empty")}</p>`;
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
      <button type="button" class="catalog-add-btn">${t("modal.add")}</button>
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
        showToast(t("scanner.saved", { name: food.nume, g: grams, meal: mealLabel(meal) }));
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
  $("#stats-target-badge").textContent = t("stats.target", { n: data.target_calories });
  $("#chart-target-label").textContent = t("stats.target", { n: data.target_calories });
  $("#stats-avg-text").textContent = t("stats.avg", { n: data.average_calories });
  $("#chart-title").textContent = data.period === "yearly" ? t("stats.yearlyTitle") : t("stats.weeklyTitle");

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
      <div class="chart-bar" style="height: ${barPx}px" title="${chartTooltip(pt, data.period)}"></div>
      <span class="chart-label">${chartLabel(pt, data.period)}</span>
    `;
    chartWrap.appendChild(col);
  });

  // Details Summary History
  const histEl = $("#stats-history-list");
  histEl.innerHTML = "";
  if (!data.history.length) {
    histEl.innerHTML = `<article class="card"><p class="empty-hint">${t("stats.empty")}</p></article>`;
    return;
  }
  data.history.forEach((day) => {
    const card = document.createElement("article");
    card.className = "history-card";
    card.innerHTML = `
      <div class="history-head">
        <span class="history-date">${formatReadableDate(day.date)}</span>
        <span class="history-total">${day.total_kcal} kcal</span>
      </div>
      ${day.avg_confidence != null ? `<div class="history-conf">${t("stats.avgConf", { n: day.avg_confidence })}</div>` : ""}
      <div class="history-meals-grid">
        <div class="history-meal-pill"><span>${mealLabel("Breakfast")}</span><strong>${day.Breakfast}</strong></div>
        <div class="history-meal-pill"><span>${mealLabel("Lunch")}</span><strong>${day.Lunch}</strong></div>
        <div class="history-meal-pill"><span>${mealLabel("Dinner")}</span><strong>${day.Dinner}</strong></div>
        <div class="history-meal-pill"><span>${mealLabel("Snacks")}</span><strong>${day.Snacks}</strong></div>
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

  const typingBubble = appendChatBubble(t("chat.thinking"), "ai");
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
    appendChatBubble(t("chat.error"), "ai");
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
  $("#profile-display-goal").textContent = goalLabel(user.obiectiv);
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
  // Language: remembered choice, otherwise the browser preference
  let savedLang = null;
  try { savedLang = localStorage.getItem("hv-lang"); } catch (err) { /* private mode */ }
  const browserLang = (navigator.language || "en").toLowerCase().startsWith("ro") ? "ro" : "en";
  applyLanguage(savedLang || browserLang, { rerender: false });
  $("#btn-lang").addEventListener("click", toggleLanguage);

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
      showToast(t("modal.added"));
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
      showToast(t("profile.saved"));
      loadProfile();
    }
  });

  // Initial load
  loadDashboard();
});
