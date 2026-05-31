const API_BASE = "https://shafnat-prediksidiabetesapi.hf.space/api";

type Mode = "basic" | "advance";
type ModelChoice = "svm" | "knn" | "decision_tree" | "mlp";

interface PredictionInput {
  pregnancies: number;
  glucose: number;
  blood_pressure: number;
  skin_thickness: number;
  insulin: number;
  bmi: number;
  diabetes_pedigree_function: number;
  age: number;
  mode: Mode;
  model_choice?: ModelChoice;
}

interface PredictionResult {
  prediction: number;
  prediction_label: string;
  model_used: string;
  confidence: number | null;
  mode: string;
}

interface HistoryRecord {
  id: string;
  created_at: string;
  pregnancies: number;
  glucose: number;
  blood_pressure: number;
  skin_thickness: number;
  insulin: number;
  bmi: number;
  diabetes_pedigree_function: number;
  age: number;
  prediction: number;
  prediction_label: string;
  model_used: string;
  mode: string;
  confidence: number | null;
}

// ── State ──────────────────────────────────────────────────────────────────
let currentMode: Mode = "basic";
let allRecords: HistoryRecord[] = [];
let currentPage = 1;

// ── Loading ────────────────────────────────────────────────────────────────
const loadingMessages = [
  "Mesin sedang meneliti data...",
  "Menganalisis pola kesehatan...",
  "Model AI sedang bekerja...",
  "Menghitung probabilitas risiko...",
  "Hampir selesai, sabar ya...",
  "Memproses 8 parameter medis...",
];
let loadingInterval: number | null = null;

function showLoading(): void {
  const overlay = document.getElementById("loading-overlay")!;
  const text    = document.getElementById("loading-text")!;
  let idx = 0;
  text.textContent = loadingMessages[0];
  overlay.classList.remove("hidden");
  loadingInterval = window.setInterval(() => {
    idx = (idx + 1) % loadingMessages.length;
    text.textContent = loadingMessages[idx];
  }, 1800);
}

function hideLoading(): void {
  document.getElementById("loading-overlay")!.classList.add("hidden");
  if (loadingInterval !== null) { clearInterval(loadingInterval); loadingInterval = null; }
}

// ── Mode Switch ────────────────────────────────────────────────────────────
function setMode(mode: Mode): void {
  currentMode = mode;
  const btnBasic   = document.getElementById("btn-basic")!;
  const btnAdvance = document.getElementById("btn-advance")!;
  const selector   = document.getElementById("model-selector")!;

  if (mode === "basic") {
    btnBasic.className   = "px-5 py-1.5 rounded-full text-sm font-semibold transition-all bg-indigo-600 text-white";
    btnAdvance.className = "px-5 py-1.5 rounded-full text-sm font-semibold transition-all text-gray-500";
    selector.classList.add("hidden");
  } else {
    btnAdvance.className = "px-5 py-1.5 rounded-full text-sm font-semibold transition-all bg-indigo-600 text-white";
    btnBasic.className   = "px-5 py-1.5 rounded-full text-sm font-semibold transition-all text-gray-500";
    selector.classList.remove("hidden");
  }
}

// ── Helpers ────────────────────────────────────────────────────────────────
function getInputValue(id: string): number {
  return parseFloat((document.getElementById(id) as HTMLInputElement).value);
}

function formatDate(iso: string): string {
  return new Date(iso).toLocaleString("id-ID");
}

// ── Predict ────────────────────────────────────────────────────────────────
async function submitPrediction(e: Event): Promise<void> {
  e.preventDefault();
  const resultBox = document.getElementById("result-box")!;
  const errorBox  = document.getElementById("error-box")!;
  resultBox.classList.add("hidden");
  errorBox.classList.add("hidden");
  showLoading();

  const body: PredictionInput = {
    pregnancies:                getInputValue("pregnancies"),
    glucose:                    getInputValue("glucose"),
    blood_pressure:             getInputValue("blood_pressure"),
    skin_thickness:             getInputValue("skin_thickness"),
    insulin:                    getInputValue("insulin"),
    bmi:                        getInputValue("bmi"),
    diabetes_pedigree_function: getInputValue("diabetes_pedigree_function"),
    age:                        getInputValue("age"),
    mode:                       currentMode,
  };

  if (currentMode === "advance") {
    body.model_choice = (document.getElementById("model-choice") as HTMLSelectElement).value as ModelChoice;
  }

  try {
    const res = await fetch(`${API_BASE}/predict`, {
      method:  "POST",
      headers: { "Content-Type": "application/json" },
      body:    JSON.stringify(body),
    });
    if (!res.ok) {
      const err = await res.json();
      throw new Error(err.detail || "Terjadi kesalahan pada server");
    }
    const data: PredictionResult = await res.json();
    hideLoading();
    showResult(data);
    currentPage = 1;
    loadHistory();
  } catch (err: unknown) {
    hideLoading();
    const msg = err instanceof Error ? err.message : "Gagal terhubung ke server";
    errorBox.textContent = msg;
    errorBox.classList.remove("hidden");
  }
}

function showResult(data: PredictionResult): void {
  const resultBox        = document.getElementById("result-box")!;
  const resultLabel      = document.getElementById("result-label")!;
  const resultModel      = document.getElementById("result-model")!;
  const resultConfidence = document.getElementById("result-confidence")!;
  const isPositive       = data.prediction === 1;

  resultBox.className = `mt-6 rounded-2xl shadow-md p-6 text-center transition-all ${
    isPositive ? "bg-red-50 border border-red-200" : "bg-green-50 border border-green-200"
  }`;
  resultLabel.textContent = isPositive ? "⚠️ Positif Diabetes" : "✅ Negatif Diabetes";
  resultLabel.className   = `text-2xl font-bold mb-1 ${isPositive ? "text-red-600" : "text-green-600"}`;
  resultModel.textContent = `Model: ${data.model_used} · Mode: ${data.mode === "basic" ? "Basic" : "Advance"}`;
  resultConfidence.textContent = data.confidence !== null
    ? `Confidence: ${(data.confidence * 100).toFixed(1)}%` : "";
  resultBox.classList.remove("hidden");
}

// ── History ────────────────────────────────────────────────────────────────
async function loadHistory(): Promise<void> {
  const sort        = (document.getElementById("filter-sort") as HTMLSelectElement).value;
  const filterRes   = (document.getElementById("filter-result") as HTMLSelectElement).value;
  const limitVal    = parseInt((document.getElementById("filter-limit") as HTMLSelectElement).value);
  const totalEl     = document.getElementById("history-total")!;
  const container   = document.getElementById("history-list")!;

  try {
    // Fetch more than needed so we can filter client-side
    const res  = await fetch(`${API_BASE}/history?limit=200`);
    const json = await res.json();
    let records: HistoryRecord[] = json.data || [];

    // Filter by result
    if (filterRes !== "all") {
      records = records.filter(r => r.prediction === parseInt(filterRes));
    }

    // Sort
    records.sort((a, b) => {
      const ta = new Date(a.created_at).getTime();
      const tb = new Date(b.created_at).getTime();
      return sort === "asc" ? ta - tb : tb - ta;
    });

    allRecords = records;
    totalEl.textContent = `${records.length} data`;

    // Pagination
    const totalPages = Math.max(1, Math.ceil(records.length / limitVal));
    if (currentPage > totalPages) currentPage = totalPages;

    const start   = (currentPage - 1) * limitVal;
    const paged   = records.slice(start, start + limitVal);

    renderHistory(paged);
    renderPagination(totalPages, limitVal);
  } catch {
    container.innerHTML = '<p class="text-red-400 text-center text-xs">Gagal memuat riwayat.</p>';
  }
}

function renderHistory(records: HistoryRecord[]): void {
  const container = document.getElementById("history-list")!;

  if (records.length === 0) {
    container.innerHTML = '<p class="text-gray-400 text-center">Belum ada riwayat.</p>';
    return;
  }

  container.innerHTML = records.map((r) => {
    const isPos  = r.prediction === 1;
    const badge  = isPos
      ? '<span class="bg-red-100 text-red-600 px-2 py-0.5 rounded-full text-xs font-medium">Positif</span>'
      : '<span class="bg-green-100 text-green-600 px-2 py-0.5 rounded-full text-xs font-medium">Negatif</span>';

    return `
      <div onclick='openDetail(${JSON.stringify(r)})'
        class="bg-white rounded-xl border border-gray-100 shadow-sm px-4 py-3 flex items-center justify-between cursor-pointer hover:border-indigo-300 hover:shadow-md transition">
        <div>
          <p class="font-medium text-gray-700">${r.prediction_label} ${badge}</p>
          <p class="text-xs text-gray-400 mt-0.5">${r.model_used} · ${r.mode === "basic" ? "Basic" : "Advance"} · Glukosa: ${r.glucose} · Usia: ${r.age}</p>
        </div>
        <p class="text-xs text-gray-400 whitespace-nowrap ml-4">${formatDate(r.created_at)}</p>
      </div>`;
  }).join("");
}

function renderPagination(totalPages: number, limitVal: number): void {
  const container = document.getElementById("pagination")!;
  if (totalPages <= 1) { container.innerHTML = ""; return; }

  let html = "";
  for (let i = 1; i <= totalPages; i++) {
    const active = i === currentPage
      ? "bg-indigo-600 text-white"
      : "bg-white text-gray-600 border border-gray-200 hover:border-indigo-300";
    html += `<button onclick="goToPage(${i}, ${limitVal})"
      class="w-9 h-9 rounded-lg text-sm font-medium transition ${active}">${i}</button>`;
  }
  container.innerHTML = html;
}

function goToPage(page: number, limitVal: number): void {
  currentPage = page;
  const start = (page - 1) * limitVal;
  const paged = allRecords.slice(start, start + limitVal);
  renderHistory(paged);

  const totalPages = Math.ceil(allRecords.length / limitVal);
  renderPagination(totalPages, limitVal);
}

// ── Modal: Detail ──────────────────────────────────────────────────────────
function openDetail(r: HistoryRecord): void {
  const isPos = r.prediction === 1;
  const badge = isPos
    ? '<span class="bg-red-100 text-red-600 px-2 py-0.5 rounded-full text-xs font-medium">Positif Diabetes</span>'
    : '<span class="bg-green-100 text-green-600 px-2 py-0.5 rounded-full text-xs font-medium">Negatif Diabetes</span>';

  const rows: [string, string | number][] = [
    ["Hasil",                     ""],
    ["Model",                     r.model_used],
    ["Mode",                      r.mode === "basic" ? "Basic" : "Advance"],
    ["Confidence",                r.confidence !== null ? `${(r.confidence * 100).toFixed(1)}%` : "—"],
    ["Waktu",                     formatDate(r.created_at)],
    ["—",                         ""],
    ["Pregnancies",               r.pregnancies],
    ["Glucose",                   `${r.glucose} mg/dL`],
    ["Blood Pressure",            `${r.blood_pressure} mmHg`],
    ["Skin Thickness",            `${r.skin_thickness} mm`],
    ["Insulin",                   `${r.insulin} µU/mL`],
    ["BMI",                       r.bmi],
    ["Diabetes Pedigree Function",r.diabetes_pedigree_function],
    ["Age",                       `${r.age} tahun`],
  ];

  const content = document.getElementById("modal-detail-content")!;
  content.innerHTML = rows.map(([label, value]) => {
    if (label === "Hasil") {
      return `<div class="flex justify-between items-center py-1.5 border-b border-gray-100">
        <span class="text-gray-500 font-medium">Hasil</span>${badge}</div>`;
    }
    if (label === "—") {
      return `<div class="border-t border-dashed border-gray-200 my-1"></div>`;
    }
    return `<div class="flex justify-between items-center py-1.5 border-b border-gray-100">
      <span class="text-gray-500">${label}</span>
      <span class="font-medium text-gray-800">${value}</span>
    </div>`;
  }).join("");

  document.getElementById("modal-detail")!.classList.remove("hidden");
}

// ── Modal: FAQ ─────────────────────────────────────────────────────────────
function openFaq(): void {
  document.getElementById("modal-faq")!.classList.remove("hidden");
}

function openAbout(): void {
  document.getElementById("modal-about")!.classList.remove("hidden");
}

function closeModal(id: string): void {
  document.getElementById(id)!.classList.add("hidden");
}

// Close modal on backdrop click
document.addEventListener("click", (e) => {
  ["modal-detail", "modal-faq", "modal-about"].forEach(id => {
    const modal = document.getElementById(id)!;
    if (e.target === modal) modal.classList.add("hidden");
  });
});

// ── Init ───────────────────────────────────────────────────────────────────
document.getElementById("predict-form")!.addEventListener("submit", submitPrediction);
loadHistory();
