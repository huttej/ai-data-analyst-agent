/* ═══════════════════════════════════════════════════════════════════════════════
   AI Data Analyst Agent — Frontend Application Logic
   Handles all API communication and dynamic DOM updates
   ═══════════════════════════════════════════════════════════════════════════════ */

const API_BASE = "";

// ─── DOM Elements ───────────────────────────────────────────────────────────────
const uploadZone = document.getElementById("upload-zone");
const fileInput = document.getElementById("file-input");
const sampleBtn = document.getElementById("sample-btn");
const loadingOverlay = document.getElementById("loading-overlay");
const loadingText = document.getElementById("loading-text");
const progressFill = document.getElementById("progress-fill");
const resultsContainer = document.getElementById("results-container");
const uploadSection = document.getElementById("upload-section");

// Chat elements
const chatInput = document.getElementById("chat-input");
const chatSendBtn = document.getElementById("chat-send-btn");
const chatMessages = document.getElementById("chat-messages");

// ML elements
const mlTarget = document.getElementById("ml-target");
const mlTrainBtn = document.getElementById("ml-train-btn");
const mlResults = document.getElementById("ml-results");

// Report
const reportBtn = document.getElementById("report-btn");

// ─── Drag & Drop ────────────────────────────────────────────────────────────────
uploadZone.addEventListener("dragover", (e) => {
    e.preventDefault();
    uploadZone.classList.add("drag-over");
});

uploadZone.addEventListener("dragleave", () => {
    uploadZone.classList.remove("drag-over");
});

uploadZone.addEventListener("drop", (e) => {
    e.preventDefault();
    uploadZone.classList.remove("drag-over");
    const files = e.dataTransfer.files;
    if (files.length > 0 && files[0].name.endsWith(".csv")) {
        uploadFile(files[0]);
    } else {
        showToast("⚠️ Please upload a CSV file");
    }
});

// ─── File Input ─────────────────────────────────────────────────────────────────
fileInput.addEventListener("change", (e) => {
    if (e.target.files.length > 0) {
        uploadFile(e.target.files[0]);
    }
});

// ─── Sample Dataset ─────────────────────────────────────────────────────────────
sampleBtn.addEventListener("click", () => {
    uploadSample();
});

// ─── Upload & Analyze ───────────────────────────────────────────────────────────
async function uploadFile(file) {
    showLoading("📋 Uploading and analyzing dataset...");
    setProgress(10);

    const formData = new FormData();
    formData.append("file", file);
    formData.append("use_sample", "false");

    try {
        setProgress(20);
        updateLoadingText("🔍 Inspecting dataset...");

        const response = await fetch(`${API_BASE}/api/upload`, {
            method: "POST",
            body: formData,
        });

        setProgress(70);
        updateLoadingText("💡 Generating insights...");

        if (!response.ok) {
            const err = await response.json();
            throw new Error(err.detail || "Upload failed");
        }

        const data = await response.json();
        setProgress(100);
        updateLoadingText("✅ Analysis complete!");

        setTimeout(() => {
            hideLoading();
            displayResults(data);
        }, 500);
    } catch (error) {
        hideLoading();
        showToast(`❌ Error: ${error.message}`);
    }
}

async function uploadSample() {
    showLoading("📂 Loading sample dataset...");
    setProgress(10);

    const formData = new FormData();
    formData.append("use_sample", "true");

    try {
        setProgress(30);
        updateLoadingText("🤖 Running AI analysis pipeline...");

        const response = await fetch(`${API_BASE}/api/upload`, {
            method: "POST",
            body: formData,
        });

        setProgress(75);
        updateLoadingText("💡 Generating insights...");

        if (!response.ok) {
            const err = await response.json();
            throw new Error(err.detail || "Upload failed");
        }

        const data = await response.json();
        setProgress(100);
        updateLoadingText("✅ Analysis complete!");

        setTimeout(() => {
            hideLoading();
            displayResults(data);
        }, 500);
    } catch (error) {
        hideLoading();
        showToast(`❌ Error: ${error.message}`);
    }
}

// ─── Display Results ────────────────────────────────────────────────────────────
function displayResults(data) {
    uploadSection.style.display = "none";
    resultsContainer.style.display = "block";

    // Metrics
    document.querySelector("#metric-rows .metric-value").textContent = data.row_count;
    document.querySelector("#metric-cols .metric-value").textContent = data.col_count;
    document.querySelector("#metric-missing .metric-value").textContent = data.missing_count;
    document.querySelector("#metric-duplicates .metric-value").textContent = data.duplicate_count;

    // Data Preview
    renderTable(data.preview);

    // Inspection
    renderInspection(data.inspection);

    // EDA
    document.getElementById("eda-content").textContent = data.eda_results;

    // Charts
    renderCharts(data.charts, "histograms-grid");
    renderCharts(data.boxplots, "boxplots-grid");

    if (data.heatmap) {
        document.getElementById("heatmap-container").style.display = "block";
        document.getElementById("heatmap-img").src = data.heatmap;
    }

    // Insights
    document.getElementById("insights-content").innerHTML = markdownToHTML(data.insights);

    // ML column selector
    populateMLColumns(data.all_columns);

    showToast("✅ Analysis complete!");
}

function renderTable(preview) {
    const thead = document.getElementById("preview-thead");
    const tbody = document.getElementById("preview-tbody");

    // Header row
    let headerHTML = "<tr>";
    preview.columns.forEach((col) => {
        headerHTML += `<th>${escapeHTML(col)}</th>`;
    });
    headerHTML += "</tr>";
    thead.innerHTML = headerHTML;

    // Data rows
    let bodyHTML = "";
    preview.rows.forEach((row) => {
        bodyHTML += "<tr>";
        row.forEach((val) => {
            bodyHTML += `<td>${escapeHTML(String(val))}</td>`;
        });
        bodyHTML += "</tr>";
    });
    tbody.innerHTML = bodyHTML;
}

function renderInspection(inspection) {
    const overview = document.getElementById("inspection-overview");
    const columns = document.getElementById("inspection-columns");

    overview.innerHTML = `
        <h3 style="color:var(--accent-secondary);margin-bottom:0.8rem;">📊 Overview</h3>
        <div class="ml-metric"><span class="ml-metric-key">Rows</span><span class="ml-metric-value">${inspection.rows}</span></div>
        <div class="ml-metric"><span class="ml-metric-key">Columns</span><span class="ml-metric-value">${inspection.columns}</span></div>
        <div class="ml-metric"><span class="ml-metric-key">Total Missing</span><span class="ml-metric-value">${inspection.total_missing}</span></div>
        <div class="ml-metric"><span class="ml-metric-key">Duplicates</span><span class="ml-metric-value">${inspection.duplicates}</span></div>
    `;

    let colHTML = `<h3 style="color:var(--accent-secondary);margin-bottom:0.8rem;">📋 Columns & Types</h3>`;
    if (inspection.dtypes) {
        Object.entries(inspection.dtypes).forEach(([col, dtype]) => {
            const missing = inspection.missing_values ? inspection.missing_values[col] || 0 : 0;
            colHTML += `<div class="ml-metric">
                <span class="ml-metric-key">${escapeHTML(col)}</span>
                <span class="ml-metric-value">${dtype} ${missing > 0 ? `<span style="color:var(--warning)">(${missing} missing)</span>` : ""}</span>
            </div>`;
        });
    }
    columns.innerHTML = colHTML;
}

function renderCharts(chartUrls, containerId) {
    const container = document.getElementById(containerId);
    if (!chartUrls || chartUrls.length === 0) {
        container.innerHTML = '<p style="color:var(--text-muted)">No charts generated.</p>';
        return;
    }

    let html = "";
    chartUrls.forEach((url) => {
        html += `<div class="chart-card"><img src="${url}" alt="Chart" loading="lazy"></div>`;
    });
    container.innerHTML = html;
}

function populateMLColumns(columns) {
    mlTarget.innerHTML = "";
    columns.forEach((col) => {
        const option = document.createElement("option");
        option.value = col;
        option.textContent = col;
        mlTarget.appendChild(option);
    });
}

// ─── Chat (RAG) ─────────────────────────────────────────────────────────────────
chatSendBtn.addEventListener("click", sendChatMessage);
chatInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
        e.preventDefault();
        sendChatMessage();
    }
});

async function sendChatMessage() {
    const question = chatInput.value.trim();
    if (!question) return;

    // Add user message
    appendChatMessage("user", question);
    chatInput.value = "";
    chatSendBtn.disabled = true;

    // Add typing indicator
    const typingId = appendTypingIndicator();

    try {
        const formData = new FormData();
        formData.append("question", question);

        const response = await fetch(`${API_BASE}/api/chat`, {
            method: "POST",
            body: formData,
        });

        removeTypingIndicator(typingId);

        if (!response.ok) {
            const err = await response.json();
            throw new Error(err.detail || "Chat failed");
        }

        const data = await response.json();
        appendChatMessage("ai", data.answer);
    } catch (error) {
        removeTypingIndicator(typingId);
        appendChatMessage("ai", `❌ Error: ${error.message}`);
    }

    chatSendBtn.disabled = false;
    chatInput.focus();
}

function appendChatMessage(role, content) {
    // Remove welcome message if present
    const welcome = chatMessages.querySelector(".chat-welcome");
    if (welcome) welcome.remove();

    const div = document.createElement("div");
    div.className = `chat-msg ${role === "user" ? "chat-user" : "chat-ai"}`;
    const icon = role === "user" ? "🧑" : "🤖";
    div.innerHTML = `${icon} ${role === "ai" ? markdownToHTML(content) : escapeHTML(content)}`;
    chatMessages.appendChild(div);
    chatMessages.scrollTop = chatMessages.scrollHeight;
}

function appendTypingIndicator() {
    const id = "typing-" + Date.now();
    const div = document.createElement("div");
    div.className = "chat-msg chat-ai";
    div.id = id;
    div.innerHTML = "🤖 <em>Thinking...</em>";
    div.style.opacity = "0.6";
    chatMessages.appendChild(div);
    chatMessages.scrollTop = chatMessages.scrollHeight;
    return id;
}

function removeTypingIndicator(id) {
    const el = document.getElementById(id);
    if (el) el.remove();
}

// ─── Auto ML ────────────────────────────────────────────────────────────────────
mlTrainBtn.addEventListener("click", trainModels);

async function trainModels() {
    const targetCol = mlTarget.value;
    if (!targetCol) return;

    mlTrainBtn.disabled = true;
    mlTrainBtn.textContent = "🏋️ Training...";
    mlResults.style.display = "none";

    try {
        const formData = new FormData();
        formData.append("target_column", targetCol);

        const response = await fetch(`${API_BASE}/api/train`, {
            method: "POST",
            body: formData,
        });

        if (!response.ok) {
            const err = await response.json();
            throw new Error(err.detail || "Training failed");
        }

        const data = await response.json();
        renderMLResults(data);
        showToast("✅ Model training complete!");
    } catch (error) {
        showToast(`❌ Error: ${error.message}`);
    }

    mlTrainBtn.disabled = false;
    mlTrainBtn.textContent = "🚀 Train Models";
}

function renderMLResults(data) {
    mlResults.style.display = "block";

    let html = `
        <div style="margin-top:1rem;">
            <span class="task-type-badge">${data.task_type}</span>
            <div class="ml-metric"><span class="ml-metric-key">Target</span><span class="ml-metric-value">${escapeHTML(data.target_column)}</span></div>
            <div class="ml-metric"><span class="ml-metric-key">Train / Test Split</span><span class="ml-metric-value">${data.train_size} / ${data.test_size}</span></div>
        </div>
    `;

    for (const [modelName, metrics] of Object.entries(data.model_results)) {
        const isBest = modelName === data.best_model;
        html += `
            <div class="ml-result-card" style="${isBest ? "border-color: rgba(72, 187, 120, 0.4);" : ""}">
                <h4>${isBest ? "🏆 " : ""}${escapeHTML(modelName)}</h4>
        `;

        for (const [key, value] of Object.entries(metrics)) {
            if (key === "Report") {
                html += `<details style="margin-top:0.5rem;"><summary style="color:var(--text-secondary);cursor:pointer;font-size:0.85rem;">View Classification Report</summary>
                    <pre class="code-block" style="margin-top:0.5rem;font-size:0.75rem;">${JSON.stringify(value, null, 2)}</pre>
                </details>`;
            } else {
                html += `<div class="ml-metric"><span class="ml-metric-key">${escapeHTML(key)}</span><span class="ml-metric-value">${value}</span></div>`;
            }
        }

        html += "</div>";
    }

    html += `<div class="best-model-badge">🏆 Best Model: ${escapeHTML(data.best_model)}</div>`;
    mlResults.innerHTML = html;
}

// ─── PDF Report ─────────────────────────────────────────────────────────────────
reportBtn.addEventListener("click", generateReport);

async function generateReport() {
    reportBtn.disabled = true;
    reportBtn.textContent = "📄 Generating...";

    try {
        const response = await fetch(`${API_BASE}/api/report`, {
            method: "POST",
        });

        if (!response.ok) {
            const err = await response.json();
            throw new Error(err.detail || "Report generation failed");
        }

        const blob = await response.blob();
        const url = URL.createObjectURL(blob);
        const a = document.createElement("a");
        a.href = url;
        a.download = "ai_analysis_report.pdf";
        document.body.appendChild(a);
        a.click();
        document.body.removeChild(a);
        URL.revokeObjectURL(url);

        showToast("✅ Report downloaded!");
    } catch (error) {
        showToast(`❌ Error: ${error.message}`);
    }

    reportBtn.disabled = false;
    reportBtn.textContent = "📥 Generate PDF Report";
}

// ─── Utilities ──────────────────────────────────────────────────────────────────
function showLoading(text) {
    loadingOverlay.style.display = "flex";
    loadingText.textContent = text;
    progressFill.style.width = "0%";
}

function hideLoading() {
    loadingOverlay.style.display = "none";
}

function updateLoadingText(text) {
    loadingText.textContent = text;
}

function setProgress(percent) {
    progressFill.style.width = `${percent}%`;
}

function showToast(message) {
    const toast = document.createElement("div");
    toast.className = "toast";
    toast.textContent = message;
    document.body.appendChild(toast);
    setTimeout(() => toast.remove(), 3000);
}

function escapeHTML(str) {
    const div = document.createElement("div");
    div.textContent = str;
    return div.innerHTML;
}

function markdownToHTML(text) {
    if (!text) return "";

    // Basic markdown → HTML conversion
    let html = escapeHTML(text);

    // Headers
    html = html.replace(/^#### (.+)$/gm, "<h4>$1</h4>");
    html = html.replace(/^### (.+)$/gm, "<h3>$1</h3>");
    html = html.replace(/^## (.+)$/gm, "<h2>$1</h2>");
    html = html.replace(/^# (.+)$/gm, "<h1>$1</h1>");

    // Bold + Italic
    html = html.replace(/\*\*\*(.+?)\*\*\*/g, "<strong><em>$1</em></strong>");
    html = html.replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>");
    html = html.replace(/\*(.+?)\*/g, "<em>$1</em>");

    // Inline code
    html = html.replace(/`([^`]+)`/g, '<code style="background:rgba(0,0,0,0.3);padding:0.15rem 0.4rem;border-radius:4px;font-size:0.85em;">$1</code>');

    // Unordered lists
    html = html.replace(/^- (.+)$/gm, "<li>$1</li>");
    html = html.replace(/(<li>.*<\/li>(\n|$))+/g, "<ul>$&</ul>");

    // Ordered lists
    html = html.replace(/^\d+\. (.+)$/gm, "<li>$1</li>");

    // Line breaks
    html = html.replace(/\n\n/g, "<br><br>");
    html = html.replace(/\n/g, "<br>");

    return html;
}
