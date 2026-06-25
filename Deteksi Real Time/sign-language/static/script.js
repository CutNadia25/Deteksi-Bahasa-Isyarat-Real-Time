// =====================================
// INISIALISASI ELEMEN HTML
// =====================================

const video  = document.getElementById("video");
const canvas = document.getElementById("canvas");
const ctx    = canvas.getContext("2d");

let currentMode = "huruf";
let loadedTabs  = {};


// =====================================
// 1. mengaktifkan WEBCAM
// =====================================

navigator.mediaDevices.getUserMedia({ video: true })
    .then((stream) => {
        video.srcObject = stream;
    });

// Muat panduan huruf saat halaman pertama dibuka
window.addEventListener("load", () => {
    loadGestures("huruf");
});


// =====================================
// FUNGSI PERGANTIAN MODE PREDIKSI
// =====================================

function setMode(mode, btn) {

    currentMode = mode;

    const labels = { huruf: "Huruf", angka: "Angka", kata: "Kata" };
    document.getElementById("modeText").innerText = labels[mode] || mode;

    document.querySelectorAll(".mode-btn").forEach(b => b.classList.remove("active"));
    if (btn) btn.classList.add("active");

    document.getElementById("hasil").innerText = "-";

    fetch("/set_mode", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ mode })
    });
}


// =====================================
// FUNGSI SWITCH TAB PANDUAN
// =====================================

function switchTab(tab, btn) {

    document.querySelectorAll(".ptab").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");

    document.querySelectorAll(".tab-content").forEach(el => el.style.display = "none");
    document.getElementById("tab-" + tab).style.display = "block";

    if (!loadedTabs[tab]) {
        loadGestures(tab);
    }
}


// =====================================
// FUNGSI MEMUAT GAMBAR DARI SERVER
// =====================================

async function loadGestures(mode) {

    const grid = document.getElementById("grid-" + mode);

    try {
        const response = await fetch("/panduan/" + mode);
        const data     = await response.json();

        if (data.items.length === 0) {
            grid.innerHTML = `<div class="grid-loading">Belum ada gambar.</div>`;
            return;
        }

        grid.innerHTML = "";

        data.items.forEach(item => {
            const card = document.createElement("div");
            card.className = "gesture-card";
            card.innerHTML = `
                <img src="${item.url}" alt="${item.label}" loading="lazy">
                <div class="gesture-label">${item.label}</div>
            `;
            grid.appendChild(card);
        });

        loadedTabs[mode] = true;

    } catch (err) {
        grid.innerHTML = `<div class="grid-loading">Gagal memuat gambar.</div>`;
    }
}


// =====================================
// FUNGSI PREDIKSI GAMBAR
// =====================================

async function predictFrame() {

    ctx.save();
    ctx.scale(-1, 1);
    ctx.drawImage(video, -canvas.width, 0, canvas.width, canvas.height);
    ctx.restore();

    const image = canvas.toDataURL("image/jpeg");

    const response = await fetch("/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ image })
    });

    const data = await response.json();

    document.getElementById("hasil").innerText = data.prediction;
}


// =====================================
// LOOP PREDIKSI REALTIME
// =====================================

// 2.mengaambil frame gambar dan mengirimkannya ke server flask
setInterval(() => {
    if (video.readyState === 4) {
        predictFrame();
    }
}, 700);