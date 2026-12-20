const root = document.documentElement;
const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];

// ------------------------------------------------------------------ language
const TR = {
  "nav.listen": "Dinle", "nav.cta": "Örnekleri çal",
  "fc.title": "İlk sesini bir dakikada üret.", "fc.text": "Tek komut CLI'ı, MCP sunucusunu ve ajan skill'ini kurar. Her şey çevrimdışı üretilir.",
  "f.product": "Ürün", "f.community": "Topluluk", "f.made": "Bu sayfadaki her örnek sentezlendi, kaydedilmedi.", "f.top": "Başa dön ↑", "nav.music": "Müzik", "nav.install": "Kurulum", "nav.quality": "Kalite",
  "hero.title": "Sesi tarif et. Hemen dinle.",
  "hero.text": "Ses efektleri, Foley, hareketli kaynaklar ve fon müzikleri; kısa bir tariften, kendi bilgisayarında sentezlenir. Aşağıdaki örneklerden birine bas.",
  "hero.listen": "Örnekleri dinle", "hero.install": "Better Sound'u kur",
  "show.title": "Tek tarif. Efekt de müzik de.",
  "show.text": "Ajanından bir ses, katmanlı bir sahne ya da fon müziği iste. Hepsi yerelde 48 kHz stereo WAV olarak üretilir.",
  "rose.tag": "Fon müzikleri · 5 sn – 10 dk", "rose.title": "İstediğin an beat.",
  "rose.text": "Trap, phonk, rap, lo-fi, jazz, ambient ve sinematik; giriş, nakarat, break ve çıkışlı ya da kesintisiz döngü. Sample yok, vokal yok.",
  "rose.link": "Yedisini de dinle ↗",
  "aqua.tag": "CC0 eğitim · 154 aile", "aqua.title": "Öğrenildi, kopyalanmadı.",
  "aqua.text": "1.449 kamu malı kayıttan çıkarılan kısmi tonlar ve gürültü zarfları. Her çıktı yeni bir dalga formu; pakette hiç kayıt yok.",
  "aqua.link": "Model kartını oku ↗",
  "lib.title": "Dinleme odası.", "lib.text": "Güncel sürümün ürettiği 32 örnek. İstediğin WAV'ı indir ya da skorunu GitHub'da aç.",
  "inst.title": "İlk sesine iki adım.", "inst.one": "CLI ve skill'i kur", "inst.two": "Bir ses iste",
  "inst.note": "Python 3.11+. Codex, Claude Code ve OpenCode ile çevrimdışı çalışır. Kurduktan sonra ajanını yeniden başlat.",
  "hint.effect": "Kaynak kimliklerini İngilizce anahtar kelimelerle bul.",
  "hint.score": "Zamanlı katmanları JSON skordan WAV'a karıştır.",
  "hint.music": "Yayın için on dakikalık, kesintisiz lo-fi döngü.",
  "q.title": "Hiç duyulmamış kayıtlarla ölçüldü.", "q.text": "Eğitim dışı 319 kayıt, her biri için üç çıktı. Gerçek kayıtlar satırı aynı sesin gerçek kayıtları arasındaki farktır.",
  "q.link": "Değerlendirmeyi çalıştır →", "q.err": "Ortalama hata, dB", "q.oracle": "Gerçek kayıtlar", "q.lower": "Düşük olan iyidir · 154 ses ailesi",
  "c.title": "Biraz ses çıkarmaya hazır mısın?", "c.text": "Kod, eğitilmiş profiller ve örnekler Apache-2.0 lisanslı.",
  "c.install": "Better Sound'u kur", "c.notes": "Sürüm notları ↗",
  "f.about": "AI ajanları için çevrimdışı ses tasarım stüdyosu.", "f.start": "Başlangıç", "f.res": "Kaynaklar", "f.card": "Model kartı",
  "f.issues": "Sorun bildir", "f.contrib": "Katkıda bulun", copy: "Kopyala", copied: "Kopyalandı ✓",
  all: "Tümü", Motion: "Hareket", Layered: "Katmanlı", Game: "Oyun", Video: "Video", Music: "Müzik", "Music beds": "Fon müzikleri",
};
const EN_HINTS = {
  "hint.effect": "Find source IDs with English keywords.",
  "hint.score": "Mix timed layers from a JSON score to WAV.",
  "hint.music": "A ten-minute seamless lo-fi loop for a stream.",
  copied: "Copied ✓", all: "All",
};
const english = new Map();
let lang = "en";
try { lang = localStorage.getItem("bs-lang") || "en"; } catch {}
const t = (key, fallback) => (lang === "tr" ? TR[key] : EN_HINTS[key]) ?? fallback ?? key;
function applyLang() {
  root.lang = lang;
  for (const el of $$("[data-i18n]")) {
    if (!english.has(el)) english.set(el, el.textContent);
    el.textContent = lang === "tr" ? TR[el.dataset.i18n] ?? english.get(el) : english.get(el);
  }
  $$(".seg button").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.lang === lang)));
  requestAnimationFrame(glide);
  renderChips();
  renderCards();
  $$("#briefs button[aria-pressed=true]").forEach((b) => ($("#briefHint").textContent = t(b.dataset.hint)));
}
$$(".seg button").forEach((b) => (b.onclick = () => {
  lang = b.dataset.lang;
  try { localStorage.setItem("bs-lang", lang); } catch {}
  applyLang();
}));

// ------------------------------------------------------------------ navbar
const navLinks = $$("#toplinks a");
const glider = $(".glider");
let activeLink = null;
function glide() {
  const a = activeLink;
  glider.style.opacity = a ? 1 : 0;
  if (a) { glider.style.left = a.offsetLeft + "px"; glider.style.width = a.offsetWidth + "px"; }
}
function spy() {
  $(".nav").classList.toggle("scrolled", scrollY > 20);
  let found = null;
  for (const a of navLinks) {
    const s = document.querySelector(a.hash);
    if (s && s.getBoundingClientRect().top < innerHeight * 0.4) found = a;
  }
  if (found !== activeLink) {
    activeLink = found;
    navLinks.forEach((a) => a.classList.toggle("active", a === found));
    glide();
  }
}
addEventListener("scroll", spy, { passive: true });
addEventListener("resize", glide);
spy();
const burger = $("#burger"), sheet = $("#sheet");
burger.onclick = (e) => {
  e.stopPropagation();
  sheet.hidden = !sheet.hidden;
  burger.setAttribute("aria-expanded", String(!sheet.hidden));
};
$$("#sheet a").forEach((a) => (a.onclick = () => { sheet.hidden = true; burger.setAttribute("aria-expanded", "false"); }));
const installCmd = "uv tool install --python 3.12 https://github.com/hacimertgokhan/better-sound/releases/download/v0.7.0/better_sound-0.7.0-py3-none-any.whl && better-sound --install-skill all";
$(".footShell code").textContent = installCmd;
$("#footCopy").onclick = async () => {
  try { await navigator.clipboard.writeText(installCmd); $("#footCopy").textContent = t("copied", "Copied ✓"); setTimeout(() => ($("#footCopy").textContent = t("copy", "Copy")), 1600); }
  catch { window.prompt("Copy", installCmd); }
};

// ------------------------------------------------------------------ theme
try { root.classList.toggle("light", localStorage.getItem("bs-theme") === "light"); } catch {}
$("#theme").onclick = () => {
  const light = root.classList.toggle("light");
  try { localStorage.setItem("bs-theme", light ? "light" : "dark"); } catch {}
};
document.addEventListener("click", (e) => {
  if (!sheet.hidden && !e.target.closest(".nav")) { sheet.hidden = true; burger.setAttribute("aria-expanded", "false"); }
});

// ------------------------------------------------------------------ audio
const audio = new Audio();
audio.preload = "none";
let ctx, analyser, freq;
let current = null;
let samples = [];
let filter = "all";

function ensureAnalyser() {
  if (ctx) return;
  try {
    ctx = new AudioContext();
    analyser = ctx.createAnalyser();
    analyser.fftSize = 2048;
    analyser.smoothingTimeConstant = 0.78;
    ctx.createMediaElementSource(audio).connect(analyser);
    analyser.connect(ctx.destination);
    freq = new Uint8Array(analyser.frequencyBinCount);
  } catch { ctx = null; }
}
const fmt = (s) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;
const title = (s) => s.id.replace(/^music-/, "").replace(/-/g, " ").replace(/\b\w/g, (c) => c.toUpperCase());

function play(sample) {
  ensureAnalyser();
  ctx?.resume();
  if (current?.id === sample.id) {
    audio.paused ? audio.play() : audio.pause();
    return;
  }
  current = sample;
  audio.src = sample.file;
  audio.play();
  $("#player").hidden = false;
  $("#nowTitle").textContent = title(sample);
  $("#nowMeta").textContent = `${t(sample.group, sample.group)} · ${sample.seconds}s`;
  $("#nowDownload").href = sample.file;
  sync();
}
function sync() {
  const playing = !audio.paused;
  document.body.classList.toggle("playing", playing);
  $("#toggle").className = playing ? "icon-pause" : "icon-play";
  for (const card of $$(".card")) {
    const on = current && card.dataset.id === current.id;
    card.classList.toggle("playing", on && playing);
    $(".play", card).className = "play " + (on && playing ? "icon-pause" : "icon-play");
  }
  for (const b of $$("#genres button")) b.querySelector("i").textContent = current?.id === "music-" + b.dataset.genre && playing ? "❚❚" : "▶";
}
audio.onplay = audio.onpause = audio.onended = sync;
audio.ontimeupdate = () => {
  if (!current || !audio.duration) return;
  const f = audio.currentTime / audio.duration;
  $("#seek").value = Math.round(f * 1000);
  $("#time").textContent = `${fmt(audio.currentTime)} / ${fmt(audio.duration)}`;
  const card = $(`.card[data-id="${current.id}"]`);
  if (card) $$(".wave i", card).forEach((bar, i, all) => bar.classList.toggle("on", i / all.length <= f));
};
$("#seek").oninput = (e) => audio.duration && (audio.currentTime = (e.target.value / 1000) * audio.duration);
$("#toggle").onclick = () => current && play(current);
document.addEventListener("keydown", (e) => {
  if (e.code === "Space" && current && !e.target.closest("input,button,a,textarea")) {
    e.preventDefault();
    play(current);
  }
});

// ------------------------------------------------------------------ library
const GROUP_ORDER = ["Music beds", "Motion", "Layered", "Game", "Video", "Music"];
function renderChips() {
  const groups = GROUP_ORDER.filter((g) => samples.some((s) => s.group === g));
  const chips = $("#chips");
  chips.replaceChildren(
    ...["all", ...groups].map((g) => {
      const b = document.createElement("button");
      const n = g === "all" ? samples.length : samples.filter((s) => s.group === g).length;
      b.innerHTML = `${t(g, g)}<b>${n}</b>`;
      b.setAttribute("aria-pressed", String(filter === g));
      b.onclick = () => { filter = g; renderChips(); renderCards(); };
      return b;
    }),
  );
}
function renderCards() {
  const grid = $("#grid");
  const list = samples
    .filter((s) => filter === "all" || s.group === filter)
    .sort((a, b) => GROUP_ORDER.indexOf(a.group) - GROUP_ORDER.indexOf(b.group));
  grid.replaceChildren(
    ...list.map((s) => {
      const card = document.createElement("article");
      card.className = "card";
      card.dataset.id = s.id;
      const desc = lang === "tr" && s.tr ? s.tr : s.en;
      const score = ["Motion", "Layered"].includes(s.group)
        ? `<a href="https://github.com/hacimertgokhan/better-sound/blob/main/scores/${s.id}.json">score ↗</a>`
        : s.genre ? `<span>--music ${s.genre}</span>` : `<span>preset ${s.id}</span>`;
      card.innerHTML = `<div class="top"><div><small>${t(s.group, s.group)}</small><h3>${title(s)}</h3></div><button class="play icon-play" aria-label="Play ${s.id}"></button></div>
        <p>${desc}</p>
        <div><div class="wave">${s.peaks.map((p) => `<i style="height:${Math.max(4, p * 100)}%"></i>`).join("")}</div>
        <div class="foot">${score}<span>${s.seconds}s · <a download href="${s.file}">WAV ↓</a></span></div></div>`;
      $(".play", card).onclick = () => play(s);
      $(".wave", card).onclick = (e) => {
        const r = e.currentTarget.getBoundingClientRect();
        const f = (e.clientX - r.left) / r.width;
        if (current?.id !== s.id) play(s);
        const seek = () => (audio.currentTime = f * audio.duration);
        audio.duration && current?.id === s.id ? seek() : audio.addEventListener("loadedmetadata", seek, { once: true });
      };
      return card;
    }),
  );
  sync();
}
$$("[data-filter]").forEach((a) => (a.onclick = () => { filter = a.dataset.filter; renderChips(); renderCards(); }));

// ------------------------------------------------------------------ music deck
const GENRES = ["trap", "phonk", "boombap", "lofi", "jazz", "ambient", "cinematic"];
const LEN = { trap: 90, phonk: 90, boombap: 120, lofi: 600, jazz: 300, ambient: 600, cinematic: 120 };
$("#genres").replaceChildren(
  ...GENRES.map((g, i) => {
    const b = document.createElement("button");
    b.dataset.genre = g;
    b.innerHTML = `<i>▶</i>${g}`;
    b.setAttribute("aria-pressed", String(i === 1));
    b.onclick = () => {
      $$("#genres button").forEach((x) => x.setAttribute("aria-pressed", String(x === b)));
      $("#deckGenre").textContent = g;
      $("#deckCmd").textContent = `better-sound --music ${g} --seconds ${LEN[g]}${LEN[g] >= 600 ? " --loop" : ""}`;
      const s = samples.find((x) => x.id === "music-" + g);
      if (s) play(s);
    };
    return b;
  }),
);

// ------------------------------------------------------------------ commands
function tabs(group, target, after) {
  const buttons = $$(`#${group} button:not(.clip)`);
  const clip = $(`#${group} .clip`);
  const select = (b) => {
    buttons.forEach((x) => x.setAttribute("aria-pressed", String(x === b)));
    $(target).textContent = b.dataset.command;
    after?.(b);
  };
  buttons.forEach((b) => (b.onclick = () => select(b)));
  select(buttons[0]);
  clip.onclick = async () => {
    try {
      await navigator.clipboard.writeText($(target).textContent);
      clip.textContent = t("copied", "Copied ✓");
      setTimeout(() => (clip.textContent = t("copy", "Copy")), 1600);
    } catch { window.prompt("Copy", $(target).textContent); }
  };
}
tabs("managers", "#managerCmd");
tabs("briefs", "#briefCmd", (b) => ($("#briefHint").textContent = t(b.dataset.hint)));

// ------------------------------------------------------------------ metrics
function metric(name) {
  $$(".comparison button").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.metric === name)));
  const tracks = $$(".meter .track");
  const top = Math.max(...tracks.map((p) => +p.dataset[name]));
  for (const p of tracks) {
    p.firstElementChild.style.width = (100 * +p.dataset[name]) / (top * 1.08) + "%";
    p.nextElementSibling.textContent = (+p.dataset[name]).toFixed(2) + " dB";
  }
}
$$(".comparison button").forEach((b) => (b.onclick = () => metric(b.dataset.metric)));
metric("mel");

// ------------------------------------------------------------------ orb rings
$(".orb").replaceChildren(
  ...Array.from({ length: 24 }, (_, i) => {
    const ring = document.createElement("i");
    ring.style.setProperty("--rotate", i * 7 + "deg");
    ring.style.setProperty("--shift", -23 + i * 2 + "%");
    return ring;
  }),
);

// ------------------------------------------------------------------ dot matrix
const canvas = $("#matrix");
const c2d = canvas.getContext("2d");
const COLS = 88, ROWS = 31;
const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
let level = new Float32Array(COLS);
function bands() {
  const out = new Float32Array(COLS);
  if (analyser && !audio.paused) {
    analyser.getByteFrequencyData(freq);
    const n = freq.length;
    for (let i = 0; i < COLS; i++) {
      // Mirror low frequencies to the centre, log-spaced outwards.
      const k = Math.abs(i - (COLS - 1) / 2) / ((COLS - 1) / 2);
      const lo = Math.floor(2 * Math.pow(n / 3, k)), hi = Math.max(lo + 1, Math.floor(2 * Math.pow(n / 3, k + 0.03)));
      let m = 0;
      for (let j = lo; j < hi && j < n; j++) m = Math.max(m, freq[j]);
      out[i] = Math.pow(m / 255, 1.6) * (1.05 - 0.25 * k);
    }
  } else {
    const time = performance.now() / 1000;
    for (let i = 0; i < COLS; i++) {
      const x = i / COLS;
      out[i] = 0.12 + 0.5 * Math.pow(Math.sin(Math.PI * x), 2) *
        (0.55 + 0.25 * Math.sin(x * 19 - time * 2.1) + 0.2 * Math.sin(x * 47 + time * 3.3));
    }
  }
  return out;
}
function draw() {
  const w = canvas.clientWidth, h = canvas.clientHeight;
  const scale = Math.min(devicePixelRatio, 2);
  if (canvas.width !== Math.round(w * scale)) { canvas.width = w * scale; canvas.height = h * scale; }
  c2d.setTransform(scale, 0, 0, scale, 0, 0);
  c2d.clearRect(0, 0, w, h);
  const target = bands();
  for (let i = 0; i < COLS; i++) level[i] += (target[i] - level[i]) * (target[i] > level[i] ? 0.5 : 0.12);
  const step = Math.min(w / (COLS + 2), h / (ROWS + 1));
  const ox = (w - step * (COLS - 1)) / 2, oy = h / 2;
  const light = root.classList.contains("light");
  const r = step * 0.3;
  for (const lit of [false, true]) {
    c2d.beginPath();
    for (let i = 0; i < COLS; i++) {
      const half = level[i] * (ROWS / 2);
      for (let j = -(ROWS >> 1); j <= ROWS >> 1; j++) {
        if ((Math.abs(j) <= half) !== lit) continue;
        const x = ox + i * step, y = oy + j * step;
        c2d.moveTo(x + r, y);
        c2d.arc(x, y, lit ? r * (1.15 - Math.abs(j) / ROWS) : r * 0.55, 0, Math.PI * 2);
      }
    }
    if (lit) {
      const g = c2d.createLinearGradient(0, oy - h / 2, 0, oy + h / 2);
      g.addColorStop(0, "#b1a1ff"); g.addColorStop(0.5, light ? "#2549cd" : "#90a5ff"); g.addColorStop(1, "#315aff");
      c2d.fillStyle = g;
    } else c2d.fillStyle = light ? "#d9dbe8" : "#1b1b29";
    c2d.fill();
  }
  if (!reduced || !audio.paused) requestAnimationFrame(draw);
}
requestAnimationFrame(draw);
audio.addEventListener("play", () => reduced && requestAnimationFrame(draw));

// ------------------------------------------------------------------ margin sprites
const SPRITES = {
  note: ["....##", "....###", "....#.#", "....#..", "....#..", ".###...", "####...", ".##...."],
  wave: ["...#....", "...#..#.", "#..#..#.", "#.###.##", "##.#.#.#", "#..#..#.", "...#....", "........"],
  speaker: ["...#..", "..##.#", "####..", "####.#", "####..", "..##.#", "...#..", "......"],
};
for (const cv of $$(".margins canvas")) {
  const g = cv.getContext("2d");
  const rows = SPRITES[cv.dataset.sprite];
  const cell = 120 / 9;
  rows.forEach((row, y) => [...row].forEach((ch, x) => {
    if (ch !== "#") return;
    g.fillStyle = ["#315aff", "#ff95bf", "#52defb", "#ffda56"][(x + y) % 4];
    g.fillRect(8 + x * cell, 8 + y * cell, cell - 2, cell - 2);
  }));
}

// ------------------------------------------------------------------ boot
fetch("samples.json").then((r) => r.json()).then((data) => {
  samples = data;
  applyLang();
});
applyLang();
