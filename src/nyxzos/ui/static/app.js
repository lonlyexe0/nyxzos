/* NYXZOS v1.0 Retro Terminal ASCII Ön Yüzü (vanilla JS, derleme adımı yok).
 * API sözleşmesi: src/nyxzos/ui/__init__.py
 * Geliştirme sahte veri modu: ?mock=1
 */
(function () {
  "use strict";

  const ROLE_LABELS = {
    brain: "ana beyin",
    dil: "dil",
    mat: "matematik",
    bellek: "bellek",
    merak: "merak",
    fizik: "fizik",
    kod: "kod",
    dunya: "dunya",
  };

  const SPEAKER_TO_KEY = {
    nyx: "brain",
    kalliope: "dil",
    urania: "mat",
    mnemosyne: "bellek",
    pandora: "merak",
    atlas: "fizik",
    hephaistos: "kod",
    gaia: "dunya",
  };

  const STATUS_BADGES = {
    dogrulandi: { text: "dogrulandi", cls: "ok" },
    aracla_hesaplandi: { text: "aracla hesaplandi", cls: "tool" },
    dogrulanamadi: { text: "dogrulanamadi", cls: "warn" },
    henuz_egitilmedi: { text: "henuz egitilmedi", cls: "m" },
    celiskili: { text: "celiskili", cls: "err" },
    yanlis: { text: "yanlis", cls: "err" },
  };

  const DEFAULT_EXPERTS = [
    { key: "brain", name: "Nyx", status: "hazir" },
    { key: "dil", name: "Kalliope", status: "hazir" },
    { key: "mat", name: "Urania", status: "hazir" },
    { key: "bellek", name: "Mnemosyne", status: "hazir" },
    { key: "merak", name: "Pandora", status: "hazir" },
    { key: "fizik", name: "Atlas", status: "henuz_egitilmedi" },
    { key: "kod", name: "Hephaistos", status: "henuz_egitilmedi" },
    { key: "dunya", name: "Gaia", status: "henuz_egitilmedi" },
  ];

  const LOGO_LINES = [
    " _  _ __  __ __  __ ____  ___  ____",
    "| \\| |\\ \\/ / \\ \\/ /|_  / / _ \\/ ___|",
    "| .` | \\  /   >  <  / / | (_) \\___ \\",
    "|_|\\_| /_/   /_/\\_\\/___| \\___/|____/",
  ];

  const IS_MOCK = new URLSearchParams(window.location.search).get("mock") === "1";

  // ------------------------------------------------------------------ yardımcı metin/hizalama
  function esc(s) {
    return String(s == null ? "" : s)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  // Uygulamanın kendi dar HTML alt kümesini DOM düğümlerine çevirir.
  // Metinler HTML olarak yorumlanmaz; her metin düğümüne textContent atanır.
  function appendSafeMarkup(container, markup) {
    const stack = [container];
    const allowedTags = new Set(["span", "button", "input", "label", "div", "details", "summary", "pre"]);
    const allowedAttrs = new Set([
      "type", "class", "data-action", "data-id", "title", "aria-label", "aria-expanded",
      "aria-pressed", "placeholder", "value", "id", "for", "disabled",
      "data-rating", "data-feedback-note", "data-code", "data-width-ch", "maxlength",
    ]);
    const decode = (value) => String(value)
      .replace(/&amp;/g, "&")
      .replace(/&lt;/g, "<")
      .replace(/&gt;/g, ">")
      .replace(/&quot;/g, "\"")
      .replace(/&#39;|&#x27;/gi, "'");
    const voidTags = new Set(["input"]);
    const parts = /<\/?([a-zA-Z][a-zA-Z0-9-]*)\b([^>]*)>|([^<]+)/g;
    let match;
    while ((match = parts.exec(String(markup)))) {
      if (match[3] !== undefined) {
        const node = document.createTextNode("");
        node.textContent = decode(match[3]);
        stack[stack.length - 1].appendChild(node);
        continue;
      }
      const tag = match[1].toLowerCase();
      if (!allowedTags.has(tag)) continue;
      if (match[0].startsWith("</")) {
        if (stack.length > 1 && stack[stack.length - 1].tagName.toLowerCase() === tag) stack.pop();
        continue;
      }
      const node = document.createElement(tag);
      const attrs = /([a-zA-Z-]+(?:-[a-zA-Z]+)*)(?:\s*=\s*(?:"([^"]*)"|'([^']*)'))?/g;
      let attr;
      while ((attr = attrs.exec(match[2]))) {
        const name = attr[1].toLowerCase();
        if (!allowedAttrs.has(name)) continue;
        const value = decode(attr[2] !== undefined ? attr[2] : (attr[3] || ""));
        if (name === "data-width-ch") {
          const ch = parseInt(value, 10);
          if (Number.isFinite(ch) && ch > 0 && ch <= 200) node.style.width = ch + "ch";
          continue;
        }
        node.setAttribute(name, value);
      }
      stack[stack.length - 1].appendChild(node);
      if (!voidTags.has(tag) && !/\/\s*>$/.test(match[0])) stack.push(node);
    }
  }

  function visLen(s) {
    return Array.from(String(s == null ? "" : s)).length;
  }

  function sliceVis(s, n) {
    const arr = Array.from(String(s == null ? "" : s));
    if (arr.length <= n) return arr.join("");
    if (n <= 1) return arr.slice(0, Math.max(0, n)).join("");
    return arr.slice(0, n).join("");
  }

  function truncVis(s, n) {
    const arr = Array.from(String(s == null ? "" : s));
    if (arr.length <= n) return arr.join("");
    if (n <= 3) return arr.slice(0, Math.max(0, n)).join("");
    return arr.slice(0, n - 1).join("") + "~";
  }

  function padRight(s, n) {
    const t = sliceVis(s, n);
    const gap = Math.max(0, n - visLen(t));
    return t + " ".repeat(gap);
  }

  function formatParams(raw) {
    if (raw == null || raw === "") return "";
    if (typeof raw === "string") {
      const trimmed = raw.trim();
      if (!trimmed) return "";
      if (!/^-?\d+(?:\.\d+)?$/.test(trimmed)) return trimmed;
      raw = Number(trimmed);
    }
    const n = Number(raw);
    if (!Number.isFinite(n) || n < 0) return "";
    if (n >= 1e9) return (n / 1e9).toFixed(1).replace(".", ",") + "B";
    if (n >= 1e6) return (n / 1e6).toFixed(1).replace(".", ",") + "M";
    if (n >= 1e3) return (n / 1e3).toFixed(1).replace(".", ",") + "K";
    return String(Math.round(n));
  }

  function shortenRunPath(rawPath, maxWidth) {
    const s = String(rawPath == null ? "" : rawPath)
      .trim()
      .replace(/\\/g, "/")
      .replace(/\/+$/, "");
    if (!s) return "";
    const w = Math.max(6, Number(maxWidth) || 24);
    if (visLen(s) <= w) return s;
    const parts = s.split("/").filter(Boolean);
    const tail = parts.length ? parts[parts.length - 1] : s;
    if (parts.length >= 2) {
      const two = "…/" + parts[parts.length - 2] + "/" + tail;
      if (visLen(two) <= w) return two;
    }
    const one = "…/" + tail;
    if (visLen(one) <= w) return one;
    return "…/" + sliceVis(tail, Math.max(1, w - 2));
  }

  function wrapText(text, width) {
    const w = Math.max(8, width);
    const raw = String(text == null ? "" : text).replace(/\r\n/g, "\n");
    const paragraphs = raw.split("\n");
    const out = [];

    for (const para of paragraphs) {
      if (!para) {
        out.push("");
        continue;
      }
      const words = para.split(" ");
      let line = "";
      for (const word of words) {
        if (visLen(word) > w) {
          if (line) {
            out.push(line);
            line = "";
          }
          const chars = Array.from(word);
          for (let i = 0; i < chars.length; i += w) {
            const chunk = chars.slice(i, i + w).join("");
            if (i + w < chars.length) {
              out.push(chunk);
            } else {
              line = chunk;
            }
          }
          continue;
        }
        const cand = line ? line + " " + word : word;
        if (visLen(cand) <= w) {
          line = cand;
        } else {
          if (line) out.push(line);
          line = word;
        }
      }
      out.push(line);
    }
    return out.length ? out : [""];
  }

  function asciiBar(pct, slots) {
    const n = slots || 10;
    const clamped = Math.max(0, Math.min(100, Number(pct) || 0));
    const filled = Math.round((clamped / 100) * n);
    return "[" + "#".repeat(filled) + "-".repeat(n - filled) + "]";
  }

  function currentExperts() {
    return Array.isArray(appState.stats.experts) && appState.stats.experts.length
      ? appState.stats.experts
      : DEFAULT_EXPERTS;
  }

  function readyExpertNames() {
    return currentExperts().filter((expert) => expert.status === "hazir").map((expert) => expert.name || expert.key);
  }

  function expertStatusSummary() {
    return currentExperts().map((expert) =>
      String(expert.name || expert.key) + (expert.status === "hazir" ? "[+]" : "[-]")
    ).join(" ");
  }

  function fmtTime(isoOrSec) {
    if (!isoOrSec) return "";
    let d;
    if (typeof isoOrSec === "number") {
      d = new Date(isoOrSec > 1e12 ? isoOrSec : isoOrSec * 1000);
    } else {
      d = new Date(isoOrSec);
    }
    if (Number.isNaN(d.getTime())) return "";
    const hh = String(d.getHours()).padStart(2, "0");
    const mm = String(d.getMinutes()).padStart(2, "0");
    return hh + ":" + mm;
  }

  function F(s) {
    return '<span class="f">' + esc(s) + "</span>";
  }

  function B(label, action, extra) {
    const attrs = extra || "";
    return (
      '<button type="button" class="b" data-action="' +
      esc(action) +
      '"' +
      attrs +
      ">" +
      esc(label) +
      "</button>"
    );
  }

  function roleForSpeaker(speakerKey, speakerName) {
    if (speakerKey && ROLE_LABELS[speakerKey]) return ROLE_LABELS[speakerKey];
    const k = SPEAKER_TO_KEY[String(speakerName || "").toLowerCase()];
    return (k && ROLE_LABELS[k]) || "uzman";
  }

  // ------------------------------------------------------------------ sahte geliştirme sunucusu (?mock=1)
  function createMockApi() {
    let seq = 10;
    let msgSeq = 100;
    const nowIso = () => new Date().toISOString();

    const state = {
      settings: {
        tool_mode: "arac",
        temperature: 0.7,
        max_new: 128,
        memory: true,
        curiosity: true,
        repetition_penalty: 1.15,
        no_repeat_ngram_size: 4,
        top_p: 0.9,
        min_new_tokens: 0,
      },
      mnemosyne: [],
      curiosity: [
        { id: "NYX-000001", topic: "Urania doğrulanamayan çarpma sorusu", score: 0.78, status: "planned" },
        { id: "NYX-000002", topic: "Park edilmiş konu örneği", score: 0.32, status: "parked_unlearnable" },
      ],
      tok_s_last: 48.2,
      chats: [
        { id: "mock-1", title: "Matematik", created_at: nowIso(), updated_at: nowIso(), n_messages: 2 },
        { id: "mock-2", title: "Defter denemesi", created_at: nowIso(), updated_at: nowIso(), n_messages: 4 },
        { id: "mock-3", title: "Selam", created_at: nowIso(), updated_at: nowIso(), n_messages: 0 },
      ],
      messages: {
        "mock-1": [
          { id: "m-1", role: "user", content: "Urania, 12x7 kac?", created_at: nowIso() },
          {
            id: "m-2",
            role: "assistant",
            content: "Cevap: 84",
            speaker: "Urania",
            speaker_key: "mat",
            verified: true,
            status: "dogrulandi",
            route: ["mat"],
            tools: ["arith"],
            created_at: nowIso(),
          },
        ],
        "mock-2": [
          { id: "m-3", role: "user", content: "Defterim mavi.", created_at: nowIso() },
          {
            id: "m-4",
            role: "assistant",
            content: "Not ettim: defterin mavi.",
            speaker: "Kalliope",
            speaker_key: "dil",
            verified: null,
            status: null,
            route: ["dil"],
            created_at: nowIso(),
          },
          { id: "m-5", role: "user", content: "Pardon, yesildi.", created_at: nowIso() },
          {
            id: "m-6",
            role: "assistant",
            content: "Guncelledim: defter yesil (eski kayit: mavi).",
            speaker: "Mnemosyne",
            speaker_key: "bellek",
            verified: null,
            status: null,
            route: ["bellek"],
            created_at: nowIso(),
          },
        ],
        "mock-3": [],
      },
    };

    function pickReply(content) {
      const trimmed = content.trim();
      const low = trimmed.toLowerCase();
      if (trimmed.startsWith("/")) {
        if (/^\/hatirla(?:\s+|$)/i.test(trimmed)) {
          const note = trimmed.replace(/^\/hatirla\s*/i, "").trim();
          if (!note) {
            return { speaker: "Mnemosyne", speaker_key: "bellek", route: ["bellek"], verified: null, status: null, text: "Kullanim: /hatirla <metin>" };
          }
          const rid = "0199-mock-" + ++seq;
          state.mnemosyne.push({ id: rid, text: note, kind: "note", namespace: "user", confidence: 0.25,
            verification_status: "dogrulanmadi" });
          return { speaker: "Mnemosyne", speaker_key: "bellek", route: ["bellek"], verified: null, status: null, text: "Kaydedildi: " + rid };
        }
        if (/^\/unut(?:\s+|$)/i.test(trimmed)) {
          const rid = trimmed.replace(/^\/unut\s*/i, "").trim();
          const idx = state.mnemosyne.findIndex((r) => r.id === rid);
          if (idx !== -1) {
            state.mnemosyne.splice(idx, 1);
            return { speaker: "Mnemosyne", speaker_key: "bellek", route: ["bellek"], verified: null, status: null, text: "Silindi: " + rid };
          }
          return { speaker: "Mnemosyne", speaker_key: "bellek", route: ["bellek"], verified: null, status: null, text: "Kayit bulunamadi: " + (rid || "(bos)") };
        }
        if (/^\/bellek(?:\s+|$)/i.test(trimmed)) {
          const q = trimmed.replace(/^\/bellek\s*/i, "").trim().toLowerCase();
          const hits = q ? state.mnemosyne.filter((r) => r.text.toLowerCase().includes(q)) : state.mnemosyne;
          const body = hits.length
            ? hits.map((r) => "[" + r.id + "] " + r.text).join("\n")
            : "Eslesen kayit yok.";
          return { speaker: "Mnemosyne", speaker_key: "bellek", route: ["bellek"], verified: null, status: null, text: body };
        }
        return {
          speaker: "Mnemosyne",
          speaker_key: "bellek",
          route: ["bellek"],
          verified: null,
          status: null,
          text: "Komutlar: /hatirla <metin> · /unut <id> · /bellek <sorgu>",
        };
      }
      if (/^(atlas|hephaistos|gaia)\b/i.test(low)) {
        const key = low.startsWith("atlas") ? "fizik" : low.startsWith("hephaistos") ? "kod" : "dunya";
        const name = DEFAULT_EXPERTS.find((e) => e.key === key).name;
        return {
          speaker: "Nyx",
          speaker_key: "brain",
          route: ["brain"],
          verified: null,
          status: "henuz_egitilmedi",
          text: name + " henüz eğitilmedi; şimdilik bu konuda yardımcı olamıyor.",
        };
      }
      if (/^mnemosyne\b/i.test(low)) {
        const summary = state.mnemosyne.map((r) => "- " + r.text).join("\n");
        return {
          speaker: "Mnemosyne",
          speaker_key: "bellek",
          route: ["bellek"],
          verified: null,
          status: null,
          text: "Bellek kayitlari (" + state.mnemosyne.length + "):\n" + summary,
        };
      }
      if (/^pandora\b/i.test(low)) {
        return {
          speaker: "Pandora",
          speaker_key: "merak",
          route: ["merak"],
          verified: null,
          status: null,
          text: "Merak kuyrugu aktif (0 GPU). Onerilen yeni konu bekleniyor.",
        };
      }
      const mathMatch = content.match(/(-?\d+)\s*([+\-*xX\/])\s*(-?\d+)/);
      if (mathMatch || /^urania\b/i.test(low)) {
        let ans = "42";
        if (mathMatch) {
          const a = Number(mathMatch[1]);
          const op = mathMatch[2].toLowerCase();
          const b = Number(mathMatch[3]);
          if (op === "+") ans = String(a + b);
          else if (op === "-") ans = String(a - b);
          else if (op === "*" || op === "x") ans = String(a * b);
          else if (op === "/" && b !== 0) ans = String(a / b);
        }
        const isTool = state.settings.tool_mode === "arac";
        return {
          speaker: "Urania",
          speaker_key: "mat",
          route: ["mat"],
          verified: isTool ? true : null,
          status: isTool ? "aracla_hesaplandi" : "dogrulanamadi",
          text: "Cevap: " + ans + (isTool ? " (mock: aracla hesaplandi)" : " (mock: aracsiz)"),
        };
      }
      return {
        speaker: "Kalliope",
        speaker_key: "dil",
        route: ["dil"],
        verified: null,
        status: null,
        text: "(mock=1) Mesajini aldim: " + content + ". Gercek model icin sunucuyu baslatip ?mock=1 olmadan acin.",
      };
    }

    return {
      async listChats() {
        return state.chats.slice().sort((a, b) => (b.updated_at || "").localeCompare(a.updated_at || ""));
      },
      async createChat(title) {
        const id = "mock-" + ++seq;
        const c = {
          id: id,
          title: (title || "Yeni sohbet").trim() || "Yeni sohbet",
          created_at: nowIso(),
          updated_at: nowIso(),
          n_messages: 0,
        };
        state.chats.unshift(c);
        state.messages[id] = [];
        return Object.assign({}, c);
      },
      async renameChat(id, title) {
        const c = state.chats.find((x) => x.id === id);
        if (!c) throw new Error("Sohbet bulunamadi");
        c.title = title.trim() || c.title;
        c.updated_at = nowIso();
        return Object.assign({}, c);
      },
      async deleteChat(id) {
        const idx = state.chats.findIndex((x) => x.id === id);
        if (idx !== -1) state.chats.splice(idx, 1);
        delete state.messages[id];
        return { ok: true };
      },
      async getMessages(id) {
        return (state.messages[id] || []).map((m) => Object.assign({}, m));
      },
      async enqueueResearch(question) {
        return { id: "NYX-000000", status: "planned", new: true, mock: true, question: question };
      },
      async researchNotifications(since) {
        return { events: [], now: Date.now() / 1000, pending: 0, enabled: false, since: since };
      },
      async submitFeedback(chatId, messageId, rating, note) {
        const message = (state.messages[chatId] || []).find((item) => item.id === messageId && item.role === "assistant");
        if (!message) throw new Error("Asistan mesajı bulunamadı");
        message.feedback = { rating, note: note || "", approved_for_training: false };
        return Object.assign({ ok: true }, message.feedback);
      },
      async streamMessage(id, content, handlers, signal) {
        const list = state.messages[id] || (state.messages[id] = []);
        const chat = state.chats.find((c) => c.id === id);
        list.push({ id: "m-" + ++msgSeq, role: "user", content: content, created_at: nowIso() });
        if (chat) {
          if (list.length === 1 && chat.title === "Yeni sohbet") {
            chat.title = sliceVis(content.trim(), 40);
          }
          chat.n_messages = list.length;
          chat.updated_at = nowIso();
        }
        const rep = pickReply(content);
        handlers.onMeta({
          speaker: rep.speaker,
          speaker_key: rep.speaker_key,
          route: rep.route,
          verified: null,
          status: null,
          tool_mode: state.settings.tool_mode,
        });
        const chunks = rep.text.split(/(\s+)/);
        const t0 = performance.now();
        for (const piece of chunks) {
          if (signal && signal.aborted) return;
          await new Promise((r) => setTimeout(r, 25));
          if (signal && signal.aborted) return;
          handlers.onToken({ text: piece });
        }
        if (rep.status === "aracla_hesaplandi" && handlers.onReplace) {
          handlers.onReplace({ text: rep.text });
        }
        if (handlers.onFinal) {
          handlers.onFinal({
            speaker: rep.speaker,
            speaker_key: rep.speaker_key,
            route: rep.route,
            verified: rep.verified,
            status: rep.status,
            tool_mode: state.settings.tool_mode,
          });
        }
        const elapsed = Math.max(0.05, (performance.now() - t0) / 1000);
        const tokS = Number((Math.max(4, chunks.length) / elapsed).toFixed(1));
        state.tok_s_last = tokS;
        const mid = "m-" + ++msgSeq;
        list.push({
          id: mid,
          role: "assistant",
          content: rep.text,
          speaker: rep.speaker,
          speaker_key: rep.speaker_key,
          verified: rep.verified,
          status: rep.status,
          route: rep.route,
          created_at: nowIso(),
        });
        if (chat) {
          chat.n_messages = list.length;
          chat.updated_at = nowIso();
        }
        handlers.onDone({ message_id: mid, tok_s: tokS, elapsed_s: Number(elapsed.toFixed(2)) });
      },
      async getStats() {
        const allMsgs = Object.values(state.messages).flat();
        const byExpert = {};
        const todayStr = new Date().toISOString().slice(0, 10);
        let todayCount = 0;
        for (const m of allMsgs) {
          if (String(m.created_at || "").slice(0, 10) === todayStr) todayCount += 1;
          if (m.role !== "assistant") continue;
          const spk = m.speaker || "Nyx";
          if (!byExpert[spk]) {
            byExpert[spk] = {
              answers: 0,
              status: { dogrulandi: 0, aracla_hesaplandi: 0, dogrulanamadi: 0 },
            };
          }
          byExpert[spk].answers += 1;
          if (m.status && m.status in byExpert[spk].status) {
            byExpert[spk].status[m.status] += 1;
          }
        }
        return {
          chats: state.chats.length,
          messages: allMsgs.length,
          today: todayCount,
          avg_tok_s: state.tok_s_last,
          mnemosyne_records: state.mnemosyne.length,
          model: "Kalliope 2,7M · Urania 2,7M",
          tok_s_last: state.tok_s_last,
          by_expert: byExpert,
          experts: DEFAULT_EXPERTS.map((e) => {
            if (e.key === "dil") {
              return Object.assign({}, e, {
                params: 2707500,
                run_dir: "/Users/lonly/Developer/nyxzos/runs/kalliope_v0",
              });
            }
            if (e.key === "mat") {
              return Object.assign({}, e, {
                params: 2707500,
                run_dir: "/Users/lonly/Developer/nyxzos/runs/urania_v0",
              });
            }
            return Object.assign({}, e);
          }),
        };
      },
      async getSettings() {
        return Object.assign({}, state.settings);
      },
      async getMemory(q, limit, kind, namespace) {
        const query = String(q || "").trim().toLocaleLowerCase("tr");
        const records = state.mnemosyne.filter((row) => !query || row.text.toLocaleLowerCase("tr").includes(query))
          .filter((row) => !kind || row.kind === kind).filter((row) => !namespace || row.namespace === namespace)
          .slice(0, limit).map((row) => Object.assign({ kind: "note", namespace: "user", source: "mock",
            confidence: 0.25, verification_status: "dogrulanmadi" }, row));
        return { query: q || "", limit: limit, records: records };
      },
      async patchMemory(id, changes) {
        const record = state.mnemosyne.find((row) => row.id === id);
        if (!record) throw new Error("Bellek kaydı bulunamadı");
        Object.assign(record, changes);
        return record;
      },
      async deleteMemory(id) {
        const index = state.mnemosyne.findIndex((row) => row.id === id);
        if (index < 0) throw new Error("Bellek kaydı bulunamadı");
        state.mnemosyne.splice(index, 1);
        return { ok: true };
      },
      async getCuriosity() {
        return { enabled: true, stats: { total_items: state.curiosity.length }, items: state.curiosity.slice(),
          parked: state.curiosity.filter((item) => item.status === "parked_unlearnable"), logs: [] };
      },
      async getResearch() { return { entries: [] }; },
      async getResearchEntry(_id) { return { entry: null }; },
      async getRuns() { return { runs: [] }; },
      async getRunSeries(_name) { return { series: {}, eta: "bilinmiyor", cost_estimate: "bilinmiyor" }; },
      async getExperts() { return { experts: [] }; },
      async getHumanEval() { return { sessions: [], session: null, next: null, summary: { status: "değerlendirme yok" } }; },
      async getSftPilot() { return { records: [], summary: { onayli: 0, reddedildi: 0, beklemede: 0, total: 0 }, category_quota: {} }; },
      async updateSftPilot() { throw new Error("Mock kipinde SFT kaydı kapalı."); },
      async getReviewPool() { return []; },
      async updateReviewPool() { throw new Error("Mock kipinde inceleme havuzu yazımı kapalı."); },
      async importHumanEval() { throw new Error("Mock kipinde değerlendirme içe aktarma kapalı."); },
      async saveHumanEvalReview() { throw new Error("Mock kipinde değerlendirme kaydı kapalı."); },
      async donateChat(id, payload) {
        const messages = state.messages[id] || [];
        return { status: "ok", human_turns: messages.filter((item) => item.role === "user").length,
          model_turns: messages.filter((item) => item.role === "assistant").length, pii_masked: 0 };
      },
      async putSettings(next) {
        state.settings = Object.assign({}, state.settings, next);
        return Object.assign({}, state.settings);
      },
    };
  }

  // ------------------------------------------------------------------ gerçek HTTP + POST SSE istemcisi
  async function parseSseStream(response, handlers) {
    if (!response.body) {
      throw new Error("Sunucu akış gövdesi döndürmedi");
    }
    const reader = response.body.getReader();
    const decoder = new TextDecoder("utf-8");
    let buf = "";

    function dispatchBlock(block) {
      const lines = block.split("\n");
      let evName = "message";
      const dataLines = [];
      for (const rawLine of lines) {
        const line = rawLine.replace(/\r$/, "");
        if (!line || line.startsWith(":")) continue;
        const colon = line.indexOf(":");
        const field = colon === -1 ? line : line.slice(0, colon);
        let value = colon === -1 ? "" : line.slice(colon + 1);
        if (value.startsWith(" ")) value = value.slice(1);
        if (field === "event") evName = value;
        else if (field === "data") dataLines.push(value);
      }
      if (!dataLines.length) return;
      const joined = dataLines.join("\n");
      let payload = joined;
      try {
        payload = JSON.parse(joined);
      } catch (_err) {
        payload = { text: joined };
      }
      if (evName === "meta" && handlers.onMeta) handlers.onMeta(payload);
      else if (evName === "token" && handlers.onToken) handlers.onToken(payload);
      else if (evName === "replace" && handlers.onReplace) handlers.onReplace(payload);
      else if (evName === "final" && handlers.onFinal) handlers.onFinal(payload);
      else if (evName === "done" && handlers.onDone) handlers.onDone(payload);
      else if (evName === "error" && handlers.onError) handlers.onError(payload);
    }

    while (true) {
      const step = await reader.read();
      if (step.done) break;
      buf += decoder.decode(step.value, { stream: true }).replace(/\r\n/g, "\n");
      let sep;
      while ((sep = buf.indexOf("\n\n")) !== -1) {
        const block = buf.slice(0, sep);
        buf = buf.slice(sep + 2);
        if (block.trim()) dispatchBlock(block);
      }
    }
    buf += decoder.decode().replace(/\r\n/g, "\n");
    if (buf.trim()) dispatchBlock(buf);
  }

  function createHttpApi() {
    async function jsonFetch(url, opts) {
      const reqOpts = opts ? Object.assign({}, opts) : {};
      const method = String(reqOpts.method || "GET").toUpperCase();
      if (method !== "GET" && method !== "HEAD") {
        reqOpts.headers = Object.assign({ "X-Nyxzos-Requested-With": "1" }, reqOpts.headers || {});
      }
      const res = await fetch(url, reqOpts);
      if (!res.ok) {
        const body = await res.text().catch(() => "");
        let detail = "";
        if (body) {
          try {
            const parsed = JSON.parse(body);
            detail = (parsed && (parsed.error || parsed.message)) || body.slice(0, 140);
          } catch (_e) {
            detail = body.slice(0, 140);
          }
        }
        throw new Error(detail ? detail : "HTTP " + res.status);
      }
      return res.json();
    }

    return {
      listChats() {
        return jsonFetch("/api/chats");
      },
      createChat(title) {
        return jsonFetch("/api/chats", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(title ? { title: title } : {}),
        });
      },
      renameChat(id, title) {
        return jsonFetch("/api/chats/" + encodeURIComponent(id), {
          method: "PATCH",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ title: title }),
        });
      },
      deleteChat(id) {
        return jsonFetch("/api/chats/" + encodeURIComponent(id), { method: "DELETE" });
      },
      getMessages(id) {
        return jsonFetch("/api/chats/" + encodeURIComponent(id) + "/messages");
      },
      enqueueResearch(question) {
        return jsonFetch("/api/research/enqueue", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ question: question }),
        });
      },
      researchNotifications(since) {
        return jsonFetch("/api/research/notifications?since=" + encodeURIComponent(String(since || 0)));
      },
      submitFeedback(chatId, messageId, rating, note) {
        return jsonFetch("/api/chats/" + encodeURIComponent(chatId) + "/messages/" +
          encodeURIComponent(messageId) + "/feedback", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ rating: rating, note: note || "" }),
        });
      },
      async streamMessage(id, content, handlers, signal) {
        const res = await fetch("/api/chats/" + encodeURIComponent(id) + "/messages", {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
            "X-Nyxzos-Requested-With": "1",
            Accept: "text/event-stream",
          },
          body: JSON.stringify({ content: content }),
          signal: signal,
        });
        if (!res.ok) {
          const body = await res.text().catch(() => "");
          throw new Error("HTTP " + res.status + (body ? ": " + body.slice(0, 140) : ""));
        }
        await parseSseStream(res, handlers);
      },
      getStats() {
        return jsonFetch("/api/stats");
      },
      getSettings() {
        return jsonFetch("/api/settings");
      },
      putSettings(next) {
        return jsonFetch("/api/settings", {
          method: "PUT",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(next),
        });
      },
      getMemory(q, limit, kind, namespace) {
        const params = new URLSearchParams({ q: q || "", limit: String(limit || 20), tur: kind || "", ns: namespace || "user" });
        return jsonFetch("/api/memory?" + params.toString());
      },
      patchMemory(id, changes) {
        return jsonFetch("/api/memory/" + encodeURIComponent(id), {
          method: "PATCH", headers: { "Content-Type": "application/json" }, body: JSON.stringify(changes),
        });
      },
      deleteMemory(id) {
        return jsonFetch("/api/memory/" + encodeURIComponent(id), { method: "DELETE" });
      },
      prepareMemoryWipe() {
        return jsonFetch("/api/memory/wipe/prepare", {
          method: "POST", headers: { "Content-Type": "application/json" }, body: "{}",
        });
      },
      wipeMemory(confirmationToken, confirmText) {
        return jsonFetch("/api/memory/wipe", {
          method: "POST", headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ confirmation_token: confirmationToken, confirm_text: confirmText }),
        });
      },
      getCuriosity() {
        return jsonFetch("/api/curiosity");
      },
      getResearch() {
        return jsonFetch("/api/research");
      },
      getResearchEntry(id) {
        return jsonFetch("/api/research/" + encodeURIComponent(id));
      },
      getRuns() {
        return jsonFetch("/api/runs");
      },
      getRunSeries(name) {
        const params = new URLSearchParams({ keys: "loss,val_loss,lr,grad_norm,tok_s,peak_mem_mb,data_wait_s,compute_s,optimizer_s,validation_s,checkpoint_prepare_s,checkpoint_write_s,upload_enqueue_s,resume_s,model_load_s,cpu_util_pct,upload_s,profil", limit: "120" });
        return jsonFetch("/api/runs/" + String(name).split("/").map(encodeURIComponent).join("/") + "/series?" + params.toString());
      },
      getExperts() {
        return jsonFetch("/api/experts");
      },
      getHumanEval(sessionId) {
        const query = sessionId ? "?session_id=" + encodeURIComponent(sessionId) : "";
        return jsonFetch("/api/human-eval" + query);
      },
      importHumanEval(sourceName, content, modelA) {
        return jsonFetch("/api/human-eval/import", {
          method: "POST", headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ source_name: sourceName, content: content, model_a: modelA || "" }),
        });
      },
      saveHumanEvalReview(sessionId, itemId, review) {
        return jsonFetch("/api/human-eval/" + encodeURIComponent(sessionId) + "/items/" + encodeURIComponent(itemId), {
          method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(review),
        });
      },
      getSftPilot() { return jsonFetch("/api/sft-pilot"); },
      getSftBatches() { return jsonFetch("/api/sft-batches"); },
      updateSftBatch(id, changes) {
        return jsonFetch("/api/sft-batches/" + encodeURIComponent(id), {
          method: "PATCH", headers: { "Content-Type": "application/json" }, body: JSON.stringify(changes),
        });
      },
      updateSftPilot(id, changes) {
        return jsonFetch("/api/sft-pilot/" + encodeURIComponent(id), {
          method: "PATCH", headers: { "Content-Type": "application/json" }, body: JSON.stringify(changes),
        });
      },
      getReviewPool() { return jsonFetch("/api/review-pool"); },
      updateReviewPool(id, changes) {
        return jsonFetch("/api/review-pool/" + encodeURIComponent(id), {
          method: "PATCH", headers: { "Content-Type": "application/json" }, body: JSON.stringify(changes),
        });
      },
      donateChat(id, payload) {
        return jsonFetch("/api/chats/" + encodeURIComponent(id) + "/donate", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        });
      },
    };
  }

  const api = IS_MOCK ? createMockApi() : createHttpApi();

  // ------------------------------------------------------------------ uygulama durumu
  const appState = {
    W: 84,
    L: 22,
    R: 59,
    chats: [],
    chatFilter: "",
    currentChatId: null,
    messages: [],
    feedbackDrafts: {},
    research: { since: 0, unseen: 0, last: null, queued: {}, enabled: true },
    stats: {
      chats: 0,
      messages: 0,
      today: 0,
      avg_tok_s: 0,
      mnemosyne_records: 0,
      model: "demo",
      tok_s_last: 0,
      by_expert: {},
      experts: DEFAULT_EXPERTS.slice(),
    },
    settings: {
      tool_mode: "arac",
      temperature: 0.7,
      max_new: 128,
      memory: true,
      curiosity: true,
      repetition_penalty: 1.15,
      no_repeat_ngram_size: 4,
      top_p: 0.9,
      min_new_tokens: 0,
    },
    memoryRecords: [],
    memoryQuery: "",
    memoryKind: "",
    memoryNamespace: "user",
    memoryEditId: null,
    memoryEditText: "",
    memoryEditConfidence: "0.25",
    memoryEditStatus: "dogrulanmadi",
    memoryWipeStep: 0,
    memoryWipeToken: null,
    memoryWipeText: "",
    donationAlias: "",
    donationTopic: "",
    donationConsent: false,
    donationResult: null,
    curiosity: { enabled: false, stats: null, items: [], parked: [], logs: [] },
    researchEntries: [],
    researchSelectedId: null,
    researchDetail: null,
    runs: [], experts: [], runSeries: null, selectedRun: null,
    humanEval: { sessions: [], session: null, next: null, summary: { status: "değerlendirme yok" } },
    humanEvalSessionId: null,
    humanEvalDraft: { fluency_a: "", accuracy_a: "", fluency_b: "", accuracy_b: "", preference: "", note: "" },
    humanEvalModelName: "",
    sftPilot: { records: [], summary: { onayli: 0, reddedildi: 0, beklemede: 0, total: 0 }, category_quota: {} },
    sftPilotIndex: 0,
    sftPilotDraft: { onaylayan: "", note: "", messages: {} },
    sftPilotView: "records",
    sftBatches: [],
    sftBatchIndex: 0,
    sftBatchSampleIndex: 0,
    sftBatchDraft: { reviewer: "", note: "" },
    reviewPool: [],
    reviewPoolIndex: 0,
    reviewPoolDraft: { note: "", messages: {} },
    activePanel: null, // null | 'stats' | 'settings' | 'memory' | 'curiosity' | 'research' | 'education' | 'human-eval' | 'sft-pilot' | 'review-pool' | 'help'
    renamingChatId: null,
    renameDraft: "",
    activeSpeaker: "Nyx",
    streaming: false,
    abortCtrl: null,
    bannerNote: IS_MOCK ? "mock=1 (sahte veri)" : "ana beyin hazir",
    bannerErr: null,
    panelNotice: null,
    panelError: null,
  };

  // DOM referansları
  const nxEl = document.getElementById("nx");
  const probeEl = document.getElementById("char-probe");
  const headEl = document.getElementById("head-frame");
  const panelEl = document.getElementById("panel-slot");
  const bodyEl = document.getElementById("body-frame");
  const midSepEl = document.getElementById("mid-sep");
  const inputForm = document.getElementById("input-form");
  const inpEl = document.getElementById("inp");
  const inpGapEl = document.getElementById("inp-gap");
  const sendBtn = document.getElementById("send");
  const inpTailEl = document.getElementById("inp-tail");
  const footEl = document.getElementById("foot-frame");

  // ------------------------------------------------------------------ pencere genişliği ölçümü
  function measureGeometry() {
    const probeRect = probeEl.getBoundingClientRect();
    const chW = probeRect.width > 0 ? probeRect.width / 40 : 7.8;
    const availPx = Math.max(480, nxEl.clientWidth - 4);
    const W = Math.max(66, Math.floor(availPx / chW));
    const L = Math.max(22, Math.min(30, Math.floor(W * 0.25)));
    const R = Math.max(40, W - L - 3);
    appState.W = L + R + 3;
    appState.L = L;
    appState.R = R;
  }

  // ------------------------------------------------------------------ üst başlık ve panel çizimi
  function renderHeader() {
    const W = appState.W;
    const L = appState.L;
    const R = appState.R;
    const lines = [];

    lines.push(F(LOGO_LINES[0]));
    lines.push(F(LOGO_LINES[1]) + "   " + F("deneme sürümü v1.0"));
    lines.push(F(LOGO_LINES[2]));
    lines.push(F(LOGO_LINES[3]));
    lines.push(F("+" + "=".repeat(W - 2) + "+"));

    const statusText = appState.bannerErr
      ? "  nyx :: " + appState.bannerErr
      : "  nyx :: " + appState.bannerNote;
    const statusCls = appState.bannerErr ? "err" : "m";

    const btnLabels = ["[ İstatistik ]", "[ Ayarlar ]", "[ Mnemosyne ]", "[ Pandora ]", "[ Araştırma ]", "[ Eğitim ]", "[ Değerlendirme ]", "[ SFT Onay ]", "[ İnceleme Havuzu ]", "[ ? ]"];
    const chatActionLabels = appState.currentChatId ? ["[ Bagisla ]", "[ Disa aktar ]"] : [];
    const btnBlockLen = [...btnLabels, ...chatActionLabels].join("  ").length;
    const compactHeader = W < btnBlockLen + 12;
    const maxStatusLen = Math.max(0, W - 2 - btnBlockLen - 4);
    const clippedStatus = truncVis(statusText, maxStatusLen);
    const gap = Math.max(1, W - 2 - visLen(clippedStatus) - btnBlockLen - 2);

    const bSt = B(btnLabels[0], "panel:stats", ' aria-expanded="' + String(appState.activePanel === "stats") + '"');
    const bAy = B(btnLabels[1], "panel:settings", ' aria-expanded="' + String(appState.activePanel === "settings") + '"');
    const bMe = B(btnLabels[2], "panel:memory", ' aria-expanded="' + String(appState.activePanel === "memory") + '"');
    const bPa = B(btnLabels[3], "panel:curiosity", ' aria-expanded="' + String(appState.activePanel === "curiosity") + '"');
    const bRe = B(btnLabels[4], "panel:research", ' aria-expanded="' + String(appState.activePanel === "research") + '"');
    const bEd = B(btnLabels[5], "panel:education", ' aria-expanded="' + String(appState.activePanel === "education") + '"');
    const bHe = B(btnLabels[6], "panel:human-eval", ' aria-expanded="' + String(appState.activePanel === "human-eval") + '"');
    const bSf = B(btnLabels[7], "panel:sft-pilot", ' aria-expanded="' + String(appState.activePanel === "sft-pilot") + '"');
    const bRp = B(btnLabels[8], "panel:review-pool", ' aria-expanded="' + String(appState.activePanel === "review-pool") + '"');
    const bHp = B(btnLabels[9], "panel:help", ' aria-expanded="' + String(appState.activePanel === "help") + '"');
    const bDo = appState.currentChatId ? B("[ Bagisla ]", "panel:donate", ' aria-label="Secili sohbeti bagisla"') : "";
    const bEx = appState.currentChatId ? B("[ Disa aktar ]", "panel:export", ' aria-label="Secili sohbeti disa aktar"') : "";
    const baseMenuHtml = [bSt, bAy, bMe, bPa, bRe, bEd, bHe, bSf, bRp, bHp].join("  ");
    const actionMenuHtml = [bDo, bEx].filter(Boolean).join("  ");
    const menuHtml = [baseMenuHtml, actionMenuHtml].filter(Boolean).join("  ");
    if (compactHeader) {
      lines.push(F("|") + '<span class="' + statusCls + '">' + esc(truncVis(statusText, W - 4)) + "</span>" + F("|"));
      for (const group of [[bSt, bAy, bMe, bPa, bRe], [bEd, bHe, bSf, bRp, bHp]]) {
        const html = group.join("  ");
        const labelText = html.replace(/<[^>]*>/g, "");
        lines.push(F("|") + html + " ".repeat(Math.max(0, W - visLen(labelText) - 2)) + F("|"));
      }
      if (actionMenuHtml) {
        const actionPlain = chatActionLabels.join("  ");
        lines.push(F("|") + actionMenuHtml + " ".repeat(Math.max(0, W - actionPlain.length - 2)) + F("|"));
      }
    } else {
      lines.push(F("|") + '<span class="' + statusCls + '">' + esc(clippedStatus) + "</span>" + " ".repeat(gap) +
        menuHtml + "  " + F("|"));
    }
    lines.push(F("+" + "=".repeat(L) + "+" + "=".repeat(R) + "+"));

    headEl.replaceChildren();
    appendSafeMarkup(headEl, lines.join("\n"));
  }

  function renderPanelRow(contentHtml, plainLen, W) {
    const inner = W - 4;
    const pad = Math.max(0, inner - plainLen);
    return F("| ") + contentHtml + " ".repeat(pad) + F(" |");
  }

  function miniGraph(points, width) {
    const values = (points || []).map((point) => Number(point.value)).filter(Number.isFinite);
    if (!values.length) return "veri yok";
    const chars = " .:-=+*#@";
    const lo = Math.min(...values);
    const hi = Math.max(...values);
    const count = Math.min(width || 40, values.length);
    const sampled = count === values.length ? values : Array.from({ length: count }, (_, i) =>
      values[Math.round(i * (values.length - 1) / Math.max(1, count - 1))]);
    return sampled.map((value) => chars[Math.round((hi === lo ? 0.5 : (value - lo) / (hi - lo)) * (chars.length - 1))]).join("");
  }

  function renderPanel() {
    if (!appState.activePanel) {
      panelEl.hidden = true;
      panelEl.replaceChildren();
      return;
    }
    const W = appState.W;
    const inner = W - 4;
    const rows = [];

    if (appState.activePanel === "stats") {
      const st = appState.stats || {};
      const title = "ISTATISTIK (/api/stats)";
      const headBtns = B("[ Yenile ]", "stats:refresh") + "  " + B("[ Kapat ]", "panel:close");
      const headBtnsLen = "[ Yenile ]  [ Kapat ]".length;
      const headGap = Math.max(1, inner - visLen(title) - headBtnsLen);
      rows.push(
        renderPanelRow(
          '<span class="n">' + esc(title) + "</span>" + " ".repeat(headGap) + headBtns,
          visLen(title) + headGap + headBtnsLen,
          W
        )
      );
      rows.push(F("+" + "-".repeat(W - 2) + "+"));

      const avgTok = Number(st.avg_tok_s || 0);
      const lastTok = Number(st.tok_s_last || 0);
      const effTok = avgTok > 0 ? avgTok : lastTok;
      const tokPct = Math.min(100, Math.round((effTok / 100) * 100));
      const memRec = Number(st.mnemosyne_records || 0);
      const memPct = Math.min(100, Math.round((memRec / 50) * 100));
      const todayVal = Number(st.today || 0);

      const s1 =
        "sohbet: " +
        (st.chats ?? 0) +
        "  |  mesaj: " +
        (st.messages ?? 0) +
        "  |  bugun: " +
        todayVal +
        "  |  model: " +
        (st.model || "—");
      for (const wl of wrapText(s1, inner)) {
        rows.push(renderPanelRow(esc(wl), visLen(wl), W));
      }

      const s2 =
        "Mnemosyne: " +
        memRec +
        " kayit " +
        asciiBar(memPct, 10) +
        "  |  ort: " +
        avgTok.toFixed(1) +
        " tok/s " +
        asciiBar(tokPct, 10) +
        " (son: " +
        lastTok.toFixed(1) +
        ")";
      for (const wl of wrapText(s2, inner)) {
        rows.push(renderPanelRow(esc(wl), visLen(wl), W));
      }

      // Uzman başına cevap sayısı (by_expert) ve ASCII çubuklar
      const byExpert = st.by_expert && typeof st.by_expert === "object" ? st.by_expert : {};
      const expertEntries = Object.entries(byExpert).sort(
        (a, b) => Number((b[1] && b[1].answers) || 0) - Number((a[1] && a[1].answers) || 0)
      );
      const totalAnswers = expertEntries.reduce((acc, [, v]) => acc + Number((v && v.answers) || 0), 0);

      rows.push(renderPanelRow(F("uzman basina cevaplar:"), 22, W));
      if (!expertEntries.length || totalAnswers === 0) {
        const emptyMsg = "  (henuz uzman cevabi yok)";
        rows.push(renderPanelRow('<span class="m">' + esc(emptyMsg) + "</span>", visLen(emptyMsg), W));
      } else {
        for (const [name, info] of expertEntries) {
          const ans = Number((info && info.answers) || 0);
          const pct = Math.round((ans / totalAnswers) * 100);
          const bar = asciiBar(pct, 10);
          const tag = padRight("[" + name + "]", 12);
          const stCounts = (info && info.status) || {};
          const detailParts = [];
          if (stCounts.dogrulandi) detailParts.push("dogr:" + stCounts.dogrulandi);
          if (stCounts.aracla_hesaplandi) detailParts.push("arac:" + stCounts.aracla_hesaplandi);
          if (stCounts.dogrulanamadi) detailParts.push("uyari:" + stCounts.dogrulanamadi);
          const fb = (info && info.feedback) || {};
          if (Number(fb.total || 0) > 0) detailParts.push("👍:" + Math.round(Number(fb.positive_rate || 0) * 100) + "%");
          const detailStr = detailParts.length ? " (" + detailParts.join(" ") + ")" : "";
          const tail = " " + bar + " " + ans + " (" + pct + "%)" + detailStr;
          const plain = "  " + tag + tail;
          if (visLen(plain) <= inner) {
            rows.push(
              renderPanelRow('  <span class="n">' + esc(tag) + "</span>" + esc(tail), visLen(plain), W)
            );
          } else {
            for (const wl of wrapText(plain, inner)) {
              rows.push(renderPanelRow(esc(wl), visLen(wl), W));
            }
          }
        }
      }

      // Durum dağılımı (dogrulandi / aracla_hesaplandi / dogrulanamadi)
      const statusTotals = { dogrulandi: 0, aracla_hesaplandi: 0, dogrulanamadi: 0 };
      for (const [, info] of expertEntries) {
        const sc = (info && info.status) || {};
        statusTotals.dogrulandi += Number(sc.dogrulandi || 0);
        statusTotals.aracla_hesaplandi += Number(sc.aracla_hesaplandi || 0);
        statusTotals.dogrulanamadi += Number(sc.dogrulanamadi || 0);
      }
      const statusSum =
        statusTotals.dogrulandi + statusTotals.aracla_hesaplandi + statusTotals.dogrulanamadi;
      if (statusSum > 0) {
        rows.push(renderPanelRow(F("durum dagilimi:"), 15, W));
        const statusOrder = [
          ["dogrulandi", "dogrulandi", "ok"],
          ["aracla_hesaplandi", "aracla hesaplandi", "tool"],
          ["dogrulanamadi", "dogrulanamadi", "warn"],
        ];
        for (const [k, label, cls] of statusOrder) {
          const cnt = statusTotals[k];
          const pct = Math.round((cnt / statusSum) * 100);
          const lblPad = padRight(label, 18);
          const rest = " " + asciiBar(pct, 10) + " " + cnt + " (" + pct + "%)";
          const plain = "  " + lblPad + rest;
          rows.push(
            renderPanelRow('  <span class="' + cls + '">' + esc(lblPad) + "</span>" + esc(rest), visLen(plain), W)
          );
        }
      }

      // Modeller bölümü: /api/stats model özeti + experts listesinden ad, durum, parametre sayısı, run yolu
      rows.push(renderPanelRow(F("Modeller:"), 9, W));
      const modelSummary = "  aktif model: " + String(st.model || "—").trim();
      for (const wl of wrapText(modelSummary, inner)) {
        rows.push(renderPanelRow('<span class="m">' + esc(wl) + "</span>", visLen(wl), W));
      }
      const experts = Array.isArray(st.experts) && st.experts.length ? st.experts : DEFAULT_EXPERTS;
      for (const ex of experts) {
        const ready = ex.status === "hazir";
        const badgeTxt = ready ? "hazir" : "henüz eğitilmedi";
        const badgeCls = ready ? "ok" : "warn";
        const rawParams = ex.params ?? ex.n_params ?? ex.param_count;
        const paramTxt = formatParams(rawParams);
        const rawPath = ex.run_dir ?? ex.run_path ?? ex.run ?? ex.path;
        const fullPath = rawPath != null ? String(rawPath).trim() : "";

        const leftTxt = "  - [" + ex.name + "] (" + ex.key + ") ";
        const paramSeg = paramTxt ? " | " + paramTxt : "";
        const baseNoPathLen = visLen(leftTxt) + 4 + 1 + visLen(badgeTxt) + visLen(paramSeg);

        let inlinePath = "";
        let wrappedPath = false;
        if (fullPath) {
          const pathAvail = inner - baseNoPathLen - 3; // " | " ayracı için 3 karakter
          if (pathAvail >= 12) {
            inlinePath = shortenRunPath(fullPath, pathAvail);
          } else {
            wrappedPath = true;
          }
        }

        const pathSeg = inlinePath ? " | " + inlinePath : "";
        const dots = Math.max(
          2,
          Math.min(20, inner - visLen(leftTxt) - 1 - visLen(badgeTxt) - visLen(paramSeg) - visLen(pathSeg))
        );
        const paramHtml = paramTxt ? F(" | ") + '<span class="m">' + esc(paramTxt) + "</span>" : "";
        const pathHtml = inlinePath
          ? F(" | ") + '<span class="m" title="' + esc(fullPath) + '">' + esc(inlinePath) + "</span>"
          : "";
        const rowHtml =
          '  - <span class="n">[' +
          esc(ex.name) +
          "]</span>" +
          F(" (" + ex.key + ") " + ".".repeat(dots) + " ") +
          '<span class="' +
          badgeCls +
          '">' +
          esc(badgeTxt) +
          "</span>" +
          paramHtml +
          pathHtml;
        const plainLen = visLen(leftTxt) + dots + 1 + visLen(badgeTxt) + visLen(paramSeg) + visLen(pathSeg);
        if (plainLen <= inner) {
          rows.push(renderPanelRow(rowHtml, plainLen, W));
        } else {
          // Çok dar pencerede durum + parametre/yol bilgisini temiz alt satıra sar
          const compactDots = Math.max(2, inner - visLen(leftTxt) - 1 - visLen(badgeTxt));
          const line1Html =
            '  - <span class="n">[' +
            esc(ex.name) +
            "]</span>" +
            F(" (" + ex.key + ") " + ".".repeat(compactDots) + " ") +
            '<span class="' +
            badgeCls +
            '">' +
            esc(badgeTxt) +
            "</span>";
          rows.push(renderPanelRow(line1Html, visLen(leftTxt) + compactDots + 1 + visLen(badgeTxt), W));
          const subParts = [];
          if (paramTxt) subParts.push("param: " + paramTxt);
          if (fullPath) subParts.push("yol: " + shortenRunPath(fullPath, Math.max(10, inner - 14)));
          if (subParts.length) {
            const subLine = "      " + subParts.join(" | ");
            rows.push(
              renderPanelRow(
                '<span class="m" title="' + esc(fullPath || subLine) + '">' + esc(sliceVis(subLine, inner)) + "</span>",
                Math.min(visLen(subLine), inner),
                W
              )
            );
          }
          wrappedPath = false;
        }
        if (wrappedPath && fullPath) {
          const shortP = shortenRunPath(fullPath, Math.max(10, inner - 11));
          const pLine = "      yol: " + shortP;
          rows.push(
            renderPanelRow(
              '<span class="m" title="' + esc(fullPath) + '">' + esc(pLine) + "</span>",
              visLen(pLine),
              W
            )
          );
        }
      }
    } else if (appState.activePanel === "settings") {
      const cfg = appState.settings;
      const title = "AYARLAR (/api/settings)";
      const headBtns = B("[ Kaydet ]", "settings:save") + "  " + B("[ Kapat ]", "panel:close");
      const headBtnsLen = "[ Kaydet ]  [ Kapat ]".length;
      const headGap = Math.max(1, inner - visLen(title) - headBtnsLen);
      rows.push(
        renderPanelRow(
          '<span class="n">' + esc(title) + "</span>" + " ".repeat(headGap) + headBtns,
          visLen(title) + headGap + headBtnsLen,
          W
        )
      );
      rows.push(F("+" + "-".repeat(W - 2) + "+"));

      const tmLabel = cfg.tool_mode === "arac" ? "[ arac ]" : "[ aracsiz ]";
      const r1Prefix = "tool_mode (Urania dogrulama) : ";
      const r1Html = esc(r1Prefix) + B(tmLabel, "set:tool_mode") + F("  (tikla degistir)");
      rows.push(renderPanelRow(r1Html, visLen(r1Prefix) + visLen(tmLabel) + 18, W));

      const tempVal = Number(cfg.temperature).toFixed(2);
      const r2Prefix = "temperature                  : ";
      const r2Html =
        esc(r2Prefix) + B("[-]", "set:temp_dec") + " " + esc(tempVal) + " " + B("[+]", "set:temp_inc");
      rows.push(renderPanelRow(r2Html, visLen(r2Prefix) + 3 + 1 + visLen(tempVal) + 1 + 3, W));

      const maxVal = String(cfg.max_new);
      const r3Prefix = "max_new (token)              : ";
      const r3Html =
        esc(r3Prefix) + B("[-]", "set:max_dec") + " " + esc(maxVal) + " " + B("[+]", "set:max_inc");
      rows.push(renderPanelRow(r3Html, visLen(r3Prefix) + 3 + 1 + visLen(maxVal) + 1 + 3, W));

      const memBtn = cfg.memory ? "[ ACIK ]" : "[ KAPALI ]";
      const r4Prefix = "Mnemosyne (bellek)           : ";
      rows.push(
        renderPanelRow(
          esc(r4Prefix) + B(memBtn, "set:memory"),
          visLen(r4Prefix) + visLen(memBtn),
          W
        )
      );

      const curBtn = cfg.curiosity ? "[ ACIK ]" : "[ KAPALI ]";
      const r5Prefix = "Pandora (merak, 0 GPU)       : ";
      rows.push(
        renderPanelRow(
          esc(r5Prefix) + B(curBtn, "set:curiosity"),
          visLen(r5Prefix) + visLen(curBtn),
          W
        )
      );

      const repLabel = cfg.repetition_penalty > 1 ? "[ 1.15 ]" : "[ KAPALI ]";
      const r6Prefix = "tekrar cezasi                 : ";
      rows.push(renderPanelRow(esc(r6Prefix) + B(repLabel, "set:repeat_penalty"),
        visLen(r6Prefix) + visLen(repLabel), W));
      const ngLabel = cfg.no_repeat_ngram_size ? "[ 4 ]" : "[ KAPALI ]";
      const r7Prefix = "no-repeat n-gram              : ";
      rows.push(renderPanelRow(esc(r7Prefix) + B(ngLabel, "set:no_repeat"),
        visLen(r7Prefix) + visLen(ngLabel), W));
      const nucleusLabel = cfg.top_p < 1 ? "[ 0.90 ]" : "[ KAPALI ]";
      const r8Prefix = "top_p                         : ";
      rows.push(renderPanelRow(esc(r8Prefix) + B(nucleusLabel, "set:top_p"),
        visLen(r8Prefix) + visLen(nucleusLabel), W));
      const minLabel = cfg.min_new_tokens ? "[ " + String(cfg.min_new_tokens) + " ]" : "[ 0 ]";
      const r9Prefix = "min_new_tokens                : ";
      rows.push(renderPanelRow(esc(r9Prefix) + B(minLabel, "set:min_new"),
        visLen(r9Prefix) + visLen(minLabel), W));

      if (appState.panelNotice) {
        for (const wl of wrapText(appState.panelNotice, inner)) {
          rows.push(renderPanelRow('<span class="ok">' + esc(wl) + "</span>", visLen(wl), W));
        }
      }
      if (appState.panelError) {
        for (const wl of wrapText(appState.panelError, inner)) {
          rows.push(renderPanelRow('<span class="err">' + esc(wl) + "</span>", visLen(wl), W));
        }
      }
    } else if (appState.activePanel === "memory") {
      const title = "MNEMOSYNE (/api/memory)";
      const headBtns = B("[ Yenile ]", "memory:refresh") + "  " + B("[ Kapat ]", "panel:close");
      const headBtnsLen = "[ Yenile ]  [ Kapat ]".length;
      const headGap = Math.max(1, inner - visLen(title) - headBtnsLen);
      rows.push(renderPanelRow('<span class="n">' + esc(title) + "</span>" + " ".repeat(headGap) + headBtns,
        visLen(title) + headGap + headBtnsLen, W));
      rows.push(F("+" + "-".repeat(W - 2) + "+"));
      const privacyActions = B("[ Kullanici bellegini disari aktar ]", "memory:export") + " " + B("[ Kullanici bellegini tumunu sil ]", "memory:wipe");
      rows.push(renderPanelRow(privacyActions, visLen("[ Kullanici bellegini disari aktar ] [ Kullanici bellegini tumunu sil ]"), W));
      if (appState.memoryWipeStep === 1) {
        const warning = "UYARI: user namespace kayitlari geri alinamaz bicimde silinecek.";
        rows.push(renderPanelRow('<span class="err">' + esc(warning) + "</span>", visLen(warning), W));
        const next = B("[ Vazgec ]", "memory:wipe-cancel") + " " + B("[ Devam ]", "memory:wipe-prepare");
        rows.push(renderPanelRow(next, visLen("[ Vazgec ] [ Devam ]"), W));
      } else if (appState.memoryWipeStep === 2) {
        const warning = "Kalici silme icin KULLANICI HAFIZASINI SIL yazin:";
        const wipeInput = '<label class="sr-only" for="memory-wipe-text">Kalıcı silme onay metni</label>' +
          '<input id="memory-wipe-text" class="ascii-input panel-search" type="text" aria-label="Kalici silme onay metni" value="' +
          esc(appState.memoryWipeText) + '" data-width-ch="' + Math.max(12, Math.min(inner - 3, 32)) + '">';
        rows.push(renderPanelRow('<span class="err">' + esc(warning) + "</span>", visLen(warning), W));
        rows.push(renderPanelRow(wipeInput, Math.min(inner, 32), W));
        const finalButtons = B("[ Vazgec ]", "memory:wipe-cancel") + " " + B("[ Kalici sil ]", "memory:wipe-final");
        rows.push(renderPanelRow(finalButtons, visLen("[ Vazgec ] [ Kalici sil ]"), W));
      }

      const searchLabel = "ara: ";
      const searchWidth = Math.max(8, Math.min(32, inner - visLen(searchLabel) - 12));
      const searchHtml = F(searchLabel) + '<label class="sr-only" for="memory-query">Bellekte ara</label>' +
        '<input id="memory-query" class="ascii-input panel-search" type="search" value="' + esc(appState.memoryQuery) +
        '" placeholder="metin" data-width-ch="' + searchWidth + '"> ' + B("[ Bul ]", "memory:search");
      rows.push(renderPanelRow(searchHtml, visLen(searchLabel) + searchWidth + 1 + 7, W));
      const kindLabel = "tur: ";
      const kindWidth = Math.max(8, Math.min(18, inner - 34));
      const filterHtml = F(kindLabel) + '<label class="sr-only" for="memory-kind">Bellek türü filtresi</label>' +
        '<input id="memory-kind" class="ascii-input panel-search" type="text" value="' + esc(appState.memoryKind) +
        '" placeholder="hepsi" data-width-ch="' + kindWidth + '"> ' +
        B("[ ns: " + appState.memoryNamespace + " ]", "memory:namespace", ' aria-label="Bellek alanını değiştir"') +
        " " + B("[ Filtrele ]", "memory:search");
      rows.push(renderPanelRow(filterHtml, visLen(kindLabel) + kindWidth + 1 + 14 + 1 + 12, W));

      const records = Array.isArray(appState.memoryRecords) ? appState.memoryRecords : [];
      if (!records.length) {
        const empty = appState.memoryQuery || appState.memoryKind ? "(eslesen kayit yok)" : "(kayit yok)";
        rows.push(renderPanelRow('<span class="m">' + esc(empty) + "</span>", visLen(empty), W));
      } else {
        for (const record of records) {
          const id = String(record.id || "");
          const shortId = id.length > 8 ? id.slice(-8) : id;
          const forget = B("[x] unut", "memory:delete", ' data-id="' + esc(id) + '"');
          const editLabel = appState.memoryEditId === id ? "[ vazgec ]" : "[ duzelt ]";
          const editAction = appState.memoryEditId === id ? "memory:cancel" : "memory:edit";
          const editButton = B(editLabel, editAction, ' data-id="' + esc(id) + '"');
          const text = String(record.text || "");
          const idLabel = "[" + shortId + "]";
          const actions = editButton + " " + forget;
          const firstGap = Math.max(1, inner - visLen(idLabel) - 22);
          rows.push(renderPanelRow('<span class="n">' + esc(idLabel) + "</span>" + " ".repeat(firstGap) + actions,
            visLen(idLabel) + firstGap + 22, W));
          const confidence = Number(record.confidence);
          const confText = Number.isFinite(confidence) ? confidence.toFixed(2) : "?";
          const status = String(record.verification_status || "dogrulanmadi");
          const badge = STATUS_BADGES[status] || { text: status, cls: status === "yanlis" || status === "celiskili" ? "err" : "warn" };
          const meta = "tur=" + String(record.kind || "bilinmiyor") + " ns=" + String(record.namespace || "user") +
            " guven=" + confText + " durum=";
          rows.push(renderPanelRow('<span class="m">' + esc(meta) + '</span><span class="' + esc(badge.cls) + '">' +
            esc(badge.text) + "</span>", Math.min(visLen(meta) + visLen(badge.text), inner), W));
          if (appState.memoryEditId === id) {
            const editText = '<label class="sr-only" for="memory-edit-text">Bellek metnini düzelt</label>' +
              '<input id="memory-edit-text" class="ascii-input panel-search" type="text" aria-label="Bellek metnini düzelt" value="' +
              esc(appState.memoryEditText) + '" data-width-ch="' + Math.max(12, Math.min(inner - 3, 42)) + '">';
            rows.push(renderPanelRow(editText, Math.min(inner, visLen(appState.memoryEditText)), W));
            const confidenceInput = '<label class="sr-only" for="memory-edit-confidence">Güven puanı</label>' +
              '<input id="memory-edit-confidence" class="ascii-input panel-search" type="text" aria-label="Guven puani" value="' +
              esc(appState.memoryEditConfidence) + '" data-width-ch="6" disabled>';
            const statusButton = B("[ durum: " + appState.memoryEditStatus + " ]", "memory:status", ' data-id="' + esc(id) + '"');
            rows.push(renderPanelRow(confidenceInput + " " + statusButton + " " + B("[ Kaydet ]", "memory:save", ' data-id="' + esc(id) + '"'),
              Math.min(inner, 6 + 1 + visLen("[ durum: " + appState.memoryEditStatus + " ]") + 1 + 11), W));
          } else {
          for (const chunk of wrapText(text, Math.max(8, inner - 2))) {
            rows.push(renderPanelRow("  " + esc(chunk), visLen(chunk) + 2, W));
          }
          }
        }
      }
      if (appState.panelError) {
        for (const wl of wrapText(appState.panelError, inner)) rows.push(renderPanelRow('<span class="err">' + esc(wl) + "</span>", visLen(wl), W));
      }
    } else if (appState.activePanel === "curiosity") {
      const title = "PANDORA (/api/curiosity)";
      const headBtns = B("[ Yenile ]", "curiosity:refresh") + "  " + B("[ Kapat ]", "panel:close");
      const headBtnsLen = "[ Yenile ]  [ Kapat ]".length;
      const headGap = Math.max(1, inner - visLen(title) - headBtnsLen);
      rows.push(renderPanelRow('<span class="n">' + esc(title) + "</span>" + " ".repeat(headGap) + headBtns,
        visLen(title) + headGap + headBtnsLen, W));
      rows.push(F("+" + "-".repeat(W - 2) + "+"));
      const topicWidth = Math.max(8, Math.min(28, inner - 38));
      const header = padRight("KONU", topicWidth) + " | " + padRight("PUAN", 6) + " | " +
        padRight("DURUM", 19) + " | PARK";
      rows.push(renderPanelRow(F(header), visLen(header), W));
      const items = Array.isArray(appState.curiosity.items) ? appState.curiosity.items : [];
      if (!items.length) {
        const empty = appState.curiosity.enabled === false ? "(Pandora kapali)" : "(kuyruk bos)";
        rows.push(renderPanelRow('<span class="m">' + esc(empty) + "</span>", visLen(empty), W));
      }
      for (const item of items) {
        const topic = String(item.topic || "");
        const score = Number(item.score || 0).toFixed(2);
        const status = String(item.status || "bilinmiyor");
        const parked = status === "parked_unlearnable" ? "evet" : "hayir";
        const topicLines = wrapText(topic, topicWidth);
        topicLines.forEach((part, index) => {
          const row = padRight(part, topicWidth) + " | " + padRight(index === 0 ? score : "", 6) + " | " +
            padRight(index === 0 ? status : "", 19) + " | " + (index === 0 ? parked : "");
          rows.push(renderPanelRow(esc(row), visLen(row), W));
        });
      }
      if (appState.panelError) {
        for (const wl of wrapText(appState.panelError, inner)) rows.push(renderPanelRow('<span class="err">' + esc(wl) + "</span>", visLen(wl), W));
      }
    } else if (appState.activePanel === "research") {
      const title = "ARASTIRMA (/api/research)";
      const headBtns = B("[ Yenile ]", "research:refresh") + "  " + B("[ Kapat ]", "panel:close");
      const headBtnsLen = "[ Yenile ]  [ Kapat ]".length;
      const headGap = Math.max(1, inner - visLen(title) - headBtnsLen);
      rows.push(renderPanelRow('<span class="n">' + esc(title) + "</span>" + " ".repeat(headGap) + headBtns,
        visLen(title) + headGap + headBtnsLen, W));
      rows.push(F("+" + "-".repeat(W - 2) + "+"));
      const entries = Array.isArray(appState.researchEntries) ? appState.researchEntries : [];
      if (!entries.length) {
        rows.push(renderPanelRow('<span class="m">(kayit yok)</span>', 11, W));
      }
      for (const entry of entries) {
        const entryId = String(entry.id || "");
        const stateText = String(entry.status || "bilinmiyor");
        const question = String(entry.question || "");
        const label = "[ " + entryId + " ] " + stateText + "  " + question;
        rows.push(renderPanelRow(B(label, "research:detail", ' data-id="' + esc(entryId) + '" aria-label="Arastirma kaydini ac"'),
          Math.min(inner, visLen(label)), W));
      }
      const detail = appState.researchDetail;
      if (detail) {
        rows.push(F("+" + "-".repeat(W - 2) + "+"));
        const addDetail = (label, value) => {
          rows.push(renderPanelRow('<span class="n">' + esc(label) + ":</span>", visLen(label) + 1, W));
          for (const line of wrapText(String(value || "(yok)"), inner - 2)) {
            rows.push(renderPanelRow("  " + esc(line), visLen(line) + 2, W));
          }
        };
        addDetail("Soru", detail.question);
        addDetail("Hipotez", detail.hypothesis);
        const sources = Array.isArray(detail.sources) ? detail.sources : [];
        if (!sources.length) addDetail("Kaynak", "(yok)");
        for (const source of sources) {
          addDetail("Kaynak", String(source.title || source.url || "(baslik yok)"));
          addDetail("URL / lisans", String(source.url || "") + " | " + String(source.license || "belirtilmedi"));
        }
        addDetail("Sonuc", detail.result);
        if (detail.failure_reason) addDetail("Basarisizlik", detail.failure_reason);
        addDetail("Guven", detail.confidence == null ? "bilinmiyor" : Number(detail.confidence).toFixed(2));
        const related = entries.filter((item) => item.id !== detail.id && detail.claim_key &&
          item.claim_key === detail.claim_key && item.claim_value !== detail.claim_value);
        addDetail("Celiskiler", related.length
          ? related.map((item) => item.id + ": " + String(item.claim_value || item.result || item.status)).join("; ")
          : (detail.status === "celiski" ? "celiski kaydi; karsi kayit liste sinirinda olabilir" : "yok"));
      } else if (entries.length) {
        rows.push(renderPanelRow('<span class="m">Ayrinti icin bir kayit secin.</span>', 31, W));
      }
      if (appState.panelError) {
        for (const wl of wrapText(appState.panelError, inner)) rows.push(renderPanelRow('<span class="err">' + esc(wl) + "</span>", visLen(wl), W));
      }
    } else if (appState.activePanel === "education") {
      const title = "EGITIM / RUN IZLEME";
      const headBtns = B("[ Yenile ]", "education:refresh") + "  " + B("[ Kapat ]", "panel:close");
      const headBtnsLen = "[ Yenile ]  [ Kapat ]".length;
      const headGap = Math.max(1, inner - title.length - headBtnsLen);
      rows.push(renderPanelRow('<span class="n">' + esc(title) + "</span>" + " ".repeat(headGap) + headBtns,
        title.length + headGap + headBtnsLen, W));
      rows.push(F("+" + "-".repeat(W - 2) + "+"));
      rows.push(renderPanelRow(F("RUN SECIMI"), 10, W));
      const runs = Array.isArray(appState.runs) ? appState.runs : [];
      if (!runs.length) {
        const empty = "veri yok: runs/ altinda checkpoint bulunamadi";
        rows.push(renderPanelRow('<span class="m">' + esc(empty) + "</span>", visLen(empty), W));
      } else {
        for (const run of runs) {
          const selected = run.name === appState.selectedRun;
          const runLine = (selected ? "> " : "  ") + run.name + " | " + (run.model_name || "veri yok") +
            " | adim " + (run.step ?? "veri yok") + " | tok " + (run.total_tokens ?? "veri yok") +
            " | " + (run.source || "veri yok");
          const visibleRunLine = sliceVis(runLine, inner);
          const button = B(visibleRunLine, "education:select", ' data-id="' + esc(run.name) + '"');
          rows.push(renderPanelRow(button, visLen(visibleRunLine), W));
        }
      }
      const selected = appState.runs.find((run) => run.name === appState.selectedRun);
      if (selected) {
        const series = (appState.runSeries && appState.runSeries.series) || {};
        rows.push(renderPanelRow(F("GRAFIK: egitim ve kaynak metrikleri"), 34, W));
        for (const [key, label] of [["loss", "loss"], ["val_loss", "val_loss"], ["lr", "lr"],
          ["grad_norm", "grad norm"], ["tok_s", "token/sn"], ["peak_mem_mb", "GPU MiB"],
          ["data_wait_s", "veri bekleme sn"], ["compute_s", "hesaplama sn"],
          ["optimizer_s", "optimizer sn"], ["validation_s", "dogrulama sn"],
          ["checkpoint_prepare_s", "checkpoint hazirlik sn"], ["checkpoint_write_s", "checkpoint yazma sn"],
          ["upload_enqueue_s", "yukleme kuyrugu sn"], ["resume_s", "resume sn"],
          ["model_load_s", "model yukleme sn"], ["cpu_util_pct", "CPU %"]]) {
          const points = Array.isArray(series[key]) ? series[key] : [];
          const graph = miniGraph(points, Math.min(44, inner - 18));
          const line = label + " " + graph;
          rows.push(renderPanelRow(esc(line), visLen(line), W));
        }
        const eta = "bitis: " + ((appState.runSeries && appState.runSeries.eta) || "bilinmiyor");
        const costData = (appState.runSeries && appState.runSeries.cost_estimate) || "bilinmiyor";
        const cost = "maliyet: " + (typeof costData === "object" ?
          (costData.hardware_profile + " · kredi " + Number(costData.remaining_credit).toFixed(2)) : costData);
        rows.push(renderPanelRow(esc(eta), visLen(eta), W));
        for (const line of wrapText(cost, inner)) rows.push(renderPanelRow(esc(line), visLen(line), W));
        const meta = selected.meta || {};
        const metaLine = "meta: schema " + (selected.schema_version ?? "veri yok") + " · dataset " +
          (meta.dataset_id || "veri yok") + " · git " + (meta.git_commit || "veri yok");
        for (const line of wrapText(metaLine, inner)) rows.push(renderPanelRow(esc(line), visLen(line), W));
        const upload = selected.upload || {};
        const uploadLine = "upload: son=" + (upload.son_yukleme_zamani || "veri yok") +
          " | dogrulama=" + (upload.son_dogrulama_zamani || "veri yok") +
          " | sure=" + (((appState.runSeries || {}).upload || {}).duration_s ?? "veri yok") + " sn";
        for (const line of wrapText(uploadLine, inner)) rows.push(renderPanelRow(esc(line), visLen(line), W));
        const sources = (appState.runSeries || {}).data_sources;
        const sourceLine = "veri dagilimi: " + (sources && Object.keys(sources).length
          ? Object.entries(sources).map(([name, count]) => name + "=" + count).join(" · ") : "veri yok");
        for (const line of wrapText(sourceLine, inner)) rows.push(renderPanelRow(esc(line), visLen(line), W));
        const growthEvents = Array.isArray((appState.runSeries || {}).growth_events)
          ? appState.runSeries.growth_events : [];
        const growthLine = "parametre buyume: " + (growthEvents.length
          ? growthEvents.map((event) => "adim " + (event.step ?? "?") + " " +
            (event.kind || event.type || "olay") + (event.accepted === false ? " (reddedildi)" : "")).join("; ")
          : "veri yok");
        for (const line of wrapText(growthLine, inner)) rows.push(renderPanelRow(esc(line), visLen(line), W));
      }
      rows.push(F("+" + "-".repeat(W - 2) + "+"));
      rows.push(renderPanelRow(F("UZMANLAR"), 8, W));
      rows.push(renderPanelRow(F("ad | mimari | parametre | adim | kaynak"), 43, W));
      const experts = Array.isArray(appState.experts) ? appState.experts : [];
      if (!experts.length) {
        rows.push(renderPanelRow('<span class="m">veri yok</span>', 8, W));
      }
      for (const expert of experts) {
        const architecture = expert.architecture && Object.keys(expert.architecture).length
          ? "d=" + (expert.architecture.d_model ?? "?") + " L=" + (expert.architecture.n_layers ?? "?") : "mimari veri yok";
        const latest = expert.last_training || {};
        const line = (expert.name || expert.key) + " | " + architecture + " | " +
          (expert.params == null ? "param veri yok" : formatParams(expert.params)) + " | adim " +
          (latest.step ?? "veri yok") + " | " + (expert.source || "veri yok");
        for (const part of wrapText(line, inner)) rows.push(renderPanelRow(esc(part), visLen(part), W));
        if (expert.key === "kod" || expert.name === "Hephaistos") {
          const metric = expert.last_pass_at_1;
          const passLine = "  son pass@1: " + (metric && typeof metric.pct === "number"
            ? metric.pct + "% · " + (metric.set || "set veri yok") + " · " + (metric.date || metric.file || "tarih veri yok")
            : "veri yok");
          for (const part of wrapText(passLine, inner)) rows.push(renderPanelRow('<span class="m">' + esc(part) + "</span>", visLen(part), W));
        }
        const history = expert.training_history || {};
        const parentText = Array.isArray(history.parent_chain) && history.parent_chain.length
          ? history.parent_chain.map((item) => item.run + " (" + (item.step ?? "?") + " adim)").join(" <- ") : "veri yok";
        for (const part of wrapText("  ebeveyn zinciri: " + parentText + " | token: " + (history.tokens ?? "veri yok"), inner))
          rows.push(renderPanelRow('<span class="m">' + esc(part) + "</span>", visLen(part), W));
        const growth = Array.isArray(history.growth_events) ? history.growth_events : [];
        const failed = Array.isArray(history.failed_growth_trials) ? history.failed_growth_trials : [];
        for (const part of wrapText("  buyume: " + (growth.length ? JSON.stringify(growth) : "veri yok") +
          " | basarisiz deneme: " + (failed.length ? JSON.stringify(failed) : "veri yok"), inner))
          rows.push(renderPanelRow('<span class="m">' + esc(part) + "</span>", visLen(part), W));
        const sources = history.data_sources || {};
        const sourceLine = "  veri: " + (sources.dataset_id || "veri yok") + " / " +
          (sources.dataset_version || "veri yok") + " | resume " + (sources.data_resume ? JSON.stringify(sources.data_resume) : "veri yok");
        for (const part of wrapText(sourceLine, inner)) rows.push(renderPanelRow('<span class="m">' + esc(part) + "</span>", visLen(part), W));
        const gaps = typeof expert.known_gaps === "string" ? expert.known_gaps :
          (expert.known_gaps ? JSON.stringify(expert.known_gaps) : "veri yok");
        for (const part of wrapText("  eksikler: " + gaps, inner)) rows.push(renderPanelRow('<span class="m">' + esc(part) + "</span>", visLen(part), W));
        const evalRows = Array.isArray(expert.eval_results) ? expert.eval_results : [];
        const evalText = evalRows.length ? "  eval: " + evalRows.map((item) =>
          item.kind + " " + (item.date || "veri yok") + " " + item.file + " · " +
          (item.command || "veri yok") + " · " + JSON.stringify(item.result)).join("; ") : "  eval: veri yok";
        for (const part of wrapText(evalText, inner)) rows.push(renderPanelRow('<span class="m">' + esc(part) + "</span>", visLen(part), W));
      }
      if (appState.panelError) {
        for (const line of wrapText(appState.panelError, inner)) rows.push(renderPanelRow('<span class="err">' + esc(line) + "</span>", visLen(line), W));
      }
    } else if (appState.activePanel === "human-eval") {
      const title = "INSAN DEGERLENDIRMESI (/api/human-eval)";
      const headBtns = B("[ Yenile ]", "human-eval:refresh") + "  " + B("[ Kapat ]", "panel:close");
      const headGap = Math.max(1, inner - visLen(title) - visLen("[ Yenile ]  [ Kapat ]"));
      rows.push(renderPanelRow('<span class="n">' + esc(title) + "</span>" + " ".repeat(headGap) + headBtns,
        visLen(title) + headGap + visLen("[ Yenile ]  [ Kapat ]"), W));
      rows.push(F("+" + "-".repeat(W - 2) + "+"));
      rows.push(renderPanelRow(F("human_review.csv veya model karsilastirma JSON yukle"),
        visLen("human_review.csv veya model karsilastirma JSON yukle"), W));
      rows.push(renderPanelRow('<label class="sr-only" for="human-eval-file">Değerlendirme CSV veya JSON dosyası</label>' +
        '<input id="human-eval-file" class="ascii-input panel-search" type="file" aria-label="Değerlendirme CSV veya JSON dosyası">',
        Math.min(inner, 44), W));
      rows.push(renderPanelRow(F("Tek model CSV etiketi (istege bagli): ") +
        '<input id="human-eval-model-name" class="ascii-input panel-search" type="text" aria-label="Model etiketi" ' +
        'value="' + esc(appState.humanEvalModelName) + '" placeholder="model adi">', Math.min(inner, 34), W));
      rows.push(renderPanelRow(B("[ Dosyayi yukle ]", "human-eval:import"), visLen("[ Dosyayi yukle ]"), W));

      const review = appState.humanEval || {};
      const sessions = Array.isArray(review.sessions) ? review.sessions : [];
      if (!sessions.length) {
        rows.push(renderPanelRow('<span class="m">değerlendirme yok</span>', visLen("değerlendirme yok"), W));
      } else {
        rows.push(renderPanelRow(F("OTURUMLAR"), 8, W));
        for (const session of sessions) {
          const label = (session.id || "").slice(0, 8) + "  " + session.reviewed + "/" + session.total +
            (session.complete ? " tamam" : " suruyor");
          rows.push(renderPanelRow(B(label, "human-eval:select", ' data-id="' + esc(session.id) + '"'), visLen(label), W));
        }
        const selected = review.session;
        const sample = review.next;
        if (selected && sample) {
          const progress = "ORNEK " + (selected.reviewed + 1) + "/" + selected.total + " · A/B sirasi gizli";
          rows.push(F("+" + "-".repeat(W - 2) + "+"));
          rows.push(renderPanelRow('<span class="n">' + esc(progress) + "</span>", visLen(progress), W));
          for (const line of wrapText("ISTEM: " + sample.prompt, inner)) {
            rows.push(renderPanelRow(esc(line), visLen(line), W));
          }
          const showAnswer = (label, text) => {
            rows.push(renderPanelRow(F(label), visLen(label), W));
            for (const line of wrapText(String(text || ""), inner - 2)) {
              rows.push(renderPanelRow("  " + esc(line), Math.min(inner, visLen(line) + 2), W));
            }
          };
          showAnswer("CEVAP A", sample.answer_a);
          if (selected.mode === "pair") showAnswer("CEVAP B", sample.answer_b);
          const field = (id, label, value) => {
            const row = label + ' <input id="' + id + '" class="ascii-input panel-search" type="number" ' +
              'aria-label="' + label + ' puanı 1–5" value="' + esc(value || "") + '" data-width-ch="5">';
            rows.push(renderPanelRow(F(label) + row.slice(label.length), visLen(label) + 7, W));
          };
          field("human-score-fluency-a", "Akicilik A", appState.humanEvalDraft.fluency_a);
          field("human-score-accuracy-a", "Dogruluk A", appState.humanEvalDraft.accuracy_a);
          if (selected.mode === "pair") {
            field("human-score-fluency-b", "Akicilik B", appState.humanEvalDraft.fluency_b);
            field("human-score-accuracy-b", "Dogruluk B", appState.humanEvalDraft.accuracy_b);
            const preference = appState.humanEvalDraft.preference;
            rows.push(renderPanelRow(F("TERCIH ") +
              B("[ A ]", "human-eval:preference", ' data-id="a" aria-pressed="' + String(preference === "a") + '"') + " " +
              B("[ B ]", "human-eval:preference", ' data-id="b" aria-pressed="' + String(preference === "b") + '"') + " " +
              B("[ Esit ]", "human-eval:preference", ' data-id="tie" aria-pressed="' + String(preference === "tie") + '"'), 24, W));
          }
          rows.push(renderPanelRow(F("Not: ") +
            '<input id="human-eval-note" class="ascii-input panel-search" type="text" aria-label="Değerlendirme notu" ' +
            'value="' + esc(appState.humanEvalDraft.note || "") + '" placeholder="istege bagli">', Math.min(inner, 30), W));
          rows.push(renderPanelRow(B("[ Degerlendirmeyi kaydet ]", "human-eval:save"),
            visLen("[ Degerlendirmeyi kaydet ]"), W));
        } else if (review.summary && review.summary.status === "complete") {
          const summary = review.summary;
          rows.push(F("+" + "-".repeat(W - 2) + "+"));
          rows.push(renderPanelRow(F("OZET · gercek insan puanlari"), 29, W));
          for (const [model, values] of Object.entries(summary.per_model || {})) {
            const line = model + " · N=" + values.n + " · akicilik " + Number(values.mean_fluency).toFixed(2) +
              " · dogruluk " + Number(values.mean_accuracy).toFixed(2);
            for (const part of wrapText(line, inner)) rows.push(renderPanelRow(esc(part), visLen(part), W));
          }
          if (summary.preference) {
            const preference = summary.preference;
            rows.push(renderPanelRow("Tercih: esitsiz " + preference.decisive_n + " · esit " + preference.ties,
              visLen("Tercih: esitsiz " + preference.decisive_n + " · esit " + preference.ties), W));
            for (const [model, interval] of Object.entries(preference.by_model || {})) {
              const ci = interval.wilson_95 ? "[" + interval.wilson_95.map((x) => Number(x).toFixed(3)).join(", ") + "]" : "veri yok";
              const line = model + " tercih Wilson %95 " + ci + " (" + interval.wins + "/" + interval.decisive_n + ")";
              for (const part of wrapText(line, inner)) rows.push(renderPanelRow(esc(part), visLen(part), W));
            }
          }
        }
      }
      if (appState.panelError) {
        for (const line of wrapText(appState.panelError, inner)) rows.push(renderPanelRow('<span class="err">' + esc(line) + "</span>", visLen(line), W));
      }
    } else if (appState.activePanel === "sft-pilot") {
      const title = "SFT ONAY (/api/sft-pilot)";
      const viewLabel = appState.sftPilotView === "batches" ? "[ Tekil kayitlar ]" : "[ Partiler ]";
      const headBtns = B(viewLabel, "sft-pilot:view") + "  " + B("[ Yenile ]", "sft-pilot:refresh") + "  " + B("[ Kapat ]", "panel:close");
      const headGap = Math.max(1, inner - visLen(title) - visLen(viewLabel + "  [ Yenile ]  [ Kapat ]"));
      rows.push(renderPanelRow('<span class="n">' + esc(title) + "</span>" + " ".repeat(headGap) + headBtns,
        visLen(title) + headGap + visLen(viewLabel + "  [ Yenile ]  [ Kapat ]"), W));
      rows.push(F("+" + "-".repeat(W - 2) + "+"));
      const pilot = appState.sftPilot || {};
      if (appState.sftPilotView === "batches") {
        const batches = Array.isArray(appState.sftBatches) ? appState.sftBatches : [];
        if (!batches.length) {
          rows.push(renderPanelRow('<span class="m">SFT partisi yok (/api/sft-batches)</span>', 37, W));
        } else {
          appState.sftBatchIndex = Math.min(Math.max(0, appState.sftBatchIndex), batches.length - 1);
          const batch = batches[appState.sftBatchIndex];
          const meta = batch.manifest || {};
          const samples = Array.isArray(batch.sample) ? batch.sample : [];
          rows.push(renderPanelRow(B("[ Onceki parti ]", "sft-batch:prev") + " " +
            B("[ Sonraki parti ]", "sft-batch:next") + "  " + String(appState.sftBatchIndex + 1) + "/" + batches.length,
            Math.min(inner, 42), W));
          const distribution = meta.category_distribution || meta.category_counts || {};
          const lint = meta.lint_summary || {};
          for (const line of wrapText("parti=" + String(meta.batch_id || "?") + " · durum=" + String(meta.review_status || "beklemede") +
            " · uretici=" + String(meta.producer_version || meta.generator_version || "veri yok") +
            " · tohum=" + String(meta.seed == null ? "veri yok" : meta.seed), inner)) {
            rows.push(renderPanelRow(esc(line), visLen(line), W));
          }
          const batchLabel = meta.review_label || (meta.review_status === "approved" ? "parti_orneklem_onayi" : "");
          if (batchLabel) rows.push(renderPanelRow(esc("onay etiketi=" + String(batchLabel)),
            Math.min(inner, visLen("onay etiketi=" + String(batchLabel))), W));
          rows.push(renderPanelRow(esc("kategori=" + JSON.stringify(distribution) + " · lint=" + JSON.stringify(lint) +
            " · review_rate=" + String(meta.review_rate == null ? "veri yok" : meta.review_rate)), Math.min(inner, 80), W));
          if (!samples.length) {
            rows.push(renderPanelRow('<span class="m">rastgele inceleme orneklemi yok</span>', 36, W));
          } else {
            appState.sftBatchSampleIndex = Math.min(Math.max(0, appState.sftBatchSampleIndex), samples.length - 1);
            const sample = samples[appState.sftBatchSampleIndex];
            rows.push(renderPanelRow("ORNEK " + (appState.sftBatchSampleIndex + 1) + "/" + samples.length + " · " +
              String(sample.id || "?"), Math.min(inner, 42), W));
            for (const message of (Array.isArray(sample.messages) ? sample.messages : [])) {
              const text = String(message.role || "mesaj").toUpperCase() + ": " + String(message.content || "");
              for (const part of wrapText(text, inner)) rows.push(renderPanelRow(esc(part), visLen(part), W));
            }
            rows.push(renderPanelRow(B("[ Onceki ornek ]", "sft-batch:sample-prev") + " " +
              B("[ Sonraki ornek ]", "sft-batch:sample-next"), 44, W));
          }
          rows.push(renderPanelRow(F("Sahip takma adi: ") + '<input id="sft-batch-reviewer" class="ascii-input panel-search" type="text" ' +
            'aria-label="SFT parti onaylayan" value="' + esc(appState.sftBatchDraft.reviewer) + '">', Math.min(inner, 34), W));
          rows.push(renderPanelRow(F("Not: ") + '<input id="sft-batch-note" class="ascii-input panel-search" type="text" ' +
            'aria-label="SFT parti notu" value="' + esc(appState.sftBatchDraft.note) + '">', Math.min(inner, 24), W));
          rows.push(renderPanelRow(B("[ Partiyi onayla ]", "sft-batch:approve") + "  " + B("[ Partiyi reddet ]", "sft-batch:reject"), 42, W));
        }
        if (appState.panelError) for (const line of wrapText(appState.panelError, inner))
          rows.push(renderPanelRow('<span class="err">' + esc(line) + "</span>", visLen(line), W));
      } else {
      const summary = pilot.summary || {};
      const totals = "onayli " + (summary.onayli || 0) + " | reddedildi " + (summary.reddedildi || 0) +
        " | beklemede " + (summary.beklemede || 0) + " | toplam " + (summary.total || 0);
      rows.push(renderPanelRow(esc(totals), visLen(totals), W));
      const quotas = pilot.category_quota || {};
      const quotaNames = Object.keys(quotas);
      rows.push(renderPanelRow(F("KATEGORI KOTASI · hedef tanimsiz; onayli dagilim"), 45, W));
      if (quotaNames.length) {
        for (const name of quotaNames) {
          const item = quotas[name];
          const line = name + " · onay " + item.onayli + " · red " + item.reddedildi + " · bekle " + item.beklemede +
            " · pay " + Number(item.onayli_pay_pct || 0).toFixed(1) + "%";
          for (const part of wrapText(line, inner)) rows.push(renderPanelRow(esc(part), visLen(part), W));
        }
      } else rows.push(renderPanelRow('<span class="m">veri yok</span>', 8, W));
      const records = Array.isArray(pilot.records) ? pilot.records : [];
      if (!records.length) {
        rows.push(renderPanelRow('<span class="m">data/sft_pilot/*.jsonl icinde veri yok</span>', 38, W));
      } else {
        const index = Math.min(Math.max(0, appState.sftPilotIndex), records.length - 1);
        const record = records[index];
        rows.push(F("+" + "-".repeat(W - 2) + "+"));
        const navigation = B("[ Onceki ]", "sft-pilot:prev") + " " + B("[ Sonraki ]", "sft-pilot:next");
        const navTitle = "KAYIT " + (index + 1) + "/" + records.length + " · " + record.id + " · " + record.review_status;
        rows.push(renderPanelRow('<span class="n">' + esc(navTitle) + "</span> " + navigation,
          Math.min(inner, visLen(navTitle) + 23), W));
        for (const line of wrapText("kategori=" + record.kategori + " · kaynak=" + record.kaynak +
          " · kisisel_veri_temizlendi=" + String(record.kisisel_veri_temizlendi), inner)) {
          rows.push(renderPanelRow(esc(line), visLen(line), W));
        }
        const messages = Array.isArray(record.messages) ? record.messages : [];
        messages.forEach((message, messageIndex) => {
          const label = String(message.role || "mesaj").toUpperCase() + " " + (messageIndex + 1);
          rows.push(renderPanelRow(F(label), visLen(label), W));
          rows.push(renderPanelRow('<input id="sft-message-' + messageIndex + '" class="ascii-input panel-search" type="text" ' +
            'aria-label="' + esc(label + " metni") + '" value="' + esc(
              Object.prototype.hasOwnProperty.call(appState.sftPilotDraft.messages, messageIndex)
                ? appState.sftPilotDraft.messages[messageIndex] : message.content) + '">', Math.min(inner, 54), W));
          rows.push(renderPanelRow(B("[ Bu mesaji duzenle ]", "sft-pilot:edit", ' data-id="' + messageIndex + '"'),
            visLen("[ Bu mesaji duzenle ]"), W));
        });
        rows.push(renderPanelRow(F("Sahip/editor takma adi: ") + '<input id="sft-reviewer" class="ascii-input panel-search" type="text" ' +
          'aria-label="Sahip/editor takma adi" value="' + esc(appState.sftPilotDraft.onaylayan) + '">', Math.min(inner, 33), W));
        rows.push(renderPanelRow(F("Not: ") + '<input id="sft-note" class="ascii-input panel-search" type="text" ' +
          'aria-label="SFT inceleme notu" value="' + esc(appState.sftPilotDraft.note) + '">', Math.min(inner, 24), W));
        rows.push(renderPanelRow(B("[ Onayla ]", "sft-pilot:approve") + "  " + B("[ Reddet ]", "sft-pilot:reject") +
          "  " + B("[ Not ekle ]", "sft-pilot:note"), 35, W));
      }
      if (appState.panelError) {
        for (const line of wrapText(appState.panelError, inner)) rows.push(renderPanelRow('<span class="err">' + esc(line) + "</span>", visLen(line), W));
      }
      }
    } else if (appState.activePanel === "review-pool") {
      const title = "INCELEME HAVUZU (/api/review-pool)";
      const headBtns = B("[ Yenile ]", "review-pool:refresh") + "  " + B("[ Onaylilari SFT JSONL indir ]", "review-pool:export") +
        "  " + B("[ Kapat ]", "panel:close");
      const headGap = Math.max(1, inner - visLen(title) - visLen("[ Yenile ]  [ Onaylilari SFT JSONL indir ]  [ Kapat ]"));
      rows.push(renderPanelRow('<span class="n">' + esc(title) + "</span>" + " ".repeat(headGap) + headBtns,
        Math.min(inner, visLen(title) + headGap + visLen("[ Yenile ]  [ Onaylilari SFT JSONL indir ]  [ Kapat ]")), W));
      rows.push(F("+" + "-".repeat(W - 2) + "+"));
      const records = Array.isArray(appState.reviewPool) ? appState.reviewPool : [];
      const counts = { onayli: 0, reddedildi: 0, beklemede: 0 };
      records.forEach((row) => { if (Object.prototype.hasOwnProperty.call(counts, row.durum)) counts[row.durum] += 1; });
      const summary = "onayli " + counts.onayli + " | reddedildi " + counts.reddedildi + " | beklemede " + counts.beklemede +
        " | toplam " + records.length;
      rows.push(renderPanelRow(esc(summary), visLen(summary), W));
      if (!records.length) {
        rows.push(renderPanelRow('<span class="m">inceleme havuzunda veri yok</span>', 31, W));
      } else {
        const index = Math.min(Math.max(0, appState.reviewPoolIndex), records.length - 1);
        const record = records[index];
        const version = record.surum == null ? (record.version == null ? "-" : record.version) : record.surum;
        const navTitle = "KAYIT " + (index + 1) + "/" + records.length + " · " + record.id + " · " + (record.durum || "beklemede");
        const navigation = B("[ Onceki ]", "review-pool:prev") + " " + B("[ Sonraki ]", "review-pool:next");
        rows.push(renderPanelRow('<span class="n">' + esc(navTitle) + "</span> " + navigation,
          Math.min(inner, visLen(navTitle) + 23), W));
        for (const line of wrapText("kaynak_turu=" + (record.kaynak_turu || "-") + " · kaynak=" + (record.kaynak || "-") +
          " · guven=" + (record.guven == null ? "-" : String(record.guven)) + " · surum=" + version, inner)) {
          rows.push(renderPanelRow(esc(line), visLen(line), W));
        }
        (Array.isArray(record.messages) ? record.messages : []).forEach((message, messageIndex) => {
          const label = String(message.role || "mesaj").toUpperCase() + " " + (messageIndex + 1);
          const value = Object.prototype.hasOwnProperty.call(appState.reviewPoolDraft.messages, messageIndex)
            ? appState.reviewPoolDraft.messages[messageIndex] : message.content;
          rows.push(renderPanelRow(F(label), visLen(label), W));
          rows.push(renderPanelRow('<input id="review-pool-message-' + messageIndex + '" class="ascii-input panel-search" type="text" ' +
            'aria-label="' + esc(label + " metni") + '" value="' + esc(value || "") + '">', Math.min(inner, 54), W));
          rows.push(renderPanelRow(B("[ Bu mesaji duzenle ]", "review-pool:edit", ' data-id="' + messageIndex + '"'),
            visLen("[ Bu mesaji duzenle ]"), W));
        });
        rows.push(renderPanelRow(F("Not: ") + '<input id="review-pool-note" class="ascii-input panel-search" type="text" ' +
          'aria-label="Inceleme notu" value="' + esc(appState.reviewPoolDraft.note) + '">', Math.min(inner, 24), W));
        rows.push(renderPanelRow(B("[ Onayla ]", "review-pool:approve") + "  " + B("[ Reddet ]", "review-pool:reject") +
          "  " + B("[ Notu kaydet ]", "review-pool:note"), 39, W));
      }
      rows.push(renderPanelRow('<span class="m">SFT JSONL indirildikten sonra data/sft_pilot dizinine tasi.</span>', 58, W));
      if (appState.panelError) {
        for (const line of wrapText(appState.panelError, inner)) rows.push(renderPanelRow('<span class="err">' + esc(line) + "</span>", visLen(line), W));
      }
    } else if (appState.activePanel === "help") {
      const title = "YARDIM";
      const closeBtn = B("[ Kapat ]", "panel:close");
      const gap = Math.max(1, inner - visLen(title) - 9);
      rows.push(
        renderPanelRow(
          '<span class="n">' + esc(title) + "</span>" + " ".repeat(gap) + closeBtn,
          visLen(title) + gap + 9,
          W
        )
      );
      rows.push(F("+" + "-".repeat(W - 2) + "+"));
      const helpLines = [
        "Uzmanlara dogrudan seslen: 'Urania, 12*7 kac?', 'Kalliope, ...', 'Mnemosyne, ...'",
        "Bellek komutlari (Mnemosyne): /hatirla <metin> · /unut <id> · /bellek <sorgu>",
        "Sohbet: soldan sec, cift tik veya [r] ile yeniden adlandir, [x] ile sil.",
        "Kisayollar: Ctrl+N yeni · Ctrl+K sohbet ara · Esc panel kapat.",
        "Ctrl+L ekrani temizler (gecmis kalir) · giris bosken ↑ son mesaji getirir.",
        "Gelistirme sahte veri modu: URL sonuna ?mock=1 ekleyin.",
      ];
      for (const hl of helpLines) {
        for (const wl of wrapText(hl, inner)) {
          rows.push(renderPanelRow(esc(wl), visLen(wl), W));
        }
      }
    } else if (appState.activePanel === "donate") {
      const title = "SOHBET BAGISI (CC BY 4.0)";
      const closeBtn = B("[ Kapat ]", "panel:close");
      const gap = Math.max(1, inner - visLen(title) - 9);
      rows.push(renderPanelRow('<span class="n">' + esc(title) + "</span>" + " ".repeat(gap) + closeBtn,
        visLen(title) + gap + 9, W));
      rows.push(F("+" + "-".repeat(W - 2) + "+"));
      const consentText = "CC BY 4.0: Paylasim ve uyarlama serbest; uygun atif, lisans baglantisi ve degisiklik belirtimi gerekir.";
      const donationScope = "Yalniz kullanici turlari insan verisi olur; model yanitlari ayri dosyada origin=model kaydedilir.";
      for (const line of wrapText(consentText, inner)) rows.push(renderPanelRow(esc(line), visLen(line), W));
      for (const line of wrapText(donationScope, inner)) rows.push(renderPanelRow(esc(line), visLen(line), W));
      const aliasLabel = "Takma ad: ";
      rows.push(renderPanelRow(F(aliasLabel) + '<label class="sr-only" for="donation-alias">Yazar takma adi</label>' +
        '<input id="donation-alias" class="ascii-input panel-search" type="text" aria-label="Yazar takma adi" value="' +
        esc(appState.donationAlias) + '" placeholder="takma ad" data-width-ch="24">', visLen(aliasLabel) + 24, W));
      const topicLabel = "Konu: ";
      rows.push(renderPanelRow(F(topicLabel) + '<label class="sr-only" for="donation-topic">Bagis konusu</label>' +
        '<input id="donation-topic" class="ascii-input panel-search" type="text" aria-label="Bagis konusu" value="' +
        esc(appState.donationTopic) + '" placeholder="konu" data-width-ch="32">', visLen(topicLabel) + 32, W));
      const consentLabel = appState.donationConsent ? "[x] onayliyorum" : "[ ] onayliyorum";
      rows.push(renderPanelRow(B(consentLabel, "donation:consent", ' aria-pressed="' + String(appState.donationConsent) + '"'),
        visLen(consentLabel), W));
      rows.push(renderPanelRow(B("[ Bagisi gonder ]", "donation:submit", appState.donationConsent ? "" : " disabled"),
        visLen("[ Bagisi gonder ]"), W));
      if (appState.panelError) {
        for (const line of wrapText(appState.panelError, inner)) rows.push(renderPanelRow('<span class="err">' + esc(line) + "</span>", visLen(line), W));
      }
      if (appState.donationResult) {
        const result = "Kaydedildi: kullanici " + appState.donationResult.human_turns +
          " tur, model " + appState.donationResult.model_turns + " tur.";
        for (const line of wrapText(result, inner)) rows.push(renderPanelRow('<span class="ok">' + esc(line) + "</span>", visLen(line), W));
      }
    } else if (appState.activePanel === "export") {
      const title = "SOHBET DISA AKTAR";
      const closeBtn = B("[ Kapat ]", "panel:close");
      const gap = Math.max(1, inner - visLen(title) - 9);
      rows.push(renderPanelRow('<span class="n">' + esc(title) + "</span>" + " ".repeat(gap) + closeBtn,
        visLen(title) + gap + 9, W));
      rows.push(F("+" + "-".repeat(W - 2) + "+"));
      rows.push(renderPanelRow("Indirme bicimini secin:", visLen("Indirme bicimini secin:"), W));
      rows.push(renderPanelRow(B("[ Markdown (.md) ]", "export:md"), visLen("[ Markdown (.md) ]"), W));
      rows.push(renderPanelRow(B("[ JSON (.json) ]", "export:json"), visLen("[ JSON (.json) ]"), W));
    }

    rows.push(F("+" + "=".repeat(appState.L) + "+" + "=".repeat(appState.R) + "+"));
    panelEl.hidden = false;
    panelEl.replaceChildren();
    appendSafeMarkup(panelEl, rows.join("\n"));
  }

  // ------------------------------------------------------------------ sol kolon (sohbet listesi)
  function buildLeftColumn() {
    const innerL = appState.L - 2;
    const rows = [];

    const newLabel = "[ + Yeni sohbet ]";
    rows.push([B(newLabel, "chat:new"), visLen(newLabel)]);
    rows.push(["", 0]);
    rows.push([F("sohbetler"), 9]);
    rows.push([F("~~~~~~~~~"), 9]);

    const filterW = Math.max(8, innerL - 1);
    rows.push([
      '<label class="sr-only" for="chat-filter">Sohbet ara ve filtrele</label>' +
      '<input id="chat-filter" class="ascii-input" type="search" aria-label="Sohbet ara ve filtrele" ' +
      'placeholder="ara..." value="' + esc(appState.chatFilter) + '" data-width-ch="' + filterW + '">',
      filterW,
    ]);

    if (!appState.chats.length) {
      const emptyTxt = "(henuz sohbet yok)";
      rows.push(['<span class="m">' + esc(truncVis(emptyTxt, innerL)) + "</span>", Math.min(visLen(emptyTxt), innerL)]);
      return rows;
    }

    const filter = appState.chatFilter.trim().toLocaleLowerCase("tr");
    const visibleChats = appState.chats.filter((c) => String(c.title || "Yeni sohbet").toLocaleLowerCase("tr").includes(filter));
    if (!visibleChats.length) {
      const emptyTxt = filter ? "(eslesme yok)" : "(henuz sohbet yok)";
      rows.push(['<span class="m">' + esc(truncVis(emptyTxt, innerL)) + "</span>", Math.min(visLen(emptyTxt), innerL)]);
    }

    for (const c of visibleChats) {
      const isCur = c.id === appState.currentChatId;
      if (appState.renamingChatId === c.id) {
        const inpW = Math.max(6, innerL - 2);
        const html =
          '&gt; <input id="rename-inp" class="ascii-input inline-rename" type="text" ' +
          'aria-label="Sohbet basligini yeniden adlandir" ' +
          'data-width-ch="' +
          inpW +
          '" value="' +
          esc(appState.renameDraft) +
          '">';
        rows.push([html, 2 + inpW]);
        continue;
      }

      if (isCur) {
        // '> ' + title + ' [r][x]'
        const actionsLen = 7; // ' [r][x]'
        const titleBudget = Math.max(4, innerL - 2 - actionsLen);
        const titleTxt = padRight(truncVis(c.title || "Yeni sohbet", titleBudget), titleBudget);
        const prefixAndTitle = "> " + titleTxt;
        const btnSelect =
          '<button type="button" class="b sel" data-action="chat:select" data-id="' +
          esc(c.id) +
          '" title="Cift tikla yeniden adlandir">' +
          esc(prefixAndTitle) +
          "</button>";
        const btnRen = B("[r]", "chat:rename", ' data-id="' + esc(c.id) + '" aria-label="Sohbeti yeniden adlandir"');
        const btnDel = B("[x]", "chat:delete", ' data-id="' + esc(c.id) + '" aria-label="Sohbeti sil"');
        rows.push([btnSelect + " " + btnRen + btnDel, 2 + titleBudget + actionsLen]);
      } else {
        const titleBudget = Math.max(4, innerL - 2);
        const titleTxt = padRight(truncVis(c.title || "Yeni sohbet", titleBudget), titleBudget);
        const prefixAndTitle = "  " + titleTxt;
        const btnSelect =
          '<button type="button" class="b" data-action="chat:select" data-id="' +
          esc(c.id) +
          '" title="Cift tikla yeniden adlandir">' +
          esc(prefixAndTitle) +
          "</button>";
        rows.push([btnSelect, 2 + titleBudget]);
      }
    }

    return rows;
  }

  // ------------------------------------------------------------------ sağ kolon (ASCII mesaj balonları)
  function renderCodeBlock(content, codeRun, width) {
    const match = String(content || "").match(/```(?:python|py)\s*\n([\s\S]*?)```/i);
    if (!match) return null;
    const code = match[1].replace(/\n$/, "");
    const lines = code.split("\n");
    const boxWidth = Math.max(12, Math.min(width - 2, Math.max(12, ...lines.map(visLen)) + 2));
    const title = "+" + "-".repeat(boxWidth - 2) + "+";
    const box = ['<div class="code-frame" role="region" aria-label="Python kodu">',
      '<div class="code-frame-line">' + esc(title) + "</div>",
      '<div class="code-frame-line">| ' + esc(padRight("python", boxWidth - 4)) + " |</div>",
      '<div class="code-frame-line">' + esc(title) + "</div>"];
    for (const line of lines) {
      for (const part of wrapText(line, boxWidth - 4)) {
        box.push('<div class="code-frame-line">| ' + esc(padRight(part, boxWidth - 4)) + " |</div>");
      }
    }
    box.push('<div class="code-frame-line">' + esc("+" + "-".repeat(boxWidth - 2) + "+") + "</div></div>");
    box.push(B("[kodu kopyala]", "code:copy", ' data-code="' + esc(code) + '" aria-label="Python kodunu kopyala"'));
    if (codeRun && typeof codeRun === "object") {
      const ok = codeRun.ok === true;
      box.push('<span class="code-badge ' + (ok ? "ok" : "err") + '">' +
        (ok ? "sandbox'ta çalıştırıldı ✓" : "doğrulanamadı ✗") + "</span>");
      const output = [codeRun.stdout, codeRun.stderr].filter((value) => typeof value === "string" && value.trim())
        .map((value) => value.slice(0, 1200)).join("\n");
      const attempts = Array.isArray(codeRun.attempt_results) ? codeRun.attempt_results : [];
      const lastAttempt = attempts.length ? attempts[attempts.length - 1] : null;
      const shortOutput = output || (lastAttempt && lastAttempt.error) || "çıktı yok";
      box.push('<details class="code-run-details"><summary>çalıştırma çıktısı / hata</summary><pre>' +
        esc(shortOutput.slice(0, 1600)) + "</pre></details>");
    }
    const before = content.slice(0, match.index).trim();
    const after = content.slice(match.index + match[0].length).trim();
    return {html: (before ? '<div class="code-context">' + esc(before) + "</div>" : "") + box.join("") +
      (after ? '<div class="code-context">' + esc(after) + "</div>" : ""), code};
  }

  function buildRightColumn() {
    const R = appState.R;
    const bw = Math.max(24, R - 4); // '.---.' toplam bw+2; başında ' ' ve sonunda ' ' ile <= R
    const innerBw = bw - 2; // '| ' + text + ' |' → bw+2 toplam; metin alanı bw-2
    const rows = [];

    if (!appState.messages.length) {
      const hint1 = "Bir mesaj yazip Enter'a bas (veya 'Urania, 12*7 kac?' dene).";
      rows.push(["", 0]);
      for (const l of wrapText(hint1, bw)) {
        rows.push([" " + '<span class="m">' + esc(l) + "</span>", 1 + visLen(l)]);
      }
      const greeting = "Uzmanlar: " + expertStatusSummary();
      for (const l of wrapText(greeting, bw)) {
        rows.push([" " + '<span class="m">' + esc(l) + "</span>", 1 + visLen(l)]);
      }
      return rows;
    }

    for (const m of appState.messages) {
      if (m.role === "user") {
        const ts = fmtTime(m.created_at) || "simdi";
        const dots = Math.max(2, bw + 2 - 4 - visLen(ts) - 1);
        const hdr = "sen " + ".".repeat(dots) + " " + ts;
        rows.push([" " + F(hdr), 1 + visLen(hdr)]);
      } else {
        const spk = m.speaker || "Nyx";
        const role = roleForSpeaker(m.speaker_key, spk);
        let badgeTxt = "";
        let badgeCls = "";
        if (m._streaming) {
          badgeTxt = "yaziyor...";
          badgeCls = "m";
        } else if (m.status && STATUS_BADGES[m.status]) {
          badgeTxt = STATUS_BADGES[m.status].text;
          badgeCls = STATUS_BADGES[m.status].cls;
        }
        if (!m._streaming && m.code_run && typeof m.code_run === "object") {
          badgeTxt = m.code_run.ok === true ? "sandbox'ta çalıştırıldı ✓" : "doğrulanamadı ✗";
          badgeCls = m.code_run.ok === true ? "ok" : "err";
        }
        const leftPlain = "[" + spk + "] ~ " + role;
        const rightPlain = badgeTxt ? " " + badgeTxt : "";
        const dots = Math.max(2, bw + 2 - visLen(leftPlain) - visLen(rightPlain) - 1);
        const hdrHtml =
          ' <span class="n">[' +
          esc(spk) +
          "]</span>" +
          F(" ~ " + role + " " + ".".repeat(dots)) +
          (badgeTxt ? ' <span class="' + badgeCls + '">' + esc(badgeTxt) + "</span>" : "");
        rows.push([hdrHtml, 1 + visLen(leftPlain) + 1 + dots + visLen(rightPlain)]);
        if (Array.isArray(m.tools) && m.tools.length) {
          const toolText = "araclar: " + m.tools.join(", ");
          for (const line of wrapText(toolText, innerBw)) {
            rows.push([" " + '<span class="tool">' + esc(line) + "</span>", 1 + visLen(line)]);
          }
        }
      }

      const topEdge = "." + "-".repeat(bw) + ".";
      const botEdge = "'" + "-".repeat(bw) + "'";
      rows.push([" " + F(topEdge), 1 + visLen(topEdge)]);

      const bodyText = m._error
        ? "[HATA] " + m._error
        : (m.content || "") + (m._streaming ? "_" : "");
      const codeBlock = m.role === "assistant" && !m._streaming && !m._error
        ? renderCodeBlock(bodyText, m.code_run, innerBw) : null;
      const wrapped = codeBlock ? null : wrapText(bodyText, innerBw);
      if (codeBlock) {
        rows.push([" " + codeBlock.html, 1 + innerBw]);
      } else for (const wl of wrapped) {
        const padded = padRight(wl, innerBw);
        let textHtml;
        if (m._error) {
          textHtml = '<span class="err">' + esc(padded) + "</span>";
        } else if (m._replaced) {
          textHtml = '<span class="flash">' + esc(padded) + "</span>";
        } else {
          textHtml = esc(padded);
        }
        rows.push([" " + F("| ") + textHtml + F(" |"), 1 + 2 + innerBw + 2]);
      }

      rows.push([" " + F(botEdge), 1 + visLen(botEdge)]);
      if (m.role === "assistant" && m.id && !m._streaming) {
        const saved = m.feedback;
        const note = saved ? "" : (appState.feedbackDrafts[m.id] || "");
        const feedbackText = saved
          ? "geri bildirim: " + (saved.rating === "up" ? "👍" : "👎") + (saved.note ? " · not kaydedildi" : "")
          : "geri bildirim: " +
            B("[👍]", "message:feedback", ' data-id="' + esc(m.id) + '" data-rating="up" aria-label="Yanit olumlu"') + " " +
            B("[👎]", "message:feedback", ' data-id="' + esc(m.id) + '" data-rating="down" aria-label="Yanit olumsuz"') + " " +
            '<label class="sr-only" for="feedback-note-' + esc(m.id) + '">Istege bagli kisa geri bildirim notu</label>' +
            '<input id="feedback-note-' + esc(m.id) + '" class="ascii-input" type="text" data-feedback-note="' +
            esc(m.id) + '" aria-label="Istege bagli geri bildirim notu" maxlength="500" value="' + esc(note) +
            '" placeholder="istege bagli not" data-width-ch="20">';
        const feedbackWidth = visLen(feedbackText.replace(/<[^>]*>/g, ""));
        rows.push([" " + feedbackText, Math.min(innerBw + 1, feedbackWidth + 1)]);
        const queued = appState.research.queued[m.id];
        const researchText = queued
          ? "Pandora: " + esc(queued.id) + " (" + esc(queued.status) + ")"
          : B("[araştır]", "message:research", ' data-id="' + esc(m.id) + '" aria-label="Bu soruyu Pandora ile araştır"');
        rows.push([" " + researchText, Math.min(innerBw + 1, visLen(researchText.replace(/<[^>]*>/g, "")) + 1)]);
      }
    }

    return rows;
  }

  // ------------------------------------------------------------------ ana gövde, yazma satırı ve durum çubuğu
  function renderBody() {
    const L = appState.L;
    const R = appState.R;
    const lc = buildLeftColumn();
    const rc = buildRightColumn();
    const minH = 12;
    const H = Math.max(minH, lc.length, rc.length);
    const lines = [];

    for (let i = 0; i < H; i++) {
      const a = lc[i] || ["", 0];
      const b = rc[i] || ["", 0];
      const padA = Math.max(0, L - 2 - a[1]);
      const padB = Math.max(0, R - b[1]);
      lines.push(F("| ") + a[0] + " ".repeat(padA) + F(" |") + b[0] + " ".repeat(padB) + F("|"));
    }

    const filterHadFocus = document.activeElement && document.activeElement.id === "chat-filter";
    const filterSelection = filterHadFocus ? document.activeElement.selectionStart : null;
    const wasAtBottom = bodyEl.scrollHeight - bodyEl.scrollTop - bodyEl.clientHeight < 40;
    bodyEl.replaceChildren();
    appendSafeMarkup(bodyEl, lines.join("\n"));
    if (wasAtBottom) {
      bodyEl.scrollTop = bodyEl.scrollHeight;
    }
    if (filterHadFocus) {
      const filterInput = document.getElementById("chat-filter");
      if (filterInput) {
        filterInput.focus();
        if (filterSelection !== null) filterInput.setSelectionRange(filterSelection, filterSelection);
      }
    }

    midSepEl.replaceChildren();
    appendSafeMarkup(midSepEl, F("+" + "-".repeat(L) + "+" + "-".repeat(R) + "+"));
  }

  function renderInputRow() {
    const W = appState.W;
    const sendLabel = appState.streaming ? "[ Durdur ]" : "[ Gonder >> ]";
    sendBtn.textContent = sendLabel;
    // '| ' (2) + '> ' (2) + input + '  ' (2) + sendLabel + ' |' (2) = W
    const overhead = 2 + 2 + 2 + visLen(sendLabel) + 2;
    const inpCh = Math.max(12, W - overhead);
    inpEl.style.width = inpCh + "ch";
    inpGapEl.textContent = "  ";
    inpTailEl.textContent = " |";
  }

  function renderFooter() {
    const W = appState.W;
    const st = appState.stats || {};
    const inner = W - 2;
    const spk = appState.activeSpeaker || "Nyx";
    const memCount = Number(st.mnemosyne_records || 0);
    const modelName = String(st.model || "demo").trim() || "demo";
    const tokS = Number(st.tok_s_last || st.avg_tok_s || 0);
    const speedPct = Math.min(100, Math.round((tokS / 100) * 100));
    const speedBar = asciiBar(speedPct, 10);
    const expertLabel = "uzmanlar: " + expertStatusSummary();

    const segs = [
      { html: ' aktif <span class="n">[' + esc(spk) + "]</span> ", plain: " aktif [" + spk + "] " },
      { html: " " + esc(expertLabel) + " ", plain: " " + expertLabel + " " },
      { html: " Mnemosyne " + esc(memCount) + " kayit ", plain: " Mnemosyne " + memCount + " kayit " },
      { html: " model: " + esc(modelName) + " ", plain: " model: " + modelName + " " },
      { html: " " + esc(tokS.toFixed(1)) + " tok/s " + esc(speedBar) + " ", plain: " " + tokS.toFixed(1) + " tok/s " + speedBar + " " },
    ];
    if (appState.research.unseen > 0) {
      const last = appState.research.last;
      const txt = " Pandora: " + appState.research.unseen + " araştırma bitti" +
        (last ? " (" + last.id + " " + (last.status === "verified" ? "doğrulandı" : "doğrulanamadı") + ")" : "") + " ";
      segs.push({ html: '<span class="ok">' + esc(txt) + "</span>", plain: txt });
    }

    // Alanları '~' ile kesmeden satırlara sığdır; tek satıra sığmazsa yeni satıra sar.
    const rowLines = [];
    let curHtml = "";
    let curLen = 0;

    function flushRow() {
      if (curLen > 0) {
        const pad = Math.max(0, inner - curLen);
        rowLines.push(F("|") + curHtml + " ".repeat(pad) + F("|"));
        curHtml = "";
        curLen = 0;
      }
    }

    for (const seg of segs) {
      const segLen = visLen(seg.plain);
      if (segLen > inner) {
        flushRow();
        for (const wl of wrapText(seg.plain.trim(), Math.max(8, inner - 2))) {
          const lineTxt = " " + wl + " ";
          const pad = Math.max(0, inner - visLen(lineTxt));
          rowLines.push(F("|") + esc(lineTxt) + " ".repeat(pad) + F("|"));
        }
        continue;
      }
      const sepLen = curLen > 0 ? 1 : 0;
      if (curLen > 0 && curLen + sepLen + segLen > inner) {
        flushRow();
      }
      if (curLen > 0) {
        curHtml += F("|");
        curLen += 1;
      }
      curHtml += seg.html;
      curLen += segLen;
    }
    flushRow();

    const border = F("+" + "=".repeat(W - 2) + "+");
    footEl.replaceChildren();
    appendSafeMarkup(footEl, border + "\n" + rowLines.join("\n") + "\n" + border);
  }

  function renderAll() {
    renderHeader();
    renderPanel();
    renderBody();
    renderInputRow();
    renderFooter();
  }

  // ------------------------------------------------------------------ veri yükleme ve eylemler
  async function refreshStats() {
    try {
      const st = await api.getStats();
      if (st && typeof st === "object") {
        appState.stats = st;
        const ready = readyExpertNames();
        appState.bannerNote = (IS_MOCK ? "mock=1 · " : "") + "hazir uzmanlar: " + (ready.join(", ") || "yok");
      }
    } catch (_err) {
      // durum çubuğu son değerini korur
    }
  }

  async function refreshSettings() {
    try {
      const cfg = await api.getSettings();
      if (cfg && typeof cfg === "object") {
        appState.settings = Object.assign({}, appState.settings, cfg);
      }
    } catch (_err) {
      // varsayılanlar korunur
    }
  }

  async function refreshMemory(query) {
    if (query !== undefined) appState.memoryQuery = String(query);
    try {
      const kindInput = document.getElementById("memory-kind");
      if (kindInput) appState.memoryKind = kindInput.value.trim();
      const result = await api.getMemory(appState.memoryQuery, 30, appState.memoryKind, appState.memoryNamespace);
      appState.memoryRecords = Array.isArray(result && result.records) ? result.records : [];
      appState.panelError = null;
    } catch (err) {
      appState.memoryRecords = [];
      appState.panelError = "bellek yuklenemedi: " + err.message;
    }
    renderPanel();
  }

  async function refreshResearch() {
    try {
      const result = await api.getResearch();
      appState.researchEntries = Array.isArray(result && result.entries) ? result.entries : [];
      if (appState.researchSelectedId) {
        const selected = await api.getResearchEntry(appState.researchSelectedId);
        appState.researchDetail = selected && selected.entry ? selected.entry : null;
      }
      appState.panelError = null;
    } catch (err) {
      appState.researchEntries = [];
      appState.researchDetail = null;
      appState.panelError = "arastirma gunlugu yuklenemedi: " + err.message;
    }
    renderPanel();
  }

  async function openResearchDetail(id) {
    try {
      const result = await api.getResearchEntry(id);
      appState.researchSelectedId = id;
      appState.researchDetail = result && result.entry ? result.entry : null;
      appState.panelError = null;
    } catch (err) {
      appState.researchDetail = null;
      appState.panelError = "arastirma kaydi acilamadi: " + err.message;
    }
    renderPanel();
  }

  async function refreshCuriosity() {
    try {
      appState.curiosity = await api.getCuriosity();
      appState.panelError = null;
    } catch (err) {
      appState.curiosity = { enabled: false, stats: null, items: [], parked: [], logs: [] };
      appState.panelError = "Pandora kuyrugu yuklenemedi: " + err.message;
    }
    renderPanel();
  }

  async function refreshEducation() {
    try {
      const [runData, expertData] = await Promise.all([api.getRuns(), api.getExperts()]);
      appState.runs = Array.isArray(runData && runData.runs) ? runData.runs : [];
      appState.experts = Array.isArray(expertData && expertData.experts) ? expertData.experts : [];
      if (!appState.runs.some((run) => run.name === appState.selectedRun)) {
        appState.selectedRun = appState.runs.length ? appState.runs[0].name : null;
      }
      appState.runSeries = appState.selectedRun ? await api.getRunSeries(appState.selectedRun) : null;
      appState.panelError = null;
    } catch (err) {
      appState.runs = [];
      appState.experts = [];
      appState.runSeries = null;
      appState.panelError = "egitim verisi yuklenemedi: " + err.message;
    }
    renderPanel();
  }

  function resetHumanEvalDraft() {
    appState.humanEvalDraft = { fluency_a: "", accuracy_a: "", fluency_b: "", accuracy_b: "", preference: "", note: "" };
  }

  function captureHumanEvalDraft() {
    for (const [key, id] of [["fluency_a", "human-score-fluency-a"], ["accuracy_a", "human-score-accuracy-a"],
      ["fluency_b", "human-score-fluency-b"], ["accuracy_b", "human-score-accuracy-b"], ["note", "human-eval-note"]]) {
      const input = document.getElementById(id);
      if (input) appState.humanEvalDraft[key] = input.value;
    }
  }

  async function refreshHumanEval(sessionId) {
    try {
      const result = await api.getHumanEval(sessionId || appState.humanEvalSessionId);
      appState.humanEval = result;
      appState.humanEvalSessionId = result.session ? result.session.id : null;
      appState.panelError = null;
    } catch (err) {
      appState.panelError = "degerlendirme yuklenemedi: " + err.message;
    }
    renderPanel();
  }

  async function refreshSftPilot(preferredId) {
    try {
      const result = await api.getSftPilot();
      appState.sftPilot = result || { records: [], summary: {}, category_quota: {} };
      const rows = Array.isArray(appState.sftPilot.records) ? appState.sftPilot.records : [];
      const wanted = preferredId || (rows[appState.sftPilotIndex] && rows[appState.sftPilotIndex].id);
      const found = rows.findIndex((row) => row.id === wanted);
      appState.sftPilotIndex = found >= 0 ? found : Math.max(0, rows.findIndex((row) => row.review_status === "beklemede"));
      appState.panelError = null;
    } catch (err) {
      appState.panelError = "SFT pilot yuklenemedi: " + err.message;
    }
    renderPanel();
  }

  async function refreshSftBatches() {
    try {
      const result = await api.getSftBatches();
      appState.sftBatches = result && Array.isArray(result.batches) ? result.batches : [];
      appState.sftBatchIndex = Math.min(appState.sftBatchIndex, Math.max(0, appState.sftBatches.length - 1));
      appState.sftBatchSampleIndex = 0;
      appState.panelError = null;
    } catch (err) {
      appState.panelError = "SFT partileri yuklenemedi: " + err.message;
    }
    renderPanel();
  }

  function captureSftBatchDraft() {
    const reviewer = document.getElementById("sft-batch-reviewer");
    const note = document.getElementById("sft-batch-note");
    if (reviewer) appState.sftBatchDraft.reviewer = reviewer.value;
    if (note) appState.sftBatchDraft.note = note.value;
  }

  async function updateSftBatch(action) {
    captureSftBatchDraft();
    const batch = (appState.sftBatches || [])[appState.sftBatchIndex];
    if (!batch || !batch.manifest) return;
    try {
      await api.updateSftBatch(batch.manifest.batch_id, { action, reviewer: appState.sftBatchDraft.reviewer,
        note: appState.sftBatchDraft.note });
      appState.panelNotice = action === "approve" ? "SFT partisi orneklem onayiyla onaylandi." : "SFT partisi reddedildi.";
      appState.sftBatchDraft.note = "";
      await refreshSftBatches();
      await refreshSftPilot();
    } catch (err) {
      appState.panelError = "SFT parti karari kaydedilemedi: " + err.message;
      renderPanel();
    }
  }

  function captureSftPilotDraft() {
    const reviewer = document.getElementById("sft-reviewer");
    const note = document.getElementById("sft-note");
    if (reviewer) appState.sftPilotDraft.onaylayan = reviewer.value;
    if (note) appState.sftPilotDraft.note = note.value;
    const record = (appState.sftPilot.records || [])[appState.sftPilotIndex];
    (record && record.messages || []).forEach((_message, index) => {
      const input = document.getElementById("sft-message-" + index);
      if (input) appState.sftPilotDraft.messages[index] = input.value;
    });
  }

  async function updateSftPilot(action, messageIndex) {
    captureSftPilotDraft();
    const record = (appState.sftPilot.records || [])[appState.sftPilotIndex];
    if (!record) return;
    const payload = { action: action, onaylayan: appState.sftPilotDraft.onaylayan || "",
      note: appState.sftPilotDraft.note || "" };
    if (action === "edit") {
      const index = Number(messageIndex);
      payload.message_index = index;
      payload.content = appState.sftPilotDraft.messages[index];
      if (!payload.content || !payload.content.trim()) {
        appState.panelError = "Mesaj metni bos olamaz."; renderPanel(); return;
      }
    }
    try {
      const result = await api.updateSftPilot(record.id, payload);
      appState.sftPilot = result.payload;
      const rows = appState.sftPilot.records || [];
      const currentIndex = rows.findIndex((row) => row.id === record.id);
      if (action === "approve" || action === "reject") {
        const nextPending = rows.findIndex((row, index) => index > currentIndex && row.review_status === "beklemede");
        appState.sftPilotIndex = nextPending >= 0 ? nextPending : Math.min(currentIndex + 1, Math.max(0, rows.length - 1));
        appState.sftPilotDraft = { onaylayan: appState.sftPilotDraft.onaylayan, note: "", messages: {} };
      } else if (action === "edit") {
        appState.sftPilotDraft.messages = {};
        appState.sftPilotDraft.note = "";
      } else if (action === "note") appState.sftPilotDraft.note = "";
      appState.panelError = null;
    } catch (err) {
      appState.panelError = "SFT kaydi yazilamadi: " + err.message;
    }
    renderPanel();
  }

  function reviewPoolRows(payload) {
    if (Array.isArray(payload)) return payload;
    if (payload && Array.isArray(payload.records)) return payload.records;
    if (payload && Array.isArray(payload.items)) return payload.items;
    return [];
  }

  async function refreshReviewPool(preferredId) {
    try {
      const rows = reviewPoolRows(await api.getReviewPool());
      const wanted = preferredId || (rows[appState.reviewPoolIndex] && rows[appState.reviewPoolIndex].id);
      appState.reviewPool = rows;
      const found = rows.findIndex((row) => row.id === wanted);
      appState.reviewPoolIndex = found >= 0 ? found : Math.max(0, rows.findIndex((row) => row.durum === "beklemede"));
      appState.reviewPoolDraft = { note: "", messages: {} };
      appState.panelError = null;
    } catch (err) {
      appState.panelError = "inceleme havuzu yuklenemedi: " + err.message;
    }
    renderPanel();
  }

  function captureReviewPoolDraft() {
    const note = document.getElementById("review-pool-note");
    if (note) appState.reviewPoolDraft.note = note.value;
    const record = (appState.reviewPool || [])[appState.reviewPoolIndex];
    (record && record.messages || []).forEach((_message, index) => {
      const input = document.getElementById("review-pool-message-" + index);
      if (input) appState.reviewPoolDraft.messages[index] = input.value;
    });
  }

  async function updateReviewPool(action, messageIndex) {
    captureReviewPoolDraft();
    const record = (appState.reviewPool || [])[appState.reviewPoolIndex];
    if (!record) return;
    let changes;
    if (action === "approve") changes = { durum: "onayli", not: appState.reviewPoolDraft.note || "" };
    else if (action === "reject") changes = { durum: "reddedildi", not: appState.reviewPoolDraft.note || "" };
    else if (action === "note") changes = { durum: record.durum || "beklemede", not: appState.reviewPoolDraft.note || "" };
    else {
      const index = Number(messageIndex);
      const content = appState.reviewPoolDraft.messages[index];
      if (!Number.isInteger(index) || !Array.isArray(record.messages) || index < 0 || index >= record.messages.length ||
          !content || !content.trim()) {
        appState.panelError = "Mesaj sirasi ve bos olmayan icerik gerekli.";
        renderPanel();
        return;
      }
      const messages = record.messages.map((message, i) => Object.assign({}, message,
        i === index ? { content: content.trim() } : {}));
      changes = { durum: "beklemede", messages: messages, not: appState.reviewPoolDraft.note || "" };
    }
    try {
      await api.updateReviewPool(record.id, changes);
      await refreshReviewPool(record.id);
    } catch (err) {
      appState.panelError = "inceleme kaydi yazilamadi: " + err.message;
      renderPanel();
    }
  }

  function reviewPoolToSftPilot(records) {
    const categories = new Set(["gundelik", "soru-cevap", "bilmiyorum", "cok-turlu", "aciklama-isteme",
      "mantik", "matematik-aciklama", "talimat", "hata-duzeltme", "baglam-hatirlama", "deyim"]);
    const authorKinds = new Set(["insan", "ogretmen", "model-taslak", "programatik"]);
    return records.filter((record) => record.durum === "onayli").map((record) => {
      const category = record.kategori || record.kaynak_turu;
      if (!categories.has(category)) {
        throw new Error("SFT aktarimi icin kayit " + record.id + " gecerli kategori (kategori/kaynak_turu) icermeli.");
      }
      if (!Array.isArray(record.messages) || !record.messages.length || typeof record.kaynak !== "string") {
        throw new Error("SFT aktarimi icin kayit " + record.id + " messages ve kaynak icermeli.");
      }
      const author = authorKinds.has(record.yazar_turu) ? record.yazar_turu : "model-taslak";
      return { id: String(record.id), kategori: category, messages: record.messages.map((message) => ({
        role: String(message.role), content: String(message.content),
      })), kaynak: record.kaynak, lisans: String(record.lisans || "bilinmiyor"), yazar_turu: author,
      // Bu paneldeki insan onayı SFT'ye aktarım için PII temizliğini de onaylar.
      kisisel_veri_temizlendi: true, insan_onayi: true,
      ...(record.duzenleme_gecmisi ? { duzenleme_gecmisi: record.duzenleme_gecmisi } : {}) };
    });
  }

  async function exportReviewPoolAsSftPilot() {
    try {
      const approved = reviewPoolToSftPilot(appState.reviewPool || []);
      if (!approved.length) throw new Error("Indirilecek onayli kayit yok.");
      const body = approved.map((record) => JSON.stringify(record)).join("\n") + "\n";
      const blob = new Blob([body], { type: "application/x-ndjson;charset=utf-8" });
      const stamp = new Date().toISOString().replace(/[-:]/g, "").replace(/\.\d+Z$/, "Z");
      const filename = "review_" + stamp + ".jsonl";
      if (typeof window.showSaveFilePicker === "function") {
        const handle = await window.showSaveFilePicker({ suggestedName: filename,
          types: [{ description: "SFT pilot JSONL", accept: { "application/x-ndjson": [".jsonl"] } }] });
        const writable = await handle.createWritable();
        await writable.write(blob);
        await writable.close();
      } else {
        const link = document.createElement("a");
        link.href = URL.createObjectURL(blob);
        link.download = filename;
        document.body.appendChild(link);
        link.click();
        URL.revokeObjectURL(link.href);
        link.remove();
      }
      appState.panelError = null;
    } catch (err) {
      appState.panelError = "SFT JSONL aktarimi yapilamadi: " + err.message;
    }
    renderPanel();
  }

  async function loadMessages(chatId) {
    if (!chatId) {
      appState.messages = [];
      renderAll();
      return;
    }
    try {
      const list = await api.getMessages(chatId);
      appState.messages = Array.isArray(list)
        ? list.map((m) => Object.assign({ status: null }, m))
        : [];
      const lastAssist = appState.messages.slice().reverse().find((m) => m.role === "assistant" && m.speaker);
      appState.activeSpeaker = lastAssist ? lastAssist.speaker : "Nyx";
      appState.bannerErr = null;
    } catch (err) {
      appState.bannerErr = "mesajlar yuklenemedi (" + err.message + ")";
    }
    renderAll();
  }

  function startResearchPolling() {
    // Pandora bildirimleri: arka plan işçisi araştırmayı bitirince rozet (alt çubuk) + kuyruğa alınan mesajın durumu
    async function poll() {
      try {
        const r = await api.researchNotifications(appState.research.since);
        appState.research.enabled = r.enabled !== false;
        const events = Array.isArray(r.events) ? r.events : [];
        if (events.length) {
          appState.research.unseen += events.length;
          appState.research.last = events[events.length - 1];
          appState.research.since = Math.max.apply(null, events.map((e) => Number(e.time || 0)).concat([appState.research.since]));
          for (const key of Object.keys(appState.research.queued)) {
            const ev = events.find((e) => e.id === appState.research.queued[key].id);
            if (ev) appState.research.queued[key].status = ev.status;
          }
          renderAll();
        }
      } catch (_e) {
        /* bildirim hatası sohbeti engellemez */
      }
      if (appState.research.enabled) setTimeout(poll, 5000);
    }
    setTimeout(poll, 3000);
  }

  async function initApp() {
    measureGeometry();
    renderAll();
    try {
      const [chats] = await Promise.all([api.listChats(), refreshStats(), refreshSettings()]);
      appState.chats = Array.isArray(chats) ? chats : [];
      if (!appState.chats.length) {
        const created = await api.createChat("Yeni sohbet");
        appState.chats = [created];
      }
      appState.currentChatId = appState.chats[0].id;
      appState.bannerErr = null;
      await loadMessages(appState.currentChatId);
      startResearchPolling();
    } catch (err) {
      appState.bannerErr = "sunucuya ulasilamadi — gelistirme icin ?mock=1 deneyin (" + err.message + ")";
      renderAll();
    }
  }

  async function handleNewChat() {
    if (appState.streaming) return;
    try {
      const c = await api.createChat("Yeni sohbet");
      appState.chats.unshift(c);
      appState.currentChatId = c.id;
      appState.messages = [];
      appState.renamingChatId = null;
      appState.bannerErr = null;
      await refreshStats();
      renderAll();
      inpEl.focus();
    } catch (err) {
      appState.bannerErr = "yeni sohbet acilamadi (" + err.message + ")";
      renderAll();
    }
  }

  async function handleDeleteChat(id) {
    if (appState.streaming || !id) return;
    try {
      await api.deleteChat(id);
      appState.chats = appState.chats.filter((c) => c.id !== id);
      if (!appState.chats.length) {
        const fresh = await api.createChat("Yeni sohbet");
        appState.chats = [fresh];
      }
      appState.currentChatId = appState.chats[0].id;
      appState.renamingChatId = null;
      await Promise.all([loadMessages(appState.currentChatId), refreshStats()]);
    } catch (err) {
      appState.bannerErr = "sohbet silinemedi (" + err.message + ")";
      renderAll();
    }
  }

  function startRename(id) {
    const c = appState.chats.find((x) => x.id === id);
    if (!c) return;
    appState.renamingChatId = id;
    appState.renameDraft = c.title || "";
    renderBody();
    const rInp = document.getElementById("rename-inp");
    if (rInp) {
      rInp.focus();
      rInp.select();
    }
  }

  async function commitRename() {
    const id = appState.renamingChatId;
    if (!id) return;
    const rInp = document.getElementById("rename-inp");
    const nextTitle = (rInp ? rInp.value : appState.renameDraft).trim();
    appState.renamingChatId = null;
    if (!nextTitle) {
      renderBody();
      return;
    }
    try {
      const updated = await api.renameChat(id, nextTitle);
      const c = appState.chats.find((x) => x.id === id);
      if (c) c.title = updated.title || nextTitle;
      appState.bannerErr = null;
    } catch (err) {
      appState.bannerErr = "yeniden adlandirma basarisiz (" + err.message + ")";
    }
    renderAll();
  }

  async function handleSend() {
    if (appState.streaming) {
      if (appState.abortCtrl) appState.abortCtrl.abort();
      appState.streaming = false;
      renderAll();
      return;
    }
    const text = inpEl.value.trim();
    if (!text) return;

    if (!appState.currentChatId) {
      await handleNewChat();
      if (!appState.currentChatId) return;
    }

    inpEl.value = "";
    const userMsg = { role: "user", content: text, created_at: new Date().toISOString() };
    const assistMsg = {
      role: "assistant",
      content: "",
      speaker: "Nyx",
      speaker_key: "brain",
      verified: null,
      status: null,
      route: [],
      created_at: new Date().toISOString(),
      _streaming: true,
    };
    appState.messages.push(userMsg, assistMsg);
    appState.streaming = true;
    appState.abortCtrl = new AbortController();
    appState.bannerErr = null;
    renderAll();

    try {
      await api.streamMessage(
        appState.currentChatId,
        text,
        {
          onMeta(meta) {
            if (meta.speaker) assistMsg.speaker = meta.speaker;
            if (meta.speaker_key) assistMsg.speaker_key = meta.speaker_key;
            if (Array.isArray(meta.route)) assistMsg.route = meta.route;
            if ("verified" in meta) assistMsg.verified = meta.verified;
            if ("status" in meta) assistMsg.status = meta.status;
            if (Array.isArray(meta.tools)) assistMsg.tools = meta.tools;
            if (meta.code_run && typeof meta.code_run === "object") assistMsg.code_run = meta.code_run;
            appState.activeSpeaker = assistMsg.speaker || "Nyx";
            renderBody();
            renderFooter();
          },
          onToken(tok) {
            const piece = typeof tok === "string" ? tok : tok && tok.text != null ? String(tok.text) : "";
            assistMsg.content += piece;
            renderBody();
          },
          onReplace(rep) {
            const nextText = typeof rep === "string" ? rep : rep && rep.text != null ? String(rep.text) : "";
            assistMsg.content = nextText;
            assistMsg._replaced = true;
            renderBody();
            if (assistMsg._flashTimer) clearTimeout(assistMsg._flashTimer);
            assistMsg._flashTimer = setTimeout(() => {
              assistMsg._replaced = false;
              assistMsg._flashTimer = null;
              renderBody();
            }, 450);
          },
          onFinal(meta) {
            if (meta && meta.speaker) assistMsg.speaker = meta.speaker;
            if (meta && meta.speaker_key) assistMsg.speaker_key = meta.speaker_key;
            if (meta && Array.isArray(meta.route)) assistMsg.route = meta.route;
            if (meta && "verified" in meta) assistMsg.verified = meta.verified;
            if (meta && "status" in meta) assistMsg.status = meta.status;
            if (meta && Array.isArray(meta.tools)) assistMsg.tools = meta.tools;
            if (meta && meta.code_run && typeof meta.code_run === "object") assistMsg.code_run = meta.code_run;
            assistMsg._streaming = false;
            appState.activeSpeaker = assistMsg.speaker || "Nyx";
            renderBody();
            renderFooter();
          },
          onDone(done) {
            assistMsg._streaming = false;
            if (done && done.message_id) assistMsg.id = done.message_id;
            if (done && done.tok_s != null) appState.stats.tok_s_last = done.tok_s;
          },
          onError(errObj) {
            assistMsg._streaming = false;
            assistMsg._error = (errObj && errObj.message) || "bilinmeyen akis hatasi";
          },
        },
        appState.abortCtrl.signal
      );
    } catch (err) {
      if (err.name !== "AbortError") {
        assistMsg._streaming = false;
        assistMsg._error = err.message || String(err);
      }
    } finally {
      assistMsg._streaming = false;
      appState.streaming = false;
      appState.abortCtrl = null;
      try {
        const [chats] = await Promise.all([api.listChats(), refreshStats()]);
        if (Array.isArray(chats) && chats.length) appState.chats = chats;
        if (appState.activePanel === "memory") await refreshMemory();
        if (appState.activePanel === "curiosity") await refreshCuriosity();
      } catch (_err) {
        // yoksay
      }
      renderAll();
    }
  }

  // ------------------------------------------------------------------ olay dinleyicileri
  nxEl.addEventListener("click", async (ev) => {
    const btn = ev.target.closest("button[data-action]");
    if (!btn) return;
    const action = btn.dataset.action;
    const id = btn.dataset.id;

    if (action === "code:copy") {
      const code = btn.dataset.code || "";
      try {
        if (navigator.clipboard && navigator.clipboard.writeText) await navigator.clipboard.writeText(code);
        else {
          const field = document.createElement("textarea");
          field.value = code; field.setAttribute("readonly", ""); document.body.appendChild(field);
          field.select(); document.execCommand("copy"); field.remove();
        }
        appState.bannerErr = null;
      } catch (_err) { appState.bannerErr = "kod panoya kopyalanamadi"; }
      renderFooter();
      return;
    }

    if (action === "message:research") {
      const idx = appState.messages.findIndex((item) => item.id === id && item.role === "assistant");
      const question = idx > 0 ? appState.messages.slice(0, idx).reverse().find((item) => item.role === "user") : null;
      if (!question) return;
      try {
        const info = await api.enqueueResearch(question.content);
        appState.research.queued[id] = { id: info.id, status: info.status };
        appState.bannerErr = null;
      } catch (err) {
        appState.bannerErr = "araştırma kuyruğuna alınamadı (" + err.message + ")";
      }
      renderAll();
      return;
    }
    if (action === "message:feedback") {
      const message = appState.messages.find((item) => item.id === id && item.role === "assistant");
      if (!message || !appState.currentChatId) return;
      try {
        const saved = await api.submitFeedback(appState.currentChatId, id, btn.dataset.rating,
          appState.feedbackDrafts[id] || "");
        message.feedback = { rating: saved.rating, note: saved.note || "", approved_for_training: false };
        delete appState.feedbackDrafts[id];
        appState.bannerErr = null;
        await refreshStats();
      } catch (err) {
        appState.bannerErr = "geri bildirim kaydedilemedi (" + err.message + ")";
      }
      renderAll();
    } else if (action === "panel:stats") {
      appState.activePanel = appState.activePanel === "stats" ? null : "stats";
      if (appState.activePanel === "stats") await refreshStats();
      renderAll();
    } else if (action === "panel:settings") {
      appState.activePanel = appState.activePanel === "settings" ? null : "settings";
      appState.panelNotice = null;
      appState.panelError = null;
      if (appState.activePanel === "settings") await refreshSettings();
      renderAll();
    } else if (action === "panel:memory") {
      appState.activePanel = appState.activePanel === "memory" ? null : "memory";
      appState.panelError = null;
      if (appState.activePanel === "memory") await refreshMemory(appState.memoryQuery);
      renderAll();
    } else if (action === "panel:curiosity") {
      appState.activePanel = appState.activePanel === "curiosity" ? null : "curiosity";
      appState.panelError = null;
      if (appState.activePanel === "curiosity") await refreshCuriosity();
      renderAll();
    } else if (action === "panel:research") {
      appState.activePanel = appState.activePanel === "research" ? null : "research";
      appState.panelError = null;
      if (appState.activePanel === "research") await refreshResearch();
      renderAll();
    } else if (action === "panel:education") {
      appState.activePanel = appState.activePanel === "education" ? null : "education";
      appState.panelError = null;
      if (appState.activePanel === "education") await refreshEducation();
      renderAll();
    } else if (action === "panel:human-eval") {
      appState.activePanel = appState.activePanel === "human-eval" ? null : "human-eval";
      appState.panelError = null;
      if (appState.activePanel === "human-eval") await refreshHumanEval();
      renderAll();
    } else if (action === "panel:sft-pilot") {
      appState.activePanel = appState.activePanel === "sft-pilot" ? null : "sft-pilot";
      appState.sftPilotView = "records";
      appState.panelError = null;
      if (appState.activePanel === "sft-pilot") await refreshSftPilot();
      renderAll();
    } else if (action === "panel:review-pool") {
      appState.activePanel = appState.activePanel === "review-pool" ? null : "review-pool";
      appState.panelError = null;
      if (appState.activePanel === "review-pool") await refreshReviewPool();
      renderAll();
    } else if (action === "panel:help") {
      appState.activePanel = appState.activePanel === "help" ? null : "help";
      renderAll();
    } else if (action === "panel:donate" && appState.currentChatId) {
      appState.activePanel = appState.activePanel === "donate" ? null : "donate";
      appState.donationConsent = false;
      appState.donationResult = null;
      appState.panelError = null;
      renderAll();
    } else if (action === "panel:export" && appState.currentChatId) {
      appState.activePanel = appState.activePanel === "export" ? null : "export";
      renderAll();
    } else if (action === "panel:close") {
      appState.activePanel = null;
      appState.panelNotice = null;
      appState.panelError = null;
      renderAll();
    } else if (action === "stats:refresh") {
      await refreshStats();
      renderAll();
    } else if (action === "memory:refresh") {
      await refreshMemory();
    } else if (action === "memory:export") {
      window.location.assign("/api/memory/export");
    } else if (action === "memory:wipe") {
      appState.memoryWipeStep = 1;
      appState.memoryWipeToken = null;
      appState.memoryWipeText = "";
      appState.panelError = null;
      renderPanel();
    } else if (action === "memory:wipe-cancel") {
      appState.memoryWipeStep = 0;
      appState.memoryWipeToken = null;
      appState.memoryWipeText = "";
      appState.panelNotice = null;
      appState.panelError = null;
      renderPanel();
    } else if (action === "memory:wipe-prepare") {
      try {
        const prepared = await api.prepareMemoryWipe();
        appState.memoryWipeToken = prepared.confirmation_token;
        appState.memoryWipeStep = 2;
        appState.panelNotice = prepared.warning;
        appState.panelError = null;
      } catch (err) {
        appState.panelError = "silme onayi hazirlanamadi: " + err.message;
      }
      renderPanel();
    } else if (action === "memory:wipe-final") {
      try {
        if (appState.memoryWipeText !== "KULLANICI HAFIZASINI SIL") {
          throw new Error("Onay metnini aynen yazin.");
        }
        if (!appState.memoryWipeToken) throw new Error("Onay belirteci yok; silme adimini yeniden baslatin.");
        await api.wipeMemory(appState.memoryWipeToken, appState.memoryWipeText);
        appState.memoryWipeStep = 0;
        appState.memoryWipeToken = null;
        appState.memoryWipeText = "";
        appState.memoryRecords = [];
        appState.memoryQuery = "";
        appState.memoryKind = "";
        appState.panelNotice = "Kullanici bellegi kalici silindi.";
        await refreshStats();
      } catch (err) {
        appState.panelError = "bellek silinemedi: " + err.message;
      }
      renderAll();
    } else if (action === "memory:search") {
      const search = document.getElementById("memory-query");
      await refreshMemory(search ? search.value : appState.memoryQuery);
    } else if (action === "memory:namespace") {
      appState.memoryNamespace = appState.memoryNamespace === "user" ? "research" : "user";
      await refreshMemory();
    } else if (action === "memory:edit" && id) {
      const record = appState.memoryRecords.find((item) => item.id === id);
      if (record) {
        appState.memoryEditId = id;
        appState.memoryEditText = String(record.text || "");
        appState.memoryEditConfidence = String(record.confidence == null ? 0.25 : record.confidence);
        appState.memoryEditStatus = String(record.verification_status || "dogrulanmadi");
        renderPanel();
      }
    } else if (action === "memory:cancel") {
      appState.memoryEditId = null;
      renderPanel();
    } else if (action === "memory:status") {
      const statuses = ["dogrulanmadi", "dogrulandi", "celiskili", "yanlis"];
      const current = statuses.indexOf(appState.memoryEditStatus);
      appState.memoryEditStatus = statuses[(current + 1) % statuses.length];
      renderPanel();
    } else if (action === "memory:save" && id) {
      const textInput = document.getElementById("memory-edit-text");
      try {
        if (!textInput || !textInput.value.trim()) {
          throw new Error("Bellek metni boş olamaz.");
        }
        await api.patchMemory(id, { text: textInput.value });
        appState.memoryEditId = null;
        await refreshMemory();
      } catch (err) {
        appState.panelError = "kayit duzeltilemedi: " + err.message;
        renderPanel();
      }
    } else if (action === "memory:delete" && id) {
      try {
        await api.deleteMemory(id);
        if (appState.memoryEditId === id) appState.memoryEditId = null;
        await Promise.all([refreshMemory(), refreshStats()]);
        renderAll();
      } catch (err) {
        appState.panelError = "kayit silinemedi: " + err.message;
        renderPanel();
      }
    } else if (action === "curiosity:refresh") {
      await refreshCuriosity();
    } else if (action === "research:refresh") {
      await refreshResearch();
    } else if (action === "research:detail" && id) {
      await openResearchDetail(id);
    } else if (action === "education:refresh") {
      await refreshEducation();
    } else if (action === "education:select" && id) {
      appState.selectedRun = id;
      try {
        appState.runSeries = await api.getRunSeries(id);
        appState.panelError = null;
      } catch (err) {
        appState.runSeries = null;
        appState.panelError = "run serisi yuklenemedi: " + err.message;
      }
      renderPanel();
    } else if (action === "human-eval:refresh") {
      await refreshHumanEval();
    } else if (action === "sft-pilot:refresh") {
      if (appState.sftPilotView === "batches") await refreshSftBatches();
      else await refreshSftPilot();
    } else if (action === "sft-pilot:view") {
      captureSftBatchDraft();
      appState.sftPilotView = appState.sftPilotView === "batches" ? "records" : "batches";
      if (appState.sftPilotView === "batches") await refreshSftBatches();
      else await refreshSftPilot();
    } else if (action === "sft-batch:prev") {
      captureSftBatchDraft();
      appState.sftBatchIndex = Math.max(0, appState.sftBatchIndex - 1);
      appState.sftBatchSampleIndex = 0;
      renderPanel();
    } else if (action === "sft-batch:next") {
      captureSftBatchDraft();
      appState.sftBatchIndex = Math.min((appState.sftBatches || []).length - 1, appState.sftBatchIndex + 1);
      appState.sftBatchSampleIndex = 0;
      renderPanel();
    } else if (action === "sft-batch:sample-prev") {
      appState.sftBatchSampleIndex = Math.max(0, appState.sftBatchSampleIndex - 1);
      renderPanel();
    } else if (action === "sft-batch:sample-next") {
      const batch = (appState.sftBatches || [])[appState.sftBatchIndex];
      appState.sftBatchSampleIndex = Math.min((batch && batch.sample || []).length - 1,
        appState.sftBatchSampleIndex + 1);
      renderPanel();
    } else if (action === "sft-batch:approve") {
      await updateSftBatch("approve");
    } else if (action === "sft-batch:reject") {
      await updateSftBatch("reject");
    } else if (action === "sft-pilot:prev") {
      captureSftPilotDraft();
      appState.sftPilotIndex = Math.max(0, appState.sftPilotIndex - 1);
      appState.sftPilotDraft.messages = {};
      renderPanel();
    } else if (action === "sft-pilot:next") {
      captureSftPilotDraft();
      appState.sftPilotIndex = Math.min((appState.sftPilot.records || []).length - 1, appState.sftPilotIndex + 1);
      appState.sftPilotDraft.messages = {};
      renderPanel();
    } else if (action === "sft-pilot:approve") {
      await updateSftPilot("approve");
    } else if (action === "sft-pilot:reject") {
      await updateSftPilot("reject");
    } else if (action === "sft-pilot:note") {
      await updateSftPilot("note");
    } else if (action === "sft-pilot:edit" && id !== null) {
      await updateSftPilot("edit", id);
    } else if (action === "review-pool:refresh") {
      await refreshReviewPool();
    } else if (action === "review-pool:prev") {
      captureReviewPoolDraft();
      appState.reviewPoolIndex = Math.max(0, appState.reviewPoolIndex - 1);
      appState.reviewPoolDraft = { note: "", messages: {} };
      renderPanel();
    } else if (action === "review-pool:next") {
      captureReviewPoolDraft();
      appState.reviewPoolIndex = Math.min((appState.reviewPool || []).length - 1, appState.reviewPoolIndex + 1);
      appState.reviewPoolDraft = { note: "", messages: {} };
      renderPanel();
    } else if (action === "review-pool:approve") {
      await updateReviewPool("approve");
    } else if (action === "review-pool:reject") {
      await updateReviewPool("reject");
    } else if (action === "review-pool:note") {
      await updateReviewPool("note");
    } else if (action === "review-pool:edit" && id !== null) {
      await updateReviewPool("edit", id);
    } else if (action === "review-pool:export") {
      exportReviewPoolAsSftPilot();
    } else if (action === "human-eval:select" && id) {
      appState.humanEvalSessionId = id;
      resetHumanEvalDraft();
      await refreshHumanEval(id);
    } else if (action === "human-eval:preference" && id) {
      captureHumanEvalDraft();
      appState.humanEvalDraft.preference = id;
      renderPanel();
    } else if (action === "human-eval:import") {
      const fileInput = document.getElementById("human-eval-file");
      const modelInput = document.getElementById("human-eval-model-name");
      const file = fileInput && fileInput.files ? fileInput.files[0] : null;
      if (!file) {
        appState.panelError = "Once CSV veya JSON degerlendirme dosyasi secin.";
        renderPanel();
        return;
      }
      try {
        const result = await api.importHumanEval(file.name, await file.text(), modelInput ? modelInput.value.trim() : "");
        appState.humanEvalSessionId = result.session_id;
        resetHumanEvalDraft();
        await refreshHumanEval(result.session_id);
      } catch (err) {
        appState.panelError = "dosya yuklenemedi: " + err.message;
        renderPanel();
      }
    } else if (action === "human-eval:save") {
      captureHumanEvalDraft();
      const session = appState.humanEval && appState.humanEval.session;
      const sample = appState.humanEval && appState.humanEval.next;
      if (!session || !sample) return;
      const draft = appState.humanEvalDraft;
      const parseScore = (value) => /^\s*[1-5]\s*$/.test(String(value)) ? Number(value) : null;
      const review = { fluency_a: parseScore(draft.fluency_a), accuracy_a: parseScore(draft.accuracy_a), note: draft.note || "" };
      if (session.mode === "pair") {
        review.fluency_b = parseScore(draft.fluency_b);
        review.accuracy_b = parseScore(draft.accuracy_b);
        review.preference = draft.preference;
      }
      if ([review.fluency_a, review.accuracy_a, review.fluency_b, review.accuracy_b].some((value) => value === null) ||
        (session.mode === "pair" && !["a", "b", "tie"].includes(review.preference))) {
        appState.panelError = "Her gorunen cevap icin akicilik ve dogruluk 1–5, karsilastirmada tercih gerekli.";
        renderPanel();
        return;
      }
      try {
        appState.humanEval = await api.saveHumanEvalReview(session.id, sample.item_id, review);
        appState.humanEvalSessionId = session.id;
        resetHumanEvalDraft();
        appState.panelError = null;
        renderPanel();
      } catch (err) {
        appState.panelError = "puan kaydedilemedi: " + err.message;
        renderPanel();
      }
    } else if (action === "set:tool_mode") {
      appState.settings.tool_mode = appState.settings.tool_mode === "arac" ? "aracsiz" : "arac";
      appState.panelNotice = null;
      appState.panelError = null;
      renderPanel();
    } else if (action === "set:temp_dec") {
      appState.settings.temperature = Math.max(0, Number((appState.settings.temperature - 0.1).toFixed(2)));
      appState.panelNotice = null;
      appState.panelError = null;
      renderPanel();
    } else if (action === "set:temp_inc") {
      appState.settings.temperature = Math.min(2, Number((appState.settings.temperature + 0.1).toFixed(2)));
      appState.panelNotice = null;
      appState.panelError = null;
      renderPanel();
    } else if (action === "set:max_dec") {
      appState.settings.max_new = Math.max(16, Number(appState.settings.max_new) - 16);
      appState.panelNotice = null;
      appState.panelError = null;
      renderPanel();
    } else if (action === "set:max_inc") {
      appState.settings.max_new = Math.min(512, Number(appState.settings.max_new) + 16);
      appState.panelNotice = null;
      appState.panelError = null;
      renderPanel();
    } else if (action === "set:memory") {
      appState.settings.memory = !appState.settings.memory;
      appState.panelNotice = null;
      appState.panelError = null;
      renderPanel();
    } else if (action === "set:curiosity") {
      appState.settings.curiosity = !appState.settings.curiosity;
      appState.panelNotice = null;
      appState.panelError = null;
      renderPanel();
    } else if (action === "set:repeat_penalty") {
      appState.settings.repetition_penalty = appState.settings.repetition_penalty > 1 ? 1 : 1.15;
      renderPanel();
    } else if (action === "set:no_repeat") {
      appState.settings.no_repeat_ngram_size = appState.settings.no_repeat_ngram_size ? 0 : 4;
      renderPanel();
    } else if (action === "set:top_p") {
      appState.settings.top_p = appState.settings.top_p < 1 ? 1 : 0.9;
      renderPanel();
    } else if (action === "set:min_new") {
      appState.settings.min_new_tokens = appState.settings.min_new_tokens ? 0 : 8;
      renderPanel();
    } else if (action === "settings:save") {
      try {
        appState.settings = await api.putSettings(appState.settings);
        appState.panelNotice = "Ayarlar kaydedildi.";
        appState.panelError = null;
        appState.bannerErr = null;
      } catch (err) {
        appState.panelNotice = null;
        appState.panelError = "Ayar hatasi: " + err.message;
        appState.bannerErr = "ayarlar kaydedilemedi (" + err.message + ")";
      }
      renderAll();
    } else if (action === "chat:new") {
      await handleNewChat();
    } else if (action === "chat:select" && id) {
      if (id !== appState.currentChatId) {
        appState.currentChatId = id;
        appState.renamingChatId = null;
        await loadMessages(id);
      }
    } else if (action === "chat:rename" && id) {
      startRename(id);
    } else if (action === "chat:delete" && id) {
      await handleDeleteChat(id);
    } else if (action === "donation:consent") {
      appState.donationConsent = !appState.donationConsent;
      renderPanel();
    } else if (action === "donation:submit") {
      if (!appState.currentChatId) return;
      const alias = document.getElementById("donation-alias");
      const topic = document.getElementById("donation-topic");
      appState.donationAlias = alias ? alias.value : appState.donationAlias;
      appState.donationTopic = topic ? topic.value : appState.donationTopic;
      if (!appState.donationConsent) {
        appState.panelError = "Bagis izni vermek icin onay kutusunu secin.";
      } else if (!appState.donationAlias.trim() || !appState.donationTopic.trim()) {
        appState.panelError = "Takma ad ve konu gerekli.";
      } else {
        try {
          appState.donationResult = await api.donateChat(appState.currentChatId, {
            consent: true, author: appState.donationAlias.trim(), topic: appState.donationTopic.trim(),
          });
          appState.panelError = null;
        } catch (err) {
          appState.panelError = "Bagis kaydedilemedi: " + err.message;
        }
      }
      renderPanel();
    } else if ((action === "export:md" || action === "export:json") && appState.currentChatId) {
      const format = action === "export:md" ? "md" : "json";
      const url = "/api/chats/" + encodeURIComponent(appState.currentChatId) + "/export?format=" + format;
      window.location.assign(url);
    }
  });

  // Çift tıklama ile sohbet yeniden adlandırma
  nxEl.addEventListener("dblclick", (ev) => {
    const btn = ev.target.closest('button[data-action="chat:select"]');
    if (!btn || !btn.dataset.id) return;
    startRename(btn.dataset.id);
  });

  // Satır içi yeniden adlandırma klavye desteği
  nxEl.addEventListener("keydown", async (ev) => {
    if (ev.ctrlKey && !ev.altKey && !ev.shiftKey) {
      const key = ev.key.toLowerCase();
      if (key === "n") {
        ev.preventDefault();
        await handleNewChat();
        return;
      }
      if (key === "k") {
        ev.preventDefault();
        const filter = document.getElementById("chat-filter");
        if (filter) {
          filter.focus();
          filter.select();
        }
        return;
      }
      if (key === "l") {
        ev.preventDefault();
        if (!appState.streaming) {
          appState.messages = [];
          renderAll();
        }
        return;
      }
    }
    if (ev.key === "ArrowUp" && ev.target === inpEl && !inpEl.value && !appState.streaming) {
      const lastUser = [...appState.messages].reverse().find((message) => message.role === "user");
      if (lastUser) {
        ev.preventDefault();
        inpEl.value = lastUser.content || "";
        inpEl.focus();
        inpEl.setSelectionRange(inpEl.value.length, inpEl.value.length);
      }
      return;
    }
    if (ev.target && ev.target.id === "memory-query" && ev.key === "Enter") {
      ev.preventDefault();
      await refreshMemory(ev.target.value);
      return;
    }
    if (ev.target && ev.target.id === "memory-kind" && ev.key === "Enter") {
      ev.preventDefault();
      await refreshMemory();
      return;
    }
    if (ev.target && ev.target.id === "rename-inp") {
      if (ev.key === "Enter") {
        ev.preventDefault();
        await commitRename();
      } else if (ev.key === "Escape") {
        ev.preventDefault();
        appState.renamingChatId = null;
        renderBody();
      }
      return;
    }
    if (ev.key === "Escape" && appState.activePanel) {
      appState.activePanel = null;
      renderAll();
      return;
    }
    if (
      (ev.key === "r" || ev.key === "R" || ev.key === "F2") &&
      ev.target &&
      ev.target.matches &&
      ev.target.matches('button[data-action="chat:select"]') &&
      ev.target.dataset.id
    ) {
      ev.preventDefault();
      startRename(ev.target.dataset.id);
    }
  });

  nxEl.addEventListener("input", (ev) => {
    if (ev.target && ev.target.id === "chat-filter") {
      appState.chatFilter = ev.target.value;
      renderBody();
    }
    if (ev.target && ev.target.id === "donation-alias") appState.donationAlias = ev.target.value;
    if (ev.target && ev.target.id === "donation-topic") appState.donationTopic = ev.target.value;
    if (ev.target && ev.target.id === "human-eval-model-name") appState.humanEvalModelName = ev.target.value;
    if (ev.target && ev.target.id === "human-score-fluency-a") appState.humanEvalDraft.fluency_a = ev.target.value;
    if (ev.target && ev.target.id === "human-score-accuracy-a") appState.humanEvalDraft.accuracy_a = ev.target.value;
    if (ev.target && ev.target.id === "human-score-fluency-b") appState.humanEvalDraft.fluency_b = ev.target.value;
    if (ev.target && ev.target.id === "human-score-accuracy-b") appState.humanEvalDraft.accuracy_b = ev.target.value;
    if (ev.target && ev.target.id === "human-eval-note") appState.humanEvalDraft.note = ev.target.value;
    if (ev.target && ev.target.id === "sft-reviewer") appState.sftPilotDraft.onaylayan = ev.target.value;
    if (ev.target && ev.target.id === "sft-note") appState.sftPilotDraft.note = ev.target.value;
    if (ev.target && ev.target.id === "sft-batch-reviewer") appState.sftBatchDraft.reviewer = ev.target.value;
    if (ev.target && ev.target.id === "sft-batch-note") appState.sftBatchDraft.note = ev.target.value;
    if (ev.target && ev.target.id === "review-pool-note") appState.reviewPoolDraft.note = ev.target.value;
    if (ev.target && ev.target.id && ev.target.id.startsWith("review-pool-message-")) {
      const index = Number(ev.target.id.slice("review-pool-message-".length));
      if (Number.isInteger(index)) appState.reviewPoolDraft.messages[index] = ev.target.value;
    }
    if (ev.target && ev.target.id && /^sft-message-\d+$/.test(ev.target.id)) {
      appState.sftPilotDraft.messages[Number(ev.target.id.slice("sft-message-".length))] = ev.target.value;
    }
    if (ev.target && ev.target.id === "memory-query") appState.memoryQuery = ev.target.value;
    if (ev.target && ev.target.id === "memory-kind") appState.memoryKind = ev.target.value;
    if (ev.target && ev.target.id === "memory-edit-text") appState.memoryEditText = ev.target.value;
    if (ev.target && ev.target.id === "memory-edit-confidence") appState.memoryEditConfidence = ev.target.value;
    if (ev.target && ev.target.id === "memory-wipe-text") appState.memoryWipeText = ev.target.value;
    if (ev.target && ev.target.dataset && ev.target.dataset.feedbackNote) {
      appState.feedbackDrafts[ev.target.dataset.feedbackNote] = ev.target.value;
    }
  });

  nxEl.addEventListener("focusout", (ev) => {
    if (ev.target && ev.target.id === "rename-inp") {
      commitRename();
    }
  });

  inputForm.addEventListener("submit", (ev) => {
    ev.preventDefault();
    handleSend();
  });

  // Pencere yeniden boyutlandırmada karakter genişliğine göre yeniden çiz
  let resizeRaf = 0;
  window.addEventListener("resize", () => {
    if (resizeRaf) cancelAnimationFrame(resizeRaf);
    resizeRaf = requestAnimationFrame(() => {
      resizeRaf = 0;
      measureGeometry();
      renderAll();
    });
  });

  initApp();
})();
