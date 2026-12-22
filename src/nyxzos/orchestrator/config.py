"""Brain'i YAML yapılandırmasından kurma (Brain.from_config) ve doğrulama.

brain.yaml:
    dil_run: runs/dil            # zorunlu (eski biçim; experts.dil.run ile de verilebilir)
    mat_run: runs/mat            # zorunlu (eski biçim)
    experts:                     # yeni biçim: herhangi bir uzman (common.names anahtarları)
      fizik: {run: runs/fizik, ckpt: null}
      kod:   {run: runs/kod}
      # dil/mat burada da verilebilir; isteğe bağlı uzmanın run'ı geçersizse atlanır (skipped_experts)
    dil_ckpt: gen-00001500       # isteğe bağlı (yoksa LATEST'in gösterdiği geçerli nesil)
    mat_ckpt: null
    tool_mode: arac              # arac | aracsiz
    memory_db: runs/bellek.db    # isteğe bağlı (SQLite + FTS5)
    curiosity: true              # isteğe bağlı; true → CuriosityQueue(budget_steps=100)
    budget: {max_calls: 4, max_calls_per_expert: 2, max_tokens: 1024}
    device: auto                 # isteğe bağlı
    generation: {max_new_tokens: 64, temperature: 0.0, top_k: null, seed: 0,
                 repetition_penalty: 1.0, no_repeat_ngram_size: 0, top_p: 1.0, min_new_tokens: 0}   # isteğe bağlı
    pandora: {web: false}        # isteğe bağlı (V5.3): belirsiz soru → Pandora kuyruğu → araştırma → 'Araştırdım: …'
                                 #   web yalnız {web: true, web_allowlist: [alan], web_urls: [url]} ile (salt okunur)
    social: true                 # isteğe bağlı (V5.1): selam/teşekkür/veda/hal → kural cevabı (answer_source=kural)
    reply_filter: true           # isteğe bağlı (V5.1): dil cevabı alaka süzgeci → "Bunu iyi cevaplayamıyorum."
                                 #   true/"tam" = tüm nedenler; "acik" = yalnız SEO/şablon, URL/e-posta, rol taklidi
    sft_chat: {social: false, reply_filter: acik, history_turns: 6}   # isteğe bağlı: dil run'ı SFT ise (meta
                                 #   data_kind=sft) social/reply_filter YERİNE bunlar; varsayılan bu satır
    persona_db: runs/persona.db  # isteğe bağlı (V5.1): tercihler sistem istemine; "kısa cevap ver" → kısa cevap
    uncertainty: {threshold: 0.5}  # isteğe bağlı (V5 P2.1): belirsizlikte 'bilmiyorum' + Pandora; true = varsayılan
    # Sayı gösterimi (orchestrator/representation): run'daki gosterim.json/results.json'dan OTOMATİK okunur
    # (reverse_answer, reverse_operands, pad_width, answer_pad); geçersiz kılmak için:
    #   experts: {mat: {run: runs/mat, gosterim: {reverse_answer: false}}}   veya   mat_gosterim: {...}
Göreli yollar YAML dosyasının dizinine göre çözülür.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from nyxzos.orchestrator.budget import Budget

KNOWN = {"dil_run", "mat_run", "dil_ckpt", "mat_ckpt", "dil_gosterim", "mat_gosterim", "experts", "tool_mode",
         "dil_generation", "mat_generation", "memory_db", "curiosity", "budget", "device", "generation",
         "uncertainty", "persona_db", "pandora", "social", "reply_filter",
         "sft_chat"}
GEN_KEYS = {"max_new_tokens", "temperature", "top_k", "seed", "repetition_penalty",
            "no_repeat_ngram_size", "top_p", "min_new_tokens"}
CURIOSITY_STEPS = 100


class BrainConfigError(ValueError):
    pass


def _validate_generation(g: Any, label: str) -> dict[str, Any]:
    if g is None:
        return {}
    if not isinstance(g, dict):
        raise BrainConfigError(f"{label} sözlük olmalı")
    if set(g) - GEN_KEYS:
        raise BrainConfigError(f"{label}: bilinmeyen alanlar {sorted(set(g) - GEN_KEYS)}")
    if "repetition_penalty" in g and (not isinstance(g["repetition_penalty"], (int, float)) or
                                      isinstance(g["repetition_penalty"], bool) or g["repetition_penalty"] <= 0):
        raise BrainConfigError(f"{label}.repetition_penalty pozitif olmalı")
    if "top_p" in g and (not isinstance(g["top_p"], (int, float)) or isinstance(g["top_p"], bool) or
                          not 0 < g["top_p"] <= 1):
        raise BrainConfigError(f"{label}.top_p (0, 1] aralığında olmalı")
    for key in ("no_repeat_ngram_size", "min_new_tokens"):
        if key in g and (not isinstance(g[key], int) or isinstance(g[key], bool) or g[key] < 0):
            raise BrainConfigError(f"{label}.{key} negatif olmayan tamsayı olmalı")
    return dict(g)


def _resolve(base: Path, p: str | None) -> Path | None:
    if p is None:
        return None
    q = Path(p).expanduser()
    return q if q.is_absolute() else (base / q)


def load_brain_config(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    if not path.is_file():
        raise BrainConfigError(f"yapılandırma dosyası yok: {path}")
    cfg = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(cfg, dict):
        raise BrainConfigError("brain.yaml bir sözlük olmalı")
    unknown = set(cfg) - KNOWN
    if unknown:
        raise BrainConfigError(f"bilinmeyen alanlar: {sorted(unknown)} (geçerli: {sorted(KNOWN)})")
    base = path.parent
    from nyxzos.train.checkpoint import latest_checkpoint, verify_generation

    from nyxzos.common.names import DISPLAY_NAMES

    allowed = set(DISPLAY_NAMES) - {"brain", "bellek", "merak"}
    specs: dict[str, dict] = {}
    raw_experts = cfg.get("experts") or {}
    if not isinstance(raw_experts, dict):
        raise BrainConfigError("experts bir sözlük olmalı: {anahtar: {run, ckpt?}}")
    for key, spec in raw_experts.items():
        if key not in allowed:
            raise BrainConfigError(f"experts: bilinmeyen uzman {key!r} (geçerli: {sorted(allowed)})")
        spec = {"run": spec} if isinstance(spec, str) else dict(spec or {})
        if set(spec) - {"run", "ckpt", "gosterim", "generation"} or not spec.get("run"):
            raise BrainConfigError(f"experts.{key}: run/ckpt/gosterim/generation alanlarıyla yapılandırılmalı")
        spec["generation"] = _validate_generation(spec.get("generation"), f"experts.{key}.generation")
        specs[key] = spec
    for key in ("dil", "mat"):  # eski alanlar (geri uyum)
        if cfg.get(f"{key}_run"):
            if key in specs:
                raise BrainConfigError(f"{key} hem {key}_run hem experts.{key} ile verilmiş")
            specs[key] = {"run": cfg[f"{key}_run"], "ckpt": cfg.get(f"{key}_ckpt"),
                          "gosterim": cfg.get(f"{key}_gosterim"),
                          "generation": _validate_generation(cfg.get(f"{key}_generation"), f"{key}_generation")}
        elif cfg.get(f"{key}_gosterim") is not None:
            raise BrainConfigError(f"{key}_gosterim yalnız {key}_run ile; experts.{key}.gosterim kullanın")

    def check(key, spec):
        run = _resolve(base, spec["run"])
        if not run.is_dir():
            return run, f"{key}: run dizini bulunamadı: {run}"
        if not (run / "tokenizer" / "tokenizer.json").is_file():
            return run, f"{key}: tokenizer yok: {run / 'tokenizer'}"
        ck = spec.get("ckpt")
        if ck:
            g = run / ck if not Path(ck).is_absolute() else Path(ck)
            if not verify_generation(g):
                return run, f"{key}: checkpoint geçersiz veya bozuk: {g}"
        elif latest_checkpoint(run) is None:
            return run, f"{key}: geçerli checkpoint (COMPLETE + manifest) bulunamadı: {run}"
        return run, None

    experts: dict[str, dict] = {}
    skipped: dict[str, str] = {}
    for key in ("dil", "mat"):
        if key not in specs:
            raise BrainConfigError(f"'{key}_run' (veya experts.{key}) zorunlu (uzman run dizini)")
    for key, spec in specs.items():
        run, err = check(key, spec)
        if err and key in ("dil", "mat"):
            raise BrainConfigError(err)
        if err:
            skipped[key] = err  # isteğe bağlı uzman: atlanır → available_experts'te yok → 'henüz eğitilmedi'
            continue
        gos = spec.get("gosterim")
        if gos is not None:
            from nyxzos.orchestrator.representation import KEYS

            if not isinstance(gos, dict) or set(gos) - set(KEYS):
                raise BrainConfigError(f"{key}: gosterim {{{', '.join(KEYS)}}} alanlı sözlük olmalı")
        experts[key] = {"run": run, "ckpt": spec.get("ckpt"), "gosterim": gos,
                        "generation": spec.get("generation", {})}
    cfg["_experts"], cfg["skipped_experts"] = experts, skipped
    cfg["dil_run"], cfg["mat_run"] = experts["dil"]["run"], experts["mat"]["run"]
    tm = cfg.get("tool_mode", "arac")
    if tm not in ("arac", "aracsiz"):
        raise BrainConfigError("tool_mode 'arac' veya 'aracsiz' olmalı")
    cfg["tool_mode"] = tm
    b = cfg.get("budget") or {}
    bad = set(b) - {"max_calls", "max_calls_per_expert", "max_tokens"}
    if bad:
        raise BrainConfigError(f"budget: bilinmeyen alanlar {sorted(bad)}")
    cfg["budget"] = b
    for key in ("reply_filter",):
        if not isinstance(cfg.get(key, False), bool) and cfg.get(key) not in ("tam", "acik"):
            raise BrainConfigError("reply_filter true/false, 'tam' veya 'acik' olmalı")
    sc = cfg.get("sft_chat")
    if sc is not None:
        if not isinstance(sc, dict) or set(sc) - {"social", "reply_filter", "history_turns", "system"}:
            raise BrainConfigError("sft_chat: {social, reply_filter, history_turns, system} sözlüğü olmalı")
        if not isinstance(sc.get("reply_filter", False), bool) and sc.get("reply_filter") not in ("tam", "acik"):
            raise BrainConfigError("sft_chat.reply_filter true/false, 'tam' veya 'acik' olmalı")
        ht = sc.get("history_turns", 0)
        if not isinstance(ht, int) or isinstance(ht, bool) or ht < 0:
            raise BrainConfigError("sft_chat.history_turns negatif olmayan tamsayı olmalı")
    cfg["generation"] = _validate_generation(cfg.get("generation"), "generation")
    cfg["memory_db"] = _resolve(base, cfg.get("memory_db"))
    cfg["persona_db"] = _resolve(base, cfg.get("persona_db"))
    pan = cfg.get("pandora")
    if pan is not None and pan is not False:
        pan = {} if pan is True else pan
        okk = {"research_db", "web", "web_allowlist", "web_urls", "web_request_budget", "web_timeout", "web_max_bytes",
               "budget", "cooldown_seconds", "min_agree", "worker", "interval_s"}
        if not isinstance(pan, dict) or set(pan) - okk:
            raise BrainConfigError(f"pandora: true veya {sorted(okk)} alanlı sözlük olmalı")
        if pan.get("web") and not pan.get("web_allowlist"):
            raise BrainConfigError("pandora.web: true için pandora.web_allowlist gerekli")
        if cfg.get("memory_db") is None:
            raise BrainConfigError("pandora için memory_db gerekli (doğrulanmış bulgular research ns'e yazılır)")
        pan = dict(pan)
        pan["research_db"] = _resolve(base, pan.get("research_db")) or Path(cfg["memory_db"]).with_name("research.sqlite")
        cfg["pandora"] = pan
    else:
        cfg["pandora"] = None
    u = cfg.get("uncertainty")
    if u is not None and u is not False:
        u = {} if u is True else u
        if not isinstance(u, dict) or set(u) - {"threshold", "mode", "weights"}:
            raise BrainConfigError("uncertainty: true veya {threshold, mode, weights} sözlüğü olmalı")
        cfg["uncertainty"] = u
    else:
        cfg["uncertainty"] = None
    return cfg


def build_brain(path: str | Path, brain_cls):
    cfg = load_brain_config(path)
    import importlib

    _chat = importlib.import_module("nyxzos.cli.chat")
    make_expert_callable = _chat.make_expert_callable
    make_dil_expert_callable = getattr(_chat, "make_dil_expert_callable", make_expert_callable)
    from nyxzos.cli.common import load_run

    dev = cfg.get("device") or "auto"
    gen = {"max_new_tokens": 64, "temperature": 0.0, "top_k": None, "seed": 0,
           "repetition_penalty": 1.0, "no_repeat_ngram_size": 0, "top_p": 1.0,
           "min_new_tokens": 0} | cfg["generation"]
    from nyxzos.orchestrator.representation import read_representation, wrap_expert

    experts, counters, reps = {}, {}, {}
    for i, (name, spec) in enumerate(cfg["_experts"].items()):
        loaded = load_run(spec["run"], ckpt=spec.get("ckpt"), device=dev)
        counters[name] = (lambda text, _t=loaded.tokenizer: len(_t.encode(text)))  # gerçek token sayısı
        seed = None if gen["seed"] is None else gen["seed"] + i
        expert_gen = gen | spec.get("generation", {})
        # dil (Kalliope): sohbet şablonu (rol kimlikleri, eğitim = çıkarım); diğerleri 'Soru: …' düz istem
        maker = make_dil_expert_callable if name == "dil" else make_expert_callable
        rep = read_representation(spec["run"], spec.get("gosterim"))  # run gösterimi (ters/dolgu) → istem/çıktı
        from nyxzos.orchestrator.representation import uses_scratchpad

        if uses_scratchpad(rep):  # ara adımlı çarpma: adımlar + cevap satırı kısa üst sınıra sığmaz
            expert_gen = expert_gen | {"max_new_tokens": max(int(expert_gen["max_new_tokens"]), 192)}
        pc_kw = {}
        # Position Coupling: make_expert_callable checkpoint'teki şemayı kendisi uygular; config'teki gosterim
        # position_coupling geçersiz kılarsa (şema ya da false) o kullanılır.
        if name != "dil" and rep["kaynak"].get("position_coupling") == "config":
            from nyxzos.orchestrator.representation import position_fn_for

            pfn = position_fn_for(loaded.tokenizer, rep["position_coupling"])
            pc_kw = {"position_fn": pfn} if pfn is not None else {"auto_positions": False}
        if name == "dil" and cfg.get("uncertainty") is not None:
            pc_kw = {**pc_kw, "return_scores": True}  # belirsizlik kapısı için token skorları
        fn = maker(loaded, max_new_tokens=expert_gen["max_new_tokens"],
                                  temperature=expert_gen["temperature"], top_k=expert_gen["top_k"],
                                  repetition_penalty=expert_gen["repetition_penalty"],
                                  no_repeat_ngram_size=expert_gen["no_repeat_ngram_size"], top_p=expert_gen["top_p"],
                                  min_new_tokens=expert_gen["min_new_tokens"], seed=seed, **pc_kw)
        reps[name] = rep
        experts[name] = wrap_expert(fn, rep)
    memory = None
    if cfg["memory_db"] is not None:
        from nyxzos.memory import MemoryStore

        memory = MemoryStore(cfg["memory_db"])
    curiosity = None
    if cfg.get("curiosity"):
        from nyxzos.curiosity import CuriosityQueue

        curiosity = CuriosityQueue(budget_steps=CURIOSITY_STEPS)
    budget_kw = dict(cfg["budget"])
    rf = cfg.get("reply_filter", False)
    extra_kw = {"social": bool(cfg.get("social", False)), "reply_filter": rf if isinstance(rf, str) else bool(rf),
                "sft_chat": cfg.get("sft_chat")}
    if cfg.get("pandora") is not None and memory is not None:
        from nyxzos.curiosity.research_store import ResearchJournal
        from nyxzos.orchestrator.pandora import loop_from_settings

        journal = ResearchJournal(cfg["pandora"]["research_db"])
        extra_kw["pandora"] = loop_from_settings(memory, journal, cfg["pandora"])
        extra_kw["research_journal"] = journal
    if cfg.get("persona_db") is not None:
        from nyxzos.memory.persona import PersonaStore

        Path(cfg["persona_db"]).parent.mkdir(parents=True, exist_ok=True)
        extra_kw["persona"] = PersonaStore(cfg["persona_db"])
    if cfg.get("uncertainty") is not None:
        from nyxzos.orchestrator.uncertainty import UncertaintyGate

        extra_kw["uncertainty"] = UncertaintyGate(**cfg["uncertainty"])
    brain = brain_cls(experts, tool_mode=cfg["tool_mode"], memory=memory, curiosity=curiosity,
                      budget_factory=lambda: Budget(**budget_kw), token_counter=counters, **extra_kw)
    brain.config = {k: (str(v) if isinstance(v, Path) else v) for k, v in cfg.items() if k != "_experts"}
    brain.config["experts"] = {k: {"run": str(v["run"]), "ckpt": v.get("ckpt"), "gosterim": reps.get(k)}
                               for k, v in cfg["_experts"].items()}
    return brain
