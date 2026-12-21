"""Otomatik büyüme denemesi (V5 P1; V4 defterindeki akışın paket API'si).

    from nyxzos.growth.trial import GrowthPolicy, GrowthTrialController
    ctl = GrowthTrialController(GrowthPolicy.from_dict(cfg.get("growth")), val_batches=val, train_batches=fn)
    train(..., growth_trial_hook=ctl)          # loop her doğrulama adımında ctl(ctx) çağırır

Akış (V4 ile aynı karar kuralları):
  1. Her doğrulamada val kaybı `recent` penceresine (son `window`=4) girer. Plato: pencere dolu,
     max−min ≤ plateau_range (0,03) ve ilk−son < plateau_drop (0,015).
  2. Plato + adım ≥ retry + WSD sabit evresi + bir sonraki FFN seviyesi otomatik sınırın (max_params, varsayılan
     118M = K2) altında + teşhis (diagnose, DECISION_ORDER) bozukluk/aşırı öğrenme/tekrar dalı DEĞİL → deneme:
     retry = adım + retry_after (2000); trial = widen_ffn(model, d_ff + d_ff_step) (sıfır w2 sütunları,
     ffn_split=True ise eski/yeni FFN parçaları ayrı hesaplanır = V4 install_split → fp32'de birebir);
     fonksiyon koruma ölçülür (gerçek val batch'leri, kalibre tolerans; protocol.measure_function_preservation);
     geçmezse "growth_preservation_failed". trial_opt = grow_optimizer_state (moment aktarımı).
     RNG deneme kurulumu (ve inline eğitim) boyunca yakalanıp geri yüklenir → ana eğitim akışı değişmez.
  3. Deneme eğitimi `trial_steps` (100) adım:
       mode="tandem" (V4): loop her eğitim adımında ctl.on_train_step(step, batches, lr, pos_kw) çağırır;
         deneme aynı batch'ler ve aynı LR ile eğitilir; karar ilk doğrulamada (adım ≥ başlangıç + trial_steps).
       mode="inline" (bugünkü loop yalnız doğrulama kancası sunar): deneme kurulunca taban modelin bir KOPYASI
         ve deneme aynı `train_batches()` batch'leriyle aynı LR'de trial_steps adım eğitilir, sonra karar.
  4. Karar: baseline = val(taban), score = val(deneme) (aynı val batch'leri). Kabul ⇔ score sonlu,
     score ≤ baseline − accept_margin (0,005) ve score < before (deneme başındaki val). Kabul → loop'a
     {"model", "optimizer", "event"} döner (growth_history'ye widen_ffn olayı; recent temizlenir); ret → taban aynen
     sürer. OOM / sonlu olmayan kayıp → "trial_cancelled". CUDA'da boş bellek < min_free_bytes → "growth_memory_low".
  Ret/iptal olayları growth_history'ye YAZILMAZ (oradaki her olay bir mimari değişikliğidir); hepsi
  <out>/growth_trials.jsonl'a, politika durumu (recent, retry) <out>/growth_policy.json'a yazılır ve devamda okunur
  (yoksa checkpoint state'indeki V4 "growth_policy" kaydı `state=` ile verilebilir).
"""
from __future__ import annotations

import copy
import json
import math
import os
import time
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path
from typing import Any, Callable, Iterable

import torch

from nyxzos.common.config import ModelConfig, param_count
from nyxzos.common.interfaces import PAD_ID
from nyxzos.growth.ops import widen_ffn
from nyxzos.growth.optim_transfer import grow_optimizer_state
from nyxzos.growth.protocol import measure_function_preservation

BLOCKING_BRANCHES = ("D5", "D1", "D4", "D3", "D6")  # bozuk veri, sayısal, aşırı öğrenme, tekrar, yanlış uzman


@dataclass
class GrowthPolicy:
    window: int = 4
    plateau_range: float = 0.03
    plateau_drop: float = 0.015
    retry_after: int = 2000
    trial_steps: int = 100
    accept_margin: float = 0.005
    d_ff_step: int = 256
    max_params: int = 118_000_000      # otomatik büyüme sınırı (K2 = 117.984.000 parametre, V4 yapısı)
    min_free_bytes: int = 6 * 1024 ** 3
    check_batches: int = 4
    check_seq: int = 128
    ffn_split: bool = True             # V4 install_split: eski/yeni FFN parçaları ayrı → fp32'de birebir koruma
    check_dtypes: tuple[str, ...] = ("float32",)
    use_diagnose: bool = True
    block_branches: tuple[str, ...] = BLOCKING_BRANCHES
    mode: str = "inline"               # "inline" | "tandem"

    def __post_init__(self):
        if self.mode not in ("inline", "tandem"):
            raise ValueError(f"mode 'inline' veya 'tandem' olmalı: {self.mode!r}")
        if self.window < 2 or self.trial_steps < 1 or self.d_ff_step < 1:
            raise ValueError("window ≥ 2, trial_steps ≥ 1, d_ff_step ≥ 1 olmalı")

    @classmethod
    def from_dict(cls, raw: dict | None) -> "GrowthPolicy":
        raw = dict(raw or {})
        names = {f.name for f in fields(cls)}
        bad = set(raw) - names
        if bad:
            raise ValueError(f"bilinmeyen büyüme politikası alanları: {sorted(bad)}")
        for k in ("check_dtypes", "block_branches"):
            if isinstance(raw.get(k), list):
                raw[k] = tuple(raw[k])
        return cls(**raw)


def growth_levels(cfg: ModelConfig, policy: GrowthPolicy | None = None) -> list[dict]:
    """Mevcut d_ff'ten d_ff_step adımlarla otomatik sınıra (max_params) kadar seviyeler: [{"level","d_ff","params"}].
    V4 (d768/L12/V24576): K0 2048 → 103.828.224 · K1 2304 → 110.906.112 · K2 2560 → 117.984.000."""
    policy = policy or GrowthPolicy()
    out, f = [], cfg.d_ff
    while True:
        n = param_count(replace(cfg, d_ff=f))
        if n > policy.max_params:
            break
        out.append({"level": f"K{len(out)}", "d_ff": f, "params": n})
        f += policy.d_ff_step
    return out


def is_plateau(recent: list[float], policy: GrowthPolicy) -> bool:
    if len(recent) < policy.window:
        return False
    w = recent[-policy.window:]
    return max(w) - min(w) <= policy.plateau_range and w[0] - w[-1] < policy.plateau_drop


def val_batches_from_stream(stream, n: int) -> list:
    """Akıştan n sabit val batch'i (akışın durumu korunur, varsa)."""
    st = stream.state_dict() if hasattr(stream, "state_dict") else None
    out = [stream.next_batch() for _ in range(n)]
    if st is not None and hasattr(stream, "load_state_dict"):
        stream.load_state_dict(st)
    return out


def _device_of(model) -> torch.device:
    return next(model.parameters()).device


def _autocast(model, train_config):
    dev = _device_of(model)
    if train_config is not None and getattr(train_config, "dtype", "") == "bfloat16" and dev.type == "cuda":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return None


def _clone_optimizer(opt, model, clone):
    """opt'un grup yapısı + durumu, clone (copy.deepcopy(model)) parametrelerine bağlı yeni optimizer."""
    pmap = {id(p): q for p, q in zip(model.parameters(), clone.parameters())}
    groups = [{k: v for k, v in g.items() if k != "params"} | {"params": [pmap[id(p)] for p in g["params"]]}
              for g in opt.param_groups]
    new = type(opt)(groups)
    # state_dict() canlı moment tensörlerine başvurur ve load_state_dict aynı aygıt/dtype'ta kopyalamaz →
    # derin kopya olmadan kopya optimizer'ı eğitmek ASIL optimizer'ın step/exp_avg/exp_avg_sq'sunu değiştirir.
    new.load_state_dict(copy.deepcopy(opt.state_dict()))
    return new


def _is_oom(e: BaseException) -> bool:
    oom = getattr(torch.cuda, "OutOfMemoryError", None)
    return (oom is not None and isinstance(e, oom)) or "out of memory" in str(e).lower()


class GrowthTrialController:
    """growth_trial_hook olarak çağrılabilir (ctx: step, model, optimizer, model_config, train_config, train_loss,
    val_loss, tokens_seen, out_dir). Değerlendirme: eval_fn(model) -> float veya val_batches (sabit (x, y) listesi).
    mode="inline" için train_batches() -> [(x, y), ...] (bir optimizer adımının mikro-batch'leri) gerekir."""

    def __init__(self, policy: GrowthPolicy | None = None, *, eval_fn: Callable[[Any], float] | None = None,
                 val_batches: list | None = None, train_batches: Callable[[], list] | None = None,
                 state: dict | None = None, out_dir=None, history_fn: Callable[[], list[dict]] | None = None,
                 diagnose_config=None, probes=None, clock: Callable[[], float] = time.time):
        self.policy = policy or GrowthPolicy()
        if eval_fn is None and not val_batches:
            raise ValueError("eval_fn veya val_batches gerekli")
        if self.policy.mode == "inline" and train_batches is None:
            raise ValueError("mode='inline' için train_batches gerekli")
        self.eval_fn, self.val_batches, self.train_batches = eval_fn, val_batches, train_batches
        self.history_fn = history_fn
        # D3 (unique_train_tokens, tokens_per_step), D5 (source_dup_rates), D6 (routing_error_share) girdileri:
        # dict | DiagnoseConfig | çağrılabilir (her teşhiste güncel değer). Verilmeyen dal "degerlendirilemedi".
        self.diagnose_config, self.probes = diagnose_config, probes
        self._last_batches: list | None = None
        self._clock = clock
        self.out_dir = Path(out_dir) if out_dir else None
        pol = dict((state or {}).get("growth_policy") or {}) if state and "growth_policy" in state else dict(state or {})
        self.recent: list[float] = [float(v) for v in pol.get("recent", [])]
        self.retry: int = int(pol.get("retry", 0))
        self._loaded = bool(pol)
        self._widen_rng = None
        self.trial = self.trial_opt = None
        self.started = self.before = None
        self.trial_info: dict = {}
        self.trial_updates = 0
        self._hist: list[dict] = []
        self.events: list[dict] = []

    # ---------------------------------------------------------------- kalıcılık
    def state_dict(self) -> dict:
        return {"recent": list(self.recent), "retry": self.retry}

    def _load(self, out: Path | None) -> None:
        if self._loaded or out is None:
            return
        f = out / "growth_policy.json"
        if f.is_file():
            try:
                d = json.loads(f.read_text(encoding="utf-8"))
                self.recent = [float(v) for v in d.get("recent", [])]
                self.retry = int(d.get("retry", 0))
            except (OSError, ValueError):
                pass
        self._loaded = True

    def _save(self) -> None:
        if self.out_dir is None:
            return
        self.out_dir.mkdir(parents=True, exist_ok=True)
        tmp = self.out_dir / ".growth_policy.json.tmp"
        tmp.write_text(json.dumps(self.state_dict()), encoding="utf-8")
        os.replace(tmp, self.out_dir / "growth_policy.json")

    def _event(self, step: int, kind: str, **extra) -> dict:
        rec = {"step": step, "event": kind, "time": self._clock(), **extra}
        self.events.append(rec)
        if self.out_dir is not None:
            self.out_dir.mkdir(parents=True, exist_ok=True)
            with open(self.out_dir / "growth_trials.jsonl", "a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
        return rec

    # ---------------------------------------------------------------- değerlendirme / eğitim
    @torch.no_grad()
    def evaluate(self, model, train_config=None) -> float:
        if self.eval_fn is not None:
            return float(self.eval_fn(model))
        was = model.training
        model.eval()
        dev = _device_of(model)
        ac = _autocast(model, train_config)
        total, count = 0.0, 0
        try:
            for x, y in self.val_batches:
                n = int((y != PAD_ID).sum())
                if n == 0:
                    continue
                if ac is not None:
                    with ac:
                        _, loss = model(x.to(dev), y.to(dev))
                else:
                    _, loss = model(x.to(dev), y.to(dev))
                total += float(loss) * n
                count += n
        finally:
            model.train(was)
        return total / count if count else float("nan")

    @staticmethod
    def _train_step(model, opt, batches, lr, train_config, pos_kw=None) -> float:
        from nyxzos.train.loop import accumulate_step

        for g in opt.param_groups:
            g["lr"] = lr
        dev = str(_device_of(model))
        loss, n = accumulate_step(model, batches, dev, _autocast(model, train_config), pos_kw)
        if n == 0:
            opt.zero_grad(set_to_none=True)
            return float("nan")
        if loss is None or not math.isfinite(loss):
            opt.zero_grad(set_to_none=True)
            raise FloatingPointError(f"deneme kaybı sonlu değil ({loss})")
        clip = getattr(train_config, "grad_clip", 0) if train_config is not None else 0
        if clip and clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
        opt.step()
        opt.zero_grad(set_to_none=True)
        return loss

    def on_train_step(self, step: int, batches, lr: float, pos_kw=None, train_config=None) -> None:
        """mode="tandem": loop'un her eğitim adımında (taban optimizer.step'ten sonra) aynı batch'lerle çağrılır."""
        self._last_batches = list(batches)  # tandem: koruma denetimi için gerçek eğitim batch'leri
        if self.trial is None:
            return
        try:
            self._train_step(self.trial, self.trial_opt, batches, lr, train_config, pos_kw)
            self.trial_updates += 1
        except (FloatingPointError, RuntimeError) as e:
            if isinstance(e, RuntimeError) and not _is_oom(e):
                raise
            self._event(step, "trial_cancelled", neden=f"{type(e).__name__}: {e}")
            self._drop_trial()

    def _drop_trial(self) -> None:
        self.trial = self.trial_opt = None
        self.started = self.before = None
        self.trial_info = {}
        self.trial_updates = 0
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # ---------------------------------------------------------------- kanca
    def __call__(self, ctx: dict) -> dict | None:
        step = int(ctx["step"])
        model, optimizer = ctx["model"], ctx["optimizer"]
        tcfg = ctx.get("train_config")
        if self.out_dir is None and ctx.get("out_dir") is not None:
            self.out_dir = Path(ctx["out_dir"])
        self._load(self.out_dir)
        val = ctx.get("val_loss")
        self._hist.append({k: v for k, v in (("step", step), ("loss", ctx.get("train_loss")),
                                             ("val_loss", val)) if v is not None})
        resp = None
        if self.trial is not None and self.policy.mode == "tandem" and step >= self.started + self.policy.trial_steps:
            resp = self._decide(step, model, tcfg)
        if val is not None and math.isfinite(float(val)):
            self.recent.append(float(val))
            del self.recent[:-self.policy.window]
        if resp is None and self.trial is None:
            resp = self._maybe_start(step, model, optimizer, tcfg, val)
        self._save()
        return resp

    def _phase_ok(self, step: int, tcfg) -> tuple[bool, str]:
        if tcfg is None:
            return True, ""
        from nyxzos.train.schedule import phase_bounds

        warm, decay_start = phase_bounds(tcfg)
        if not (warm <= step and step + self.policy.trial_steps <= decay_start):
            return False, f"WSD sabit evresi dışında (adım {step}, sabit evre {warm}..{decay_start})"
        return True, ""

    def _diagnose_block(self) -> dict | None:
        if not self.policy.use_diagnose:
            return None
        from nyxzos.growth.diagnose import diagnose

        from dataclasses import asdict as _asdict

        from nyxzos.growth.diagnose import DiagnoseConfig

        hist = self.history_fn() if self.history_fn is not None else self._hist
        dc = self.diagnose_config() if callable(self.diagnose_config) else self.diagnose_config
        dc = _asdict(dc) if isinstance(dc, DiagnoseConfig) else dict(dc or {})
        dc.setdefault("window", self.policy.window)
        probes = self.probes() if callable(self.probes) else self.probes
        res = diagnose(hist, dc, probes)
        b = res["branch"]
        lr_high = b == "D2" and res["evidence"].get("D2", {}).get("alt_dal") == "LR fazla"
        if b in self.policy.block_branches or lr_high:
            return {"branch": b, "label": res["label"]}
        return None

    def _maybe_start(self, step, model, optimizer, tcfg, val) -> dict | None:
        if not is_plateau(self.recent, self.policy) or step < self.retry:
            return None
        cfg = model.cfg
        new_ff = cfg.d_ff + self.policy.d_ff_step
        if param_count(replace(cfg, d_ff=new_ff)) > self.policy.max_params:
            return None  # otomatik sınır (K2) — üstü yalnız elle
        ok, why = self._phase_ok(step, tcfg)
        if not ok:
            self._event(step, "growth_skipped", neden=why)
            return None
        blk = self._diagnose_block()
        if blk is not None:
            self.retry = step + self.policy.retry_after
            self._event(step, "growth_blocked_by_diagnosis", **blk)
            return None
        self.retry = step + self.policy.retry_after
        dev = _device_of(model)
        if dev.type == "cuda" and torch.cuda.mem_get_info()[0] < self.policy.min_free_bytes:
            self._event(step, "growth_memory_low", free=torch.cuda.mem_get_info()[0])
            return None
        from nyxzos.train.checkpoint import capture_rng, restore_rng

        rng = capture_rng()
        try:
            if self.policy.ffn_split and getattr(model, "ffn_split", None) is None:
                model.set_ffn_split(cfg.d_ff, self.policy.d_ff_step)  # n ≤ width → tabanın hesabı aynen
            src = self._check_source()
            if not src:
                self._event(step, "growth_skipped", neden="fonksiyon koruma için batch yok (val_batches/"
                            "train_batches verin ya da tandem modda on_train_step çağrılsın)")
                return None
            self._widen_rng = capture_rng()  # kabulde eğitilmemiş denemeyi birebir yeniden kurmak için
            trial = widen_ffn(model, new_ff)
            check = self._check(model, trial, src)
            if not check["ok"]:
                self._event(step, "growth_preservation_failed", koruma=check)
                return None
            trial_opt = grow_optimizer_state(model, trial, optimizer)
            self.trial, self.trial_opt = trial, trial_opt
            self.started, self.before = step, float(val) if val is not None else self.evaluate(model, tcfg)
            self.trial_info = {"koruma": check, "from_d_ff": cfg.d_ff, "to_d_ff": new_ff}
            self.trial_updates = 0
            self._event(step, "growth_trial", candidate=trial.num_params(), params=model.num_params(),
                        max_abs_dlogit=check["max_abs_dlogit"])
            if self.policy.mode == "inline":
                return self._run_inline(step, model, optimizer, tcfg)
        except (RuntimeError, FloatingPointError) as e:
            if isinstance(e, RuntimeError) and not _is_oom(e):
                raise
            self._event(step, "trial_cancelled", neden=f"{type(e).__name__}: {e}")
            self._drop_trial()
        finally:
            restore_rng(rng)
        return None

    def _check_source(self) -> list:
        if self.val_batches:
            return list(self.val_batches)
        if self.train_batches is not None:
            return list(self.train_batches())
        return list(self._last_batches or [])

    def _check(self, old, new, src) -> dict:
        xs = [(b[0] if isinstance(b, (tuple, list)) else b)[:1, : self.policy.check_seq]
              for b in src[: self.policy.check_batches]]
        if not xs:
            raise ValueError("fonksiyon koruma için batch yok (val_batches veya train_batches)")
        rep = measure_function_preservation(old, new, xs, dtypes=self.policy.check_dtypes, tf32_modes=(False,))
        worst = max((v["max_abs"] for v in rep["sonuclar"].values() if "max_abs" in v), default=float("inf"))
        return {"ok": rep["ok"], "max_abs_dlogit": worst, "rapor": rep}

    def _run_inline(self, step, model, optimizer, tcfg) -> dict | None:
        """Taban KOPYASI ve deneme aynı batch'ler/LR ile trial_steps adım; sonra karar (taban değişmez)."""
        from nyxzos.train.schedule import lr_at

        base = copy.deepcopy(model)
        base_opt = _clone_optimizer(optimizer, model, base)
        try:
            for i in range(self.policy.trial_steps):
                batches = self.train_batches()
                lr = lr_at(step + i, tcfg) if tcfg is not None else optimizer.param_groups[0]["lr"]
                self._train_step(base, base_opt, batches, lr, tcfg)
                self._train_step(self.trial, self.trial_opt, batches, lr, tcfg)
                self.trial_updates += 1
            return self._decide(step, base, tcfg, inline=True, live_model=model, live_optimizer=optimizer)
        except (FloatingPointError, RuntimeError) as e:
            if isinstance(e, RuntimeError) and not _is_oom(e):
                raise
            self._event(step, "trial_cancelled", neden=f"{type(e).__name__}: {e}")
            self._drop_trial()
            return None
        finally:
            del base, base_opt

    def _fresh_trial(self, model, optimizer):
        from nyxzos.train.checkpoint import capture_rng, restore_rng

        now = capture_rng()
        try:
            restore_rng(self._widen_rng)
            fresh = widen_ffn(model, self.trial_info["to_d_ff"])
        finally:
            restore_rng(now)
        return fresh, grow_optimizer_state(model, fresh, optimizer)

    def _decide(self, step, baseline_model, tcfg, inline: bool = False, live_model=None,
                live_optimizer=None) -> dict | None:
        try:
            baseline = self.evaluate(baseline_model, tcfg)
            score = self.evaluate(self.trial, tcfg)
        except RuntimeError as e:
            if not _is_oom(e):
                raise
            self._event(step, "trial_cancelled", neden=f"değerlendirme: {e}")
            self._drop_trial()
            return None
        accepted = math.isfinite(score) and score <= baseline - self.policy.accept_margin and score < self.before
        info = dict(baseline=baseline, score=score, before=self.before, trial_updates=self.trial_updates,
                    mode="inline" if inline else "tandem", from_d_ff=self.trial_info.get("from_d_ff"),
                    to_d_ff=self.trial_info.get("to_d_ff"))
        if self.trial_updates < self.policy.trial_steps:
            accepted = False
            info["neden"] = f"deneme yalnız {self.trial_updates}/{self.policy.trial_steps} adım eğitildi " \
                            "(tandem modda loop on_train_step çağırmalı)"
        self._event(step, "growth_accepted" if accepted else "growth_rejected", **info)
        if not accepted:
            self._drop_trial()
            return None
        trial, trial_opt = self.trial, self.trial_opt
        if inline:
            # Inline deneme trial_steps ek güncelleme gördü; loop'un adım/token/LR sayaçları bunları bilmez →
            # karşılaştırma bir sondadır: kurulan model, tabandan aynı RNG ile yeniden genişletilmiş EĞİTİLMEMİŞ
            # deneme (fonksiyonu tabanla aynı) + tabanın optimizer'ından moment aktarımı.
            trial, trial_opt = self._fresh_trial(live_model, live_optimizer)
            info["kurulan"] = "egitilmemis_genisletilmis (inline sonda)"
        koruma = self.trial_info.get("koruma", {})
        event = dict(getattr(trial, "growth_event", {}) or {})
        event.update(step=step, trial_start=self.started, max_abs_dlogit=koruma.get("max_abs_dlogit"),
                     params_before=baseline_model.num_params(), params_after=trial.num_params(),
                     ffn_split=list(trial.ffn_split) if getattr(trial, "ffn_split", None) else None, **info)
        self.recent.clear()
        self._drop_trial()
        return {"model": trial, "optimizer": trial_opt, "event": event}
