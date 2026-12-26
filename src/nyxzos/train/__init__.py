"""Görev: train — WSD çizelgesi, eğitim döngüsü, atomik checkpoint/resume. Arayüz:

    from nyxzos.train import lr_at, save_checkpoint, load_checkpoint, latest_checkpoint, train
    lr_at(step: int, cfg: TrainConfig) -> float              # WSD veya warmup_constant
    save_checkpoint(root, model, optimizer, state: dict) -> Path   # atomik nesil dizini (interfaces.CKPT_*)
    latest_checkpoint(root) -> Path | None                   # COMPLETE + manifest doğrulanmış en son nesil
    load_checkpoint(path, model, optimizer=None, map_location="cpu") -> dict   # state.json içeriği
    train(model_cfg, train_cfg, stream: TokenStream, out_dir, val_stream=None,
          tokenizer_hash="", resume=True, stop_after: int | None = None,
          on_checkpoint=None, growth_trial_hook=None) -> dict
        # stop_after: test için N adım sonra (checkpoint yazıp) çık — kesinti simülasyonu
        # isteğe bağlı (eklemeli, varsayılan kapalı): train(..., trainable_top_layers=N, kl_to_base=λ) — SFT unutma
        #   düzenlileştirmesi (train.regularize): yalnız üst N blok eğitilir / kayba λ·KL(taban‖model); CLI
        #   --trainable-top-layers N --kl-to-base λ (taban = --init-from)
    # bulut yüklemesi (V5 P0.4): nyxzos.train.upload — UploadBackend/LocalDirBackend, CheckpointUploader
    #   (on_checkpoint(gen_path, state=None, tags=()) eğitim kancası; arka plan kuyruğu, A/B yuva, kilometre
    #   taşları, oturum kilidi, close(final=...)), restore_latest(backend, run, dest_root) -> dict | None
    python -m nyxzos.train --model configs/model/X.yaml --train configs/train/Y.yaml --data <shard_dir|metin.txt> --out runs/Z
"""
from nyxzos.train.schedule import lr_at  # noqa: F401
from nyxzos.train.checkpoint import save_checkpoint, load_checkpoint, latest_checkpoint  # noqa: F401
from nyxzos.train.loop import train  # noqa: F401
