"""ASCII sohbet arayüzü (v1.0). Sunucu: Codex (egitim) · Ön yüz (static/): Antigravity (bilis).
Ön yüz başlangıç noktası: static/index.html = sahibin onaylı taslağı (sahte veri).

Çalıştırma: python -m nyxzos.ui --config brain.yaml [--db runs/ui.db] [--port 8765] [--open]
  Yalnız 127.0.0.1'e bağlanır. Derleme adımı yok; static/ dosyaları olduğu gibi sunulur.
  Brain TEMBEL içe aktarılır (torch'suz test için): create_app(brain_factory=callable) ile sahte Brain verilebilir.

HTTP API (JSON, UTF-8):
  GET    /                              → static/index.html ; GET /static/<dosya>
  GET    /api/chats                     → [{"id","title","created_at","updated_at","n_messages"}]  (updated_at azalan)
  POST   /api/chats        {"title"?}   → chat nesnesi (varsayılan başlık "Yeni sohbet")
  PATCH  /api/chats/<id>   {"title"}    → chat nesnesi
  DELETE /api/chats/<id>                → {"ok": true}
  GET    /api/chats/<id>/messages       → [{"id","role":"user"|"assistant","content","speaker","speaker_key","verified","status","route","tools","feedback","created_at"}]
  POST   /api/chats/<id>/messages/<mid>/feedback {"rating":"up"|"down","note"?} → assistant mesajı için geri bildirim; eğitim aktarımına otomatik girmez
  POST   /api/chats/<id>/messages {"content"} → text/event-stream (SSE):
         event: meta   data: {"speaker","speaker_key","route","verified","tool_mode","status","tools"}
                       status: "dogrulandi" (uzman cevabı doğrulandı) | "aracla_hesaplandi" (uzman yanlış/doğrulanamadı, araç sonucu verildi)
                               | "dogrulanamadi" | "henuz_egitilmedi" | null (sohbet, doğrulama yok)
                       speaker: cevabın İÇERİĞİNİN sahibi uzman (araçla hesaplansa da mat sorusunda "Urania"); Nyx yalnız yedek/not_yet yolunda.
         Mesaj "/" ile başlıyorsa Brain'e GİTMEZ, sunucu komutu işler (CLI ile aynı): /hatirla <metin> · /unut <id> · /bellek <sorgu>
           → meta.speaker "Mnemosyne", token ile sonuç metni; kayıtlar Brain config'indeki memory_db'ye yazılır. Bilinmeyen komut → yardım metni.
         event: token  data: {"text"}            (Brain.answer_stream varsa GERÇEK token akışı; yoksa parça bölme)
         event: replace data: {"text"}           (doğrulama sonrası cevap değiştiyse balon metni bununla DEĞİŞTİRİLİR)
         event: final  data: {"speaker","speaker_key","route","verified","tool_mode","status","tools"}  (kesin meta; tools araç adlarıdır, ön yüz başlık/etiketi günceller)
         event: done   data: {"message_id","tok_s","elapsed_s"}
         event: error  data: {"message"}
         Kullanıcı mesajı ve tamamlanan asistan cevabı SQLite'a yazılır; ilk mesajda başlık otomatik (ilk 40 karakter).
  GET    /api/stats                     → {"chats","messages","mnemosyne_records" (Brain memory_db kayıt sayısı),"model" (kısa: "Kalliope 2,7M · Urania 2,7M"),"tok_s_last",
                                           "experts":[{"key","name","status":"hazir"|"henuz_egitilmedi"}],"by_expert":{"Urania":{"feedback":{"up","down","total","positive_rate"}}}}
  GET    /api/memory?q=&limit=          → Mnemosyne kayıtları (arama) · DELETE /api/memory/<id> → unut
  GET    /api/curiosity                 → Pandora kuyruğu (konu, puan, durum, park edilenler, son günlük kayıtları)
  GET    /api/human-eval[?session_id=]  → kör örnek kuyruğu ve tamamlanınca gerçek insan puan özeti/Wilson tercih aralığı
  POST   /api/human-eval/import         → {"source_name","format":"csv"|"json","content","model_a"?}; human_review.csv veya iki-run karşılaştırma JSON'u
  POST   /api/human-eval/<oturum>/items/<id> → {"fluency_a","accuracy_a","fluency_b"?,"accuracy_b"?,"preference":"a"|"b"|"tie"?,"note"}; 1–5 doğrulaması
  GET    /api/chats/<id>/export?format=md|json → indirilebilir dosya (Content-Disposition); md'de [Uzman] başlıkları + durum etiketleri
  POST   /api/chats/<id>/donate {"consent":true,"author","topic"} → izinli sohbet bağışı (yalnız kullanıcı turları insan; model cevapları origin=model; PII maskeli); consent yoksa 400
  GET    /api/settings · PUT /api/settings {"tool_mode":"arac"|"aracsiz","temperature","max_new","memory":bool,"curiosity":bool}
Uzman görünen adları: nyxzos.common.names.
"""
