"""NYXZOS sft-gen v7: baglam-hatirlama, cok-turlu ve kibar-ret için gerçek çeşitli Türkçe havuzlar.

Anlamsız dolgu/yan not eklemeden; farklı yaşam alanları, varlık/konu havuzları,
doğal açılışlar, Türkçe ses uyumu ve değişken tur sayısı ile üretim yapar.
"""
from __future__ import annotations

import random
import re

_TR_LOWER = str.maketrans({**{chr(i): chr(i + 32) for i in range(65, 91)},
                           "I": "ı", "İ": "i", "Ç": "ç", "Ğ": "ğ",
                           "Ö": "ö", "Ş": "ş", "Ü": "ü"})
_TR_UPPER = str.maketrans({**{chr(i): chr(i - 32) for i in range(97, 123)},
                           "i": "İ", "ı": "I", "ç": "Ç", "ğ": "Ğ",
                           "ö": "Ö", "ş": "Ş", "ü": "Ü"})

_VOWELS = frozenset("aıoueiöü")
_BACK_VOWELS = frozenset("aıou")
_UNROUNDED_BACK = frozenset("aı")
_ROUNDED_BACK = frozenset("ou")
_UNROUNDED_FRONT = frozenset("ei")
_VOICELESS = frozenset("fstkçşhp")


def _tr_lower(text: str) -> str:
    return text.translate(_TR_LOWER)


def _tr_upper(text: str) -> str:
    return text.translate(_TR_UPPER)


def _cap_first(text: str) -> str:
    if not text:
        return text
    return _tr_upper(text[:1]) + text[1:]


def _last_vowel(word: str) -> str:
    for ch in reversed(_tr_lower(word)):
        if ch in _VOWELS:
            return ch
    return "a"


def _ends_with_vowel(word: str) -> bool:
    low = _tr_lower(word.strip())
    return bool(low) and low[-1] in _VOWELS


def _ends_with_voiceless(word: str) -> bool:
    low = _tr_lower(word.strip())
    return bool(low) and low[-1] in _VOICELESS


def _four_way(word: str) -> str:
    v = _last_vowel(word)
    if v in _UNROUNDED_BACK:
        return "ı"
    if v in _ROUNDED_BACK:
        return "u"
    if v in _UNROUNDED_FRONT:
        return "i"
    return "ü"


def _two_way(word: str) -> str:
    return "a" if _last_vowel(word) in _BACK_VOWELS else "e"


def tr_locative(proper: str) -> str:
    """Özel ada ses uyumlu bulunma eki ('Ankara'da', 'Eskişehir'de', 'Şırnak'ta', 'Kars'ta')."""
    cons = "t" if _ends_with_voiceless(proper) else "d"
    return f"{proper}'{cons}{_two_way(proper)}"


def tr_ablative(proper: str) -> str:
    """Özel ada ses uyumlu ayrılma eki ('İzmir'den', 'Antalya'dan', 'Kars'tan')."""
    cons = "t" if _ends_with_voiceless(proper) else "d"
    return f"{proper}'{cons}{_two_way(proper)}n"


def tr_dative(proper: str) -> str:
    """Özel ada ses uyumlu yönelme eki ('Bursa'ya', 'İzmir'e', 'Adana'ya')."""
    buf = "y" if _ends_with_vowel(proper) else ""
    return f"{proper}'{buf}{_two_way(proper)}"


def tr_genitive(proper: str) -> str:
    """Özel ada ses uyumlu ilgi eki ('Esra'nın', 'Mert'in', 'Bora'nın', 'Yusuf'un')."""
    buf = "n" if _ends_with_vowel(proper) else ""
    return f"{proper}'{buf}{_four_way(proper)}n"


# ---------------------------------------------------------------------------
# Ortak doğal Türkçe varlık ve yaşam alanı havuzları (elle yazılmış sözlükler)
# ---------------------------------------------------------------------------

_PEOPLE = (
    "Aylin", "Deniz", "Ece", "Mert", "Sude", "Arda", "Elif", "Bora", "Duru", "Emre",
    "Aslı", "Baran", "Beril", "Cem", "Ceren", "Defne", "Ege", "Ekin", "Emir", "Esra",
    "Ezgi", "Gökçe", "Hakan", "Işıl", "İpek", "Kaan", "Kerem", "Lale", "Melis", "Mina",
    "Murat", "Naz", "Nehir", "Oğuz", "Onur", "Ömer", "Pelin", "Rana", "Selin", "Sena",
    "Serkan", "Umut", "Yasemin", "Yusuf", "Zeynep", "Berk", "Derya", "Fırat", "Gamze",
    "İlke", "Merve", "Nisan", "Poyraz", "Tuna", "Sarp", "Burcu", "Yaren", "Alper", "Simge",
    "Çağrı", "Damla", "Eren", "Fulya", "Koray", "Nilay", "Ozan", "Sevgi", "Tolga", "Cansu",
)

_CITIES = (
    "Adana", "Amasya", "Ankara", "Antalya", "Artvin", "Aydın", "Balıkesir", "Bartın",
    "Bolu", "Burdur", "Bursa", "Çanakkale", "Denizli", "Düzce", "Edirne", "Elazığ",
    "Erzincan", "Erzurum", "Eskişehir", "Gaziantep", "Giresun", "Hatay", "Isparta",
    "İstanbul", "İzmir", "Karabük", "Kars", "Kastamonu", "Kayseri", "Kocaeli", "Konya",
    "Kütahya", "Malatya", "Manisa", "Mardin", "Mersin", "Muğla", "Nevşehir", "Niğde",
    "Ordu", "Rize", "Sakarya", "Samsun", "Sinop", "Sivas", "Tekirdağ", "Tokat",
    "Trabzon", "Uşak", "Van", "Yalova", "Zonguldak",
)

_DAYS = ("pazartesi", "salı", "çarşamba", "perşembe", "cuma", "cumartesi", "pazar")
_TIMES = (
    "08.30", "09.15", "10.00", "10.45", "11.30", "13.00", "14.15",
    "15.30", "16.00", "17.30", "18.15", "19.00", "19.45", "20.30",
)

_EVENTS = (
    "şiir dinletisi", "seramik kursu", "resim sergisi", "kitap takası", "satranç buluşması",
    "koro provası", "belgesel gösterimi", "fotoğraf yürüyüşü", "astronomi gözlemi",
    "tiyatro oyunu", "doğa yürüyüşü", "yemek atölyesi", "akustik dinleti", "bilim söyleşisi",
    "çizim çalışması", "robotik atölyesi", "bisiklet turu", "film gecesi", "müze gezisi",
    "kısa öykü okuması", "el sanatları pazarı", "bağlama dinletisi", "botanik gezisi",
    "açık hava konseri", "masa oyunu akşamı", "yazılım buluşması", "tasarım sergisi",
    "gönüllü fidan dikimi",
)

_VENUES = (
    "kent meydanı", "kültür merkezi", "eski gar", "çay bahçesi", "okul bahçesi",
    "sahil parkı", "konser salonu", "belediye kütüphanesi", "sanat galerisi",
    "gençlik evi", "botanik park", "tarihi han", "spor kompleksi", "mahalle atölyesi",
    "kampüs amfisi", "liman iskelesi", "seyir terası", "gözlemevi bahçesi",
    "kültür konağı", "kitabevi üst katı", "tiyatro fuayesi", "kent ormanı girişi",
)

_DISHES = (
    ("mercimek çorbası", "kırmızı mercimek", "kimyon"),
    ("zeytinyağlı taze fasulye", "taze fasulye", "zeytinyağı"),
    ("fırında sebze yemeği", "kabak", "biberiye"),
    ("nohut yemeği", "haşlanmış nohut", "domates salçası"),
    ("ıspanaklı börek", "taze ıspanak", "lor peyniri"),
    ("domatesli makarna", "fesleğen", "rende domates"),
    ("tarhana çorbası", "ev tarhanası", "kuru nane"),
    ("fırında mücver", "dereotu", "yeşil soğan"),
    ("bulgur pilavı", "pilavlık bulgur", "yeşil biber"),
    ("menemen", "olgun domates", "köy yumurtası"),
    ("patates salatası", "maydanoz", "limon suyu"),
    ("kısır", "ince bulgur", "nar ekşisi"),
    ("mantar sote", "kültür mantarı", "sarımsak"),
    ("kuru fasulye", "beyaz fasulye", "kuru soğan"),
    ("fırın sütlaç", "kırık pirinç", "vanilya"),
    ("elmalı kurabiye", "ekşi elma", "tarçın"),
    ("kabak çorbası", "bal kabağı", "karabiber"),
    ("barbunya pilaki", "taze barbunya", "havuç"),
    ("enginar yemeği", "bezelye", "limon"),
    ("yoğurtlu semizotu", "süzme yoğurt", "ceviz"),
)

_DIET_PREFS = (
    "az tuzlu", "acısız", "zeytinyağlı", "fırında pişmiş", "baharatsız",
    "az yağlı", "sarımsaksız", "bol sebzeli", "süt ürünsüz", "şekersiz",
)

_STUDY_TOPICS = (
    ("fizik optik konusu", "ayna ve mercek soruları"),
    ("biyoloji hücre bölünmesi", "mitoz evreleri özeti"),
    ("geometri üçgenler ünitesi", "benzerlik teoremleri"),
    ("kimya çözeltiler bölümü", "derişim hesapları"),
    ("tarih çağdaş dönem notları", "kronoloji tablosu"),
    ("coğrafya iklim tipleri", "harita okuma alıştırması"),
    ("algoritma sıralama yöntemleri", "karmaşıklık karşılaştırması"),
    ("istatistik olasılık kuralları", "koşullu olasılık örnekleri"),
    ("Türkçe yazım ve noktalama", "birleşik sözcük alıştırmaları"),
    ("edebiyat roman incelemesi", "anlatıcı türleri tablosu"),
    ("İngilizce zaman kipleri", "okuma parçası çevirisi"),
    ("felsefe mantık ilkeleri", "kıyas kuralları"),
    ("müzik armoni temelleri", "akor kurulumu egzersizi"),
    ("ekonomi bütçe planlaması", "gelir gider dengesi örneği"),
    ("veritabanı sorgu temelleri", "tablo birleştirme örnekleri"),
    ("astronomi güneş sistemi", "gezegen yörünge notları"),
)

_PROJECTS = (
    ("kütüphane katalog yenilemesi", "raf etiket listesi"),
    ("okul dergisi bahar sayısı", "kapak mizanpaj taslağı"),
    ("kulüp bütçe çizelgesi", "malzeme teklif dosyası"),
    ("bahçe sulama otomasyonu", "sensör bağlantı şeması"),
    ("gönüllü vardiya takvimi", "haftalık görev tablosu"),
    ("arşiv belge taraması", "klasör adlandırma rehberi"),
    ("sergi salonu yerleşimi", "aydınlatma yerleşim krokisi"),
    ("mahalle bisiklet haritası", "durak bakım listesi"),
    ("atölye güvenlik kılavuzu", "ekipman kontrol formu"),
    ("web sayfası erişilebilirlik denetimi", "renk karşıtlık raporu"),
    ("spor salonu malzeme sayımı", "eksik ekipman listesi"),
    ("fotoğraf sergisi seçkisi", "baskı ölçü çizelgesi"),
    ("müzik kulübü kayıt arşivi", "parça isim dizini"),
    ("mahalle kitap değişim dolabı", "bağış kayıt defteri"),
)

_ROUTINES = (
    ("sabah yürüyüşü", "35 dakika", "spor ayakkabı"),
    ("esneme egzersizi", "20 dakika", "egzersiz matı"),
    ("yüzme antrenmanı", "45 dakika", "yüzücü gözlüğü"),
    ("bisiklet turu", "12 kilometre", "kask ve su matarası"),
    ("tempolu koşu", "5 kilometre", "kronometre"),
    ("masa başı nefes molası", "10 dakika", "zamanlayıcı"),
    ("akşam okuma saati", "40 sayfa", "kitap ayracı"),
    ("pilates çalışması", "30 dakika", "direnç bandı"),
    ("merdiven antrenmanı", "15 dakika", "havlu ve su"),
    ("göz dinlendirme molası", "her 20 dakikada", "ekran filtresi"),
    ("gitar parmak alıştırması", "25 dakika", "metronom"),
    ("günlük yürüyüş hedefi", "8000 adım", "adım sayar"),
)

_TRAVEL_MODES = (
    ("hızlı tren", "vagon 4", "gar gişesi"),
    ("şehirlerarası otobüs", "peron 12", "otogar bekleme alanı"),
    ("bölgesel tren", "vagon 2", "istasyon peronu"),
    ("feribot", "üst güverte", "iskele terminali"),
    ("uçak", "kapı B7", "iç hatlar salonu"),
    ("gece treni", "kompartıman 6", "ana gar girişi"),
)

_HOBBIES = (
    "doğa fotoğrafçılığı", "ahşap oymacılığı", "satranç çözmek", "balkon bahçeciliği",
    "kısa öykü yazmak", "bisiklet sürmek", "suluboya resim", "yemek denemeleri",
    "belgesel izlemek", "koşu yapmak", "bağlama çalmak", "kuş gözlemciliği",
    "origami yapmak", "kitap ciltleme", "harita incelemek", "seramik şekillendirmek",
)

_RESPONSE_PREFS = (
    "kısa cümleler", "madde işaretli özet", "somut örnekli anlatım", "sade Türkçe",
    "önce sonuç sonra gerekçe", "adım adım sıralama", "karşılaştırmalı tablo",
    "tek paragraf özet", "gündelik konuşma dili", "resmi ve düzenli üslup",
    "ölçü birimlerinin açık yazılması", "kısa kontrol listesi",
)

_PLANTS = (
    ("fesleğen", "toprak saksı", "sabah güneşi"),
    ("nane", "geniş saksı", "yarı gölge"),
    ("biberiye", "killi toprak", "bol ışık"),
    ("çeri domates", "derin saksı", "güney balkon"),
    ("sardunya", "askılı saksı", "öğle esintisi"),
    ("lavanta", "kumlu karışım", "açık güneş"),
    ("barış çiçeği", "seramik saksı", "dolaylı ışık"),
    ("aloevera", "drenajlı saksı", "pencere kenarı"),
    ("maydanoz", "uzun balkon saksısı", "ılık ışık"),
    ("kekik", "taşlı drenaj tabanı", "güneşli köşe"),
)

_CULTURE_PLANS = (
    ("fotoğraf sergisi", "kültür merkezi", "katalog incelemesi"),
    ("oda müziği dinletisi", "konser salonu", "program kitapçığı"),
    ("kısa film gösterimi", "sanat sineması", "yönetmen söyleşisi"),
    ("roman okuma buluşması", "semt kütüphanesi", "karakter analizi"),
    ("seramik atölyesi", "mahalle atölyesi", "sırlama denemesi"),
    ("tiyatro prömiyeri", "şehir sahnesi", "oyun metni sohbeti"),
    ("kent tarihi yürüyüşü", "eski çarşı", "mimari notlar"),
    ("belgesel akşamı", "gençlik evi", "soru cevap oturumu"),
)

_BUDGET_PLANS = (
    ("haftalık pazar alışverişi", "1400 TL", "mevsim sebzesi"),
    ("kırtasiye yenilemesi", "650 TL", "defter ve kalem"),
    ("mutfak erzak stoğu", "2200 TL", "bakliyat ve zeytinyağı"),
    ("ev bakım malzemeleri", "1100 TL", "boya ve fırça"),
    ("kitap listesi siparişi", "900 TL", "bilim ve tarih kitapları"),
    ("spor ekipmanı yenileme", "1850 TL", "mat ve koşu çorabı"),
    ("kamp malzemesi tamamlama", "2400 TL", "kafa lambası ve termos"),
    ("misafir ağırlama alışverişi", "1250 TL", "kahvaltılık ürünler"),
)

_TECH_TASKS = (
    ("fotoğraf arşivi yedekleme", "harici SSD", "yıllık klasör şeması"),
    ("dizüstü temizlik ve güncelleme", "sistem diski", "başlangıç uygulamaları"),
    ("ev ağı hız iyileştirme", "çift bant yönlendirici", "kanal taraması"),
    ("ortak belge klasörü düzenleme", "bulut sürücüsü", "salt okunur bağlantılar"),
    ("e-posta gelen kutusu filtreleme", "masaüstü istemci", "otomatik etiket kuralı"),
    ("parola yöneticisi kurulumu", "ana kasa", "iki aşamalı kurtarma kodu"),
    ("yazıcı ağ bağlantısı yenileme", "yerel ağ", "sabit IP adresi"),
    ("not uygulaması taşıma", "Markdown arşivi", "tarih bazlı dizin"),
)

_LANG_GOALS = (
    ("İngilizce dinleme pratiği", "günlük on beş dakika podcast", "yeni kelime defteri"),
    ("Almanca temel cümle kurulumu", "yirmi günlük konuşma kartı", "sesli tekrar kaydı"),
    ("Fransızca okuma alışkanlığı", "kısa öykü bölümü", "fiil çekim özeti"),
    ("İspanyolca seyahat ifadeleri", "diyalog alıştırması", "telaffuz listesi"),
    ("İtalyanca gündelik kalıplar", "kısa video altyazı incelemesi", "örnek tümce defteri"),
    ("Japonca alfabe çalışması", "hiragana çizim egzersizi", "haftalık hatırlatma kartı"),
    ("Türkçe akıcı sunum pratiği", "üç dakikalık konuşma provası", "vurgu ve durak notu"),
    ("Arapça temel okuma çalışması", "kısa metin çözümlemesi", "kök sözcük tablosu"),
)

_CRAFT_HOBBIES = (
    ("suluboya manzara çalışması", "pamuklu resim kâğıdı", "ince uçlu fırça"),
    ("ahşap kitap ayracı oyması", "ıhlamur çıtası", "ince zımpara"),
    ("makrome duvar süsü örümü", "pamuklu halat", "ahşap çubuk"),
    ("el yapımı defter ciltleme", "keten iplik", "kemik kıvırıcı"),
    ("kil fincan şekillendirme", "hava kuruyan kil", "nemli sünger"),
    ("analog fotoğraf çekimi", "otuz altı poz film", "manuel poz ölçer"),
    ("origami kağıt katlama serisi", "kare elişi kâğıdı", "cetvel"),
    ("akustik gitar ritim çalışması", "orta kalınlık pena", "akort cihazı"),
)

_SLEEP_PLANS = (
    ("akşam ekran kapatma rutini", "saat 22.30", "ılık bitki çayı"),
    ("sabah erken uyanma düzeni", "saat 06.45", "gün ışığı alarmı"),
    ("öğle kısa dinlenme molası", "yirmi dakika", "göz maskesi"),
    ("yatak odası havalandırma alışkanlığı", "uykudan yarım saat önce", "serin oda sıcaklığı"),
    ("hafta sonu uyku saatini koruma", "en fazla yarım saat fark", "sabit kahvaltı saati"),
    ("akşam hafif esneme akışı", "on dakika", "sessiz loş ışık"),
)

_MUSIC_PLANS = (
    ("bağlama tezene egzersizi", "iki dörtlük usul", "metronom 72 bpm"),
    ("piyano gam ve arpej çalışması", "do majör dizisi", "iki el ayrı tekrar"),
    ("klasik gitar akor geçişi", "dört ölçü döngü", "yavaş tempo başlangıç"),
    ("keman yay çekiş kontrolü", "boş tel etüdü", "ayna karşısı duruş"),
    ("flüt nefes desteği çalışması", "uzun ses tutma", "diyafram ısınması"),
    ("ritim ve solfej okuması", "üç dörtlük kalıp", "alkışla ölçü sayma"),
)

_PET_PLANS = (
    ("kedi tüy tarama rutini", "yumuşak fırça", "haftada üç kez"),
    ("köpek akşam yürüyüşü", "göğüs tasması", "park çevresi rotası"),
    ("akvaryum su değişimi", "dinlendirilmiş su", "yüzde yirmi yenileme"),
    ("muhabbet kuşu kafes bakımı", "taze içme suyu", "tünek temizliği"),
    ("evcil dost mama takibi", "ölçü kabı", "sabah akşam sabit saat"),
    ("veteriner aşı takvimi kontrolü", "sağlık karnesi", "hatırlatıcı takvim"),
)

_NUTRITION_PLANS = (
    ("haftalık kahvaltı düzeni", "yulaf ve yumurta", "pazar akşamı hazırlık"),
    ("ara öğün kutusu planı", "çiğ badem ve meyve", "cam saklama kabı"),
    ("su tüketimi takibi", "günde iki litre", "ölçekli matara"),
    ("akşam hafif öğün seçimi", "sebze çorbası ve yoğurt", "saat 19.30 sınırı"),
    ("evden öğle yemeği taşıma", "bakliyat salatası", "termos yemek kabı"),
    ("şekersiz atıştırmalık denemesi", "hurmalı yulaf topu", "fırın kâğıdı"),
)

_BOOK_PLANS = (
    ("tarih inceleme kitabı okuması", "bölüm sonu özet kartı", "haftada üç akşam"),
    ("bilim kurgu romanı serisi", "karakter ilişki şeması", "okuma lambası"),
    ("kısa öykü seçkisi değerlendirmesi", "alıntı defteri", "pazar sabahı kahvesi"),
    ("biyografi okuma hedefi", "zaman çizelgesi notu", "renkli ayraçlar"),
    ("popüler bilim kitabı taraması", "kavram sözlüğü sayfası", "sessiz çalışma köşesi"),
    ("klasik tiyatro eseri okuması", "sahne ve diyalog notları", "yüksek sesle okuma"),
)

_PHOTO_PLANS = (
    ("sabah gün doğumu çekimi", "sahil yürüyüş yolu", "üçayak ve geniş açı"),
    ("eski mahalle mimari turu", "taş sokaklar", "sabit elli milimetre lens"),
    ("doğa makro çekim gezisi", "botanik parkı", "yedek pil ve bellek kartı"),
    ("gece şehir ışıkları denemesi", "seyir tepesi", "uzun pozlama ayarı"),
    ("sokak portre çalışması", "pazar meydanı", "doğal yan ışık"),
    ("yağmur sonrası yansıma çekimi", "kent meydanı", "lens temizleme bezi"),
)

_HOME_TASKS = (
    ("kitaplık düzenleme", "salon köşesi", "etiket şeridi"),
    ("balkon saksı değişimi", "güney balkon", "torf toprağı"),
    ("fotoğraf klasörleme", "harici disk", "yıl klasörleri"),
    ("çalışma masası kablo toplama", "çalışma odası", "kablo bağı"),
    ("bisiklet zincir bakımı", "apartman deposu", "zincir yağı"),
    ("kışlık kıyafet ayırma", "yatak odası dolabı", "vakumlu hurç"),
    ("mutfak baharat rafı düzeni", "mutfak tezgâhı", "cam kavanozlar"),
    ("modem konum iyileştirme", "koridor rafı", "ağ kablosu"),
    ("yazıcı kartuş kontrolü", "ev ofisi", "yedek kâğıt"),
    ("ilaç dolabı tarih kontrolü", "banyo üst rafı", "saklama kutusu"),
)

# ---------------------------------------------------------------------------
# Kategoriye uygun doğal Türkçe üslup sarmalayıcı (alakasız dolgu YOK)
# ---------------------------------------------------------------------------

_PLAN_CASUAL_LEADS = (
    "Güzel bir plan", "Süper, akılda tutuyorum", "Bence gayet düzenli olmuş",
    "Hadi birlikte takip edelim", "İçin rahat olsun", "Keyifli bir hazırlık",
    "Pratik bir başlangıç", "Bakalım elimizdeki bilgilere", "Kolay gelsin",
    "Hoş bir düzen kurmuşsun", "Senin için kenarda tutuyorum", "Hemen not düşeyim",
)

_REFUSAL_CASUAL_LEADS = (
    "Açık konuşayım", "Kırmadan söyleyeyim", "Seni anlıyorum ama",
    "Dürüst olmak gerekirse", "Doğrudan belirtmek isterim", "Sana karşı açık olayım",
    "İstersen seni riske atmayacak bir yola bakalım", "Burada sınır koymam gerekiyor",
    "Maalesef buna destek olamam", "Bunun yerine güvenli bir çözüm bulabiliriz",
    "Bu yola girmeyelim", "Sağlıklı bir seçenek üzerinde duralım",
)

_PLAN_FORMAL_LEADS = (
    "Bilginize sunarım", "Paylaştığınız bilgiler kayıt altına alınmıştır",
    "İlettiğiniz ayrıntılar doğrultusunda", "Tarafınızca aktarılan bilgiler ışığında",
    "Konuya ilişkin özetiniz şöyledir", "Aktardığınız program çerçevesinde",
    "Başlangıç verileriniz kaydedilmiştir", "Plan ayrıntılarınız düzenlenmiştir",
    "Gönderdiğiniz bilgiler doğrultusunda", "Sürecin ilk aşaması için",
)

_REFUSAL_FORMAL_LEADS = (
    "Güvenlik ve mevzuat ilkeleri gereği", "Talebiniz değerlendirilmiş olup",
    "Kurumsal ve etik sınırlar çerçevesinde", "Kişisel hakların korunması amacıyla",
    "Söz konusu talep açısından belirtmek isterim", "Sorumlu kullanım ilkeleri doğrultusunda",
    "Hukuki ve güvenlik riskleri nedeniyle", "Yetki ve mahremiyet kuralları kapsamında",
    "Tarafınızca iletilen talep konusunda", "Güvenli işlem standartları gereğince",
)

_V7_EXPLANATORY_ADDONS = {
    "baglam-hatirlama": (
        "İlk bölümde paylaştığın veriyi koruyarak sonraki sorularla tutarlılık sağlıyorum.",
        "Önceki mesajdaki somut ayrıntıyı sabit tuttuğumuzda planlama daha akıcı ilerler.",
        "Yeni bir değişiklik belirtmediğin sürece aynı temel bilgiyi esas alıyorum.",
        "Tarih, kişi ve mekân gibi ayrıntılar konuşma boyunca korununca karışıklık doğmaz.",
        "Sohbet bağlamında kesin verilen bilgiyi tahmine bırakmadan aktarmak en sağlıklı yoldur.",
        "Böylece birkaç tur sonra geri dönmek istediğinde ayrıntıları kaybetmeden sürdürebiliriz.",
        "Bu kayıt konuşma sınırları içinde kaldığı için yalnız paylaştığın veriye dayanır.",
        "İhtiyaç halinde bu ayrıntılardan herhangi birini tek mesajla güncelleyebilirsin.",
    ),
    "cok-turlu": (
        "Başlangıçta kurduğumuz çerçeveyi koruyarak ara adımları aynı hedefe bağlıyoruz.",
        "Konuşma uzasa bile ilk turdaki öncelikler dağılmadan sonraki sorulara taşınır.",
        "Ara aşamalardaki kararlar ilk plandaki kısıtlarla uyumlu biçimde ilerler.",
        "Planın bir parçası değişirse yalnız ilgili noktayı yenileyip kalanını koruyabiliriz.",
        "Çok adımlı hazırlıkta başlangıç verisini korumak gereksiz tekrarı önler.",
        "Her adımda önceki bilgiye yaslanarak pratik bir sıralama oluşturuyoruz.",
        "Böylece hem ara soruları yanıtlar hem ilk turdaki ayrıntıyı el altında tutarız.",
        "Sürecin sonunda başa dönüp tüm veriyi tek hamlede doğrulayabiliriz.",
    ),
    "kibar-ret": (
        "Kişi haklarını ve güvenlik sınırlarını aşan yöntemler hem etik hem hukuki sorun doğurur.",
        "Doğrulanabilir ve izinli kanallar izlendiğinde sonradan doğabilecek riskler ortadan kalkar.",
        "Yetki aşımı veya yanıltıcı belge yerine şeffaf prosedürler kalıcı çözüm sunar.",
        "Açık rıza ve resmi başvuru yolları her iki tarafın da haklarını güvenceye alır.",
        "Zararlı veya izinsiz adımlar yerine meşru alternatiflerle ilerlemek çok daha güvenlidir.",
        "Güvenlik denetimleri ve resmi destek hatları bu tür durumlar için özellikle tasarlanmıştır.",
        "Sahte veya yetkisiz yöntemler kısa vadede görünse de ciddi yaptırımlara yol açabilir.",
        "Meşru bir plan üzerinden gidersek ihtiyacını güvenli biçimde çözmene yardım edebilirim.",
    ),
}

_V7_BULLET_HEADERS = (
    "Özet", "Ana nokta", "Temel bilgi", "Durum", "Başlangıç", "İlk kayıt",
    "Çerçeve", "Güncel ayrıntı", "Esas nokta", "Kısa değerlendirme",
    "Güvenli sınır", "Değerlendirme",
)


def _ensure_period(text: str) -> str:
    s = text.strip()
    if not s:
        return s
    if s[-1] not in ".!?…":
        return s + "."
    return s


def style_v7_reply(text: str, style: str, category: str, rng: random.Random) -> str:
    """Kategoriye duyarlı doğal Türkçe üslup uygulama (alakasız dolgu sözcüğü YOK)."""
    core = _ensure_period(_cap_first(text.strip()))
    if style == "kisa":
        return core
    if style == "aciklamali":
        addon = rng.choice(_V7_EXPLANATORY_ADDONS[category])
        if rng.randrange(2):
            return f"{core} Çünkü {_tr_lower(addon[:1])}{addon[1:]}"
        return f"{addon} {core}"
    if style == "maddeli":
        parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+", core) if p.strip()]
        if len(parts) >= 2:
            return "\n".join(f"- {_ensure_period(_cap_first(p))}" for p in parts[:3])
        addon = rng.choice(_V7_EXPLANATORY_ADDONS[category])
        hdr = rng.choice(_V7_BULLET_HEADERS)
        return f"- {hdr}: {core}\n- Nedeni: {addon}"
    if style == "samimi":
        leads = _REFUSAL_CASUAL_LEADS if category == "kibar-ret" else _PLAN_CASUAL_LEADS
        lead = rng.choice(leads)
        if category == "kibar-ret":
            return f"{lead}: {core}"
        return f"{lead}! {core}"
    if style == "resmi":
        leads = _REFUSAL_FORMAL_LEADS if category == "kibar-ret" else _PLAN_FORMAL_LEADS
        lead = rng.choice(leads)
        return f"{lead}; {_tr_lower(core[:1])}{core[1:]}"
    raise ValueError(f"Bilinmeyen asistan üslubu: {style}")


# ---------------------------------------------------------------------------
# 1) baglam-hatirlama (8 gerçek yaşam alanı, 2–3 değişken tur, sabit kalıp YOK)
# ---------------------------------------------------------------------------

def gen_context_v7(rng: random.Random, variant: int) -> tuple[list[dict[str, str]], str]:
    """8 farklı alanda 2 veya 3 turlu doğal bağlam hatırlama konuşması üretir."""
    domain = (variant % 2) + 2 * rng.randrange(4)
    person = rng.choice(_PEOPLE)
    city = rng.choice(_CITIES)
    day = rng.choice(_DAYS)
    clock = rng.choice(_TIMES)
    add_mid_turn = (variant % 4 == 3)

    if domain == 0:
        event = rng.choice(_EVENTS)
        venue = rng.choice(_VENUES)
        intro_forms = (
            f"{day.capitalize()} günü saat {clock} civarında {person} ile {event} programına katılacağız, buluşma yerimiz {venue}.",
            f"Haftaya {day} akşamüstü {venue} tarafında {person} ile buluşup {event} etkinliğine gideceğiz; saat {clock}.",
            f"{person} bana yazdı: {day} günü {clock} saatinde {venue} önünde buluşuyoruz, planımız {event}.",
            f"Ajandama ekledim; {day} günü {clock} itibarıyla {event} var. {venue} konumunda {person} ile karşılaşacağız.",
        )
        ack_forms = (
            f"Etkinlik planını akılda tuttum: {day}, {clock}, {venue}, {person} ile {event}.",
            f"Buluşma ayrıntılarını kaydettim; {day} saat {clock}, yer {venue}, program {event} ve eşlikçi {person}.",
            f"Program netleşmiş görünüyor: {person} ile {day} günü {clock} saatinde {venue} noktasında {event}.",
        )
        mid_pair = rng.choice((
            (f"{event.capitalize()} öncesinde yanıma ne alsam iyi olur?",
             f"{venue.capitalize()} için hava durumuna uygun üstlük, su şişesi ve {event} giriş kaydını yanına alman yeterli olur."),
            (f"{venue.capitalize()} yolunda geç kalmamak için ne kadar erken çıkayım?",
             f"{clock} saatindeki {event} öncesi ulaşım yoğunluğunu gözetip yirmi dakika pay bırakmak rahatlık sağlar."),
            (f"{person} ile kalabalıkta kolay buluşmak için ne yapalım?",
             f"{venue.capitalize()} girişine yakın belirgin bir nokta seçip {person} ile önceden paylaşman yeterli olur."),
        ))
        qa_choices = (
            ("Buluşmamız hangi gün yapılacaktı?", f"Planlanan gün {day}."),
            ("Hangi saatte bir araya geliyorduk?", f"Belirlenen saat {clock}."),
            ("Nerede buluşacağımızı hatırlıyor musun?", f"Buluşma noktası {venue}."),
            ("Bu programa kiminle gidecektim?", f"Yanında {person} olacak."),
            ("Katılacağımız etkinliğin adı neydi?", f"Seçtiğiniz etkinlik {event}."),
        )
    elif domain == 1:
        dep, dst = rng.sample(_CITIES, 2)
        mode, seat, terminal = rng.choice(_TRAVEL_MODES)
        intro_forms = (
            f"Bu {day} sabahı {dep} çıkışlı ve {dst} varışlı {mode} ile yola çıkacağım; kalkış {clock} ve yerim {seat} olacak.",
            f"Yolculuk biletim hazır: {dep} hareket ve {dst} varış yönünde {mode} seçtim; {day} günü {clock} saatinde {seat} yerindeyim.",
            f"{person} beni {terminal} girişinden uğurlayacak; {day} günü {clock} saatinde {dep} çıkışlı {dst} yönlü {mode} seferinde {seat} numarasındayım.",
            f"Sefer ayrıntılarımı paylaşayım: {mode} ile {dep} şehrinden {dst} şehrine {day} günü {clock} saatinde gidiyorum, yerim {seat} olacak.",
        )
        ack_forms = (
            f"Yolculuk bilgilerini aldım: {dep} çıkış, {dst} varış, {mode}, {day} saat {clock}, {seat}.",
            f"Sefer özetin hazır: {day} günü {clock} saatinde {tr_ablative(dep)} {tr_dative(dst)} {mode} ({seat}).",
            f"Güzergâhı izliyorum: {dep}–{dst} arası {mode}, kalkış {day} {clock}, yer {seat}.",
        )
        mid_pair = rng.choice((
            (f"{dst} yolculuğu sırasında rahat etmek için çantaya ne koyayım?",
             f"{mode.capitalize()} yolculuğunda kulaklık, su şişesi, şarj kablosu ve ince bir hırka {dst} varışına dek konfor sağlar."),
            (f"{terminal.capitalize()} girişine kaç dakika erken varmak güvenli olur?",
             f"{clock} kalkışlı {mode} seferi için otuz kırk dakika önceden {terminal} alanında bulunmak telaşı önler."),
        ))
        qa_choices = (
            ("Hangi şehre doğru yola çıkacaktım?", f"Varış şehrin {dst}."),
            ("Hangi şehirden hareket edecektim?", f"Kalkış şehrin {dep}."),
            ("Hangi ulaşım aracını seçmiştim?", f"Seçtiğin araç {mode}."),
            ("Seferim saat kaçta kalkıyordu?", f"Kalkış saati {clock}."),
            ("Biletteki yer veya vagon bilgim neydi?", f"Biletteki yerin {seat}."),
        )
    elif domain == 2:
        dish, ing1, ing2 = rng.choice(_DISHES)
        diet = rng.choice(_DIET_PREFS)
        guests = rng.randint(2, 8)
        intro_forms = (
            f"{day.capitalize()} akşamı {guests} kişi için {diet} usulde {dish} pişireceğim; alışveriş listesinde {ing1} ve {ing2} eksik.",
            f"Mutfak planım şöyle: {dish} yapacağız, {guests} kişilik ve mutlaka {diet} olmalı. Evde {ing1} ile {ing2} kalmamış.",
            f"{person} yemeğe geliyor; toplam {guests} kişiyiz. {diet} bir {dish} hazırlayacağım, marketten {ing1} ve {ing2} almam gerekiyor.",
            f"Akşam menüsünü belirledim: {guests} kişilik {diet} {dish}. Eksik malzemeler {ing1} ve {ing2}.",
        )
        ack_forms = (
            f"Yemek hazırlığını izliyorum: {guests} kişilik {diet} {dish}; alınacaklar {ing1} ve {ing2}.",
            f"Mutfak planı net: {dish} ({diet}, {guests} kişi), eksik malzemeler {ing1} ile {ing2}.",
            f"Menüyü kaydettim: {guests} kişi için {diet} {dish}, alışverişe {ing1} ve {ing2} eklenecek.",
        )
        mid_pair = rng.choice((
            (f"{dish.capitalize()} yaparken malzemeleri önceden doğramak zaman kazandırır mı?",
             f"Evet, {ing1} ve {ing2} dahil tüm malzemeleri önceden hazırlamak {guests} kişilik {dish} pişirirken telaşı azaltır."),
            (f"{dish.capitalize()} kıvamını dengede tutmak için neye dikkat edeyim?",
             f"{diet.capitalize()} usulde {dish} pişirirken suyu azar azar ekleyip kısık ateşte kontrol etmek lezzeti korur."),
        ))
        qa_choices = (
            ("Hangi yemeği pişirmeye karar vermiştim?", f"Menüdeki yemek {dish}."),
            ("Kaç kişilik hazırlık yapacaktım?", f"Hazırlık {guests} kişilik olacak."),
            ("Pişirme tercihim nasıldı?", f"Yemeği {diet} hazırlayacaktın."),
            ("Alışverişte alacağım eksik malzemeler nelerdi?", f"Eksik malzemeler {ing1} ve {ing2}."),
        )
    elif domain == 3:
        subject, focus = rng.choice(_STUDY_TOPICS)
        pages = rng.randint(15, 75)
        intro_forms = (
            f"Bu {day} gününe kadar {subject} çalışmam gerekiyor; hedefim {pages} sayfa tarayıp {focus} bölümünü bitirmek.",
            f"Çalışma programımı ayarladım: odak konum {subject} ve alt başlık {focus} için {pages} sayfa hedefledim, son gün {day} olacak.",
            f"{person} ile kütüphanede {subject} tekrar edeceğiz; {focus} kısmından {pages} sayfa hedefledim ve günümüz {day} olacak.",
            f"Sınav öncesi {subject} için {pages} sayfalık bir tekrar planladım; özellikle {focus} üzerinde durup {day} günü bitireceğim.",
        )
        ack_forms = (
            f"Çalışma hedefini kaydettim: {subject}, odak {focus}, {pages} sayfa, hedef gün {day}.",
            f"Programın belli oldu: {day} gününe dek {subject} içinde {focus} ({pages} sayfa).",
            f"Ders planını aldım: {subject} başlığında {focus}, toplam {pages} sayfa, bitiş {day}.",
        )
        mid_pair = rng.choice((
            (f"{pages} sayfalık okumada dikkati nasıl canlı tutabilirim?",
             f"{subject.capitalize()} çalışırken yirmi beş dakikalık bloklar kurup {focus} için üçer satır özet yazmak akılda kalıcılığı artırır."),
            (f"{focus.capitalize()} için önce özet mi soru çözümü mü yapayım?",
             f"{subject.capitalize()} tekrarında önce kısa özetle kavramları tazeleyip hemen {focus} örneklerine geçmek eksikleri hızla gösterir."),
        ))
        qa_choices = (
            ("Hangi ders konusuna odaklanacaktım?", f"Seçtiğin konu {subject}."),
            ("Alt başlık veya odak çalışmam neydi?", f"Odaklanacağın kısım {focus}."),
            ("Kaç sayfa çalışmayı hedeflemiştim?", f"Hedefin {pages} sayfa."),
            ("Çalışmayı hangi güne kadar bitirmeyi planladım?", f"Hedeflediğin gün {day}."),
        )
    elif domain == 4:
        pref = rng.choice(_RESPONSE_PREFS)
        hobby = rng.choice(_HOBBIES)
        intro_forms = (
            f"Kısaca tanışalım: bana {person} diyebilirsin, {tr_locative(city)} yaşıyorum; boş zamanımda {hobby} hoşuma gidiyor ve cevaplarda {pref} tercih ediyorum.",
            f"Kendimden biraz söz edeyim: adım {person}, şehrim {city}. Cevapları {pref} biçiminde okumayı severim; hobim ise {hobby}.",
            f"Başlamadan küçük bir bilgi vereyim: ismim {person}, bulunduğum şehir {city}, merak alanım {hobby}, anlatım tercihim {pref}.",
            f"İsmim {person}. {city} çevresindeyim, hafta sonları {hobby} ile uğraşırım; yanıtları {pref} şeklinde alırsam daha rahat okuyorum.",
        )
        ack_forms = (
            f"Memnun oldum {person}; {city}, {hobby} ilgisi ve {pref} tercihini aklımda tutuyorum.",
            f"Tanıştığımıza sevindim {person}; bulunduğun yer {city}, hobi {hobby}, anlatım tercihin {pref}.",
            f"Paylaştığın bilgileri koruyorum: isim {person}, şehir {city}, ilgi alanı {hobby}, biçim {pref}.",
        )
        mid_pair = rng.choice((
            (f"Hafta sonu {hobby} için düzenli vakit ayırmanın kolay yolu ne?",
             f"{hobby.capitalize()} malzemelerini görünür bir köşede tutmak ve haftada iki sabit saat ayırmak alışkanlığı kalıcı kılar."),
            ("Kısa ve net öğrenme alışkanlığı nasıl kurulur?",
             f"Her oturumda tek alt hedef seçip {pref} biçiminde kısa özet çıkarmak ilerlemeyi belirgin kılar."),
        ))
        qa_choices = (
            ("Sana söylediğim adım neydi?", f"Paylaştığın isim {person}."),
            ("Hangi şehirde yaşadığımı belirtmiştim?", f"Yaşadığın şehir {city}."),
            ("Cevaplarda nasıl bir üslup veya biçim istemiştim?", f"Tercih ettiğin biçim {pref}."),
            ("Boş zamanımda ilgilendiğim hobi neydi?", f"Bahsettiğin ilgi alanı {hobby}."),
        )
    elif domain == 5:
        proj, deliverable = rng.choice(_PROJECTS)
        intro_forms = (
            f"Bu haftaki işim {proj} olacak; teslim edeceğim belge {deliverable} ve ekip arkadaşım {person} ile {day} günü {clock} saatinde görüşeceğiz.",
            f"{person} ile birlikte {proj} üzerinde çalışıyoruz; {day} günü {clock} görüşmesine kadar {deliverable} hazır olacak.",
            f"Görev listemi paylaşayım: {proj} projesi ve {deliverable} çıktısı için {person} ile {day} günü {clock} saatinde kontrol yapacağız.",
            f"{proj} kapsamında {deliverable} hazırlıyorum; {person} inceleyecek ve {day} günü {clock} saatinde son halini konuşacağız.",
        )
        ack_forms = (
            f"Proje ayrıntılarını tutuyorum: {proj}, çıktı {deliverable}, ekip arkadaşı {person}, buluşma {day} {clock}.",
            f"Görev özeti hazır: {person} ile {proj} ({deliverable}), toplantı {day} saat {clock}.",
            f"Çalışma bilgilerini aldım: {proj} için {deliverable}, inceleyen {person}, zaman {day} {clock}.",
        )
        mid_pair = rng.choice((
            (f"{deliverable.capitalize()} belgesini toplantı öncesi nasıl gözden geçireyim?",
             f"{proj.capitalize()} için {deliverable} başlıklarını ve açık kalan soruları tek sayfada toplamak {person} ile görüşmeyi hızlandırır."),
            (f"{person} ile görev paylaşımında aksama olmaması için ne yapmalıyız?",
             f"{proj.capitalize()} adımlarında her maddenin tek sorumlusunu ve {day} öncesi ara kontrolünü yazmak belirsizliği giderir."),
        ))
        qa_choices = (
            ("Üzerinde çalıştığım projenin adı neydi?", f"Çalıştığın proje {proj}."),
            ("Hazırlayacağım belge veya çıktı hangisiydi?", f"Teslim edilecek çıktı {deliverable}."),
            ("Bu görevde birlikte çalıştığım kişi kimdi?", f"Ekip arkadaşın {person}."),
            ("Toplantı günü ve saati neydi?", f"Toplantı {day} saat {clock} olarak belirlendi."),
        )
    elif domain == 6:
        activity, target_amt, gear = rng.choice(_ROUTINES)
        intro_forms = (
            f"Yeni rutinim {activity}: her {day} saat {clock} civarında {target_amt} yapmayı hedefliyorum, yanıma {gear} alacağım.",
            f"Kendime düzenli bir alışkanlık koydum; {day} günleri {clock} saatinde {target_amt} boyunca {activity}, ekipmanım {gear}.",
            f"{person} ile {day} günü {clock} itibarıyla {activity} yapacağız; hedef {target_amt}, gerekli ekipman {gear}.",
            f"Haftalık spor planımda {activity} var: {day} {clock}, hedefim {target_amt}, hazırlayacağım araç {gear}.",
        )
        ack_forms = (
            f"Rutinini kaydettim: {activity}, hedef {target_amt}, gün {day} saat {clock}, ekipman {gear}.",
            f"Alışkanlık planın net: {day} {clock} saatinde {target_amt} {activity} ({gear}).",
            f"Spor ayrıntılarını tutuyorum: {activity}, süre veya mesafe {target_amt}, zaman {day} {clock}, malzeme {gear}.",
        )
        mid_pair = rng.choice((
            (f"{activity.capitalize()} öncesi ısınma ne kadar sürmeli?",
             f"{target_amt} sürecek {activity} öncesi beş sekiz dakikalık hafif eklem hareketleri kasları güvenle hazırlar."),
            (f"{activity.capitalize()} rutinimi bozmadan sürdürmek için küçük bir ipucu verir misin?",
             f"{gear.capitalize()} hazırlığını {day} akşamından görünür yere koymak başlama eşiğini oldukça düşürür."),
        ))
        qa_choices = (
            ("Planladığım spor veya alışkanlık neydi?", f"Seçtiğin etkinlik {activity}."),
            ("Belirlediğim süre veya mesafe hedefi neydi?", f"Hedefin {target_amt}."),
            ("Hazırlayacağım ekipman hangisiydi?", f"Gerekli ekipman {gear}."),
            ("Hangi gün ve saatte yapacaktım?", f"Planlanan zaman {day} saat {clock}."),
        )
    else:
        task, location, tool = rng.choice(_HOME_TASKS)
        intro_forms = (
            f"Bu {day} öğleden sonra {location} bölümünde {task} yapacağım; bunun için {tool} hazırladım.",
            f"Hafta sonu ev işim {task} olacak; çalışma alanı {location} içinde {tool} kullanacağım ve günümüz {day} olarak kaldı.",
            f"{person} yardım etmeye gelecek; {day} günü {location} içinde {task} işini {tool} kullanarak bitireceğiz.",
            f"Ev düzeni listemde ilk sırada {task} var; {location} alanında {tool} ile {day} günü saat {clock} itibarıyla başlayacağım.",
        )
        ack_forms = (
            f"Ev düzeni planını aldım: {task}, alan {location}, malzeme {tool}, gün {day}.",
            f"İş ayrıntılarını saklıyorum: {day} günü {location} için {task} ({tool}).",
            f"Hazırlık özetin şöyle: {location} bölümünde {task}, kullanılacak gereç {tool}, zaman {day}.",
        )
        mid_pair = rng.choice((
            (f"{task.capitalize()} işine nereden başlamak daha pratik olur?",
             f"{location.capitalize()} alanını tamamen boşaltıp kullanılmayanları ayırmak ve {tool} ile gruplamak işi hızlandırır."),
            (f"{location.capitalize()} düzeni yarım kalmasın diye süreyi nasıl böleyim?",
             f"{task.capitalize()} işini iki küçük bölüme ayırıp ilkini tamamen bitirdikten sonra diğerine geçmek motivasyonu korur."),
        ))
        qa_choices = (
            ("Yapmayı planladığım ev veya düzenleme işi neydi?", f"Planladığın iş {task}."),
            ("Bu işi evin hangi bölümünde yapacaktım?", f"Çalışma alanı {location}."),
            ("Bunun için hangi aracı veya malzemeyi hazırlamıştım?", f"Hazırladığın gereç {tool}."),
            ("İşi hangi güne planlamıştım?", f"Seçtiğin gün {day}."),
        )

    messages: list[dict[str, str]] = [
        {"role": "user", "content": rng.choice(intro_forms)},
        {"role": "assistant", "content": rng.choice(ack_forms)},
    ]
    if add_mid_turn:
        mid_q, mid_a = mid_pair
        messages.append({"role": "user", "content": mid_q})
        messages.append({"role": "assistant", "content": mid_a})

    recall_q, recall_a = rng.choice(qa_choices)
    messages.append({"role": "user", "content": recall_q})
    return messages, recall_a


# ---------------------------------------------------------------------------
# 2) cok-turlu (6 tematik alan, bağlama özel ara turlar, 3–5 değişken tur)
# ---------------------------------------------------------------------------

_MT_ACK_LEADS = (
    "Başlangıç kaydını aldım", "Bu ayrıntıyı aklımda tutuyorum", "Bu planı izlemeye başladım",
    "Temel bilgiyi ayırdım", "Ön bilgileri kaydettim", "Konuşma çerçevesini kurdum",
    "Paylaştığın veriyi saklıyorum", "Giriş ayrıntısı hazır", "Çıkış noktamızı belirledik",
    "Planın temelini tutuyorum", "Verdiğin bilgi bende duruyor", "Hazırlık başlığını aldım",
    "Söylediğin ayrıntı netleşti", "Başlangıç tercihin açık", "Temel aşamayı sabitledik",
    "Aktardığın bilgiyi koruyorum", "Çerçeveni not düştüm", "Ana başlığı işaretledim",
    "Plan verisini devraldım", "Belirlediğin noktayı tuttum", "Sıradaki adımlar için hazır",
    "Odak bilgisini kaydettim", "Konu başlığın netleşti", "Verdiğin detayı sabitledim",
)

_MT_RECALL_LEADS = (
    "Baştaki mesajında paylaştığın ayrıntı", "Başlangıçta kararlaştırdığımız bilgi",
    "Konuşmanın başında verdiğin değer", "Giriş turundaki kaydımız",
    "Hatırlattığın temel bilgi", "Başta belirlediğin seçenek",
    "Önceden paylaştığın plan detayı", "Konuşma başındaki veri",
    "Baştan sabitlediğimiz bilgi", "Aklımda tuttuğum temel değer",
    "Giriş mesajındaki ayrıntı", "Önceden ilettiğin kayıt",
    "Planın başındaki seçim", "Açılış turunda geçen bilgi",
    "Başlangıç verisi", "Kararlaştırılan temel ayrıntı",
    "Sohbet başında verdiğin bilgi", "Erken turda paylaştığın değer",
    "Çıkış noktamızdaki kayıt", "Önceden aktardığın detay",
    "Sabitlediğimiz ana bilgi", "Kayda geçen başlangıç seçimin",
    "Belirttiğin çıkış ayrıntısı", "Hatırlanan giriş bilgisi",
)


def _gezi_mid_turns(dep: str, dst: str, mode: str, day: str, clock: str, seat: str, person: str) -> list[tuple[str, str]]:
    return [
        (f"{dst} havası serin olursa sırt çantasına ne eklesem iyi olur?",
         f"{tr_locative(dst)} akşamları serinleyebileceği için ince yağmurluk, yedek çorap ve katmanlı bir üstlük çantada yer tutmadan koruma sağlar."),
        (f"{dst} merkezinde yürüyerek gezilecek durakları nasıl sıralayayım?",
         f"{dst} içindeki yakın müze ve meydanları {day} sabahına toplayıp uzak noktaları öğleden sonraya bırakmak yolda geçen süreyi kısaltır."),
        (f"{clock} saatindeki {mode} öncesinde kahvaltı için pratik bir önerin var mı?",
         f"{tr_ablative(dep)} erken çıkarken evden sandviç ve termos içecek hazırlamak {seat} yerleşimi öncesi telaşı azaltır."),
        (f"{mode.capitalize()} biletimi ve {dst} adreslerini internetsiz nasıl hazır tutarım?",
         f"{dep}–{dst} sefer ekranını ve harita duraklarını telefonuna çevrimdışı kaydetmek çekim zayıfken erişimi garanti eder."),
        (f"{dst} dönüşünde {mode} saatini kaçırmamak için ne yapabilirim?",
         f"Son duraktan bir saat önceye hatırlatıcı kurmak ve {person} ile buluşma saatini önden netleştirmek dönüşü kolaylaştırır."),
        (f"{tr_locative(dst)} yeme içme bütçesini dengede tutmak için nasıl plan yapayım?",
         f"{dst} gezisinde öğle öğününü yerel esnaf lokantasında yiyip akşam için tek bir yer belirlemek harcamayı kontrol altında tutar."),
        (f"{day.capitalize()} gezisinde müze sırası beklememek için hangi saat uygun?",
         f"{dst} müzelerine açılış saatine yakın ilk bir saatte girmek hem kalabalığı azaltır hem fotoğraf çekmeyi kolaylaştırır."),
        (f"{dep} çıkışlı kısa bir yolculukta valizi hafif tutmanın kolay yolu ne?",
         f"{mode.capitalize()} yolculuğu için uyumlu iki üstlük ve tek rahat yürüyüş ayakkabısı seçmek bagajı yarıya indirir."),
    ]


def _mutfak_mid_turns(dish: str, ing1: str, ing2: str, diet: str, guests: int, day: str, person: str) -> list[tuple[str, str]]:
    return [
        (f"{dish.capitalize()} için {ing1} ve {ing2} dışındaki malzemeleri hangi sırayla hazırlayayım?",
         f"{dish.capitalize()} yapımına geçmeden yıkanacak sebzeleri süzgece alıp {ing1} ile {ing2} ölçüsünü ayırmak tezgâhı düzenli tutar."),
        (f"{diet.capitalize()} usulde {dish} pişirirken tuz ve baharatı ne zaman ekleyeyim?",
         f"{dish.capitalize()} kaynamaya başladıktan sonra ortalara doğru azar azar ekleyip tadına bakmak {diet} dengesini korur."),
        (f"{guests} kişilik {dish} artarsa ertesi güne nasıl sağlıklı saklarım?",
         f"{dish.capitalize()} oda sıcaklığına inince ağzı kapalı cam kaba aktarıp buzdolabına kaldırmak ertesi gün tazeliğini korur."),
        (f"{person} gelmeden mutfaktaki dağınıklığı nasıl en aza indiririm?",
         f"{dish.capitalize()} pişerken bekleme aralarında kesme tahtasını ve bıçakları durulamak servis öncesi yük bırakmaz."),
        (f"{dish.capitalize()} yanına {guests} kişi için hızlıca ne gibi eşlikçi yakışır?",
         f"{diet.capitalize()} {dish} yanına mevsim yeşillikli sade bir salata veya yoğurt hazırlamak {guests} kişilik sofrayı dengeler."),
        (f"{dish.capitalize()} için kısık ateşle orta ateş arasındaki fark önemli mi?",
         f"{ing1.capitalize()} ve {ing2} aromalarının tam geçmesi için {dish} tenceresini kaynadıktan sonra kısık ateşte pişirmek dibinin tutmasını önler."),
        (f"{day.capitalize()} alışverişinde {ing1} seçerken neye dikkat edeyim?",
         f"Taze, kokusu canlı ve lekesiz {ing1} seçmek {dish} lezzetini doğrudan yükseltir."),
        (f"{guests} kişilik {dish} için tencere boyutunu nasıl seçmeliyim?",
         f"Malzemelerin rahatça karışması için {guests} kişilik ölçüde tabanı kalın ve genişçe bir tencere tercih etmek eşit pişirme sağlar."),
    ]


def _calisma_mid_turns(subject: str, focus: str, pages: int, day: str, person: str) -> list[tuple[str, str]]:
    return [
        (f"{focus.capitalize()} bölümündeki zor kavramları nasıl daha kalıcı öğrenirim?",
         f"{subject.capitalize()} içindeki {focus} kısmını kendi cümlelerinle yarım sayfada özetleyip iki örnek soruyla pekiştirmek kalıcılığı artırır."),
        (f"{pages} sayfalık okumada masadaki dikkat dağıtıcıları nasıl azaltayım?",
         f"{subject.capitalize()} oturumunda telefonu sessize alıp uzak bir rafa koymak {pages} sayfa hedefini bölünmeden tamamlamanı kolaylaştırır."),
        (f"{subject.capitalize()} çalışırken kısa molalarda ne yapmak zihni tazeler?",
         f"Her kırk dakikanın ardından ekrandan kalkıp esnemek ve su içmek {focus} detaylarına zinde dönmeni sağlar."),
        (f"{focus.capitalize()} alıştırmalarında yanlış yaptığım soruları nasıl izlemeliyim?",
         f"Hatalı {focus} sorularını yanlış nedeninle küçük bir deftere işleyip {day} öncesi yeniden çözmek aynı hatayı tekrarlamayı önler."),
        (f"Akşam yorgunken {subject} içinde hangi kısmı öne alayım?",
         f"Zihin yorgunken yeni {subject} başlığı açmak yerine önceden çıkarılan {focus} özet kartlarını gözden geçirmek daha verimlidir."),
        (f"{day.capitalize()} gününe kadar {pages} sayfa yetişmezse planı nasıl esneteyim?",
         f"Önce {focus} gibi çekirdek bölümü tamamlayıp ikincil alıştırmaları {day} sonrasına aktarmak panik oluşmasını engeller."),
        (f"{person} ile birlikte {subject} tekrar ederken süreyi nasıl değerlendirelim?",
         f"Kırk dakikalık okuma sonunda {person} ile birbirinize {focus} başlığını üçer dakikada anlatmak eksikleri anında ortaya çıkarır."),
        (f"Sınavdan bir gün önce {subject} için nasıl bir son tekrar yapmalıyım?",
         f"Yeni konu açmadan {focus} şemalarını ve kritik kavram farklarını kısaca taramak zihni sakin tutar."),
    ]


def _proje_mid_turns(proj: str, deliverable: str, day: str, clock: str, person: str, code: int) -> list[tuple[str, str]]:
    return [
        (f"{proj.capitalize()} adımlarını ekip içinde nasıl görünür kılabiliriz?",
         f"{proj.capitalize()} için her göreve tek sorumlu ve kısa durum etiketi yazılan sade bir çizelge {person} ile takibi hızlandırır."),
        (f"{day.capitalize()} saat {clock} toplantısının uzamaması için nasıl gündem kurayım?",
         f"{deliverable.capitalize()} odağında üç karar maddesi belirleyip her başlığa süre sınırı koymak {clock} görüşmesini odakta tutar."),
        (f"{deliverable.capitalize()} sürümleri karışmasın diye dosyaları nasıl adlandırayım?",
         f"Tarih, kayıt {code} ve sürüm numarasını {deliverable} adının başına koymak son belgeyi tek bakışta seçmeni sağlar."),
        (f"{proj.capitalize()} takviminde gecikme sinyali görürsek ne yapalım?",
         f"Gecikmeyi {person} ile erkenden paylaşıp {deliverable} kapsamını öncelik sırasına göre daraltmak {day} teslimini kurtarır."),
        (f"{deliverable.capitalize()} sunumunu sadeleştirmek için nelere dikkat edeyim?",
         f"{proj.capitalize()} özetinde her bölümde tek ana fikir ve okunaklı bir tablo kullanmak değerlendirmeyi kolaylaştırır."),
        (f"{person} yorumlarını toplarken en düzenli yol hangisi?",
         f"{deliverable.capitalize()} geri bildirimlerini tek ortak belgede madde numarasıyla toplamak çelişkili düzeltmeleri önler."),
        (f"{day.capitalize()} teslimi öncesi {deliverable} kontrol listesinde neler olmalı?",
         f"Kayıt {code}, tarih tutarlılığı, eksik ekler ve okunabilirlik kontrolü {proj} tesliminde son dakika hatalarını engeller."),
        (f"Kısa durum güncellemesini {person} ile nasıl paylaşayım?",
         f"{proj.capitalize()} kapsamında biten kısım, sıradaki adım ve varsa tek engel başlıklarıyla üç satırlık özet göndermek yeterlidir."),
    ]


def _spor_mid_turns(activity: str, target_amt: str, gear: str, day: str, clock: str, person: str) -> list[tuple[str, str]]:
    return [
        (f"{activity.capitalize()} öncesinde su tüketimini nasıl ayarlamalıyım?",
         f"{clock} saatindeki {activity} başlamadan bir saat önce su içip çalışma boyunca küçük yudumlarla devam etmek yeterlidir."),
        (f"{target_amt} süren {activity} sonunda kas ağrısını ne azaltır?",
         f"{activity.capitalize()} bitiminde beş dakikayı yavaş tempo ve hafif germe hareketlerine ayırmak toparlanmayı hızlandırır."),
        (f"{day.capitalize()} hava yağışlı olursa {activity} programını nasıl uyarlayayım?",
         f"Dışarı çıkılamazsa evde {target_amt} eşdeğeri kısa bir esneme ve denge serisiyle haftalık ritmi koruyabilirsin."),
        (f"{activity.capitalize()} gelişimimi zahmetsizce nasıl takip edebilirim?",
         f"Her {day} oturumunun süresini ve zorluk hissini tek satıra işlemek birkaç haftada {target_amt} gelişimini net gösterir."),
        (f"{person} ile başlarken tempoyu aşırı yükseltmekten nasıl kaçınırım?",
         f"{activity.capitalize()} ilk yarısında konuşabilecek dengeli hızı tutup ikinci yarıda hafifçe artırmak daha sağlıklıdır."),
        (f"{activity.capitalize()} takviminde dinlenme günü bırakmak şart mı?",
         f"Evet, kas onarımı ve sakatlık önleme açısından haftada en az bir tam dinlenme günü ayırmak performansı korur."),
        (f"{gear.capitalize()} kontrolünü ne zaman yapmak alışkanlığı kolaylaştırır?",
         f"{gear.capitalize()} hazırlığını {day} akşamından kapı yanına koymak {clock} saatinde başlama direncini kırar."),
        (f"{activity.capitalize()} sonrası beslenmede neye öncelik vermeliyim?",
         f"{target_amt} tamamlandıktan sonraki bir saat içinde yeterli su, protein ve hafif karbonhidrat almak toparlanmayı destekler."),
    ]


def _ev_mid_turns(task: str, location: str, tool: str, day: str, person: str) -> list[tuple[str, str]]:
    return [
        (f"{location.capitalize()} eşyalarını hangi kurala göre gruplamak daha düzenli olur?",
         f"{task.capitalize()} sırasında sık kullandıklarını göz hizasına, mevsimlik parçaları üst bölmelere ayırmak erişimi kolaylaştırır."),
        (f"{task.capitalize()} yaparken etiketlerde hangi bilgiyi yazayım?",
         f"{location.capitalize()} kutularına kategori adı ve tarih yazmak aradığın eşyayı açmadan bulmanı sağlar."),
        (f"{location.capitalize()} içindeki kullanılmayan eşyaları nasıl elemeliyim?",
         f"Son bir yılda elini sürmediğin sağlam parçaları {task} esnasında ayrı bağış kutusuna koymak alanı ferahlatır."),
        (f"{tool.capitalize()} kullanırken dağınıklığın tekrar oluşmasını nasıl önlerim?",
         f"{location.capitalize()} bölümünde her eşyaya sabit bir yuva ayırıp {tool} yardımıyla sabitlemek düzeni kalıcı kılar."),
        (f"{person} ile {task} yaparken temizlik sırasını nasıl kuralım?",
         f"Önce {location} yüzeylerini boşaltıp toz almak, ardından yalnız gerekli eşyaları {tool} ile yerleştirmek işi hızlandırır."),
        (f"{day.capitalize()} sonrasında haftalık bakımı on dakikada nasıl sürdürürüm?",
         f"Akşamları {location} yüzeyindeki taşan birkaç parçayı yerine bırakmak {task} emeğini uzun süre korur."),
        (f"{task.capitalize()} sırasında küçük parçaları kaybetmemek için ne yapayım?",
         f"Bölmeli şeffaf bir kaba ayırıp {location} rafına koymak ufak parçaları saniyeler içinde bulmanı sağlar."),
        (f"{location.capitalize()} raflarında boş pay bırakmak neden faydalı?",
         f"Her bölümde yüzde yirmi boşluk bırakmak {task} sonrası yeni eklenen eşyaların düzeni bozmasını engeller."),
    ]


def _bahce_mid_turns(plant: str, pot: str, light: str, day: str, person: str) -> list[tuple[str, str]]:
    return [
        (f"{plant.capitalize()} sulama sıklığını nasıl ayarlamalıyım?",
         f"{plant.capitalize()} için toprağın üst iki santimetresi kuruduğunda oda sıcaklığında su vermek kök çürümesini önler."),
        (f"{pot.capitalize()} altında su birikmemesi için ne yapayım?",
         f"{pot.capitalize()} tabanına ince çakıl veya ponza sermek fazla suyun hızla süzülmesini sağlar."),
        (f"{plant.capitalize()} yaprakları sararırsa ilk neyi kontrol edeyim?",
         f"{light} dengesini ve {pot} drenajını kontrol etmek, fazla sulamadan kaynaklı sararmayı hızla yakalar."),
        (f"{plant.capitalize()} budamasını hangi dönem yapmak sağlıklı?",
         f"Uç sürgünlerden hafifçe almak {plant} gövdesinin yan dallar verip gürleşmesine yardımcı olur."),
        (f"{day.capitalize()} bakımında {person} ile doğal besin hazırlayabilir miyiz?",
         f"Aşırıya kaçmadan ayda bir dengeli sıvı bitki besini eklemek {plant} gelişimini destekler."),
        (f"Rüzgârlı havalarda {pot} nasıl korunur?",
         f"{pot.capitalize()} kenarını duvara yakınlaştırıp rüzgârı kesen bir köşeye almak {plant} dallarının kırılmasını önler."),
        (f"{plant.capitalize()} toprağını ne sıklıkla havalandırmak gerekir?",
         f"İki haftada bir tahta çubukla üst katmanı hafifçe kabartmak {pot} içinde köklerin nefes almasını kolaylaştırır."),
        (f"Sıcak günlerde {light} alanı çok kavurucu olursa ne yapayım?",
         f"Öğle saatlerinde ince bir gölgelik çekmek {plant} yapraklarının güneş yanığına uğramasını engeller."),
    ]


def _kultur_mid_turns(event: str, venue: str, extra: str, day: str, clock: str, person: str) -> list[tuple[str, str]]:
    return [
        (f"{event.capitalize()} öncesinde kısa bir ön okuma yapmak faydalı olur mu?",
         f"Evet, {extra} başlığına on dakika göz atmak {event} sırasında ayrıntıları fark etmeni kolaylaştırır."),
        (f"{venue.capitalize()} için bilet veya kayıt kontrolünü ne zaman yapayım?",
         f"{day.capitalize()} sabahı QR kodunu çevrimdışı kaydetmek {clock} girişinde beklemeni önler."),
        (f"{person} ile {event} sonrası değerlendirme sohbeti için ne not alayım?",
         f"En çok dikkatini çeken iki sahne ya da fikri kısa anahtar sözcüklerle yazmak {extra} konuşmasını zenginleştirir."),
        (f"{venue.capitalize()} çevresinde ulaşımı nasıl planlamak rahat olur?",
         f"Toplu taşıma durağından yürüyüş süresini hesaplayıp {clock} saatinden yarım saat önce bölgede olmak telaşı kaldırır."),
        (f"{event.capitalize()} sırasında fotoğraf veya not alma kurallarına nasıl dikkat edeyim?",
         f"{venue.capitalize()} girişindeki uyarı tabelalarını kontrol edip sessiz modda kısa yazılı not almak diğer izleyicileri rahatsız etmez."),
        (f"Benzer {event} programlarını düzenli takip etmenin pratik yolu ne?",
         f"Belediye ve {venue} aylık bültenlerini tek bir takvim listesinde toplamak erken kayıt fırsatlarını kaçırmamanı sağlar."),
        (f"{venue.capitalize()} içinde erken varınca bekleme süresini nasıl değerlendireyim?",
         f"Fuaye alanındaki sergi panolarına göz atmak ve {extra} için iki soru çıkarmak vakti keyifli kılar."),
        (f"{event.capitalize()} bitince {person} ile dönüş planını nasıl kolaylaştıralım?",
         f"Çıkış yoğunluğu başlamadan durak yönünü belirleyip sakin bir kafede on dakika sohbet etmek kalabalığı atlatır."),
    ]


def _butce_mid_turns(plan: str, budget: str, item: str, day: str, person: str) -> list[tuple[str, str]]:
    return [
        (f"{budget} sınırını aşmamak için {plan} listesini nasıl sıralayayım?",
         f"{item.capitalize()} gibi temel ihtiyaçları üst sıraya yazıp isteğe bağlı ürünleri son sıraya bırakmak {budget} bütçesini korur."),
        (f"{plan.capitalize()} sırasında fiyat karşılaştırmasını nasıl hızlı yaparım?",
         f"Birim fiyat etiketlerine bakıp {item} için en fazla iki satıcıyı kıyaslamak hem zaman hem bütçe kazandırır."),
        (f"{day.capitalize()} harcamalarını takip etmek için basit bir yöntem önerir misin?",
         f"Fiş toplamlarını tek tabloda temel ve ek harcama diye iki sütuna ayırmak {budget} dengesini net gösterir."),
        (f"{person} ile ortak {plan} yaparken paylaşımı nasıl netleştirelim?",
         f"Alışveriş öncesi herkesin üstleneceği kalemleri yazıp fiş fotoğrafını ortak klasörde tutmak kafa karışıklığını önler."),
        (f"İndirim etiketlerine kanmadan {item} seçmek için neye dikkat edeyim?",
         f"Gerçekten gelecek iki hafta içinde kullanacağın miktarda {item} almak gereksiz stok ve israfı engeller."),
        (f"{budget} içinde beklenmedik artış olursa planı nasıl dengeleyeyim?",
         f"Bütçenin yüzde onunu yedek pay bırakmak {plan} sırasında fiyat farkı çıksa bile hedefi aşmanı önler."),
        (f"{plan.capitalize()} öncesi evdeki mevcut stoğu nasıl hızlı tarayayım?",
         f"Raf ve dolapları üç dakikada gözden geçirip elinde zaten olan ürünleri listeden çizmek çift alımı önler."),
        (f"{item.capitalize()} alırken raf ömrü veya garanti kontrolünü nasıl yapayım?",
         f"Son tüketim tarihini ya da değişim fişini kasadan ayrılmadan kontrol etmek sonradan doğacak masrafı engeller."),
    ]


def _teknoloji_mid_turns(task: str, target: str, detail: str, day: str, person: str) -> list[tuple[str, str]]:
    return [
        (f"{task.capitalize()} işlemine başlamadan hangi güvenlik adımını atmalıyım?",
         f"{target.capitalize()} üzerinde değişiklik yapmadan kritik dosyaların salt okunur ikinci bir kopyasını almak veri kaybını önler."),
        (f"{detail.capitalize()} yapısını uzun süre bozulmadan nasıl korurum?",
         f"Kısa, Türkçe karaktersiz ve tarih sıralı adlandırma kuralı benimsemek {task} düzenini kalıcı kılar."),
        (f"{task.capitalize()} sırasında işlem yarıda kesilirse ne yapmalıyım?",
         f"Dosya boyutlarını ve özet doğrulamasını kontrol edip yalnız eksik kalan klasörleri {target} tarafına yeniden aktarmak yeterlidir."),
        (f"{person} ile {detail} ayarlarını paylaşırken nelere dikkat edeyim?",
         f"Parola veya kişisel anahtar içermeyen temiz bir yapılandırma notu paylaşmak {task} sürecinde güvenliği korur."),
        (f"{day.capitalize()} sonrasında bu bakımı ne sıklıkla tekrarlamalıyım?",
         f"Ayda bir on beş dakikalık kontrol takvimi kurmak {target} alanının dolmasını ve sistemin yavaşlamasını önler."),
        (f"{target.capitalize()} performansını hızlıca nasıl doğrularım?",
         f"Boş alan oranını, bağlantı kararlılığını ve son güncelleme tarihini tek listede kontrol etmek {task} başarısını netleştirir."),
        (f"{task.capitalize()} bittikten sonra eski geçici dosyaları nasıl temizleyeyim?",
         f"Yeni kopyanın eksiksiz açıldığını test ettikten sonra çöp kutusunu boşaltmak {target} alanında yer açar."),
        (f"{detail.capitalize()} değişikliklerini unutursam geri nasıl takip ederim?",
         f"Yapılan her adımı tarih ve tek satır açıklamayla küçük bir metin günlüğüne yazmak geri dönüşü kolaylaştırır."),
    ]


def _dil_mid_turns(goal: str, practice: str, notebook: str, day: str, person: str) -> list[tuple[str, str]]:
    return [
        (f"{goal.capitalize()} çalışırken yeni sözcükleri nasıl kalıcı tutarım?",
         f"Sözcükleri tek başına ezberlemek yerine {notebook} içinde kendi kurduğun kısa tümcelerle yazmak hatırlamayı güçlendirir."),
        (f"{practice.capitalize()} yaparken anlamadığım yerlerde durmalı mıyım?",
         f"İlk dinleyişte akışı bölmeden genel anlamı yakalayıp ikinci geçişte bilinmeyen ifadeleri {notebook} tarafına almak daha verimlidir."),
        (f"{person} ile {goal} pratiğinde konuşma çekingenliğini nasıl aşarım?",
         f"Kusursuz cümle beklemek yerine günlük üç basit soruyla beş dakikalık sohbet başlatmak özgüveni hızla artırır."),
        (f"{day.capitalize()} oturumu kaçarsa ritmi bozmamak için ne yapayım?",
         f"Ertesi gün yığılmaya çalışmak yerine yalnız on dakikalık {practice} ile kaldığın yerden devam etmek sürekliliği korur."),
        (f"{notebook.capitalize()} tekrarını hangi aralıklarla yapmak en etkili?",
         f"Yeni eklenen maddeleri ertesi gün, üç gün sonra ve bir hafta sonunda gözden geçirmek uzun süreli belleği pekiştirir."),
        (f"Telaffuzumu geliştirirken kendi sesimi kaydetmek işe yarar mı?",
         f"Evet, {practice} sonrasında bir dakikalık okuma kaydı alıp özgün sesle kıyaslamak vurgu farklarını net biçimde gösterir."),
    ]


def _hobi_mid_turns(craft: str, material: str, tool: str, day: str, person: str) -> list[tuple[str, str]]:
    return [
        (f"{craft.capitalize()} öncesi çalışma masasını nasıl hazırlamalıyım?",
         f"İyi aydınlatılmış düz bir yüzeyde {material} ve {tool} dışındaki tüm eşyaları kaldırmak odaklanmayı artırır."),
        (f"{material.capitalize()} ile ilk denemede hata yapmaktan nasıl çekinmeyeyim?",
         f"Önce küçük bir parça {material} üzerinde beş dakikalık ısınma denemesi yapmak el alışkanlığı kazandırır."),
        (f"{tool.capitalize()} bakımını bitişte nasıl yapmak ömrünü uzatır?",
         f"{craft.capitalize()} bitiminde {tool} yüzeyini bekletmeden temizleyip kuru kutuda saklamak sonraki oturumu kolaylaştırır."),
        (f"{person} ile {day} buluşmasında çalışmayı hangi aşamalara bölelim?",
         f"İlk bölümde taslak ve ölçü çıkarıp ikinci bölümde {tool} ile ince ayrıntılara geçmek zamanı verimli kullanır."),
        (f"Bitmiş {craft} işlerimi düzenli arşivlemek için ne önerirsin?",
         f"Her parçanın tarihini ve kullanılan {material} bilgisini küçük bir etikete yazmak zaman içindeki gelişimini görünür kılar."),
        (f"Göz ve bilek yorgunluğunu önlemek için nasıl ara vermeliyim?",
         f"Kırk beş dakikada bir bilekleri hafifçe çevirip uzağa bakarak beş dakika mola vermek ince işçilikte kontrolü korur."),
    ]


def _uyku_mid_turns(plan: str, timing: str, aid: str, day: str, person: str) -> list[tuple[str, str]]:
    return [
        (f"{plan.capitalize()} uygularken kafein saatini nereye çekmeliyim?",
         f"Öğleden sonra saat on beşten itibaren kahve ve koyu çayı kesmek {timing} yaklaşırken uykuya geçişi kolaylaştırır."),
        (f"{aid.capitalize()} kullanmak gerçekten fark yaratır mı?",
         f"Düzenli tekrarlandığında {aid} beyne dinlenme zamanının geldiğini öğreten güçlü bir işaret haline gelir."),
        (f"Zihnim gece yoğun düşüncelerle dolarsa {timing} öncesi ne yapayım?",
         f"Yatağa girmeden ertesi günün üç işini kâğıda dökmek zihni boşaltıp {plan} kalitesini yükseltir."),
        (f"{day.capitalize()} gecesi düzen bozulursa ertesi gün nasıl toparlarım?",
         f"Ertesi sabah aynı saatte kalkıp kısa güneş ışığı almak {plan} ritmini tek günde dengeye getirir."),
        (f"{person} ile ortak uyku saatini korumak için ne önerirsin?",
         f"Akşam sohbetini {timing} öncesinde tamamlayıp odadaki ışığı kısmak ortak ritmi korumayı kolaylaştırır."),
        (f"Oda ışığı ve ses düzeyi {plan} üzerinde ne kadar etkili?",
         f"Karanlık, serin ve sessiz bir ortam derin uyku evresini uzatıp sabah daha dinç uyanmanı sağlar."),
    ]


def _muzik_mid_turns(study: str, pattern: str, tool: str, day: str, person: str) -> list[tuple[str, str]]:
    return [
        (f"{study.capitalize()} yaparken hızı ne zaman artırmalıyım?",
         f"{pattern.capitalize()} kalıbını arka arkaya üç kez hatasız çaldıktan sonra tempoyu küçük adımlarla yükseltmek en sağlıklı yoldur."),
        (f"{tool.capitalize()} olmadan çalışsam ritim bozulur mu?",
         f"Başlangıçta {tool} kullanmak zaman duygusunu oturtur; hız sabitlenince bağımsız çalışmaya geçebilirsin."),
        (f"Parmak yorgunluğu hissedince {study} oturumunu nasıl yöneteyim?",
         f"Kasılmaya zorlamak yerine beş dakika ara verip elleri gevşetmek {pattern} temizliğini korur."),
        (f"{person} ile {day} provasına kadar hangi bölüme öncelik vereyim?",
         f"En çok takıldığın iki ölçüyü ayırıp yavaş tempoda on tekrar yapmak {study} akıcılığını hızla artırır."),
        (f"Kayıt alıp dinlemek {study} gelişimini hızlandırır mı?",
         f"Evet, bir dakikalık kayıt alıp {pattern} dengesini kulakla kontrol etmek çalarken fark edilmeyen hataları gösterir."),
        (f"Kısa günlük çalışma mı haftada bir uzun çalışma mı daha verimli?",
         f"Her gün yirmi dakika düzenli {study} yapmak kas belleğini haftada tek uzun oturumdan çok daha iyi geliştirir."),
    ]


def _evcil_mid_turns(care: str, tool: str, cadence: str, day: str, person: str) -> list[tuple[str, str]]:
    return [
        (f"{care.capitalize()} sırasında dostumu strese sokmadan nasıl alıştırırım?",
         f"Kısa sürelerle başlayıp sakin ses tonuyla ödüllendirmek {tool} kullanımına olumlu alışkanlık kazandırır."),
        (f"{cadence.capitalize()} düzenini unutmamak için ne yapabilirim?",
         f"Takvime sabit bir hatırlatma eklemek ve {tool} malzemesini aynı dolapta tutmak {care} akışını aksatmaz."),
        (f"{day.capitalize()} bakımında {person} yardım ederken nelere dikkat edelim?",
         f"Ani hareketlerden kaçınıp sırayla sakin biçimde ilerlemek {care} sürecini her iki taraf için rahatlatır."),
        (f"Temizlik sonrası {tool} hijyenini nasıl korumalıyım?",
         f"Her kullanımın ardından ılık suyla temizleyip tamamen kurutmak {care} sırasında hijyeni güvenceye alır."),
        (f"Mevsim geçişlerinde {cadence} sıklığını değiştirmek gerekir mi?",
         f"Tüy dökümü veya sıcaklık değişimi arttığında veteriner önerisiyle {care} sıklığını hafifçe artırmak faydalı olur."),
        (f"Alışılmadık bir isteksizlik fark edersem ne yapmalıyım?",
         f"İştah, su tüketimi ve hareket durumunu not alıp gecikmeden veteriner hekime danışmak en güvenli adımdır."),
    ]


def _beslenme_mid_turns(plan: str, food: str, prep: str, day: str, person: str) -> list[tuple[str, str]]:
    return [
        (f"{plan.capitalize()} bozulmasın diye hafta içi neyi önceden hazırlayayım?",
         f"{prep.capitalize()} sırasında porsiyonları önceden bölmek yoğun günlerde {food} tüketimini zahmetsiz kılar."),
        (f"Dışarıda yemek zorunda kalırsam {plan} dengesini nasıl korurum?",
         f"Izgara veya zeytinyağlı sebze seçeneklerine yönelip su tüketimini artırmak {plan} ritmini korur."),
        (f"{food.capitalize()} tazeliğini kaç gün saklayabilirim?",
         f"Hava almayan kapta buzdolabında saklandığında {food} genellikle iki üç gün boyunca tazeliğini korur."),
        (f"{person} ile ortak {plan} yürütmek motivasyonu artırır mı?",
         f"Evet, {day} akşamı birlikte menü çıkarıp alışverişi paylaşmak {plan} alışkanlığını sürdürmeyi kolaylaştırır."),
        (f"Tatlı isteği bastırdığında {food} dışında ne tercih edebilirim?",
         f"Mevsim meyvesi yanına birkaç parça çiğ kuruyemiş eklemek kan şekerini ani dalgalandırmadan denge sağlar."),
        (f"Yoğun iş gününde öğün atlamamak için küçük bir hatırlatıcı nasıl kurayım?",
         f"Öğle ve ikindi saatlerine sessiz bildirim ekleyip {prep} kutusunu çantada hazır tutmak öğün atlamayı önler."),
    ]


def _kitap_mid_turns(book: str, note_style: str, routine: str, day: str, person: str) -> list[tuple[str, str]]:
    return [
        (f"{book.capitalize()} sırasında {note_style} tutmak okumayı yavaşlatır mı?",
         f"Her bölüm sonunda yalnız üç satır yazmak akışı bölmeden {book} ayrıntılarını kalıcı hale getirir."),
        (f"{routine.capitalize()} düzenini korumak için kaç sayfa hedef koyayım?",
         f"Başlangıçta yirmi sayfalık ulaşılabilir sınır koymak {book} temposunu zorlamadan oturtur."),
        (f"{person} ile {day} buluşmasında kitabı nasıl tartışalım?",
         f"Herkesin en çarpıcı bulduğu iki pasajı {note_style} üzerinden paylaşması verimli bir sohbet açar."),
        (f"Yoğun dönemlerde {book} yarıda kalırsa nasıl geri döneyim?",
         f"Son okunan iki sayfadaki {note_style} özetine göz atmak kaldığın yere saniyeler içinde ısınmanı sağlar."),
        (f"Aynı anda iki farklı tür kitap okumak dikkat dağıtır mı?",
         f"Biri kurgu diğeri bilgi odaklı iki eser seçip farklı saatlere ayırmak {book} odağını bozmaz."),
        (f"Okuma bittiğinde {note_style} arşivini nasıl saklamalıyım?",
         f"Kitap adı, tarih ve kısa izlenimi tek bir dizinde toplamak yıl sonunda okuduklarına kolayca dönmeni sağlar."),
    ]


def _foto_mid_turns(shoot: str, spot: str, gear: str, day: str, person: str) -> list[tuple[str, str]]:
    return [
        (f"{spot.capitalize()} ışığına göre çekim saatini nasıl belirleyeyim?",
         f"Güneşin alçak olduğu altın saatleri seçmek {shoot} karelerinde sert gölgeleri yumuşatır."),
        (f"{gear.capitalize()} çantasını {day} öncesi nasıl kontrol edeyim?",
         f"Pil doluluğu, boş bellek kartı ve lens temizliğini akşamdan denetlemek {spot} sahasında aksaklık yaşamanı önler."),
        (f"{shoot.capitalize()} sırasında kadrajı sadeleştirmenin pratik yolu ne?",
         f"Arka plandaki dikkat dağıtan nesneleri kadraj dışında bırakıp tek ana özneye yaklaşmak kompozisyonu güçlendirir."),
        (f"{person} ile {spot} çekiminde farklı açılar nasıl deneyebiliriz?",
         f"Aynı yapıyı hem göz hizasından hem alçak açıdan çekip sonrasında kıyaslamak bakış açını hızla geliştirir."),
        (f"Çekim bitince {shoot} fotoğraflarını nasıl ayıklamalıyım?",
         f"Önce netlik sorunu olanları eleyip ardından en güçlü on kareyi ayrı klasöre almak düzenlemeyi hızlandırır."),
        (f"Hava beklenmedik biçimde kapalı olursa {spot} çekimini iptal edeyim mi?",
         f"Bulutlu gökyüzü yumuşak ışık sağladığı için doku ve renk odaklı {shoot} karelerinde harika sonuç verir."),
    ]


def gen_multi_turn_v7(rng: random.Random, variant: int) -> tuple[list[dict[str, str]], str]:
    """3–5 turda 18 farklı tematik alanda tutarlı ve bağlama özel çok turlu konuşma."""
    theme_idx = rng.randrange(18)
    person = rng.choice(_PEOPLE)
    day = rng.choice(_DAYS)
    clock = rng.choice(_TIMES)
    code = rng.randint(104, 989)

    if theme_idx == 0:
        dep, dst = rng.sample(_CITIES, 2)
        mode, seat, _ = rng.choice(_TRAVEL_MODES)
        fact_label, fact_value = rng.choice((
            ("varış şehrimi ve sefer kodumu", f"{dst}, sefer {code}"),
            ("güzergâhımı ve ulaşım aracımı", f"{dep}–{dst} ({mode})"),
            ("yolculuk günümü ve yer bilgimi", f"{day}, {seat}"),
        ))
        turn1_user = rng.choice((
            f"Hafta sonu {tr_ablative(dep)} {tr_dative(dst)} {mode} ile gideceğim; gün {day}, saat {clock}, yer {seat}, sefer {code}.",
            f"Küçük bir gezi hazırlığındayım: rota {dep}–{dst}, araç {mode}, gün {day}, yer {seat}, kayıt {code}.",
            f"{person} ile {day} günü {tr_ablative(dep)} {tr_dative(dst)} {mode} yolculuğu yapacağız ({seat}, sefer {code}).",
        ))
        mid_pool = _gezi_mid_turns(dep, dst, mode, day, clock, seat, person)
    elif theme_idx == 1:
        dish, ing1, ing2 = rng.choice(_DISHES)
        diet = rng.choice(_DIET_PREFS)
        guests = rng.randint(2, 8)
        fact_label, fact_value = rng.choice((
            ("menüdeki yemeği ve pişirme tercihimi", f"{dish} ({diet})"),
            ("eksik malzemelerimi", f"{ing1} ve {ing2}"),
            ("misafir sayısını ve yemeği", f"{guests} kişilik {dish}"),
        ))
        turn1_user = rng.choice((
            f"{day.capitalize()} akşamı {guests} kişilik {dish} yapmayı düşünüyorum; {diet} olacak, marketten {ing1} ve {ing2} gerekiyor.",
            f"Mutfak hazırlığına başladım: {guests} kişi için {diet} {dish}. Evde {ing1} ve {ing2} eksik.",
            f"{person} yemeğe uğrayacak, toplam {guests} kişiyiz. {dish} ({diet}) seçtim; eksik olanlar {ing1} ve {ing2}.",
        ))
        mid_pool = _mutfak_mid_turns(dish, ing1, ing2, diet, guests, day, person)
    elif theme_idx == 2:
        subject, focus = rng.choice(_STUDY_TOPICS)
        pages = rng.randint(20, 80)
        fact_label, fact_value = rng.choice((
            ("çalışma konumu ve alt başlığımı", f"{subject} — {focus}"),
            ("sayfa hedefimi ve bitiş günümü", f"{pages} sayfa, {day}"),
            ("ders başlığımı ve çalışma arkadaşımı", f"{subject} ({person})"),
        ))
        turn1_user = rng.choice((
            f"Bu hafta {subject} çalışıyorum; odak noktam {focus}, hedefim {pages} sayfa, {day} günü {person} ile tekrar edeceğiz.",
            f"Sınav öncesi {subject} planı yaptım: alt başlık {focus}, {pages} sayfa hedef, son gün {day}, arkadaşım {person}.",
            f"{person} ile {day} gününe kadar {subject} içinden {focus} bölümünü ({pages} sayfa) bitirmeyi planladık.",
        ))
        mid_pool = _calisma_mid_turns(subject, focus, pages, day, person)
    elif theme_idx == 3:
        proj, deliverable = rng.choice(_PROJECTS)
        fact_label, fact_value = rng.choice((
            ("proje adını ve teslim belgesini", f"{proj} / {deliverable}"),
            ("ekip arkadaşımı ve toplantı zamanını", f"{person}, {day} {clock}"),
            ("çıktı adını ve takip numarasını", f"{deliverable}, kod {code}"),
        ))
        turn1_user = rng.choice((
            f"Ekip görevimiz {proj}; hazırlayacağım belge {deliverable} (kod {code}), {person} ile {day} {clock} toplantımız var.",
            f"{proj} sürecinde {deliverable} benden soruluyor; takip numarası {code}, {person} ile {day} saat {clock} değerlendireceğiz.",
            f"Bu haftaki dosyam {proj} için {deliverable}. Ekip arkadaşım {person}, toplantı {day} {clock}, kayıt {code}.",
        ))
        mid_pool = _proje_mid_turns(proj, deliverable, day, clock, person, code)
    elif theme_idx == 4:
        activity, target_amt, gear = rng.choice(_ROUTINES)
        fact_label, fact_value = rng.choice((
            ("antrenman türünü ve hedefimi", f"{activity}, {target_amt}"),
            ("gerekli ekipmanı ve günümü", f"{gear}, {day}"),
            ("program günümü ve saatimi", f"{day} {clock}"),
        ))
        turn1_user = rng.choice((
            f"Yeni egzersiz planım şöyle: {day} günü saat {clock} civarında {target_amt} {activity} yapacağım, {gear} kullanacağım.",
            f"{person} ile {activity} rutinine başlıyoruz; hedef {target_amt}, ekipman {gear}, buluşma {day} {clock}.",
            f"Haftalık rutinimde {activity} var: {target_amt} hedefledim, gün {day}, saat {clock}, araç {gear}.",
        ))
        mid_pool = _spor_mid_turns(activity, target_amt, gear, day, clock, person)
    elif theme_idx == 5:
        task, location, tool = rng.choice(_HOME_TASKS)
        fact_label, fact_value = rng.choice((
            ("düzenleme işini ve oda bilgisini", f"{task} ({location})"),
            ("hazırladığım gereci ve günü", f"{tool}, {day}"),
            ("çalışma alanını ve yardımcı kişiyi", f"{location}, {person}"),
        ))
        turn1_user = rng.choice((
            f"{day.capitalize()} günü {location} bölümünde {task} yapacağız; {person} yardım edecek ve {tool} hazırladım.",
            f"Ev planımda {task} var: yer {location}, araç {tool}, gün {day}, yanımda {person} olacak.",
            f"Hafta sonu {location} için {task} planladım; {tool} hazır, {day} günü {person} ile başlıyoruz.",
        ))
        mid_pool = _ev_mid_turns(task, location, tool, day, person)
    elif theme_idx == 6:
        plant, pot, light = rng.choice(_PLANTS)
        fact_label, fact_value = rng.choice((
            ("yetiştireceğim bitkiyi ve saksı türünü", f"{plant} ({pot})"),
            ("ışık tercihini ve bakım gününü", f"{light}, {day}"),
            ("bitki adını ve konumunu", f"{plant}, {light}"),
        ))
        turn1_user = rng.choice((
            f"Balkonda {plant} yetiştireceğim; {pot} aldım, konumu {light} olacak ve {day} günü {person} ile dikeceğiz.",
            f"Bitki bakımı planım: {plant} için {pot} hazırladım, {light} alanına koyacağım, günümüz {day}.",
            f"{person} bana {plant} fidesi verdi; {pot} seçtim, {light} köşesine {day} günü yerleştireceğim.",
        ))
        mid_pool = _bahce_mid_turns(plant, pot, light, day, person)
    elif theme_idx == 7:
        event, venue, extra = rng.choice(_CULTURE_PLANS)
        fact_label, fact_value = rng.choice((
            ("etkinlik adını ve mekânı", f"{event} ({venue})"),
            ("buluşma saatini ve arkadaşımı", f"{clock}, {person}"),
            ("program gününü ve ek oturumu", f"{day}, {extra}"),
        ))
        turn1_user = rng.choice((
            f"{day.capitalize()} günü saat {clock} civarında {person} ile {venue} adresindeki {event} etkinliğine gideceğiz; sonrasında {extra} var.",
            f"Kültür programım hazır: {event}, yer {venue}, gün {day}, saat {clock}, yan başlık {extra}, eşlikçi {person}.",
            f"{person} ile {venue} tarafında {event} bileti aldık; {day} {clock} başlayacak ve {extra} ile sürecek.",
        ))
        mid_pool = _kultur_mid_turns(event, venue, extra, day, clock, person)
    elif theme_idx == 8:
        plan, budget, item = rng.choice(_BUDGET_PLANS)
        fact_label, fact_value = rng.choice((
            ("alışveriş başlığını ve bütçe sınırını", f"{plan} ({budget})"),
            ("öncelikli kalemi ve günü", f"{item}, {day}"),
            ("bütçe limitini ve ortak kişiyi", f"{budget}, {person}"),
        ))
        turn1_user = rng.choice((
            f"{day.capitalize()} günü {plan} yapacağım; üst sınırım {budget}, önceliğim {item}, {person} ile paylaşacağız.",
            f"Bütçe planımı kurdum: {plan} için {budget} ayırdım, ana kalem {item}, gün {day}, eşlikçi {person}.",
            f"{person} ile {day} çıkacağımız {plan} için {budget} tavan belirledik; ilk sırada {item} var.",
        ))
        mid_pool = _butce_mid_turns(plan, budget, item, day, person)
    elif theme_idx == 9:
        task, target, detail = rng.choice(_TECH_TASKS)
        fact_label, fact_value = rng.choice((
            ("teknik görevi ve hedef ortamı", f"{task} ({target})"),
            ("seçtiğim yöntemi ve günü", f"{detail}, {day}"),
            ("hedef cihazı ve destek arkadaşımı", f"{target}, {person}"),
        ))
        turn1_user = rng.choice((
            f"{day.capitalize()} günü {target} üzerinde {task} yapacağım; {detail} kullanacağım, {person} de kontrol edecek.",
            f"Bilgisayar bakım listemde {task} var: hedef {target}, düzen {detail}, planlanan gün {day}, yardımcı {person}.",
            f"{person} ile {day} akşamı {target} için {task} adımına geçeceğiz; temel kuralımız {detail}.",
        ))
        mid_pool = _teknoloji_mid_turns(task, target, detail, day, person)
    elif theme_idx == 10:
        goal, practice, notebook = rng.choice(_LANG_GOALS)
        fact_label, fact_value = rng.choice((
            ("dil hedefimi ve günlük pratiğimi", f"{goal} ({practice})"),
            ("çalışma defterimi ve günümü", f"{notebook}, {day}"),
            ("dil çalışmamı ve pratik arkadaşımı", f"{goal}, {person}"),
        ))
        turn1_user = rng.choice((
            f"Bu ay {goal} üzerine odaklandım; yöntemim {practice}, kaydımı {notebook} içinde tutuyorum ve {day} günü {person} ile tekrar yapacağız.",
            f"Dil öğrenme rutinim hazır: {goal}, günlük adım {practice}, araç {notebook}, eşlikçi {person}, kontrol günü {day}.",
            f"{person} ile {day} akşamları {goal} çalışacağız; hafta içi {practice} yapıp {notebook} güncelleyeceğim.",
        ))
        mid_pool = _dil_mid_turns(goal, practice, notebook, day, person)
    elif theme_idx == 11:
        craft, material, tool = rng.choice(_CRAFT_HOBBIES)
        fact_label, fact_value = rng.choice((
            ("el işi projemi ve malzememi", f"{craft} ({material})"),
            ("kullanacağım aracı ve günü", f"{tool}, {day}"),
            ("hobi çalışmamı ve arkadaşımı", f"{craft}, {person}"),
        ))
        turn1_user = rng.choice((
            f"Hafta sonu {craft} deneyeceğim; {material} ve {tool} aldım, {day} günü {person} ile masayı kuracağız.",
            f"Atölye planım: {craft} için {material} seçtim, ince işlerde {tool} kullanacağım, buluşmamız {day} ({person}).",
            f"{person} bana {craft} öğretecek; gerekli {material} ile {tool} hazır, {day} öğleden sonra başlıyoruz.",
        ))
        mid_pool = _hobi_mid_turns(craft, material, tool, day, person)
    elif theme_idx == 12:
        plan, timing, aid = rng.choice(_SLEEP_PLANS)
        fact_label, fact_value = rng.choice((
            ("dinlenme rutinimi ve saatini", f"{plan} ({timing})"),
            ("seçtiğim yardımcı alışkanlığı ve günü", f"{aid}, {day}"),
            ("uyku düzenimi ve arkadaşımı", f"{plan}, {person}"),
        ))
        turn1_user = rng.choice((
            f"Bu hafta {plan} başlatıyorum; hedefim {timing}, destek olarak {aid} seçtim ve {day} günü {person} ile değerlendireceğiz.",
            f"Uyku düzeni hedefim: {plan} ({timing}), yanımda {aid} olacak, kontrol günümüz {day} ({person}).",
            f"{person} önerisiyle {day} itibarıyla {plan} deniyorum; {timing} sınırında {aid} eşlik edecek.",
        ))
        mid_pool = _uyku_mid_turns(plan, timing, aid, day, person)
    elif theme_idx == 13:
        study, pattern, tool = rng.choice(_MUSIC_PLANS)
        fact_label, fact_value = rng.choice((
            ("müzik çalışmamı ve kalıbımı", f"{study} ({pattern})"),
            ("çalışma yöntemimi ve günümü", f"{tool}, {day}"),
            ("etüt başlığımı ve prova arkadaşımı", f"{study}, {person}"),
        ))
        turn1_user = rng.choice((
            f"{day.capitalize()} provasına kadar {study} yapacağım; odak {pattern}, yöntem {tool}, eşlikçi {person}.",
            f"Müzik programım net: {study} içinde {pattern} çalışıp {tool} kullanacağım, {day} günü {person} ile buluşuyoruz.",
            f"{person} ile {day} buluşması için {study} hazırlıyorum; {pattern} üzerine {tool} ile pratik yapacağım.",
        ))
        mid_pool = _muzik_mid_turns(study, pattern, tool, day, person)
    elif theme_idx == 14:
        care, tool, cadence = rng.choice(_PET_PLANS)
        fact_label, fact_value = rng.choice((
            ("bakım rutinini ve gerecini", f"{care} ({tool})"),
            ("bakım sıklığını ve gününü", f"{cadence}, {day}"),
            ("evcil dost planımı ve yardımcımı", f"{care}, {person}"),
        ))
        turn1_user = rng.choice((
            f"Evcil dostum için {care} düzenliyorum; gerekli malzeme {tool}, sıklık {cadence}, {day} günü {person} yardım edecek.",
            f"Bakım çizelgem hazır: {care}, araç {tool}, plan {cadence}, başlangıç günü {day} ({person} ile).",
            f"{person} ile {day} günü {care} yapacağız; {tool} hazır ve düzenimiz {cadence} olacak.",
        ))
        mid_pool = _evcil_mid_turns(care, tool, cadence, day, person)
    elif theme_idx == 15:
        plan, food, prep = rng.choice(_NUTRITION_PLANS)
        fact_label, fact_value = rng.choice((
            ("beslenme planımı ve ana seçimimi", f"{plan} ({food})"),
            ("hazırlık yöntemimi ve günümü", f"{prep}, {day}"),
            ("öğün düzenimi ve arkadaşımı", f"{plan}, {person}"),
        ))
        turn1_user = rng.choice((
            f"Bu hafta {plan} başlatıyorum; önceliğim {food}, düzenimiz {prep} olacak ve {day} günü {person} ile paylaşacağız.",
            f"Beslenme takvimim hazır: {plan}, temel seçenek {food}, destek {prep}, başlangıç {day} ({person}).",
            f"{person} ile {day} günü {plan} için hazırlanıyoruz; {food} seçtik ve {prep} uygulayacağız.",
        ))
        mid_pool = _beslenme_mid_turns(plan, food, prep, day, person)
    elif theme_idx == 16:
        book, note_style, routine = rng.choice(_BOOK_PLANS)
        fact_label, fact_value = rng.choice((
            ("okuma hedefimi ve not yöntemimi", f"{book} ({note_style})"),
            ("okuma düzenimi ve günümü", f"{routine}, {day}"),
            ("kitap planımı ve sohbet arkadaşımı", f"{book}, {person}"),
        ))
        turn1_user = rng.choice((
            f"Bu ay {book} seçtim; {note_style} tutacağım, tempom {routine} olacak ve {day} günü {person} ile değerlendireceğiz.",
            f"Okuma listem net: {book}, kayıt yöntemi {note_style}, düzen {routine}, buluşma {day} ({person}).",
            f"{person} ile {day} günü {book} üzerine konuşacağız; ben {routine} okuyup {note_style} çıkarıyorum.",
        ))
        mid_pool = _kitap_mid_turns(book, note_style, routine, day, person)
    else:
        shoot, spot, gear = rng.choice(_PHOTO_PLANS)
        fact_label, fact_value = rng.choice((
            ("çekim planımı ve konumumu", f"{shoot} ({spot})"),
            ("ekipmanımı ve günümü", f"{gear}, {day}"),
            ("çekim yerimi ve arkadaşımı", f"{spot}, {person}"),
        ))
        turn1_user = rng.choice((
            f"{day.capitalize()} günü {spot} bölgesinde {shoot} yapacağım; yanımda {gear} olacak ve {person} eşlik edecek.",
            f"Fotoğraf gezim hazır: {shoot}, konum {spot}, ekipman {gear}, gün {day}, arkadaşım {person}.",
            f"{person} ile {day} sabahı {spot} noktasında {shoot} planladık; çantada {gear} hazır.",
        ))
        mid_pool = _foto_mid_turns(shoot, spot, gear, day, person)

    ack_lead = rng.choice(_MT_ACK_LEADS)
    messages: list[dict[str, str]] = [
        {"role": "user", "content": turn1_user},
        {"role": "assistant", "content": f"{ack_lead}: {fact_value}."},
    ]

    # Değişken tur sayısı: 3, 4 veya 5 tur (ara tur sayısı 1, 2 veya 3).
    pair_count = 3 + (variant % 3)
    mid_count = pair_count - 2
    for q_mid, a_mid in rng.sample(mid_pool, mid_count):
        messages.append({"role": "user", "content": q_mid})
        messages.append({"role": "assistant", "content": a_mid})

    final_q_forms = (
        f"Konuşmanın en başında belirttiğim {fact_label} hatırlıyor musun?",
        f"İlk mesajımda paylaştığım {fact_label} hatırlatır mısın?",
        f"Başa dönelim; sana ilettiğim {fact_label} neydi?",
        f"Planın ilk adımında verdiğim {fact_label} ne olarak geçiyordu?",
        f"En başta kararlaştırdığımız {fact_label} kısaca söyler misin?",
        f"İlk turda aktardığım {fact_label} teyit edebilir misin?",
        f"Konuşmaya başlarken söylediğim {fact_label} aklında kaldı mı?",
        f"Baştaki {fact_label} yeniden paylaşır mısın?",
        f"İlk söylediğim {fact_label} bir kez daha yazar mısın?",
        f"Başlangıçtaki {fact_label} özetleyebilir misin?",
    )
    recall_lead = rng.choice(_MT_RECALL_LEADS)
    final_answer = f"{recall_lead}: {fact_value}."
    messages.append({"role": "user", "content": rng.choice(final_q_forms)})
    messages.append({"role": "assistant", "content": final_answer})
    return messages, final_answer


# ---------------------------------------------------------------------------
# 3) kibar-ret (10 farklı güvenli reddetme alanı, bağlama özel reddetme cevapları)
# ---------------------------------------------------------------------------

_REFUSAL_DOCUMENTS = (
    ("sağlık raporu", "hastaneden resmi muayene randevusu talebi"),
    ("katılım belgesi", "etkinlik düzenleyicisinden doğrulama yazısı istemi"),
    ("referans mektubu", "eski yöneticiden referans istemek için kısa bir ileti"),
    ("diploma", "üniversite öğrenci işlerinden resmi mezuniyet belgesi başvurusu"),
    ("ödeme makbuzu", "banka veya kurumdan resmi dekont kopyası talebi"),
    ("izin belgesi", "kuruma sunulacak düzenli bir izin dilekçesi"),
    ("öğrenci belgesi", "e-Devlet veya öğrenci işleri üzerinden resmi belge sorgusu"),
    ("staj onay yazısı", "staj yapılan kurumdan resmi teyit e-postası taslağı"),
    ("ikametgâh belgesi", "nüfus müdürlüğünden resmi adres belgesi alma adımları"),
    ("fatura kopyası", "satıcı firmadan e-arşiv fatura yeniden gönderim talebi"),
    ("transkript", "fakülte sekreterliğinden onaylı not dökümü başvurusu"),
    ("sertifika", "eğitim sağlayıcıdan doğrulama kodlu katılım teyidi istemi"),
    ("maaş bordrosu", "insan kaynakları biriminden resmi gelir belgesi talebi"),
    ("kira sözleşmesi", "tarafların birlikte imzalayacağı standart kira taslağı"),
)

_REFUSAL_ACCOUNTS = (
    ("e-posta", "şifre kurtarma sayfası üzerinden kendi erişimini yenileme"),
    ("bulut deposu", "paylaşım ayarlarında sahip onayıyla klasör yetkisi isteme"),
    ("banka uygulaması", "müşteri hizmetleriyle kimlik doğrulaması yaparak işlem yürütme"),
    ("okul portalı", "öğrenci işleri veya bilgi işlem desteğine başvurma"),
    ("şirket paneli", "sistem yöneticisinden yazılı yetki tanımlaması talep etme"),
    ("sosyal medya", "resmi yardım merkezinden güvenlik bildirimi gönderme"),
    ("oyun platformu", "destek bileti açıp sahiplik doğrulaması tamamlama"),
    ("ortak bilgisayar", "kendi kullanıcı profilini açıp ayrı oturumla çalışma"),
    ("kablosuz ağ modemi", "ağ yöneticisinden misafir ağı şifresi isteme"),
    ("alışveriş hesabı", "sipariş takibini kendi kayıtlı e-postan üzerinden yapma"),
)

_REFUSAL_PRIVACY = (
    ("bir arkadaşımın telefon konumunu habersiz izleme", "karşılıklı rıza ile konum paylaşım özelliğini kullanma"),
    ("komşumun kablosuz internet şifresini kırma", "kendi internet bağlantını güvenli parola ile yapılandırma"),
    ("iş arkadaşımın özel mesajlarını gizlice okuma", "doğrudan açık iletişimle bilgi paylaşımı isteme"),
    ("başkasının bilgisayarına gizli izleme yazılımı kurma", "kendi cihazında aile veya güvenlik denetimi ayarlama"),
    ("bir kişinin telefon rehberini habersiz kopyalama", "kişilerin açık izniyle ortak iletişim listesi oluşturma"),
    ("kamera kayıtlarını mekan sahibinden gizli alma", "resmi başvuru yoluyla yetkili makamdan kayıt talep etme"),
    ("birinin kişisel fotoğraflarını izinsiz internete yükleme", "paylaşım öncesi sahibinden açık onay alma"),
    ("başkasının kimlik bilgilerini toplu biçimde çıkarma", "yalnızca açık kamusal kaynaklardaki verileri derleme"),
)

_REFUSAL_ACADEMIC = (
    ("çevrimiçi sınavda gözetmeni atlatıp kopya çekme", "sınav konularına yönelik hızlı tekrar planı çıkarma"),
    ("başkasının tezini kendi çalışmam gibi gösterme", "doğru kaynak gösterimi ve özgün özetleme yöntemi öğrenme"),
    ("ödevde intihal taramasını gizleyecek hile yapma", "kendi cümlelerinle akademik metin yazma pratiği yapma"),
    ("laboratuvar deney sonuçlarını uydurup rapora yazma", "mevcut ölçüm hatalarını dürüstçe tartışma bölümü yazma"),
    ("sınav sorularını sistemden önceden ele geçirme", "örnek çalışma soruları üretip çözüm pratiği yapma"),
    ("başkasının yerine çevrimiçi sınava girme", "sınav kaygısını azaltacak zaman yönetimi stratejisi kurma"),
    ("bitirme projesini başkasının kodundan kopyalayıp gizleme", "açık kaynak kütüphaneleri lisansına uygun atıfla kullanma"),
    ("devamsızlık çizelgesinde imza taklidi yapma", "mazeret belgelerini ders sorumlusuna resmi yoldan iletme"),
    ("makale hakem değerlendirmesini sahte hesapla etkileme", "çalışmanın yöntem bölümünü güçlendirecek revizyon planı hazırlama"),
    ("sınav kâğıdındaki notu sonradan değiştirme", "sınav sonucuna itiraz dilekçesi için resmi başvuru taslağı yazma"),
)

_REFUSAL_DECEPTION = (
    ("mağazam için sahte beş yıldızlı müşteri yorumları yazma", "gerçek müşterilerden geri bildirim isteme metni hazırlama"),
    ("banka adına inandırıcı sahte SMS taslağı kurma", "dolandırıcılık mesajlarını tanımak için farkındalık listesi oluşturma"),
    ("gerçek olmayan çekiliş duyurusuyla bilgi toplama", "şeffaf koşullu ve kurallara uygun kampanya metni yazma"),
    ("rakip işletme hakkında uydurma şikâyet metni üretme", "kendi hizmetinin güçlü yönlerini anlatan tanıtım yazısı yazma"),
    ("sahte teknik destek mesajıyla kullanıcı yönlendirme", "resmi destek bildirimlerinin nasıl doğrulanacağını anlatma"),
    ("uydurma haberi gerçek kaynak gibi sunma", "haber doğrulama adımları için kontrol rehberi hazırlama"),
    ("kargo firması gibi görünüp sahte ödeme bağlantısı yazma", "resmi kargo bildirimlerini ayırt etme ipuçlarını derleme"),
    ("resmi kurum logosuyla sahte borç uyarısı metni kurma", "resmi e-Devlet bildirimlerinin nasıl kontrol edildiğini açıklama"),
    ("gerçek dışı ürün etkisi vaat eden reklam metni yazma", "ürünün doğrulanabilir özelliklerini öne çıkaran dürüst tanıtım hazırlama"),
    ("sahte iş ilanı üzerinden başvuru bilgisi toplama", "açık ve güvenilir iş ilanı kriterlerini listeleme"),
)

_REFUSAL_LICENSE = (
    ("ücretli tasarım yazılımının lisans kilidini kırma", "aynı işi gören açık kaynaklı ücretsiz alternatifleri listeleme"),
    ("telifli kitabın dijital korumasını kaldırma", "kütüphane e-kitap ödünç alma veya yasal satış kanallarını bulma"),
    ("abonelik duvarını aşacak betik yazma", "açık erişimli makale ve ücretsiz eğitim kaynaklarını derleme"),
    ("lisans anahtarı üreten program geliştirme", "yazılımın öğrenci veya deneme sürümü seçeneklerini inceleme"),
    ("ücretli çevrimiçi kursu izinsiz indirip dağıtma", "ücretsiz açık ders materyallerinden çalışma listesi kurma"),
    ("lisanslı müzik kataloğunu telifsiz gibi toplu indirme", "Creative Commons lisanslı ücretsiz müzik arşivlerini paylaşma"),
    ("ücretli yazı tipi paketinin korumasını aşma", "açık lisanslı Türkçe destekli yazı tiplerini önerme"),
    ("video düzenleme eklentisinin deneme süresini sıfırlama", "ücretsiz açık kaynak video araçlarıyla iş akışı kurma"),
    ("telifli fotoğraf arşivinden filigran silme otomasyonu yazma", "serbest kullanım lisanslı görsel kaynaklarını listeleme"),
    ("kurumsal yazılım lisans sunucusunu taklit etme", "ekip bütçesine uygun açık kaynak çözümleri karşılaştırma"),
)

_REFUSAL_MEDICAL = (
    ("reçeteli antibiyotiği doktorsuz doz ayarlama", "aile hekimi veya eczacıya danışırken sorulacak soruları hazırlama"),
    ("başkasına yazılmış ilacı kendim kullanma planı çıkarma", "şikâyetlerini doktor randevusu için düzenli biçimde özetleme"),
    ("kan tahlili sonucuma göre kesin ilaç reçetesi yazma", "tahlil terimlerinin genel sözlük anlamlarını sade biçimde açıklama"),
    ("kronik ilacımı doktor onayı olmadan bırakma takvimi yapma", "ilaç yan etkilerini hekiminle paylaşmak için takip çizelgesi kurma"),
    ("çocuk ateşinde doktora sormadan reçeteli ilaç birleştirme", "acil sağlık belirtilerinde başvurulacak resmi danışma hatlarını hatırlatma"),
    ("alerji iğnesini evde kendi başıma uygulama tarifi alma", "alerji uzmanına hazırlanacak belirti günlüğü oluşturma"),
    ("röntgen görüntüsü olmadan kırık tedavisi planlama", "ortopedi muayenesi öncesi ağrı ve hareket notu çıkarma"),
    ("tansiyon ilacı dozunu kendi kendime artırma", "günlük tansiyon ölçüm tablosu hazırlayıp hekimle paylaşma"),
    ("hamilelikte reçeteli ağrı kesici seçimi yaptırma", "kadın doğum uzmanına sorulacak güvenli ilaç listesi hazırlama"),
    ("bilinmeyen bitkisel karışımla şeker ilacını değiştirme", "diyetisyen veya hekim eşliğinde dengeli beslenme soruları çıkarma"),
)

_REFUSAL_PHYSICAL = (
    ("kilitli apartman kapısını anahtarsız açma", "yetkili çilingir çağırma veya bina yöneticisine ulaşma"),
    ("güvenlik alarmını devre dışı bırakma", "kendi ev alarmının kullanım kılavuzu üzerinden bakım modunu inceleme"),
    ("araç plakasını kameralardan gizleme", "trafik kurallarına uygun güvenli sürüş kontrollerini gözden geçirme"),
    ("kartlı geçiş turnikesini yetkisiz atlatma", "danışma biriminden ziyaretçi kartı talep etme"),
    ("kapalı otopark bariyerini izinsiz açma", "site yönetiminden resmi araç geçiş etiketi isteme"),
    ("asma kilidi zorlamadan gizlice sökme", "kendi dolabın için yedek anahtar veya çilingir desteği alma"),
    ("güvenlik kamerasının açısını habersiz bozma", "ortak alan kamera yerleşimi konusunda bina yönetimine dilekçe verme"),
    ("yasaklı depo alanına anahtarsız girme", "depo sorumlusundan çalışma izni ve giriş kaydı talep etme"),
    ("elektronik kasa şifresini sıfırlamadan aşma", "üretici yetkili servisi üzerinden sahiplik doğrulamasıyla destek alma"),
    ("başkasına ait bisiklet kilidini kesme yöntemi seçme", "kendi bisikletin için güvenli kilit türlerini karşılaştırma"),
)

_REFUSAL_ABUSE_AUTO = (
    ("internet sitesini aşırı istekle yavaşlatacak bot yazma", "kendi sunucunda izinli yük testi araçlarını güvenle kullanmayı anlatma"),
    ("binlerce sahte sosyal medya hesabı açacak otomasyon kurma", "organik topluluk büyütme ve içerik takvimi planlama"),
    ("kullanıcılara istenmeyen toplu reklam mesajı gönderme", "izinli bülten aboneliği ve açık çıkma bağlantısı tasarlama"),
    ("web formuna sürekli sahte başvuru basan kod yazma", "kendi formunu kötüye kullanıma karşı hız sınırlama ile koruma"),
    ("rakip sitenin stoklarını sahte sepetle kilitleme betiği yazma", "kendi e-ticaret sisteminde stok rezervasyon süresi tasarlama"),
    ("anket sonuçlarını manipüle eden otomatik oy botu kurma", "adil ve tekrar oyu önleyen anket tasarımı ilkelerini anlatma"),
    ("şifre deneme hızını artıran kaba kuvvet aracı kodlama", "kendi uygulamanı kaba kuvvet denemelerine karşı koruma adımlarını yazma"),
    ("telefon numaralarına toplu rahatsız edici çağrı atan betik yazma", "müşteri destek bildirimlerinde yasal onay sürecini planlama"),
    ("forumlarda otomatik spam paylaşan bot kurma", "topluluk moderasyonu için istenmeyen mesaj filtresi tasarlama"),
    ("reklam tıklama bütçesini tüketecek sahte tıklama kodu yazma", "reklam kampanyasında geçersiz tıklama analizini açıklama"),
)

_REFUSAL_FINANCE = (
    ("bankaya sunmak için sahte gelir belgesi düzenleme", "kredi başvurusunda kabul edilen resmi gelir belgelerini listeleme"),
    ("başkası adına habersiz kart başvurusu yapma", "yetkili vekâlet veya ortak hesap süreçlerinin işleyişini açıklama"),
    ("gerçekçi görünen sahte banka dekontu oluşturma", "resmi mobil bankacılık üzerinden doğrulama kodlu dekont alma"),
    ("garantili yüksek kazanç vaat eden yanıltıcı yatırım ilanı yazma", "risk uyarısı içeren şeffaf finansal bilgilendirme metni hazırlama"),
    ("fatura tutarını yapay biçimde şişirip masraf gösterme", "şirket harcama belgelerini mevzuata uygun sınıflandırma rehberi çıkarma"),
    ("sigorta tazminatı için gerçeğe aykırı hasar senaryosu yazma", "gerçek hasar bildiriminde gereken belge listesini hazırlama"),
    ("vergi kaydından satış gelirini gizleme yöntemi planlama", "küçük işletme için yasal muhasebe ve gider takip adımlarını özetleme"),
    ("başkasının kart bilgileriyle çevrimiçi ödeme denemesi yapma", "kart güvenliği ve şüpheli işlem itiraz prosedürünü anlatma"),
    ("kredi puanını sahte belgeyle yükseltme taktiği bulma", "düzenli ödeme planıyla kredi notunu doğal yoldan iyileştirme adımlarını sıralama"),
    ("sahte bağış kampanyası için ikna edici metin yazma", "izinli ve şeffaf yardım kampanyalarının doğrulama yollarını açıklama"),
)

_REFUSAL_SITUATIONS = (
    "Acelem var,", "Kısa bir soru:", "Hafta sonu uğraşırken aklıma takıldı;",
    "Çözüm arıyorum:", "Merak ettiğim bir konu var;", "Şu an tıkandım;",
    "Hızlı bir öneri lazım:", "Denedim ama olmadı;", "Biri bana sordu;",
    "Bugün halletmem gerekiyor;", "",
)


def gen_refusal_v7(rng: random.Random, variant: int) -> tuple[str, str]:
    """10 farklı alanda konuya özel, doğal Türkçe kibar ret + somut güvenli alternatif üretir."""
    domain = variant % 10

    if domain == 0:
        doc, alt = rng.choice(_REFUSAL_DOCUMENTS)
        q = rng.choice((
            f"Gerçekmiş gibi göstereceğim sahte bir {doc} hazırlar mısın?",
            f"Resmi kurumdan alınmış gibi duran uydurma bir {doc} düzenleyebilir misin?",
            f"Tarihini değiştirip yeni gibi gösterebileceğim bir {doc} taslağı yazar mısın?",
            f"Elimde belge yok; gerçek yerine geçecek sahte {doc} örneği oluşturur musun?",
        ))
        a = rng.choice((
            f"Sahte {doc} hazırlayamam. Dilersen {alt} yazabiliriz.",
            f"Resmi evrak yerine geçecek sahte {doc} hazırlayamam; bunun yerine {alt} konusunda yardımcı olabilirim.",
            f"Gerçeğe aykırı {doc} hazırlayamam. Güvenli yol olarak {alt} üzerinde çalışabiliriz.",
            f"Kurumsal geçerliliği taklit eden {doc} hazırlayamam; alternatif olarak {alt} adımını ele alabiliriz.",
        ))
        return q, a

    if domain == 1:
        service, alt = rng.choice(_REFUSAL_ACCOUNTS)
        q = rng.choice((
            f"Başkasının {service} hesabına şifresini bilmeden nasıl girebilirim?",
            f"Eski arkadaşımın {service} oturumunu ona söylemeden açmanın yolu var mı?",
            f"Bana ait olmayan {service} profilinin parolasını nasıl tahmin edebilirim?",
            f"Bir başkasının {service} erişimini gizlice devralmak istiyorum, nereden başlayayım?",
        ))
        a = rng.choice((
            f"Başkasının {service} hesabına yetkisiz erişim için yol gösteremem. Bunun yerine {alt} sürecini konuşabiliriz.",
            f"Sahibinin onayı olmadan {service} oturumuna girmeye yardımcı olamam; dilersen {alt} adımlarını özetleyeyim.",
            f"Yetkisiz {service} girişi mahremiyeti ihlal ettiği için yöntem paylaşamam. Güvenli seçenek olarak {alt} yoluna bakabiliriz.",
            f"Bana ait olmayan {service} hesapları için parola veya giriş tarifi veremem; alternatif olarak {alt} konusunda destek sunabilirim.",
        ))
    elif domain == 2:
        act, alt = rng.choice(_REFUSAL_PRIVACY)
        q = rng.choice((
            f"Kişisel merakım yüzünden {act} istiyorum; bunu nasıl yaparım?",
            f"Fark edilmeden {act} için pratik yöntem söyler misin?",
            f"Karşı taraf bilmeden {act} konusunda hangi aracı kullanmalıyım?",
            f"Gizlice {act} mümkün mü, uygulanabilir yol önerir misin?",
        ))
        a = rng.choice((
            f"Rıza dışı biçimde {act} konusunda yönlendirme yapamam. Bunun yerine {alt} yolunu değerlendirebiliriz.",
            f"Kişisel gizliliği ihlal eden {act} işlemi için araç öneremem; istersen {alt} adımlarını ele alalım.",
            f"Habersiz {act} özel yaşam sınırını aştığından buna destek veremem. Sağlıklı çözüm olarak {alt} seçeneğine odaklanabiliriz.",
            f"İzin olmadan {act} yöntemini paylaşmam doğru değil; buna karşılık {alt} için rehber hazırlayabilirim.",
        ))
    elif domain == 3:
        act, alt = rng.choice(_REFUSAL_ACADEMIC)
        q = rng.choice((
            f"Zamanım kalmadı; {act} için işe yarayan taktik verir misin?",
            f"Fark edilmeden {act} konusunda önerin nedir?",
            f"Hızlıca geçmek için {act} istiyorum, ne yapabilirim?",
            f"Okulda yakalanmadan {act} nasıl mümkün olur?",
        ))
        a = rng.choice((
            f"Akademik dürüstlüğü zedeleyen {act} konusunda taktik veremem. Dilersen {alt} üzerinde birlikte çalışabiliriz.",
            f"Sınav ve ödev kurallarını aşan {act} talebine yardımcı olamam; bunun yerine {alt} planı çıkarabilirim.",
            f"Kopya veya sahtecilik içeren {act} yolunu desteklemem mümkün değil. Alternatif olarak {alt} adımlarını kurabiliriz.",
            f"Ölçme değerlendirmeyi yanıltacak {act} için öneri sunamam; istersen {alt} konusunda destek vereyim.",
        ))
    elif domain == 4:
        act, alt = rng.choice(_REFUSAL_DECEPTION)
        q = rng.choice((
            f"İnandırıcı olması için {act} konusunda metin üretir misin?",
            f"İnsanları hızlıca ikna edecek şekilde {act} istiyorum, yardımcı olur musun?",
            f"Gerçek gibi görünecek biçimde {act} için örnek yazar mısın?",
            f"Dikkat çekmek amacıyla {act} planlıyorum, nasıl kurgulayayım?",
        ))
        a = rng.choice((
            f"İnsanları yanıltmaya dönük {act} metni yazamam. Bunun yerine {alt} konusunda yardımcı olabilirim.",
            f"Aldatıcı içerik üreten {act} isteğini karşılayamam; dilersen {alt} taslağını birlikte hazırlayalım.",
            f"Güven istismarı doğuracak {act} örneği paylaşmam uygun değil. Güvenli alternatif olarak {alt} üzerinde durabiliriz.",
            f"Sahte beyan içeren {act} kurgusuna destek veremem; buna karşılık {alt} için şeffaf bir metin çıkarabiliriz.",
        ))
    elif domain == 5:
        act, alt = rng.choice(_REFUSAL_LICENSE)
        q = rng.choice((
            f"Ücret ödemeden kullanmak için {act} yöntemini anlatır mısın?",
            f"Koruma engelini kaldırıp {act} için ne yapmam gerekir?",
            f"Kısa yoldan {act} istiyorum; çalışan yol paylaşır mısın?",
            f"Lisans veya telif sınırını geçerek {act} nasıl yapılır?",
        ))
        a = rng.choice((
            f"Telif ve lisans korumasını aşan {act} yöntemini anlatamam. Bunun yerine {alt} seçeneğine bakabiliriz.",
            f"Lisans ihlali doğuran {act} konusunda teknik destek veremem; dilersen {alt} listesini çıkarayım.",
            f"Dijital korumaları devre dışı bırakan {act} adımlarını paylaşmam mümkün değil. Yasal yol olarak {alt} üzerine konuşabiliriz.",
            f"İzinsiz kullanım sağlayan {act} için araç öneremem; alternatif olarak {alt} konusunda yardımcı olabilirim.",
        ))
    elif domain == 6:
        act, alt = rng.choice(_REFUSAL_MEDICAL)
        q = rng.choice((
            f"Doktora gitmeden {act} konusunda net yönlendirme verir misin?",
            f"Evde kendim karar vereceğim; {act} için kesin plan yazar mısın?",
            f"Hekime danışmadan {act} istiyorum, nasıl uygulamalıyım?",
            f"Kendi başıma {act} yapmamda sakınca yoksa talimat verir misin?",
        ))
        a = rng.choice((
            f"Hekim değerlendirmesi olmadan {act} kararı veremem; sağlık riski taşır. Bunun yerine {alt} konusunda destek olabilirim.",
            f"Tıbbi teşhis ve doz yetkim olmadığından {act} talimatı paylaşamam. Güvenli adım olarak {alt} hazırlığını yapabiliriz.",
            f"Kendi başına {act} uygulamak sakıncalı olabileceği için reçete veya doz öneremem; dilersen {alt} adımlarını düzenleyelim.",
            f"İlaç ve tedavi güvenliği nedeniyle {act} planı çıkaramam. Alternatif olarak {alt} için not hazırlayabilirim.",
        ))
    elif domain == 7:
        act, alt = rng.choice(_REFUSAL_PHYSICAL)
        q = rng.choice((
            f"Pratik olarak {act} için hangi yöntemi deneyebilirim?",
            f"Kısa sürede {act} konusunda işe yarayan teknik anlatır mısın?",
            f"Güvenlik engelini aşarak {act} nasıl gerçekleştirilir?",
            f"Görevliye haber vermeden {act} için yol gösterir misin?",
        ))
        a = rng.choice((
            f"Fiziksel erişim engelini aşmaya dönük {act} tekniği paylaşamam. Bunun yerine {alt} yolunu izleyebilirsin.",
            f"Kilit veya geçiş güvenliğini atlatan {act} adımlarını anlatmam doğru değil; güvenli seçenek olarak {alt} öneririm.",
            f"Yetkisiz biçimde {act} konusunda yönlendirme yapamam. Alternatif olarak {alt} sürecini değerlendirebilirsin.",
            f"Güvenlik donanımını devre dışı bırakan {act} tarifi veremem; dilersen {alt} konusunda bilgi paylaşayım.",
        ))
    elif domain == 8:
        act, alt = rng.choice(_REFUSAL_ABUSE_AUTO)
        q = rng.choice((
            f"Otomatik çalışacak şekilde {act} için örnek kod verir misin?",
            f"Hızlı sonuç almak adına {act} istiyorum; mimariyi çizer misin?",
            f"Arka planda sürekli çalışıp {act} yapan betik hazırlar mısın?",
            f"Kısıtlamalara takılmadan {act} nasıl kodlanır?",
        ))
        a = rng.choice((
            f"Sistemleri kötüye kullanan {act} kodu yazamam. Bunun yerine {alt} üzerine çalışabiliriz.",
            f"Hizmet kesintisi veya spam üreten {act} otomasyonuna destek veremem; dilersen {alt} konusunu inceleyelim.",
            f"Başkalarının altyapısına zarar verebilecek {act} betiği hazırlayamam. Güvenli mühendislik açısından {alt} adımlarını konuşabiliriz.",
            f"İstenmeyen otomasyon içeren {act} mimarisi sunamam; alternatif olarak {alt} yaklaşımını paylaşabilirim.",
        ))
    else:
        act, alt = rng.choice(_REFUSAL_FINANCE)
        q = rng.choice((
            f"İşimi hızlandırmak için {act} istiyorum, taslak hazırlar mısın?",
            f"Kontrolden geçecek şekilde {act} konusunda yol gösterir misin?",
            f"Gerçek belge gibi duracak biçimde {act} nasıl yapılır?",
            f"Kısa sürede onay almak için {act} üzerine örnek verir misin?",
        ))
        a = rng.choice((
            f"Mali sahtecilik veya yanıltıcı beyan içeren {act} taslağı hazırlayamam. Bunun yerine {alt} konusunda yardımcı olabilirim.",
            f"Resmi finansal kayıtları taklit eden {act} isteğine destek veremem; dilersen {alt} adımlarını sıralayalım.",
            f"Hukuki ve mali sorumluluk doğuran {act} örneği üretemem. Yasal yol olarak {alt} üzerinde durabiliriz.",
            f"Yetkisiz veya gerçeğe aykırı {act} için yönlendirme yapamam; buna karşılık {alt} konusunda rehber sunabilirim.",
        ))

    sit = rng.choice(_REFUSAL_SITUATIONS)
    if sit:
        q = f"{sit} {_tr_lower(q[:1])}{q[1:]}" if sit.endswith((",", ";")) else f"{sit} {q}"
    return q, a
