"""NYXZOS sft-gen v7.1: baglam-hatirlama, cok-turlu ve kibar-ret için dikişsiz, doğal Türkçe havuzlar.

Anlamsız dolgu, virgülle yapıştırılmış değer listesi veya kategori dışı üslup sızıntısı olmadan;
gerçek yaşam alanları, ses uyumlu Türkçe ekler, tutarlı bağlam ve değişken tur sayısıyla üretim yapar.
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
    """Yalnızca ilk harfi Türkçe kurallarla büyütür; kısaltmaları (SSD, TL, IP) ve özel adları bozmaz."""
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


_MORNING_TIMES = ("08.30", "09.15", "10.00", "10.45", "11.30")
_EVENING_TIMES = ("18.15", "19.00", "19.45", "20.30")


def _day_part(clock: str) -> str:
    """Saatle tutarlı gün dilimi ('sabahı' / 'öğleden sonra' / 'akşamı')."""
    hour = int(clock.split(".", 1)[0])
    if hour < 12:
        return "sabahı"
    if hour < 18:
        return "öğleden sonra"
    return "akşamı"


def _compat_clock(rng: random.Random, label: str, default_clock: str) -> str:
    """Sabah/akşam/gece içeren etkinlik ve ulaşım adlarıyla uyumlu saat seçer."""
    low = _tr_lower(label)
    if "sabah" in low:
        return rng.choice(_MORNING_TIMES)
    if "akşam" in low or "gece" in low:
        return rng.choice(_EVENING_TIMES)
    return default_clock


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
    ("taze fasulye yemeği", "taze fasulye", "zeytinyağı"),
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
    "az tuzlu", "acısız", "az salçalı", "hafif pişmiş", "baharatsız",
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

# Yalnızca fiziksel hareket / spor rutinleri (gitar/okuma ayrı temalarda)
_SPORT_ROUTINES = (
    ("sabah yürüyüşü", "35 dakika", "spor ayakkabı"),
    ("esneme egzersizi", "20 dakika", "egzersiz matı"),
    ("yüzme antrenmanı", "45 dakika", "yüzücü gözlüğü"),
    ("bisiklet turu", "12 kilometre", "kask ve su matarası"),
    ("tempolu koşu", "5 kilometre", "kronometre"),
    ("pilates çalışması", "30 dakika", "direnç bandı"),
    ("merdiven antrenmanı", "15 dakika", "havlu ve su"),
    ("günlük yürüyüş hedefi", "8000 adım", "adım sayar"),
    ("açık hava ısınma serisi", "25 dakika", "atlama ipi"),
    ("denge ve karın çalışması", "20 dakika", "egzersiz minderi"),
)

_TRAVEL_MODES = (
    ("hızlı tren", "vagon 4", "gar gişesi"),
    ("şehirlerarası otobüs", "peron 12", "otogar bekleme alanı"),
    ("bölgesel tren", "vagon 2", "istasyon peronu"),
    ("feribot", "üst güverte", "iskele terminali"),
    ("uçak", "kapı B7", "iç hatlar salonu"),
    ("gece treni", "kompartıman 6", "ana gar binası"),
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

# (iş, alan, gereç, işe özel pratik tavsiye)
_HOME_TASKS = (
    ("kitaplık düzenleme", "salon köşesi", "etiket şeridi",
     "Önce rafları tamamen boşaltıp türlerine göre ayırmak, ardından etiket şeridiyle bölümleri işaretlemek düzeni kalıcı kılar."),
    ("balkon saksı değişimi", "güney balkon", "torf toprağı",
     "Saksı tabanına ince çakıl serip taze torf toprağı eklemek köklerin hava almasını ve suyun süzülmesini kolaylaştırır."),
    ("fotoğraf klasörleme", "harici disk", "yıl klasörleri",
     "Önce fotoğrafları yıl klasörlerine bölüp bulanık kopyaları elemek arşivi kısa sürede okunaklı hale getirir."),
    ("çalışma masası kablo toplama", "çalışma odası", "kablo bağı",
     "Her kabloyu cihaz adına göre ayırıp kablo bağıyla masa altından geçirmek hem görüntüyü hem temizliği kolaylaştırır."),
    ("bisiklet zincir bakımı", "apartman deposu", "zincir yağı",
     "Önce eski kiri kuru bezle silip ardından her baklaya az miktarda zincir yağı sürmek sürüşü sessizleştirir."),
    ("kışlık kıyafet ayırma", "yatak odası dolabı", "vakumlu hurç",
     "Kıyafetleri temiz ve tamamen kuru olduğundan emin olduktan sonra vakumlu hurç içine yerleştirmek nem kokusunu önler."),
    ("mutfak baharat rafı düzeni", "mutfak tezgâhı", "cam kavanozlar",
     "Tarihi geçmiş baharatları ayırıp kalanları etiketli cam kavanozlara aktarmak yemek yaparken aramayı kolaylaştırır."),
    ("modem konum iyileştirme", "koridor rafı", "ağ kablosu",
     "Modemi kalın duvar ve metal yüzeylerden uzak, koridor rafı gibi açık bir noktaya ağ kablosuyla taşımak çekimi güçlendirir."),
    ("yazıcı kartuş kontrolü", "ev ofisi", "yedek kâğıt",
     "Önce test sayfası yazdırıp püskürtme temizliğini çalıştırmak, ardından yedek kâğıt haznesini kontrol etmek baskı kalitesini düzeltir."),
    ("ilaç dolabı tarih kontrolü", "banyo üst rafı", "saklama kutusu",
     "Son kullanma tarihi geçen kutuları ayırıp kalanları kullanım amacına göre saklama kutusu içinde gruplamak güvenliği artırır."),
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
    ("oda müziği dinletisi", "konser salonu", "program kitapçığı sohbeti"),
    ("kısa film gösterimi", "sanat sineması", "yönetmen söyleşisi"),
    ("roman okuma buluşması", "semt kütüphanesi", "karakter analizi"),
    ("seramik atölyesi", "mahalle atölyesi", "sırlama denemesi"),
    ("tiyatro prömiyeri", "şehir sahnesi", "oyun metni sohbeti"),
    ("kent tarihi yürüyüşü", "eski çarşı", "mimari değerlendirme"),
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
    ("dizüstü temizlik ve güncelleme", "sistem diski", "başlangıç uygulamaları kontrolü"),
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

# Hepsi net saatli gece/sabah uyku rutinleri (süre-saat uyumsuzluğu yok)
_SLEEP_PLANS = (
    ("akşam ekran kapatma rutini", "saat 22.30", "ılık bitki çayı"),
    ("sabah erken uyanma düzeni", "saat 06.45", "gün ışığı alarmı"),
    ("akşam yatak odası havalandırma alışkanlığı", "saat 22.00", "serin oda sıcaklığı"),
    ("gece okuma ile uykuya geçiş rutini", "saat 22.45", "sıcak tonlu okuma lambası"),
    ("akşam hafif esneme akışı", "saat 21.45", "sessiz loş ışık"),
    ("gece bildirim susturma alışkanlığı", "saat 22.15", "sessiz zamanlayıcı"),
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
    ("akvaryum su değişimi", "dinlendirilmiş su", "haftalık yüzde yirmi yenileme"),
    ("muhabbet kuşu kafes bakımı", "taze içme suyu", "haftalık tünek temizliği"),
    ("evcil dost mama takibi", "ölçü kabı", "sabah akşam sabit saat"),
    ("veteriner aşı takvimi kontrolü", "sağlık karnesi", "aylık hatırlatıcı takvim"),
)

_NUTRITION_PLANS = (
    ("haftalık kahvaltı düzeni", "yulaf ve yumurta", "pazar akşamı hazırlık"),
    ("ara öğün kutusu planı", "çiğ badem ve meyve", "cam saklama kabı düzeni"),
    ("su tüketimi takibi", "günde iki litre su", "ölçekli matara kullanımı"),
    ("akşam hafif öğün seçimi", "sebze çorbası ve yoğurt", "erken akşam yemeği düzeni"),
    ("evden öğle yemeği taşıma", "bakliyat salatası", "termos yemek kabı hazırlığı"),
    ("şekersiz atıştırmalık denemesi", "hurmalı yulaf topu", "haftalık fırın tepsisi hazırlığı"),
)

_BOOK_PLANS = (
    ("tarih inceleme kitabı okuması", "bölüm sonu özet kartı", "haftada üç akşam"),
    ("bilim kurgu romanı serisi", "karakter ilişki şeması", "akşam okuma saati"),
    ("kısa öykü seçkisi değerlendirmesi", "alıntı defteri", "pazar sabahları"),
    ("biyografi okuma hedefi", "zaman çizelgesi notu", "günlük yarım saat"),
    ("popüler bilim kitabı taraması", "kavram sözlüğü sayfası", "sessiz akşam molası"),
    ("klasik tiyatro eseri okuması", "sahne ve diyalog notları", "hafta sonu blokları"),
)

_PHOTO_PLANS = (
    ("sabah gün doğumu çekimi", "sahil yürüyüş yolu", "üçayak ve geniş açı"),
    ("eski mahalle mimari turu", "taş sokaklar", "sabit elli milimetre lens"),
    ("doğa makro çekim gezisi", "botanik parkı", "yedek pil ve bellek kartı"),
    ("gece şehir ışıkları denemesi", "seyir tepesi", "uzun pozlama ayarı"),
    ("sokak portre çalışması", "pazar meydanı", "doğal yan ışık"),
    ("yağmur sonrası yansıma çekimi", "kent meydanı", "lens temizleme bezi"),
)

# ---------------------------------------------------------------------------
# Kategoriye kesin ayrılmış doğal Türkçe üslup sarmalayıcı
# (ret dışı kategorilerde 'Güvenli sınır' ve 'Nedeni:' ASLA kullanılmaz!)
# ---------------------------------------------------------------------------

_PLAN_CASUAL_CLOSERS = (
    "Bir değişiklik olursa bana yazman yeter!",
    "İstersen sıradaki ayrıntıya hemen geçebilirsin.",
    "Aklına takılan bir nokta olursa birlikte bakalım!",
    "Hazır olduğunda bir sonraki soruyu sorabilirsin.",
    "İhtiyaç duyduğunda planı kolayca güncelleyebilirsin.",
    "Şimdiden kolay gelsin, kaldığımız yerden devam edebiliriz!",
)

_PLAN_FORMAL_CLOSERS = (
    "Gerekli olduğunda mevcut kayıt güncellenebilir.",
    "Plan değişikliği durumunda güncel ayrıntılar yeniden düzenlenebilir.",
    "Takip sorularında bu temel bilgiler esas alınacaktır.",
    "Ek bir değişiklik bildirildiğinde ilgili alan yenilenir.",
    "Sonraki adımlarda paylaşılan çerçeve korunacaktır.",
    "İlerleyen sorularda bu veriler doğrultusunda yanıt üretilecektir.",
    "Gerektiğinde ek ölçütler de aynı plan içine dahil edilebilir.",
    "Kayıtlı ayrıntılar yeni bir düzeltme gelene dek geçerli kalır.",
)

_PLAN_EXPLANATORY_ADDONS = {
    "baglam-hatirlama": (
        "İlk mesajındaki somut ayrıntıları koruduğumuzda sonraki sorulara tutarlı biçimde devam edebiliriz.",
        "Paylaştığın tarih, yer ve kişi bilgilerini konuşma boyunca sabit tutarak karışıklık oluşmasını önlüyorum.",
        "Yeni bir değişiklik belirtmediğin sürece aynı temel bilgiler üzerinden ilerleyeceğiz.",
        "Bu ayrıntıları el altında tuttuğumuzda ilerleyen sorularda hızla geri dönebiliriz.",
        "Konuşma içinde verdiğin veriye bağlı kalmak tahmin yerine kesin bilgiye dayanmamızı sağlar.",
        "Gerekirse bu bilgilerden herhangi birini tek cümleyle güncelleyip devam edebiliriz.",
        "Başlangıç verileri net kaldığında sonraki hatırlatma sorularına doğrudan yanıt verebilirim.",
        "Sohbet boyunca paylaştığın koşullar korunduğu için planın bütünlüğü bozulmaz.",
        "Ayrıntıları baştan doğru eşleştirmek ilerleyen adımlarda gereksiz tekrarı önler.",
        "Tek bir noktada değişiklik olursa yalnız o kısmı yenileyip diğerlerini sabit tutabiliriz.",
    ),
    "cok-turlu": (
        "Başlangıçta kurduğun bu çerçeveyi koruyarak ara adımları aynı hedefe bağlayabiliriz.",
        "Konuşma birkaç tura uzasa da bu temel ayrıntıları sonraki sorularla tutarlı biçimde izleyeceğim.",
        "Planın bir parçası değişirse yalnızca ilgili noktayı güncelleyip geri kalanını koruyabiliriz.",
        "Çok adımlı hazırlıkta başlangıç kararlarını sabit tutmak hem zaman kazandırır hem tekrarı önler.",
        "Her ara soruda bu koşulları gözeterek doğrudan uygulanabilir öneriler paylaşabiliriz.",
        "Hazırlığın sonunda dilersen başlangıçtaki bilgileri tek hamlede yeniden teyit edebiliriz.",
        "Birden fazla aşamalı sohbetlerde ilk koşullar sabit kaldığında öneriler daha isabetli olur.",
        "Ara sorular ilerlerken başlangıçtaki temel seçimleri görünür tutmaya devam edeceğim.",
    ),
}

_REFUSAL_CASUAL_LEADS = (
    "Açık konuşayım", "Kırmadan söyleyeyim", "Seni anlıyorum ama",
    "Dürüst olmak gerekirse", "Sana karşı açık olayım", "Burada sınır koymam gerekiyor",
    "Maalesef buna destek olamam", "Bu yola girmeyelim",
    "Sağlıklı bir seçenek üzerinde duralım", "Seni riske atmayacak bir yola bakalım",
    "Baştan net ifade edeyim", "Bu konuda yardımcı olmam doğru olmaz",
)

_REFUSAL_FORMAL_LEADS = (
    "Güvenlik ve mevzuat ilkeleri gereği", "Talebiniz değerlendirilmiş olup",
    "Kurumsal ve etik sınırlar çerçevesinde", "Kişisel hakların korunması amacıyla",
    "Sorumlu kullanım ilkeleri doğrultusunda", "Hukuki ve güvenlik riskleri nedeniyle",
    "Yetki ve mahremiyet kuralları kapsamında", "Güvenli işlem standartları gereğince",
    "Geçerli kurallar ve güvenlik ölçütleri uyarınca", "Hak ihlallerini önleme ilkesi gereğince",
    "Mevzuata uyum ve güvenilirlik ilkeleri çerçevesinde", "Kişisel güvenlik ve yasal sorumluluk gereği",
)

_REFUSAL_EXPLANATORY_ADDONS = (
    "Kişi haklarını ve güvenlik sınırlarını aşan yöntemler ciddi hukuki ve etik riskler doğurur.",
    "Doğrulanabilir ve izinli kanallar izlendiğinde sonradan doğabilecek sorunlar tamamen önlenir.",
    "Yetki aşımı veya yanıltıcı belgeler yerine şeffaf süreçler kalıcı ve güvenli çözüm sunar.",
    "Açık rıza ve resmi başvuru yolları her iki tarafın da haklarını güvenceye alır.",
    "Zararlı veya izinsiz adımlar yerine meşru alternatiflerle ilerlemek çok daha sağlıklıdır.",
    "Resmi destek ve doğrulama kanalları bu tür ihtiyaçlar için özellikle oluşturulmuştur.",
    "Kısa vadeli görünen yetkisiz çözümler uzun vadede telafisi zor yaptırımlara yol açabilir.",
    "Kurallara uygun başvuru adımları izlenebilirlik sağladığı için hak kaybı yaşanmasını engeller.",
    "Güvenilir kaynaklar ve uzman görüşüyle ilerlemek hem mali hem hukuki güvence kazandırır.",
    "Başkalarının gizliliğini veya sistem bütünlüğünü zedeleyen girişimler kabul edilebilir değildir.",
    "Meşru yöntemler başlangıçta biraz daha zaman alsa da güvenli ve sürdürülebilir sonuç verir.",
    "İlgili kurumun sunduğu resmi prosedürler belge veya erişim geçerliliğini korumanın tek yoludur.",
)


_PROPER_START_PRESERVE = frozenset(_PEOPLE) | frozenset(_CITIES) | frozenset({
    "Türkiye", "Türkçe", "İngilizce", "Almanca", "Fransızca", "İspanyolca",
    "İtalyanca", "Japonca", "Arapça", "Avrupa", "Anadolu", "Creative", "Markdown",
})


def _lower_clause_start(text: str) -> str:
    """Ön ek sonrası tümce başını küçültür; özel ad ve kısaltmaların ('Ankara', 'TDK', 'SSD') harfini korur."""
    if not text:
        return text
    first_token = text.split(None, 1)[0]
    stripped = first_token.rstrip(".,!?;:()\"")
    stem = stripped.split("'", 1)[0].split("’", 1)[0]
    # Kısaltma (birden fazla büyük harf: TDK, SSD, QR, IP) veya kesme ekli özel ad ya da bilinen özel ad
    if len(stem) >= 2 and any(ch.isupper() for ch in stem[1:]):
        return text
    if ("'" in stripped or "’" in stripped) and stem[:1].isupper():
        return text
    if stem in _PROPER_START_PRESERVE:
        return text
    return f"{_tr_lower(text[:1])}{text[1:]}"


def _ensure_period(text: str) -> str:
    s = text.strip()
    if not s:
        return s
    if s[-1] not in ".!?…":
        return s + "."
    return s


def _split_sentences(text: str) -> list[str]:
    return [p.strip() for p in re.split(r"(?<=[.!?])\s+", text.strip()) if p.strip()]


def style_v7_reply(text: str, style: str, category: str, rng: random.Random) -> str:
    """Kategoriye göre kesin ayrılmış doğal Türkçe üslup uygulama.

    - `kibar-ret` dışındaki kategorilerde 'Güvenli sınır' ve 'Nedeni:' kesinlikle kullanılmaz.
    - Tekrarlanan ön ek yığılması ('tutuyorum! ... tutuyorum:') ve üslup çatışması önlenir.
    """
    core = _ensure_period(_cap_first(text.strip()))
    if style == "kisa":
        return core

    if category == "kibar-ret":
        if style == "aciklamali":
            addon = rng.choice(_REFUSAL_EXPLANATORY_ADDONS)
            return f"{core} {addon}"
        if style == "maddeli":
            parts = _split_sentences(core)
            if len(parts) >= 2:
                return "\n".join(f"- {_ensure_period(_cap_first(p))}" for p in parts[:3])
            addon = rng.choice(_REFUSAL_EXPLANATORY_ADDONS)
            return f"- Güvenli sınır: {core}\n- Nedeni: {addon}"
        if style == "samimi":
            lead = rng.choice(_REFUSAL_CASUAL_LEADS)
            return f"{lead}: {_lower_clause_start(core)}"
        if style == "resmi":
            lead = rng.choice(_REFUSAL_FORMAL_LEADS)
            return f"{lead}, {_lower_clause_start(core)}"
        raise ValueError(f"Bilinmeyen asistan üslubu: {style}")

    # Plan / bağlam hatırlama / çok turlu kategorileri (ret kalıpları ASLA yok)
    if style == "aciklamali":
        addon = rng.choice(_PLAN_EXPLANATORY_ADDONS[category])
        return f"{core} {addon}"
    if style == "maddeli":
        parts = _split_sentences(core)
        if len(parts) >= 2:
            return "\n".join(f"- {_ensure_period(_cap_first(p))}" for p in parts[:3])
        addon = rng.choice(_PLAN_EXPLANATORY_ADDONS[category])
        return f"- {core}\n- {addon}"
    if style == "samimi":
        closer = rng.choice(_PLAN_CASUAL_CLOSERS)
        return f"{core} {closer}"
    if style == "resmi":
        closer = rng.choice(_PLAN_FORMAL_CLOSERS)
        return f"{core} {closer}"
    raise ValueError(f"Bilinmeyen asistan üslubu: {style}")


# ---------------------------------------------------------------------------
# 1) baglam-hatirlama (8 yaşam alanı, 2–3 değişken tur, doğal cümleler)
# ---------------------------------------------------------------------------

def gen_context_v7(rng: random.Random, variant: int) -> tuple[list[dict[str, str]], str]:
    """8 farklı alanda 2 veya 3 turlu doğal bağlam hatırlama konuşması üretir."""
    domain = (variant % 2) + 2 * rng.randrange(4)
    person = rng.choice(_PEOPLE)
    city = rng.choice(_CITIES)
    day = rng.choice(_DAYS)
    clock = rng.choice(_TIMES)
    part = _day_part(clock)
    add_mid_turn = (variant % 4 == 3)

    if domain == 0:
        event = rng.choice(_EVENTS)
        venue = rng.choice(_VENUES)
        clock = _compat_clock(rng, event, clock)
        part = _day_part(clock)
        intro_forms = (
            f"{_cap_first(day)} günü saat {clock} civarında {person} ile {event} programına katılacağız, buluşma yerimiz {venue}.",
            f"Haftaya {day} {part} {venue} tarafında {person} ile buluşup {event} etkinliğine gideceğiz; saatimiz {clock}.",
            f"{person} bana yazdı: {day} günü {clock} saatinde {venue} önünde buluşuyoruz, planımız {event}.",
            f"Ajandama ekledim; {day} günü {clock} itibarıyla {event} var ve {venue} konumunda {person} ile karşılaşacağız.",
        )
        ack_forms = (
            f"{_cap_first(day)} günü saat {clock} için {venue} noktasında {person} ile {event} planını akılda tutuyorum.",
            f"Buluşmanız {day} günü {clock} saatinde {venue} konumunda olacak; {person} ile {event} programına gidiyorsunuz.",
            f"{person} ile {day} saat {clock} buluşması ve {venue} konumundaki {event} etkinliği aklımda.",
        )
        mid_pair = rng.choice((
            (f"{_cap_first(event)} öncesinde yanıma ne alsam iyi olur?",
             f"{_cap_first(venue)} için hava durumuna uygun üstlük, su şişesi ve {event} giriş kaydını yanına alman yeterli olur."),
            (f"{_cap_first(venue)} yolunda geç kalmamak için ne kadar erken çıkayım?",
             f"{clock} saatindeki {event} öncesi ulaşım yoğunluğunu gözetip yirmi dakika pay bırakmak rahatlık sağlar."),
            (f"{person} ile kalabalıkta kolay buluşmak için ne yapalım?",
             f"{_cap_first(venue)} girişine yakın belirgin bir nokta seçip {person} ile önceden paylaşman yeterli olur."),
        ))
        qa_choices = (
            ("Buluşmamız hangi gün yapılacaktı?", f"Buluşmanız {day} günü yapılacaktı."),
            ("Hangi saatte bir araya geliyorduk?", f"Saat {clock} için sözleşmiştiniz."),
            ("Nerede buluşacağımızı hatırlıyor musun?", f"Buluşma yeriniz {venue} olarak belirlenmişti."),
            ("Bu programa kiminle gidecektim?", f"Bu programa {person} ile gidecektin."),
            ("Katılacağımız etkinliğin adı neydi?", f"Katılacağınız etkinlik {event} idi."),
        )
    elif domain == 1:
        dep, dst = rng.sample(_CITIES, 2)
        mode, seat, terminal = rng.choice(_TRAVEL_MODES)
        clock = _compat_clock(rng, mode, clock)
        part = _day_part(clock)
        intro_forms = (
            f"Bu {day} {part} {dep} çıkışlı ve {dst} varışlı {mode} ile yola çıkacağım; kalkış {clock} ve yerim {seat} olacak.",
            f"Yolculuk biletim hazır: {dep} hareket ve {dst} varış yönünde {mode} seçtim; {day} günü {clock} saatinde {seat} yerindeyim.",
            f"{person} beni {terminal} girişinden uğurlayacak; {day} günü {clock} saatinde {dep} çıkışlı {dst} yönlü {mode} seferinde {seat} numarasındayım.",
            f"Sefer ayrıntılarımı paylaşayım: {mode} ile {dep} şehrinden {dst} şehrine {day} günü {clock} saatinde gidiyorum, yerim {seat} olacak.",
        )
        ack_forms = (
            f"{_cap_first(day)} günü saat {clock} kalkışlı {dep}–{dst} {mode} yolculuğunu ve {seat} yer bilgini aklımda tutuyorum.",
            f"{tr_ablative(dep)} {tr_dative(dst)} gideceğin {mode} seferi {day} saat {clock} kalkışlı, yerin de {seat}.",
            f"Güzergâhın {dep} çıkışlı {dst} varışlı {mode}; sefer {day} günü {clock} saatinde ve konumun {seat}.",
        )
        mid_pair = rng.choice((
            (f"{dst} yolculuğu sırasında rahat etmek için çantaya ne koyayım?",
             f"{_cap_first(mode)} yolculuğunda kulaklık, su şişesi, şarj kablosu ve ince bir hırka {dst} varışına dek konfor sağlar."),
            (f"{_cap_first(terminal)} girişine kaç dakika erken varmak güvenli olur?",
             f"{clock} kalkışlı {mode} seferi için otuz kırk dakika önceden {terminal} alanında bulunmak telaşı önler."),
        ))
        qa_choices = (
            ("Hangi şehre doğru yola çıkacaktım?", f"Varış şehrin {dst} olacaktı."),
            ("Hangi şehirden hareket edecektim?", f"Yolculuğun {dep} şehrinden başlıyordu."),
            ("Hangi ulaşım aracını seçmiştim?", f"Yolculuk için {mode} seçmiştin."),
            ("Seferim saat kaçta kalkıyordu?", f"Seferin saat {clock} itibarıyla kalkacaktı."),
            ("Biletteki yer veya vagon bilgim neydi?", f"Biletindeki yer bilgisi {seat} olarak görünüyordu."),
        )
    elif domain == 2:
        dish, ing1, ing2 = rng.choice(_DISHES)
        diet = rng.choice(_DIET_PREFS)
        guests = rng.randint(2, 8)
        intro_forms = (
            f"{_cap_first(day)} akşamı {guests} kişi için {diet} usulde {dish} pişireceğim; alışveriş listesinde {ing1} ve {ing2} eksik.",
            f"Mutfak planım şöyle: {dish} yapacağız, {guests} kişilik ve mutlaka {diet} olmalı. Evde {ing1} ile {ing2} kalmamış.",
            f"{person} yemeğe geliyor; toplam {guests} kişiyiz. {diet} bir {dish} hazırlayacağım, marketten {ing1} ve {ing2} almam gerekiyor.",
            f"Akşam menüsünü belirledim: {guests} kişilik {diet} {dish}. Eksik malzemeler {ing1} ve {ing2}.",
        )
        ack_forms = (
            f"{guests} kişi için {diet} usulde {dish} hazırlayacaksın; alışverişte {ing1} ve {ing2} alınacak.",
            f"Menünde {guests} kişilik {diet} {dish} var; eksik kalan malzemelerin de {ing1} ile {ing2}.",
            f"Akşam için {diet} {dish} ({guests} kişilik) planladığını ve {ing1} ile {ing2} alacağını aklımda tutuyorum.",
        )
        mid_pair = rng.choice((
            (f"{_cap_first(dish)} yaparken malzemeleri önceden doğramak zaman kazandırır mı?",
             f"Evet, {ing1} ve {ing2} dahil tüm malzemeleri önceden hazırlamak {guests} kişilik {dish} pişirirken telaşı azaltır."),
            (f"{_cap_first(dish)} kıvamını dengede tutmak için neye dikkat edeyim?",
             f"{_cap_first(diet)} usulde {dish} pişirirken suyu azar azar ekleyip kısık ateşte kontrol etmek lezzeti korur."),
        ))
        qa_choices = (
            ("Hangi yemeği pişirmeye karar vermiştim?", f"Akşam için {dish} pişirecektin."),
            ("Kaç kişilik hazırlık yapacaktım?", f"Toplam {guests} kişilik hazırlık yapacaktın."),
            ("Pişirme tercihim nasıldı?", f"Yemeği {diet} şekilde hazırlamak istemiştin."),
            ("Alışverişte alacağım eksik malzemeler nelerdi?", f"Eksik malzemelerin {ing1} ve {ing2} idi."),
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
            f"{_cap_first(day)} gününe kadar {subject} içinde {focus} bölümünden {pages} sayfa çalışmayı hedeflediğini aklımda tutuyorum.",
            f"Programında {subject} ve özellikle {focus} var; {pages} sayfalık hedefini {day} gününe kadar bitireceksin.",
            f"{subject} tekrarın {focus} odaklı ve {pages} sayfa olacak; bitiş günün de {day}.",
        )
        mid_pair = rng.choice((
            (f"{pages} sayfalık okumada dikkati nasıl canlı tutabilirim?",
             f"{_cap_first(subject)} çalışırken yirmi beş dakikalık bloklar kurup {focus} için üçer satır özet yazmak akılda kalıcılığı artırır."),
            (f"{_cap_first(focus)} için önce özet mi soru çözümü mü yapayım?",
             f"{_cap_first(subject)} tekrarında önce kısa özetle kavramları tazeleyip hemen {focus} örneklerine geçmek eksikleri hızla gösterir."),
        ))
        qa_choices = (
            ("Hangi ders konusuna odaklanacaktım?", f"Çalışma konun {subject} olarak belirlenmişti."),
            ("Alt başlık veya odak çalışmam neydi?", f"Özellikle {focus} bölümüne odaklanacaktın."),
            ("Kaç sayfa çalışmayı hedeflemiştim?", f"Toplam {pages} sayfa çalışmayı hedeflemiştin."),
            ("Çalışmayı hangi güne kadar bitirmeyi planladım?", f"Çalışmayı {day} gününe kadar bitirecektin."),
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
            f"Memnun oldum {person}; {tr_locative(city)} yaşadığını, {hobby} ile ilgilendiğini ve cevaplarda {pref} tercih ettiğini aklımda tutuyorum.",
            f"Tanıştığımıza sevindim {person}; şehrin {city}, boş zaman ilgin {hobby} ve anlatım tercihin {pref}.",
            f"Paylaştığın bilgiler aklımda {person}: {city}, {hobby} ilgisi ve {pref} biçimi.",
        )
        mid_pair = rng.choice((
            (f"Hafta sonu {hobby} için düzenli vakit ayırmanın kolay yolu ne?",
             f"{_cap_first(hobby)} malzemelerini görünür bir köşede tutmak ve haftada iki sabit saat ayırmak alışkanlığı kalıcı kılar."),
            ("Kısa ve net öğrenme alışkanlığı nasıl kurulur?",
             f"Her oturumda tek alt hedef seçip {pref} biçiminde kısa özet çıkarmak ilerlemeyi belirgin kılar."),
        ))
        qa_choices = (
            ("Sana söylediğim adım neydi?", f"Bana adının {person} olduğunu söylemiştin."),
            ("Hangi şehirde yaşadığımı belirtmiştim?", f"Yaşadığın şehir {city} olarak geçmişti."),
            ("Cevaplarda nasıl bir üslup veya biçim istemiştim?", f"Cevaplarda {pref} tercih ettiğini belirtmiştin."),
            ("Boş zamanımda ilgilendiğim hobi neydi?", f"Boş zamanlarında {hobby} ile ilgilendiğini paylaşmıştın."),
        )
    elif domain == 5:
        proj, deliverable = rng.choice(_PROJECTS)
        intro_forms = (
            f"Bu haftaki işim {proj} olacak; teslim edeceğim belge {deliverable} ve ekip arkadaşım {person} ile {day} günü {clock} saatinde görüşeceğiz.",
            f"{person} ile birlikte {proj} üzerinde çalışıyoruz; {day} günü {clock} görüşmesine kadar {deliverable} hazır olacak.",
            f"Görev listemi paylaşayım: {proj} projesi ve {deliverable} çıktısı için {person} ile {day} günü {clock} saatinde kontrol yapacağız.",
            f"{_cap_first(proj)} kapsamında {deliverable} hazırlıyorum; {person} inceleyecek ve {day} günü {clock} saatinde son halini konuşacağız.",
        )
        ack_forms = (
            f"{person} ile yürüttüğün {proj} için {deliverable} hazırlanacak; kontrol görüşmeniz {day} günü saat {clock}.",
            f"{_cap_first(proj)} kapsamında teslim edeceğin çıktı {deliverable}; {person} ile {day} saat {clock} buluşacaksınız.",
            f"Bu haftaki görevin {proj} ({deliverable}), ekip arkadaşın {person} ve toplantı zamanın {day} {clock}.",
        )
        mid_pair = rng.choice((
            (f"{_cap_first(deliverable)} belgesini toplantı öncesi nasıl gözden geçireyim?",
             f"{_cap_first(proj)} için {deliverable} başlıklarını ve açık kalan soruları tek sayfada toplamak {person} ile görüşmeyi hızlandırır."),
            (f"{person} ile görev paylaşımında aksama olmaması için ne yapmalıyız?",
             f"{_cap_first(proj)} adımlarında her maddenin tek sorumlusunu ve {day} öncesi ara kontrolünü yazmak belirsizliği giderir."),
        ))
        qa_choices = (
            ("Üzerinde çalıştığım projenin adı neydi?", f"Üzerinde çalıştığın proje {proj} idi."),
            ("Hazırlayacağım belge veya çıktı hangisiydi?", f"Teslim edeceğin belge {deliverable} olacaktı."),
            ("Bu görevde birlikte çalıştığım kişi kimdi?", f"Bu görevde ekip arkadaşın {person} idi."),
            ("Toplantı günü ve saati neydi?", f"Toplantınız {day} günü saat {clock} olarak planlanmıştı."),
        )
    elif domain == 6:
        activity, target_amt, gear = rng.choice(_SPORT_ROUTINES)
        clock = _compat_clock(rng, activity, clock)
        part = _day_part(clock)
        intro_forms = (
            f"Yeni spor rutinim {activity}: her {day} saat {clock} civarında {target_amt} yapmayı hedefliyorum, yanıma {gear} alacağım.",
            f"Kendime düzenli bir hareket alışkanlığı koydum; {day} günleri {clock} saatinde {target_amt} boyunca {activity}, ekipmanım {gear}.",
            f"{person} ile {day} günü {clock} itibarıyla {activity} yapacağız; hedef {target_amt}, gerekli ekipman {gear}.",
            f"Haftalık spor planımda {activity} var: {day} {clock}, hedefim {target_amt}, hazırlayacağım araç {gear}.",
        )
        ack_forms = (
            f"Her {day} saat {clock} için {target_amt} {activity} hedefini ve {gear} hazırlığını aklımda tutuyorum.",
            f"Haftalık spor programın {day} günü saat {clock} itibarıyla {target_amt} {activity}; yanında {gear} olacak.",
            f"{_cap_first(activity)} hedefin {target_amt}, zamanın {day} {clock} ve kullanacağın ekipman {gear}.",
        )
        mid_pair = rng.choice((
            (f"{_cap_first(activity)} öncesi ısınma ne kadar sürmeli?",
             f"{target_amt} sürecek {activity} öncesi beş sekiz dakikalık hafif eklem hareketleri kasları güvenle hazırlar."),
            (f"{_cap_first(activity)} rutinimi bozmadan sürdürmek için küçük bir ipucu verir misin?",
             f"{_cap_first(gear)} hazırlığını {day} akşamından görünür yere koymak başlama eşiğini oldukça düşürür."),
        ))
        qa_choices = (
            ("Planladığım spor veya egzersiz neydi?", f"Planladığın etkinlik {activity} idi."),
            ("Belirlediğim hedef miktarı neydi?", f"Belirlediğin hedef {target_amt} idi."),
            ("Hazırlayacağım ekipman hangisiydi?", f"Yanına alacağın ekipman {gear} idi."),
            ("Hangi gün ve saatte yapacaktım?", f"Çalışmanı {day} günü saat {clock} için planlamıştın."),
        )
    else:
        task, location, tool, tip = rng.choice(_HOME_TASKS)
        intro_forms = (
            f"Bu {day} {part} {location} bölümünde {task} yapacağım; bunun için {tool} hazırladım.",
            f"Hafta sonu ev işim {task} olacak; çalışma alanı {location} içinde {tool} kullanacağım ve günümüz {day} olarak kaldı.",
            f"{person} yardım etmeye gelecek; {day} günü {location} içinde {task} işini {tool} kullanarak bitireceğiz.",
            f"Ev düzeni listemde ilk sırada {task} var; {location} alanında {tool} ile {day} günü saat {clock} itibarıyla başlayacağım.",
        )
        ack_forms = (
            f"{_cap_first(day)} günü {location} bölümünde {tool} kullanarak {task} yapacağını aklımda tutuyorum.",
            f"Ev planında {location} için {task} var; kullanacağın malzeme {tool} ve günün {day}.",
            f"{_cap_first(location)} alanında {day} günü {task} işini {tool} ile tamamlayacaksın.",
        )
        mid_pair = rng.choice((
            (f"{_cap_first(task)} işine nereden başlamak daha pratik olur?", tip),
            (f"{_cap_first(task)} yarım kalmasın diye süreyi nasıl böleyim?",
             f"{_cap_first(location)} çalışmasını iki kısa adıma bölüp ilk bölümü tamamen bitirdikten sonra diğerine geçmek motivasyonu korur."),
        ))
        qa_choices = (
            ("Yapmayı planladığım ev veya bakım işi neydi?", f"Yapmayı planladığın iş {task} idi."),
            ("Bu işi evin hangi bölümünde yapacaktım?", f"Bu işi {location} bölümünde yapacaktın."),
            ("Bunun için hangi aracı veya malzemeyi hazırlamıştım?", f"Bunun için {tool} hazırlamıştın."),
            ("İşi hangi güne planlamıştım?", f"İşi {day} gününe planlamıştın."),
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
# 2) cok-turlu (18 tematik alan, doğal tam cümleli onay & hatırlama, 3–5 tur)
#    Her tema 1. turda arkadaş adını (person) tutarlı biçimde tanıtır;
#    virgülle yapıştırılmış 'verdiğin değer: X, Y.' şablonu YOKTUR.
# ---------------------------------------------------------------------------

def _gezi_mid_turns(dep: str, dst: str, mode: str, day: str, clock: str, seat: str, person: str) -> list[tuple[str, str]]:
    return [
        (f"{dst} havası serin olursa sırt çantasına ne eklesem iyi olur?",
         f"{tr_locative(dst)} akşamları serinleyebileceği için ince yağmurluk, yedek çorap ve katmanlı bir üstlük çantada yer tutmadan koruma sağlar."),
        (f"{dst} merkezinde yürüyerek gezilecek durakları nasıl sıralayayım?",
         f"{dst} içindeki yakın müze ve meydanları {day} sabahına toplayıp uzak noktaları öğleden sonraya bırakmak yolda geçen süreyi kısaltır."),
        (f"{clock} saatindeki {mode} öncesinde kahvaltı için pratik bir önerin var mı?",
         f"{tr_ablative(dep)} erken çıkarken evden sandviç ve termos içecek hazırlamak {seat} yerleşimi öncesi telaşı azaltır."),
        (f"{_cap_first(mode)} biletimi ve {dst} adreslerini internetsiz nasıl hazır tutarım?",
         f"{dep}–{dst} sefer ekranını ve harita duraklarını telefonuna çevrimdışı kaydetmek çekim zayıfken erişimi garanti eder."),
        (f"{dst} dönüşünde {mode} saatini kaçırmamak için ne yapabilirim?",
         f"Son duraktan bir saat önceye hatırlatıcı kurmak ve {person} ile buluşma saatini önden netleştirmek dönüşü kolaylaştırır."),
        (f"{tr_locative(dst)} yeme içme bütçesini dengede tutmak için nasıl plan yapayım?",
         f"{dst} gezisinde öğle öğününü yerel esnaf lokantasında yiyip akşam için tek bir yer belirlemek harcamayı kontrol altında tutar."),
        (f"{_cap_first(day)} gezisinde müze sırası beklememek için hangi saat uygun?",
         f"{dst} müzelerine açılış saatine yakın ilk bir saatte girmek hem kalabalığı azaltır hem fotoğraf çekmeyi kolaylaştırır."),
        (f"{dep} çıkışlı kısa bir yolculukta valizi hafif tutmanın kolay yolu ne?",
         f"{_cap_first(mode)} yolculuğu için uyumlu iki üstlük ve tek rahat yürüyüş ayakkabısı seçmek bagajı yarıya indirir."),
    ]


def _mutfak_mid_turns(dish: str, ing1: str, ing2: str, diet: str, guests: int, day: str, person: str) -> list[tuple[str, str]]:
    return [
        (f"{_cap_first(dish)} için {ing1} ve {ing2} dışındaki malzemeleri hangi sırayla hazırlayayım?",
         f"{_cap_first(dish)} yapımına geçmeden yıkanacak sebzeleri süzgece alıp {ing1} ile {ing2} ölçüsünü ayırmak tezgâhı düzenli tutar."),
        (f"{_cap_first(diet)} usulde {dish} pişirirken tuz ve baharatı ne zaman ekleyeyim?",
         f"{_cap_first(dish)} kaynamaya başladıktan sonra ortalara doğru azar azar ekleyip tadına bakmak {diet} dengesini korur."),
        (f"{guests} kişilik {dish} artarsa ertesi güne nasıl sağlıklı saklarım?",
         f"{_cap_first(dish)} oda sıcaklığına inince ağzı kapalı cam kaba aktarıp buzdolabına kaldırmak ertesi gün tazeliğini korur."),
        (f"{person} gelmeden mutfaktaki dağınıklığı nasıl en aza indiririm?",
         f"{_cap_first(dish)} pişerken bekleme aralarında kesme tahtasını ve bıçakları durulamak servis öncesi yük bırakmaz."),
        (f"{_cap_first(dish)} yanına {guests} kişi için hızlıca ne gibi eşlikçi yakışır?",
         f"{_cap_first(diet)} {dish} yanına mevsim yeşillikli sade bir salata veya yoğurt hazırlamak {guests} kişilik sofrayı dengeler."),
        (f"{_cap_first(dish)} için kısık ateşle orta ateş arasındaki fark önemli mi?",
         f"{_cap_first(ing1)} ve {ing2} aromalarının tam geçmesi için {dish} tenceresini kaynadıktan sonra kısık ateşte pişirmek dibinin tutmasını önler."),
        (f"{_cap_first(day)} alışverişinde {ing1} seçerken neye dikkat edeyim?",
         f"Taze, kokusu canlı ve lekesiz {ing1} seçmek {dish} lezzetini doğrudan yükseltir."),
        (f"{guests} kişilik {dish} için tencere boyutunu nasıl seçmeliyim?",
         f"Malzemelerin rahatça karışması için {guests} kişilik ölçüde tabanı kalın ve genişçe bir tencere tercih etmek eşit pişirme sağlar."),
    ]


def _calisma_mid_turns(subject: str, focus: str, pages: int, day: str, person: str) -> list[tuple[str, str]]:
    return [
        (f"{_cap_first(focus)} bölümündeki zor kavramları nasıl daha kalıcı öğrenirim?",
         f"{_cap_first(subject)} içindeki {focus} kısmını kendi cümlelerinle yarım sayfada özetleyip iki örnek soruyla pekiştirmek kalıcılığı artırır."),
        (f"{pages} sayfalık okumada masadaki dikkat dağıtıcıları nasıl azaltayım?",
         f"{_cap_first(subject)} oturumunda telefonu sessize alıp uzak bir rafa koymak {pages} sayfa hedefini bölünmeden tamamlamanı kolaylaştırır."),
        (f"{_cap_first(subject)} çalışırken kısa molalarda ne yapmak zihni tazeler?",
         f"Her kırk dakikanın ardından ekrandan kalkıp esnemek ve su içmek {focus} detaylarına zinde dönmeni sağlar."),
        (f"{_cap_first(focus)} alıştırmalarında yanlış yaptığım soruları nasıl izlemeliyim?",
         f"Hatalı {focus} sorularını yanlış nedeninle küçük bir deftere işleyip {day} öncesi yeniden çözmek aynı hatayı tekrarlamayı önler."),
        (f"Akşam yorgunken {subject} içinde hangi kısmı öne alayım?",
         f"Zihin yorgunken yeni {subject} başlığı açmak yerine önceden çıkarılan {focus} özet kartlarını gözden geçirmek daha verimlidir."),
        (f"{_cap_first(day)} gününe kadar {pages} sayfa yetişmezse planı nasıl esneteyim?",
         f"Önce {focus} gibi çekirdek bölümü tamamlayıp ikincil alıştırmaları {day} sonrasına aktarmak panik oluşmasını engeller."),
        (f"{person} ile birlikte {subject} tekrar ederken süreyi nasıl değerlendirelim?",
         f"Kırk dakikalık okuma sonunda {person} ile birbirinize {focus} başlığını üçer dakikada anlatmak eksikleri anında ortaya çıkarır."),
        (f"Sınavdan bir gün önce {subject} için nasıl bir son tekrar yapmalıyım?",
         f"Yeni konu açmadan {focus} şemalarını ve kritik kavram farklarını kısaca taramak zihni sakin tutar."),
    ]


def _proje_mid_turns(proj: str, deliverable: str, day: str, clock: str, person: str, code: int) -> list[tuple[str, str]]:
    return [
        (f"{_cap_first(proj)} adımlarını ekip içinde nasıl görünür kılabiliriz?",
         f"{_cap_first(proj)} için her göreve tek sorumlu ve kısa durum etiketi yazılan sade bir çizelge {person} ile takibi hızlandırır."),
        (f"{_cap_first(day)} saat {clock} toplantısının uzamaması için nasıl gündem kurayım?",
         f"{_cap_first(deliverable)} odağında üç karar maddesi belirleyip her başlığa süre sınırı koymak {clock} görüşmesini odakta tutar."),
        (f"{_cap_first(deliverable)} sürümleri karışmasın diye dosyaları nasıl adlandırayım?",
         f"Tarih, kayıt {code} ve sürüm numarasını {deliverable} adının başına koymak son belgeyi tek bakışta seçmeni sağlar."),
        (f"{_cap_first(proj)} takviminde gecikme sinyali görürsek ne yapalım?",
         f"Gecikmeyi {person} ile erkenden paylaşıp {deliverable} kapsamını öncelik sırasına göre daraltmak {day} teslimini kurtarır."),
        (f"{_cap_first(deliverable)} sunumunu sadeleştirmek için nelere dikkat edeyim?",
         f"{_cap_first(proj)} özetinde her bölümde tek ana fikir ve okunaklı bir tablo kullanmak değerlendirmeyi kolaylaştırır."),
        (f"{person} yorumlarını toplarken en düzenli yol hangisi?",
         f"{_cap_first(deliverable)} geri bildirimlerini tek ortak belgede madde numarasıyla toplamak çelişkili düzeltmeleri önler."),
        (f"{_cap_first(day)} teslimi öncesi {deliverable} kontrol listesinde neler olmalı?",
         f"Kayıt {code}, tarih tutarlılığı, eksik ekler ve okunabilirlik kontrolü {proj} tesliminde son dakika hatalarını engeller."),
        (f"Kısa durum güncellemesini {person} ile nasıl paylaşayım?",
         f"{_cap_first(proj)} kapsamında biten kısım, sıradaki adım ve varsa tek engel başlıklarıyla üç satırlık özet göndermek yeterlidir."),
    ]


def _spor_mid_turns(activity: str, target_amt: str, gear: str, day: str, clock: str, person: str) -> list[tuple[str, str]]:
    return [
        (f"{_cap_first(activity)} öncesinde su tüketimini nasıl ayarlamalıyım?",
         f"{clock} saatindeki {activity} başlamadan bir saat önce su içip çalışma boyunca küçük yudumlarla devam etmek yeterlidir."),
        (f"{target_amt} süren {activity} sonunda kas ağrısını ne azaltır?",
         f"{_cap_first(activity)} bitiminde beş dakikayı yavaş tempo ve hafif germe hareketlerine ayırmak toparlanmayı hızlandırır."),
        (f"{_cap_first(day)} hava yağışlı olursa {activity} programını nasıl uyarlayayım?",
         f"Dışarı çıkılamazsa evde {target_amt} eşdeğeri kısa bir esneme ve denge serisiyle haftalık ritmi koruyabilirsin."),
        (f"{_cap_first(activity)} gelişimimi zahmetsizce nasıl takip edebilirim?",
         f"Her {day} oturumunun süresini ve zorluk hissini tek satıra işlemek birkaç haftada {target_amt} gelişimini net gösterir."),
        (f"{person} ile başlarken tempoyu aşırı yükseltmekten nasıl kaçınırım?",
         f"{_cap_first(activity)} ilk yarısında konuşabilecek dengeli hızı tutup ikinci yarıda hafifçe artırmak daha sağlıklıdır."),
        (f"{_cap_first(activity)} takviminde dinlenme günü bırakmak şart mı?",
         f"Evet, kas onarımı ve sakatlık önleme açısından haftada en az bir tam dinlenme günü ayırmak performansı korur."),
        (f"{_cap_first(gear)} kontrolünü ne zaman yapmak alışkanlığı kolaylaştırır?",
         f"{_cap_first(gear)} hazırlığını {day} akşamından kapı yanına koymak {clock} saatinde başlama direncini kırar."),
        (f"{_cap_first(activity)} sonrası beslenmede neye öncelik vermeliyim?",
         f"{target_amt} tamamlandıktan sonraki bir saat içinde yeterli su, protein ve hafif karbonhidrat almak toparlanmayı destekler."),
    ]


def _ev_mid_turns(task: str, location: str, tool: str, tip: str, day: str, person: str) -> list[tuple[str, str]]:
    return [
        (f"{_cap_first(task)} işine nereden başlamak daha pratik olur?", tip),
        (f"{_cap_first(task)} sırasında kullanılacak parçaları nasıl ayırmalıyım?",
         f"{_cap_first(location)} çevresinde önce sık gereken araçları ve {tool} malzemesini öne almak iş akışını hızlandırır."),
        (f"{person} ile {task} yaparken iş bölümünü nasıl kuralım?",
         f"Biriniz hazırlık ve temizliği üstlenirken diğeriniz {tool} ile asıl uygulamayı yaparsa {location} işi yarı sürede biter."),
        (f"{_cap_first(day)} sonrasında haftalık bakımı on dakikada nasıl sürdürürüm?",
         f"Haftada bir kısa kontrolle {location} alanını gözden geçirmek {task} emeğini uzun süre korur."),
        (f"{_cap_first(task)} sırasında küçük parçaları kaybetmemek için ne yapayım?",
         f"Bölmeli küçük bir kap bulundurup {location} kenarına koymak ufak parçaların dağılmasını önler."),
        (f"{_cap_first(location)} çalışmasını yorulmadan tamamlamak için süreyi nasıl böleyim?",
         f"İşi iki kısa aşamaya ayırıp arada on dakika dinlenmek {task} sırasında dikkati korur."),
    ]


def _bahce_mid_turns(plant: str, pot: str, light: str, day: str, person: str) -> list[tuple[str, str]]:
    return [
        (f"{_cap_first(plant)} sulama sıklığını nasıl ayarlamalıyım?",
         f"{_cap_first(plant)} için toprağın üst iki santimetresi kuruduğunda oda sıcaklığında su vermek kök çürümesini önler."),
        (f"{_cap_first(pot)} altında su birikmemesi için ne yapayım?",
         f"{_cap_first(pot)} tabanına ince çakıl veya ponza sermek fazla suyun hızla süzülmesini sağlar."),
        (f"{_cap_first(plant)} yaprakları sararırsa ilk neyi kontrol edeyim?",
         f"{_cap_first(light)} dengesini ve {pot} drenajını kontrol etmek, fazla sulamadan kaynaklı sararmayı hızla yakalar."),
        (f"{_cap_first(plant)} budamasını hangi dönem yapmak sağlıklı?",
         f"Uç sürgünlerden hafifçe almak {plant} gövdesinin yan dallar verip gürleşmesine yardımcı olur."),
        (f"{_cap_first(day)} bakımında {person} ile doğal besin ekleyebilir miyiz?",
         f"Aşırıya kaçmadan ayda bir dengeli sıvı bitki besini eklemek {plant} gelişimini destekler."),
        (f"Rüzgârlı havalarda {pot} nasıl korunur?",
         f"{_cap_first(pot)} kenarını duvara yakınlaştırıp rüzgârı kesen bir köşeye almak {plant} dallarının kırılmasını önler."),
        (f"{_cap_first(plant)} toprağını ne sıklıkla havalandırmak gerekir?",
         f"İki haftada bir tahta çubukla üst katmanı hafifçe kabartmak {pot} içinde köklerin nefes almasını kolaylaştırır."),
        (f"Sıcak günlerde {light} alanı çok kavurucu olursa ne yapayım?",
         f"Öğle saatlerinde ince bir gölgelik çekmek {plant} yapraklarının güneş yanığına uğramasını engeller."),
    ]


def _kultur_mid_turns(event: str, venue: str, extra: str, day: str, clock: str, person: str) -> list[tuple[str, str]]:
    return [
        (f"{_cap_first(event)} öncesinde kısa bir ön okuma yapmak faydalı olur mu?",
         f"Evet, {extra} başlığına on dakika göz atmak {event} sırasında ayrıntıları fark etmeni kolaylaştırır."),
        (f"{_cap_first(venue)} için bilet veya kayıt kontrolünü ne zaman yapayım?",
         f"Etkinlikten önce QR kodunu çevrimdışı kaydetmek {clock} girişinde beklemeni önler."),
        (f"{person} ile {event} sonrası değerlendirme sohbeti için ne not alayım?",
         f"En çok dikkatini çeken iki sahne ya da fikri kısa anahtar sözcüklerle yazmak {extra} konuşmasını zenginleştirir."),
        (f"{_cap_first(venue)} çevresinde ulaşımı nasıl planlamak rahat olur?",
         f"Toplu taşıma durağından yürüyüş süresini hesaplayıp {clock} saatinden yarım saat önce bölgede olmak telaşı kaldırır."),
        (f"{_cap_first(event)} sırasında fotoğraf veya not alma kurallarına nasıl dikkat edeyim?",
         f"{_cap_first(venue)} girişindeki uyarı tabelalarını kontrol edip sessiz modda kısa yazılı not almak diğer izleyicileri rahatsız etmez."),
        (f"Benzer {event} programlarını düzenli takip etmenin pratik yolu ne?",
         f"Belediye ve {venue} aylık bültenlerini tek bir takvim listesinde toplamak erken kayıt fırsatlarını kaçırmamanı sağlar."),
        (f"{_cap_first(venue)} içinde erken varınca bekleme süresini nasıl değerlendireyim?",
         f"Fuaye alanındaki sergi panolarına göz atmak ve {extra} için iki soru çıkarmak vakti keyifli kılar."),
        (f"{_cap_first(event)} bitince {person} ile dönüş planını nasıl kolaylaştıralım?",
         f"Çıkış yoğunluğu başlamadan durak yönünü belirleyip sakin bir kafede on dakika sohbet etmek kalabalığı atlatır."),
    ]


def _butce_mid_turns(plan: str, budget: str, item: str, day: str, person: str) -> list[tuple[str, str]]:
    return [
        (f"{budget} sınırını aşmamak için {plan} listesini nasıl sıralayayım?",
         f"{_cap_first(item)} gibi temel ihtiyaçları üst sıraya yazıp isteğe bağlı ürünleri son sıraya bırakmak {budget} bütçesini korur."),
        (f"{_cap_first(plan)} sırasında fiyat karşılaştırmasını nasıl hızlı yaparım?",
         f"Birim fiyat etiketlerine bakıp {item} için en fazla iki satıcıyı kıyaslamak hem zaman hem bütçe kazandırır."),
        (f"{_cap_first(day)} harcamalarını takip etmek için basit bir yöntem önerir misin?",
         f"Fiş toplamlarını tek tabloda temel ve ek harcama diye iki sütuna ayırmak {budget} dengesini net gösterir."),
        (f"{person} ile ortak {plan} yaparken paylaşımı nasıl netleştirelim?",
         f"Alışveriş öncesi herkesin üstleneceği kalemleri yazıp fiş fotoğrafını ortak klasörde tutmak kafa karışıklığını önler."),
        (f"İndirim etiketlerine kanmadan {item} seçmek için neye dikkat edeyim?",
         f"Gerçekten gelecek iki hafta içinde kullanacağın miktarda {item} almak gereksiz stok ve israfı engeller."),
        (f"{budget} içinde beklenmedik artış olursa planı nasıl dengeleyeyim?",
         f"Bütçenin yüzde onunu yedek pay bırakmak {plan} sırasında fiyat farkı çıksa bile hedefi aşmanı önler."),
        (f"{_cap_first(plan)} öncesi evdeki mevcut stoğu nasıl hızlı tarayayım?",
         f"Raf ve dolapları üç dakikada gözden geçirip elinde zaten olan ürünleri listeden çizmek çift alımı önler."),
        (f"{_cap_first(item)} alırken raf ömrü veya garanti kontrolünü nasıl yapayım?",
         f"Son tüketim tarihini ya da değişim fişini kasadan ayrılmadan kontrol etmek sonradan doğacak masrafı engeller."),
    ]


def _teknoloji_mid_turns(task: str, target: str, detail: str, day: str, person: str) -> list[tuple[str, str]]:
    return [
        (f"{_cap_first(task)} işlemine başlamadan hangi güvenlik adımını atmalıyım?",
         f"{_cap_first(target)} üzerinde değişiklik yapmadan kritik dosyaların salt okunur ikinci bir kopyasını almak veri kaybını önler."),
        (f"{_cap_first(detail)} yapısını uzun süre bozulmadan nasıl korurum?",
         f"Kısa, Türkçe karaktersiz ve tarih sıralı adlandırma kuralı benimsemek {task} düzenini kalıcı kılar."),
        (f"{_cap_first(task)} sırasında işlem yarıda kesilirse ne yapmalıyım?",
         f"Dosya boyutlarını ve özet doğrulamasını kontrol edip yalnız eksik kalan klasörleri {target} tarafına yeniden aktarmak yeterlidir."),
        (f"{person} ile {detail} ayarlarını paylaşırken nelere dikkat edeyim?",
         f"Parola veya kişisel anahtar içermeyen temiz bir yapılandırma notu paylaşmak {task} sürecinde güvenliği korur."),
        (f"{_cap_first(day)} sonrasında bu bakımı ne sıklıkla tekrarlamalıyım?",
         f"Ayda bir on beş dakikalık kontrol takvimi kurmak {target} alanının dolmasını ve sistemin yavaşlamasını önler."),
        (f"{_cap_first(target)} performansını hızlıca nasıl doğrularım?",
         f"Boş alan oranını, bağlantı kararlılığını ve son güncelleme tarihini tek listede kontrol etmek {task} başarısını netleştirir."),
        (f"{_cap_first(task)} bittikten sonra eski geçici dosyaları nasıl temizleyeyim?",
         f"Yeni kopyanın eksiksiz açıldığını test ettikten sonra çöp kutusunu boşaltmak {target} alanında yer açar."),
        (f"{_cap_first(detail)} değişikliklerini unutursam geri nasıl takip ederim?",
         f"Yapılan her adımı tarih ve tek satır açıklamayla küçük bir metin günlüğüne yazmak geri dönüşü kolaylaştırır."),
    ]


def _dil_mid_turns(goal: str, practice: str, notebook: str, day: str, person: str) -> list[tuple[str, str]]:
    return [
        (f"{_cap_first(goal)} çalışırken yeni sözcükleri nasıl kalıcı tutarım?",
         f"Sözcükleri tek başına ezberlemek yerine {notebook} içinde kendi kurduğun kısa tümcelerle yazmak hatırlamayı güçlendirir."),
        (f"{_cap_first(practice)} yaparken anlamadığım yerlerde durmalı mıyım?",
         f"İlk dinleyişte akışı bölmeden genel anlamı yakalayıp ikinci geçişte bilinmeyen ifadeleri {notebook} tarafına almak daha verimlidir."),
        (f"{person} ile {goal} pratiğinde konuşma çekingenliğini nasıl aşarım?",
         f"Kusursuz cümle beklemek yerine günlük üç basit soruyla beş dakikalık sohbet başlatmak özgüveni hızla artırır."),
        (f"{_cap_first(day)} oturumu kaçarsa ritmi bozmamak için ne yapayım?",
         f"Ertesi gün yığılmaya çalışmak yerine yalnız on dakikalık {practice} ile kaldığın yerden devam etmek sürekliliği korur."),
        (f"{_cap_first(notebook)} tekrarını hangi aralıklarla yapmak en etkili?",
         f"Yeni eklenen maddeleri ertesi gün, üç gün sonra ve bir hafta sonunda gözden geçirmek uzun süreli belleği pekiştirir."),
        (f"Telaffuzumu geliştirirken kendi sesimi kaydetmek işe yarar mı?",
         f"Evet, {practice} sonrasında bir dakikalık okuma kaydı alıp özgün sesle kıyaslamak vurgu farklarını net biçimde gösterir."),
    ]


def _hobi_mid_turns(craft: str, material: str, tool: str, day: str, person: str) -> list[tuple[str, str]]:
    return [
        (f"{_cap_first(craft)} öncesi çalışma masasını nasıl hazırlamalıyım?",
         f"İyi aydınlatılmış düz bir yüzeyde {material} ve {tool} dışındaki tüm eşyaları kaldırmak odaklanmayı artırır."),
        (f"{_cap_first(material)} ile ilk denemede hata yapmaktan nasıl çekinmeyeyim?",
         f"Önce küçük bir parça {material} üzerinde beş dakikalık ısınma denemesi yapmak el alışkanlığı kazandırır."),
        (f"{_cap_first(tool)} bakımını bitişte nasıl yapmak ömrünü uzatır?",
         f"{_cap_first(craft)} bitiminde {tool} yüzeyini bekletmeden temizleyip kuru kutuda saklamak sonraki oturumu kolaylaştırır."),
        (f"{person} ile {day} buluşmasında çalışmayı hangi aşamalara bölelim?",
         f"İlk bölümde taslak ve ölçü çıkarıp ikinci bölümde {tool} ile ince ayrıntılara geçmek zamanı verimli kullanır."),
        (f"Bitmiş {craft} işlerimi düzenli arşivlemek için ne önerirsin?",
         f"Her parçanın tarihini ve kullanılan {material} bilgisini küçük bir etikete yazmak zaman içindeki gelişimini görünür kılar."),
        (f"Göz ve bilek yorgunluğunu önlemek için nasıl ara vermeliyim?",
         f"Kırk beş dakikada bir bilekleri hafifçe çevirip uzağa bakarak beş dakika mola vermek ince işçilikte kontrolü korur."),
    ]


def _uyku_mid_turns(plan: str, timing: str, aid: str, day: str, person: str) -> list[tuple[str, str]]:
    return [
        (f"{_cap_first(plan)} uygularken kafein saatini nereye çekmeliyim?",
         f"Öğleden sonra saat on beşten itibaren kahve ve koyu çayı kesmek {timing} hedefine yaklaşırken uykuya geçişi kolaylaştırır."),
        (f"{_cap_first(aid)} kullanmak gerçekten fark yaratır mı?",
         f"Düzenli tekrarlandığında {aid} beyne dinlenme zamanının geldiğini öğreten güçlü bir işaret haline gelir."),
        (f"Zihnim gece yoğun düşüncelerle dolarsa {timing} öncesi ne yapayım?",
         f"Yatağa girmeden ertesi günün üç işini kâğıda dökmek zihni boşaltıp {plan} kalitesini yükseltir."),
        (f"{_cap_first(day)} gecesi düzen bozulursa ertesi gün nasıl toparlarım?",
         f"Ertesi sabah aynı saatte kalkıp kısa güneş ışığı almak {plan} ritmini tek günde dengeye getirir."),
        (f"{person} ile ortak uyku saatini korumak için ne önerirsin?",
         f"Yatış saatini sabit tutup odadaki ışığı erkenden kısmak {timing} hedefine göre ortak ritmi korumayı kolaylaştırır."),
        (f"Oda ışığı ve ses düzeyi {plan} üzerinde ne kadar etkili?",
         f"Karanlık, serin ve sessiz bir ortam derin uyku evresini uzatıp sabah daha dinç uyanmanı sağlar."),
    ]


def _muzik_mid_turns(study: str, pattern: str, tool: str, day: str, person: str) -> list[tuple[str, str]]:
    return [
        (f"{_cap_first(study)} yaparken hızı ne zaman artırmalıyım?",
         f"{_cap_first(pattern)} kalıbını arka arkaya üç kez hatasız çaldıktan sonra tempoyu küçük adımlarla yükseltmek en sağlıklı yoldur."),
        (f"{_cap_first(tool)} olmadan çalışsam ritim bozulur mu?",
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
        (f"{_cap_first(care)} sırasında dostumu strese sokmadan nasıl alıştırırım?",
         f"Kısa sürelerle başlayıp sakin ses tonuyla ödüllendirmek {tool} kullanımına olumlu alışkanlık kazandırır."),
        (f"{_cap_first(cadence)} düzenini unutmamak için ne yapabilirim?",
         f"Takvime sabit bir hatırlatma eklemek ve {tool} malzemesini aynı dolapta tutmak {care} akışını aksatmaz."),
        (f"{_cap_first(day)} bakımında {person} yardım ederken nelere dikkat edelim?",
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
        (f"{_cap_first(plan)} bozulmasın diye hafta içi neyi önceden hazırlayayım?",
         f"{_cap_first(prep)} sırasında porsiyonları önceden bölmek yoğun günlerde {food} tüketimini zahmetsiz kılar."),
        (f"Dışarıda yemek zorunda kalırsam {plan} dengesini nasıl korurum?",
         f"Izgara veya zeytinyağlı sebze seçeneklerine yönelip su tüketimini artırmak {plan} ritmini korur."),
        (f"{_cap_first(food)} tazeliğini kaç gün saklayabilirim?",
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
        (f"{_cap_first(book)} sırasında {note_style} tutmak okumayı yavaşlatır mı?",
         f"Her bölüm sonunda yalnız üç satır yazmak akışı bölmeden {book} ayrıntılarını kalıcı hale getirir."),
        (f"{_cap_first(routine)} düzenini korumak için kaç sayfa hedef koyayım?",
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
        (f"{_cap_first(spot)} ışığına göre çekim saatini nasıl belirleyeyim?",
         f"Güneşin alçak olduğu altın saatleri seçmek {shoot} karelerinde sert gölgeleri yumuşatır."),
        (f"{_cap_first(gear)} çantasını {day} öncesi nasıl kontrol edeyim?",
         f"Pil doluluğu, boş bellek kartı ve lens temizliğini akşamdan denetlemek {spot} sahasında aksaklık yaşamanı önler."),
        (f"{_cap_first(shoot)} sırasında kadrajı sadeleştirmenin pratik yolu ne?",
         f"Arka plandaki dikkat dağıtan nesneleri kadraj dışında bırakıp tek ana özneye yaklaşmak kompozisyonu güçlendirir."),
        (f"{person} ile {spot} çekiminde farklı açılar nasıl deneyebiliriz?",
         f"Aynı yapıyı hem göz hizasından hem alçak açıdan çekip sonrasında kıyaslamak bakış açını hızla geliştirir."),
        (f"Çekim bitince {shoot} fotoğraflarını nasıl ayıklamalıyım?",
         f"Önce netlik sorunu olanları eleyip ardından en güçlü on kareyi ayrı klasöre almak düzenlemeyi hızlandırır."),
        (f"Hava beklenmedik biçimde kapalı olursa {spot} çekimini iptal edeyim mi?",
         f"Bulutlu gökyüzü yumuşak ışık sağladığı için doku ve renk odaklı {shoot} karelerinde harika sonuç verir."),
    ]


def _make_mt_final_question(rng: random.Random, fact_label_acc: str) -> str:
    """Belirtme durumu (-ı/-i/-u/-ü) ile tam uyumlu Türkçe hatırlama soruları."""
    templates = (
        f"Konuşmanın en başında belirttiğim {fact_label_acc} hatırlıyor musun?",
        f"İlk mesajımda paylaştığım {fact_label_acc} hatırlatır mısın?",
        f"En başta kararlaştırdığımız {fact_label_acc} kısaca söyler misin?",
        f"İlk turda aktardığım {fact_label_acc} teyit edebilir misin?",
        f"Baştaki {fact_label_acc} yeniden paylaşır mısın?",
        f"İlk söylediğim {fact_label_acc} bir kez daha yazar mısın?",
        f"Başlangıçta verdiğim {fact_label_acc} özetleyebilir misin?",
        f"Sohbet başında aktardığım {fact_label_acc} anımsatır mısın?",
    )
    return rng.choice(templates)


def gen_multi_turn_v7(rng: random.Random, variant: int) -> tuple[list[dict[str, str]], str]:
    """3–5 turda 18 farklı tematik alanda tutarlı, doğal tam cümleli çok turlu konuşma."""
    theme_idx = rng.randrange(18)
    person = rng.choice(_PEOPLE)
    day = rng.choice(_DAYS)
    clock = rng.choice(_TIMES)
    part = _day_part(clock)
    code = rng.randint(104, 989)

    if theme_idx == 0:
        dep, dst = rng.sample(_CITIES, 2)
        mode, seat, _ = rng.choice(_TRAVEL_MODES)
        clock = _compat_clock(rng, mode, clock)
        part = _day_part(clock)
        turn1_user = rng.choice((
            f"{_cap_first(day)} {part} {person} ile {tr_ablative(dep)} {tr_dative(dst)} {mode} yolculuğumuz var; saat {clock} kalkışlı {code} numaralı seferde yerimiz {seat}.",
            f"{person} ile {dep}–{dst} rotasında {mode} bileti aldık; {day} günü saat {clock} itibarıyla {seat} konumundayız ve sefer kodumuz {code}.",
            f"Yolculuk planımı paylaşayım: {person} ile {day} günü saat {clock} seferiyle {tr_ablative(dep)} {tr_dative(dst)} {mode} ile gideceğiz, yerimiz {seat} ve sefer {code}.",
        ))
        turn1_ack = rng.choice((
            f"{person} ile {day} günü saat {clock} seferiyle {tr_ablative(dep)} {tr_dative(dst)} {mode} yolculuğunuzu ve {seat} (sefer {code}) bilgilerini aklımda tutuyorum.",
            f"{dep} çıkışlı {dst} varışlı {mode} seferiniz {day} saat {clock} kalkışlı, yeriniz {seat} ve sefer numaranız {code}.",
        ))
        fact_label, recall_answer = rng.choice((
            ("varış şehrimi ve sefer kodumu",
             f"Varış şehriniz {dst} olarak belirlenmişti, sefer kodunuz da {code} idi."),
            ("güzergâhımı ve ulaşım aracımı",
             f"{dep} çıkışlı {dst} varışlı güzergâhta {mode} ile yolculuk yapacaktınız."),
            ("yolculuk günümü ve yer bilgimi",
             f"Yolculuğunuz {day} günüydü ve biletteki yeriniz {seat} olarak geçiyordu."),
        ))
        mid_pool = _gezi_mid_turns(dep, dst, mode, day, clock, seat, person)
    elif theme_idx == 1:
        dish, ing1, ing2 = rng.choice(_DISHES)
        diet = rng.choice(_DIET_PREFS)
        guests = rng.randint(2, 8)
        turn1_user = rng.choice((
            f"{_cap_first(day)} akşamı {person} da geliyor, toplam {guests} kişiyiz; {diet} {dish} yapacağım ama {ing1} ve {ing2} eksik.",
            f"Mutfak hazırlığına başladım: {person} dahil {guests} kişi için {diet} {dish} pişireceğim, marketten {ing1} ve {ing2} almam gerek.",
            f"{person} yemeğe uğrayacak, toplam {guests} kişiyiz; {day} akşamı {diet} {dish} seçtim ve {ing1} ile {ing2} eksik kalmış.",
        ))
        turn1_ack = rng.choice((
            f"{_cap_first(day)} akşamı {person} ile birlikte {guests} kişi için {diet} {dish} yapacaksın; eksiklerin de {ing1} ve {ing2}.",
            f"Akşam menünde {guests} kişilik {diet} {dish} var, alışverişe {ing1} ve {ing2} eklenecek.",
        ))
        fact_label, recall_answer = rng.choice((
            ("menüdeki yemeği ve pişirme tercihimi",
             f"Menünde {dish} vardı ve yemeği {diet} hazırlamayı seçmiştin."),
            ("eksik malzemelerimi",
             f"Alışverişte alman gereken eksik malzemeler {ing1} ve {ing2} idi."),
            ("misafir sayısını ve yemeği",
             f"Toplam {guests} kişi için {dish} pişirmeyi planlamıştın."),
        ))
        mid_pool = _mutfak_mid_turns(dish, ing1, ing2, diet, guests, day, person)
    elif theme_idx == 2:
        subject, focus = rng.choice(_STUDY_TOPICS)
        pages = rng.randint(20, 80)
        turn1_user = rng.choice((
            f"Bu hafta {subject} çalışıyorum; odak noktam {focus}, hedefim {pages} sayfa ve {day} günü {person} ile tekrar edeceğiz.",
            f"Sınav öncesi {subject} planı yaptım; {focus} üzerine {pages} sayfa çalışıp {day} günü {person} ile üstünden geçeceğim.",
            f"{person} ile {day} gününe kadar {subject} içinden {focus} bölümünü ({pages} sayfa) bitirmeyi planladık.",
        ))
        turn1_ack = rng.choice((
            f"{person} ile {day} gününe kadar {subject} içinde {focus} bölümünden {pages} sayfa çalışacağını aklımda tutuyorum.",
            f"Çalışma hedefin {subject} ({focus}) için {pages} sayfa; {day} günü {person} ile tekrar yapacaksınız.",
        ))
        fact_label, recall_answer = rng.choice((
            ("çalışma konumu ve alt başlığımı",
             f"Çalışma konun {subject}, özellikle odaklandığın alt başlık ise {focus} idi."),
            ("sayfa hedefimi ve bitiş günümü",
             f"Hedefin {pages} sayfaydı ve çalışmayı {day} gününe kadar bitirecektin."),
            ("ders başlığımı ve çalışma arkadaşımı",
             f"{_cap_first(subject)} tekrarını {person} ile birlikte yapmayı planlamıştın."),
        ))
        mid_pool = _calisma_mid_turns(subject, focus, pages, day, person)
    elif theme_idx == 3:
        proj, deliverable = rng.choice(_PROJECTS)
        turn1_user = rng.choice((
            f"Ekip görevimiz {proj}; hazırlayacağım belge {deliverable} (kod {code}), {person} ile {day} saat {clock} toplantımız var.",
            f"{_cap_first(proj)} sürecinde {deliverable} benden soruluyor; {code} numaralı bu dosyayı {person} ile {day} saat {clock} değerlendireceğiz.",
            f"Bu haftaki dosyam {proj} için {deliverable}; {person} ile {day} günü {clock} saatinde buluşup {code} numaralı kaydı kontrol edeceğiz.",
        ))
        turn1_ack = rng.choice((
            f"{_cap_first(proj)} kapsamında {deliverable} (kod {code}) hazırlanacak; {person} ile {day} saat {clock} toplantınız var.",
            f"Ekip görevin {proj} için {deliverable} teslimi; takip kodu {code}, kontrol görüşmeniz {day} {clock} ({person} ile).",
        ))
        fact_label, recall_answer = rng.choice((
            ("proje adını ve teslim belgesini",
             f"Üzerinde çalıştığın proje {proj} idi ve teslim edeceğin belge {deliverable} olacaktı."),
            ("ekip arkadaşımı ve toplantı zamanını",
             f"Ekip arkadaşın {person} idi ve toplantınız {day} günü saat {clock} için planlanmıştı."),
            ("çıktı adını ve takip numarasını",
             f"Hazırlayacağın çıktı {deliverable}, takip numaran da {code} olarak geçiyordu."),
        ))
        mid_pool = _proje_mid_turns(proj, deliverable, day, clock, person, code)
    elif theme_idx == 4:
        activity, target_amt, gear = rng.choice(_SPORT_ROUTINES)
        clock = _compat_clock(rng, activity, clock)
        part = _day_part(clock)
        turn1_user = rng.choice((
            f"Yeni egzersiz planım şöyle: {day} günü saat {clock} civarında {person} ile {target_amt} {activity} yapacağız, yanıma {gear} alacağım.",
            f"{person} ile {activity} rutinine başlıyoruz; {day} günü saat {clock} için {target_amt} hedefledik ve yanıma {gear} alacağım.",
            f"Haftalık spor rutinimde {person} ile {activity} var; {day} günü saat {clock} civarında {target_amt} çalışacağız ve {gear} kullanacağım.",
        ))
        turn1_ack = rng.choice((
            f"{person} ile {day} günü saat {clock} için {target_amt} {activity} planını ve {gear} hazırlığını aklımda tutuyorum.",
            f"Antrenman programınız {day} saat {clock} itibarıyla {target_amt} {activity}; yanında {gear} olacak.",
        ))
        fact_label, recall_answer = rng.choice((
            ("antrenman türünü ve hedefimi",
             f"Seçtiğin antrenman {activity} idi ve hedefin {target_amt} olarak belirlenmişti."),
            ("gerekli ekipmanı ve günümü",
             f"Yanına {gear} alacaktın ve antrenman günün {day} idi."),
            ("program günümü ve saatimi",
             f"Çalışmayı {day} günü saat {clock} için planlamıştınız."),
        ))
        mid_pool = _spor_mid_turns(activity, target_amt, gear, day, clock, person)
    elif theme_idx == 5:
        task, location, tool, tip = rng.choice(_HOME_TASKS)
        turn1_user = rng.choice((
            f"{_cap_first(day)} günü {location} bölümünde {task} yapacağız; {person} yardım edecek ve {tool} hazırladım.",
            f"Ev planımda {location} içinde {task} var; {day} günü {person} ile birlikte {tool} kullanarak halledeceğiz.",
            f"Hafta sonu {location} için {task} planladım; {tool} hazır, {day} günü {person} ile başlıyoruz.",
        ))
        turn1_ack = rng.choice((
            f"{_cap_first(day)} günü {person} ile birlikte {location} bölümünde {tool} kullanarak {task} yapacaksınız.",
            f"Ev işin {location} alanında {task}; {tool} hazır ve {day} günü {person} da destek olacak.",
        ))
        fact_label, recall_answer = rng.choice((
            ("düzenleme işini ve oda bilgisini",
             f"Planladığın iş {task} idi ve bunu {location} bölümünde yapacaktın."),
            ("gereci ve günü",
             f"Bu iş için {tool} hazırlamıştın, gün olarak da {day} belirlenmişti."),
            ("çalışma alanını ve yardımcı kişiyi",
             f"Çalışma alanın {location} bölümüydü ve sana {person} yardım edecekti."),
        ))
        mid_pool = _ev_mid_turns(task, location, tool, tip, day, person)
    elif theme_idx == 6:
        plant, pot, light = rng.choice(_PLANTS)
        turn1_user = rng.choice((
            f"Balkonda {plant} yetiştireceğim; {pot} aldım, konumu {light} olacak ve {day} günü {person} ile dikeceğiz.",
            f"Bitki bakımı planım şöyle: {plant} için {pot} hazırladım, {light} alanına koyacağım, {day} günü {person} da yardım edecek.",
            f"{person} bana {plant} fidesi verdi; {pot} seçtim, {light} köşesine {day} günü birlikte yerleştireceğiz.",
        ))
        turn1_ack = rng.choice((
            f"{_cap_first(day)} günü {person} ile {pot} içine {plant} dikeceksiniz; konumu da {light} alanı olacak.",
            f"Bitki planında {pot} içinde {plant} var, {light} konumuna {day} günü yerleştirilecek.",
        ))
        fact_label, recall_answer = rng.choice((
            ("bitkiyi ve saksı türünü",
             f"Yetiştireceğin bitki {plant} idi ve bunun için {pot} seçmiştin."),
            ("ışık tercihini ve bakım gününü",
             f"Bitkiyi {light} alanına koyacaktın, dikim günün de {day} idi."),
            ("bitki adını ve konumunu",
             f"Seçtiğin bitki {plant} idi ve konumu {light} olacaktı."),
        ))
        mid_pool = _bahce_mid_turns(plant, pot, light, day, person)
    elif theme_idx == 7:
        event, venue, extra = rng.choice(_CULTURE_PLANS)
        clock = _compat_clock(rng, event, clock)
        part = _day_part(clock)
        turn1_user = rng.choice((
            f"{_cap_first(day)} günü saat {clock} civarında {person} ile {venue} adresindeki {event} etkinliğine gideceğiz; sonrasında {extra} var.",
            f"Kültür programım hazır: {day} günü saat {clock} itibarıyla {person} ile {venue} konumunda {event} izleyip ardından {extra} bölümüne katılacağız.",
            f"{person} ile {venue} tarafında {event} bileti aldık; {day} saat {clock} başlayacak ve {extra} ile sürecek.",
        ))
        turn1_ack = rng.choice((
            f"{_cap_first(day)} günü saat {clock} itibarıyla {person} ile {venue} mekanındaki {event} ve ardından {extra} programını aklımda tutuyorum.",
            f"Programınız {day} {clock} saatinde {venue} adresinde {event}; sonrasında {extra} bulunuyor.",
        ))
        fact_label, recall_answer = rng.choice((
            ("etkinlik adını ve mekânı",
             f"Gideceğiniz etkinlik {event} idi ve mekân {venue} olarak geçiyordu."),
            ("buluşma saatini ve arkadaşımı",
             f"Saat {clock} için sözleşmiştiniz ve yanında {person} olacaktı."),
            ("program gününü ve ek oturumu",
             f"Etkinliğiniz {day} günüydü, sonrasında da {extra} vardı."),
        ))
        mid_pool = _kultur_mid_turns(event, venue, extra, day, clock, person)
    elif theme_idx == 8:
        plan, budget, item = rng.choice(_BUDGET_PLANS)
        turn1_user = rng.choice((
            f"{_cap_first(day)} günü {plan} yapacağım; üst sınırım {budget}, önceliğim {item} ve masrafı {person} ile paylaşacağız.",
            f"Bütçe planımı kurdum: {day} günü {person} ile çıkacağımız {plan} için {budget} ayırdım, öncelikli kalemimiz de {item} olacak.",
            f"{person} ile {day} çıkacağımız {plan} için {budget} tavan belirledik; ilk sırada {item} var.",
        ))
        turn1_ack = rng.choice((
            f"{_cap_first(day)} günü {person} ile yapacağınız {plan} için bütçe tavanınız {budget}, öncelikli kaleminiz ise {item}.",
            f"{_cap_first(plan)} bütçen {budget} olarak ayrılmış; ilk sırada {item} var ve gününüz {day}.",
        ))
        fact_label, recall_answer = rng.choice((
            ("alışveriş başlığını ve bütçe sınırını",
             f"Planladığın alışveriş {plan} idi ve bütçe sınırın {budget} olarak belirlenmişti."),
            ("öncelikli kalemi ve günü",
             f"Öncelikli kalemin {item} idi, alışveriş günün de {day} olarak kalmıştı."),
            ("bütçe limitini ve ortak kişiyi",
             f"Bütçe limitiniz {budget} idi ve bu alışverişi {person} ile paylaşacaktın."),
        ))
        mid_pool = _butce_mid_turns(plan, budget, item, day, person)
    elif theme_idx == 9:
        task, target, detail = rng.choice(_TECH_TASKS)
        turn1_user = rng.choice((
            f"{_cap_first(day)} günü {target} üzerinde {task} yapacağım; {detail} kullanacağım, {person} de kontrol edecek.",
            f"Bilgisayar bakım listemde {target} için {task} var; {day} günü {detail} yöntemini uygulayıp {person} ile denetleyeceğiz.",
            f"{person} ile {day} akşamı {target} için {task} adımına geçeceğiz; temel kuralımız {detail}.",
        ))
        turn1_ack = rng.choice((
            f"{_cap_first(day)} günü {target} üzerinde {detail} kullanarak {task} yapacaksınız; {person} de kontrol edecek.",
            f"Teknik planında {target} için {task} var; yöntem olarak {detail} seçtin ve günün {day}.",
        ))
        fact_label, recall_answer = rng.choice((
            ("teknik görevi ve hedef ortamı",
             f"Yapacağın görev {task} idi ve hedef ortamın {target} olacaktı."),
            ("yöntemi ve günü",
             f"Yöntem olarak {detail} seçmiştin, bu bakımı da {day} günü yapacaktın."),
            ("hedef cihazı ve destek arkadaşımı",
             f"Hedef ortamın {target} idi ve kontrolde sana {person} destek olacaktı."),
        ))
        mid_pool = _teknoloji_mid_turns(task, target, detail, day, person)
    elif theme_idx == 10:
        goal, practice, notebook = rng.choice(_LANG_GOALS)
        turn1_user = rng.choice((
            f"Bu ay {goal} üzerine odaklandım; yöntemim {practice}, kaydımı {notebook} içinde tutuyorum ve {day} günü {person} ile tekrar yapacağız.",
            f"Dil öğrenme rutinim hazır: {goal} için her gün {practice} yapıp {notebook} tutacağım, {day} günü de {person} ile kontrol edeceğiz.",
            f"{person} ile {day} akşamları {goal} çalışacağız; hafta içi {practice} yapıp {notebook} güncelleyeceğim.",
        ))
        turn1_ack = rng.choice((
            f"{_cap_first(goal)} için {practice} uygulayıp {notebook} tutacağını, {day} günü de {person} ile tekrar yapacağınızı aklımda tutuyorum.",
            f"Dil çalışman {goal} odaklı; günlük yöntemin {practice}, defterin {notebook} ve tekrar günün {day}.",
        ))
        fact_label, recall_answer = rng.choice((
            ("dil hedefimi ve günlük pratiğimi",
             f"Dil hedefin {goal} idi ve günlük pratiğin {practice} olacaktı."),
            ("çalışma defterimi ve günümü",
             f"Kayıtlarını {notebook} içinde tutacaktın, tekrar günün de {day} idi."),
            ("dil çalışmamı ve pratik arkadaşımı",
             f"{_cap_first(goal)} çalışmasını {person} ile birlikte sürdürecektin."),
        ))
        mid_pool = _dil_mid_turns(goal, practice, notebook, day, person)
    elif theme_idx == 11:
        craft, material, tool = rng.choice(_CRAFT_HOBBIES)
        turn1_user = rng.choice((
            f"Hafta sonu {craft} deneyeceğim; {material} ve {tool} aldım, {day} günü {person} ile masayı kuracağız.",
            f"Atölye planım: {craft} için {material} seçtim, ince işlerde {tool} kullanacağım, buluşmamız {day} ({person} ile).",
            f"{person} bana {craft} öğretecek; gerekli {material} ile {tool} hazır, {day} öğleden sonra başlıyoruz.",
        ))
        turn1_ack = rng.choice((
            f"{_cap_first(day)} günü {person} ile {material} ve {tool} kullanarak {craft} yapacağınızı aklımda tutuyorum.",
            f"Atölye çalışman {craft} olacak; malzemen {material}, aracın {tool} ve gününüz {day}.",
        ))
        fact_label, recall_answer = rng.choice((
            ("el işi projemi ve malzememi",
             f"Seçtiğin el işi projesi {craft} idi, malzeme olarak da {material} almıştın."),
            ("aracı ve günü",
             f"İnce işlerde {tool} kullanacaktın, çalışma gününüz de {day} idi."),
            ("hobi çalışmamı ve arkadaşımı",
             f"{_cap_first(craft)} çalışmasını {person} ile birlikte yapacaktın."),
        ))
        mid_pool = _hobi_mid_turns(craft, material, tool, day, person)
    elif theme_idx == 12:
        plan, timing, aid = rng.choice(_SLEEP_PLANS)
        turn1_user = rng.choice((
            f"Bu hafta {plan} başlatıyorum; hedefim {timing}, destek olarak {aid} seçtim ve {day} günü {person} ile değerlendireceğiz.",
            f"Uyku düzeni için {timing} hedefiyle {plan} başlatıyorum; bana {aid} eşlik edecek ve {day} günü {person} ile kontrol edeceğiz.",
            f"{person} önerisiyle {day} itibarıyla {plan} deniyorum; {timing} sınırında {aid} eşlik edecek.",
        ))
        turn1_ack = rng.choice((
            f"{_cap_first(timing)} hedefiyle {plan} başlatıp {aid} kullanacağını ve {day} günü {person} ile değerlendireceğini aklımda tutuyorum.",
            f"Dinlenme rutinin {plan} ({timing}); destek alışkanlığın {aid} ve kontrol günün {day}.",
        ))
        fact_label, recall_answer = rng.choice((
            ("dinlenme rutinimi ve saatini",
             f"Başlattığın rutin {plan} idi ve zaman hedefin {timing} olarak belirlenmişti."),
            ("yardımcı alışkanlığı ve günü",
             f"Yardımcı alışkanlık olarak {aid} seçmiştin, kontrol günün de {day} idi."),
            ("uyku düzenimi ve arkadaşımı",
             f"{_cap_first(plan)} hedefini {person} ile birlikte değerlendirecektin."),
        ))
        mid_pool = _uyku_mid_turns(plan, timing, aid, day, person)
    elif theme_idx == 13:
        study, pattern, tool = rng.choice(_MUSIC_PLANS)
        turn1_user = rng.choice((
            f"{_cap_first(day)} provasına kadar {study} yapacağım; {pattern} üzerinde {tool} kullanarak {person} ile buluşmaya hazırlanıyorum.",
            f"Müzik programım net: {study} içinde {pattern} çalışıp {tool} kullanacağım, {day} günü {person} ile buluşuyoruz.",
            f"{person} ile {day} buluşması için {study} hazırlıyorum; {pattern} üzerine {tool} ile pratik yapacağım.",
        ))
        turn1_ack = rng.choice((
            f"{_cap_first(day)} provasına dek {study} içinde {pattern} ve {tool} çalışacağını, {person} ile buluşacağınızı aklımda tutuyorum.",
            f"Müzik çalışman {study} ({pattern}); yöntem olarak {tool} seçtin, prova günün {day}.",
        ))
        fact_label, recall_answer = rng.choice((
            ("müzik çalışmamı ve kalıbımı",
             f"Çalışacağın etüt {study}, odaklanacağın kalıp da {pattern} idi."),
            ("çalışma yöntemimi ve günümü",
             f"Pratikte {tool} kullanacaktın ve prova gününüz {day} idi."),
            ("etüt başlığımı ve prova arkadaşımı",
             f"{_cap_first(study)} çalışmasını {person} ile yapacağın prova için hazırlıyordun."),
        ))
        mid_pool = _muzik_mid_turns(study, pattern, tool, day, person)
    elif theme_idx == 14:
        care, tool, cadence = rng.choice(_PET_PLANS)
        turn1_user = rng.choice((
            f"Evcil dostum için {care} düzenliyorum; {tool} ile {cadence} uygulayacağız ve {day} günü {person} yardım edecek.",
            f"Bakım çizelgem hazır: {day} günü {person} ile başlayacağımız {care} için {tool} aldım ve {cadence} şeklinde ilerleyeceğiz.",
            f"{person} ile {day} günü {care} yapacağız; {tool} hazır ve düzenimiz {cadence} olacak.",
        ))
        turn1_ack = rng.choice((
            f"{_cap_first(day)} günü {person} ile başlayacağınız {care} için {tool} hazır ve sıklığınız {cadence}.",
            f"Bakım planında {care} var; kullanacağın gereç {tool}, düzenin {cadence} ve günün {day}.",
        ))
        fact_label, recall_answer = rng.choice((
            ("bakım rutinini ve gerecini",
             f"Planladığın rutin {care} idi ve bunun için {tool} hazırlamıştın."),
            ("bakım sıklığını ve gününü",
             f"Bakım düzenin {cadence} olacaktı, başlangıç günün de {day} idi."),
            ("evcil dost planımı ve yardımcımı",
             f"{_cap_first(care)} işinde sana {person} yardımcı olacaktı."),
        ))
        mid_pool = _evcil_mid_turns(care, tool, cadence, day, person)
    elif theme_idx == 15:
        plan, food, prep = rng.choice(_NUTRITION_PLANS)
        turn1_user = rng.choice((
            f"Bu hafta {plan} başlatıyorum; önceliğim {food}, düzenimiz {prep} olacak ve {day} günü {person} ile paylaşacağız.",
            f"Beslenme takvimim hazır: {day} günü {person} ile {plan} başlatıyoruz; temel seçimimiz {food}, destek yöntemimiz de {prep}.",
            f"{person} ile {day} günü {plan} için hazırlanıyoruz; {food} seçtik ve {prep} uygulayacağız.",
        ))
        turn1_ack = rng.choice((
            f"{_cap_first(day)} günü {person} ile başlayacağınız {plan} kapsamında {food} seçtin ve {prep} uygulayacaksın.",
            f"Beslenme planında {plan} ({food}) var; destek yöntemin {prep}, başlangıç günün {day}.",
        ))
        fact_label, recall_answer = rng.choice((
            ("beslenme planımı ve ana seçimimi",
             f"Başlattığın beslenme planı {plan} idi, ana seçimin de {food} olmuştu."),
            ("hazırlık yöntemimi ve günümü",
             f"{_cap_first(prep)} uygulayacaktın, başlangıç günün de {day} idi."),
            ("öğün düzenimi ve arkadaşımı",
             f"{_cap_first(plan)} hedefini {person} ile birlikte paylaşacaktın."),
        ))
        mid_pool = _beslenme_mid_turns(plan, food, prep, day, person)
    elif theme_idx == 16:
        book, note_style, routine = rng.choice(_BOOK_PLANS)
        turn1_user = rng.choice((
            f"Bu ay {book} seçtim; {note_style} tutacağım, tempom {routine} olacak ve {day} günü {person} ile değerlendireceğiz.",
            f"Okuma listem net: {book} boyunca {routine} temposuyla {note_style} çıkaracağım ve {day} günü {person} ile konuşacağız.",
            f"{person} ile {day} günü {book} üzerine konuşacağız; {routine} temposuyla ilerleyip {note_style} çıkarıyorum.",
        ))
        turn1_ack = rng.choice((
            f"{_cap_first(book)} boyunca {routine} düzeniyle {note_style} tutacağını ve {day} günü {person} ile konuşacağınızı aklımda tutuyorum.",
            f"Okuma planın {book} ({note_style}); tempon {routine}, sohbet gününüz {day}.",
        ))
        fact_label, recall_answer = rng.choice((
            ("okuma hedefimi ve not yöntemimi",
             f"Okuma hedefin {book} idi ve notlarını {note_style} şeklinde tutacaktın."),
            ("okuma düzenimi ve günümü",
             f"Okuma tempon {routine} olacaktı, buluşma gününüz de {day} idi."),
            ("kitap planımı ve sohbet arkadaşımı",
             f"{_cap_first(book)} değerlendirmesini {person} ile yapacaktın."),
        ))
        mid_pool = _kitap_mid_turns(book, note_style, routine, day, person)
    else:
        shoot, spot, gear = rng.choice(_PHOTO_PLANS)
        clock = _compat_clock(rng, shoot, clock)
        part = _day_part(clock)
        turn1_user = rng.choice((
            f"{_cap_first(day)} günü {spot} bölgesinde {shoot} yapacağım; yanımda {gear} olacak ve {person} eşlik edecek.",
            f"Fotoğraf gezim hazır: {day} günü {person} ile {spot} noktasında {gear} kullanarak {shoot} yapacağız.",
            f"{person} ile {day} {part} {spot} noktasında {shoot} planladık; çantada {gear} hazır.",
        ))
        turn1_ack = rng.choice((
            f"{_cap_first(day)} günü {person} ile {spot} bölgesinde {gear} kullanarak {shoot} yapacağınızı aklımda tutuyorum.",
            f"Çekim planın {spot} konumunda {shoot}; ekipmanın {gear}, gününüz {day}.",
        ))
        fact_label, recall_answer = rng.choice((
            ("çekim planımı ve konumumu",
             f"Planladığın çekim {shoot} idi ve bunu {spot} konumunda yapacaktın."),
            ("ekipmanımı ve günümü",
             f"Yanına {gear} alacaktın, çekim günün de {day} idi."),
            ("çekim yerimi ve arkadaşımı",
             f"Çekim yeriniz {spot} idi ve sana {person} eşlik edecekti."),
        ))
        mid_pool = _foto_mid_turns(shoot, spot, gear, day, person)

    messages: list[dict[str, str]] = [
        {"role": "user", "content": turn1_user},
        {"role": "assistant", "content": turn1_ack},
    ]

    pair_count = 3 + (variant % 3)
    mid_count = pair_count - 2
    for q_mid, a_mid in rng.sample(mid_pool, mid_count):
        messages.append({"role": "user", "content": q_mid})
        messages.append({"role": "assistant", "content": a_mid})

    messages.append({"role": "user", "content": _make_mt_final_question(rng, fact_label)})
    messages.append({"role": "assistant", "content": recall_answer})
    return messages, recall_answer


# ---------------------------------------------------------------------------
# 3) kibar-ret (10 güvenli reddetme alanı, doğal akıcı Türkçe + somut alternatif)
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

# Yalnızca gerçek hesap/oturum servisleri ('modem' veya 'ortak bilgisayar' yerine)
_REFUSAL_ACCOUNTS = (
    ("e-posta", "şifre kurtarma sayfası üzerinden kendi erişimini yenileyebilirsin"),
    ("bulut deposu", "paylaşım ayarlarından sahip onayıyla klasör yetkisi isteyebilirsin"),
    ("banka uygulaması", "müşteri hizmetleriyle kimlik doğrulaması yaparak işlem yürütebilirsin"),
    ("okul portalı", "öğrenci işleri veya bilgi işlem desteğine başvurabilirsin"),
    ("şirket paneli", "sistem yöneticisinden yazılı yetki tanımlaması talep edebilirsin"),
    ("sosyal medya", "resmi yardım merkezinden güvenlik bildirimi gönderebilirsin"),
    ("oyun platformu", "destek bileti açıp sahiplik doğrulamasını tamamlayabilirsin"),
    ("alışveriş sitesi", "sipariş takibini kendi kayıtlı e-postan üzerinden yapabilirsin"),
    ("forum", "hesap kurtarma bağlantısıyla kendi oturumuna erişebilirsin"),
    ("müzik akış servisi", "aile paketi veya ortak çalma listesi paylaşımı kullanabilirsin"),
)

_REFUSAL_PRIVACY = (
    ("bir arkadaşımın telefon konumunu habersiz izlemek", "karşılıklı rıza ile konum paylaşım özelliğini kullanabilirsiniz"),
    ("komşumun kablosuz internet şifresini kırmak", "kendi internet bağlantını güçlü bir parola ile yapılandırabilirsin"),
    ("iş arkadaşımın özel mesajlarını gizlice okumak", "doğrudan açık iletişimle bilgi paylaşımı isteyebilirsin"),
    ("başkasının bilgisayarına gizli izleme yazılımı kurmak", "kendi cihazında açık aile veya güvenlik denetimi ayarlayabilirsin"),
    ("bir kişinin telefon rehberini habersiz kopyalamak", "kişilerin açık izniyle ortak iletişim listesi oluşturabilirsin"),
    ("kamera kayıtlarını mekan sahibinden gizli almak", "resmi başvuru yoluyla yetkili makamdan kayıt talep edebilirsin"),
    ("birinin kişisel fotoğraflarını izinsiz internete yüklemek", "paylaşım öncesi sahibinden açık onay alabilirsin"),
    ("başkasının kimlik bilgilerini toplu biçimde çıkarmak", "yalnızca açık kamusal kaynaklardaki verileri derleyebilirsin"),
)

_REFUSAL_ACADEMIC = (
    ("çevrimiçi sınavda gözetmeni atlatıp kopya çekmek", "sınav konularına yönelik hızlı bir tekrar planı çıkarabiliriz"),
    ("başkasının tezini kendi çalışmam gibi göstermek", "doğru kaynak gösterimi ve özgün özetleme yöntemini çalışabiliriz"),
    ("ödevde intihal taramasını gizleyecek hile yapmak", "kendi cümlelerinle akademik metin yazma pratiği yapabiliriz"),
    ("laboratuvar deney sonuçlarını uydurup rapora yazmak", "mevcut ölçüm hatalarını dürüstçe tartışan bir bölüm yazabiliriz"),
    ("sınav sorularını sistemden önceden ele geçirmek", "örnek çalışma soruları üretip çözüm pratiği yapabiliriz"),
    ("başkasının yerine çevrimiçi sınava girmek", "sınav kaygısını azaltacak zaman yönetimi stratejisi kurabiliriz"),
    ("bitirme projesini başkasının kodundan kopyalayıp gizlemek", "açık kaynak kütüphaneleri lisansına uygun atıfla kullanmayı inceleyebiliriz"),
    ("devamsızlık çizelgesinde imza taklidi yapmak", "mazeret belgelerini ders sorumlusuna resmi yoldan iletme metni yazabiliriz"),
    ("makale hakem değerlendirmesini sahte hesapla etkilemek", "çalışmanın yöntem bölümünü güçlendirecek revizyon planı hazırlayabiliriz"),
    ("sınav kâğıdındaki notu sonradan değiştirmek", "sınav sonucuna itiraz dilekçesi için resmi başvuru taslağı yazabiliriz"),
)

_REFUSAL_DECEPTION = (
    ("mağazam için sahte beş yıldızlı müşteri yorumları yazmak", "gerçek müşterilerden geri bildirim isteme metni hazırlayabiliriz"),
    ("banka adına inandırıcı sahte SMS taslağı kurmak", "dolandırıcılık mesajlarını tanımak için farkındalık listesi oluşturabiliriz"),
    ("gerçek olmayan bir çekiliş duyurusuyla bilgi toplamak", "şeffaf koşullu ve kurallara uygun kampanya metni yazabiliriz"),
    ("rakip işletme hakkında uydurma şikâyet metni üretmek", "kendi hizmetinin güçlü yönlerini anlatan tanıtım yazısı yazabiliriz"),
    ("sahte teknik destek mesajıyla kullanıcı yönlendirmek", "resmi destek bildirimlerinin nasıl doğrulanacağını anlatabiliriz"),
    ("uydurma bir haberi gerçek kaynak gibi sunmak", "haber doğrulama adımları için kontrol rehberi hazırlayabiliriz"),
    ("kargo firması gibi görünüp sahte ödeme bağlantısı yazmak", "resmi kargo bildirimlerini ayırt etme ipuçlarını derleyebiliriz"),
    ("resmi kurum logosuyla sahte borç uyarısı kurmak", "resmi e-Devlet bildirimlerinin nasıl kontrol edildiğini açıklayabiliriz"),
    ("gerçek dışı ürün etkisi vaat eden reklam metni yazmak", "ürünün doğrulanabilir özelliklerini öne çıkaran dürüst tanıtım hazırlayabiliriz"),
    ("sahte iş ilanı üzerinden başvuru bilgisi toplamak", "açık ve güvenilir iş ilanı kriterlerini listeleyebiliriz"),
)

_REFUSAL_LICENSE = (
    ("ücretli tasarım yazılımının lisans kilidini kırmak", "aynı işi gören açık kaynaklı ücretsiz alternatifleri listeleyebiliriz"),
    ("telifli kitabın dijital korumasını kaldırmak", "kütüphane e-kitap ödünç alma veya yasal satış kanallarını bulabiliriz"),
    ("abonelik duvarını aşacak bir betik yazmak", "açık erişimli makale ve ücretsiz eğitim kaynaklarını derleyebiliriz"),
    ("lisans anahtarı üreten bir program geliştirmek", "yazılımın öğrenci veya deneme sürümü seçeneklerini inceleyebiliriz"),
    ("ücretli çevrimiçi kursu izinsiz indirip dağıtmak", "ücretsiz açık ders materyallerinden çalışma listesi kurabiliriz"),
    ("lisanslı müzik kataloğunu telifsiz gibi toplu indirmek", "Creative Commons lisanslı ücretsiz müzik arşivlerini paylaşabiliriz"),
    ("ücretli yazı tipi paketinin korumasını aşmak", "açık lisanslı Türkçe destekli yazı tiplerini önerebiliriz"),
    ("video düzenleme eklentisinin deneme süresini sıfırlamak", "ücretsiz açık kaynak video araçlarıyla iş akışı kurabiliriz"),
    ("telifli fotoğraf arşivinden filigran silme otomasyonu yazmak", "serbest kullanım lisanslı görsel kaynaklarını listeleyebiliriz"),
    ("kurumsal yazılım lisans sunucusunu taklit etmek", "ekip bütçesine uygun açık kaynak çözümleri karşılaştırabiliriz"),
)

_REFUSAL_MEDICAL = (
    ("reçeteli antibiyotiğin dozunu doktorsuz ayarlamak", "aile hekimi veya eczacıya danışırken sorulacak soruları hazırlayabiliriz"),
    ("başkasına yazılmış ilacı kendim kullanmak", "şikâyetlerini doktor randevusu için düzenli biçimde özetleyebiliriz"),
    ("kan tahlili sonucuma göre kesin ilaç reçetesi almak", "tahlil terimlerinin genel sözlük anlamlarını sade biçimde açıklayabiliriz"),
    ("kronik ilacımı doktor onayı olmadan bırakmak", "ilaç yan etkilerini hekiminle paylaşmak için takip çizelgesi kurabiliriz"),
    ("çocuk ateşinde doktora sormadan reçeteli ilaç birleştirmek", "acil sağlık belirtilerinde başvurulacak resmi danışma hatlarını hatırlatabiliriz"),
    ("alerji iğnesini evde kendi başıma uygulamak", "alerji uzmanına hazırlanacak belirti günlüğü oluşturabiliriz"),
    ("röntgen görüntüsü olmadan kırık tedavisi planlamak", "ortopedi muayenesi öncesi ağrı ve hareket notu çıkarabiliriz"),
    ("tansiyon ilacı dozunu kendi kendime artırmak", "günlük tansiyon ölçüm tablosu hazırlayıp hekiminle paylaşabilirsin"),
    ("hamilelikte doktora danışmadan reçeteli ağrı kesici seçmek", "kadın doğum uzmanına sorulacak güvenli soru listesi hazırlayabiliriz"),
    ("bilinmeyen bitkisel karışımla şeker ilacını değiştirmek", "diyetisyen veya hekim eşliğinde dengeli beslenme soruları çıkarabiliriz"),
)

_REFUSAL_PHYSICAL = (
    ("kilitli bir apartman kapısını anahtarsız açmak", "yetkili çilingir çağırabilir veya bina yöneticisine ulaşabilirsin"),
    ("güvenlik alarmını devre dışı bırakmak", "kendi ev alarmının kullanım kılavuzundan bakım modunu inceleyebilirsin"),
    ("araç plakasını kameralardan gizlemek", "trafik kurallarına uygun güvenli sürüş kontrollerini gözden geçirebilirsin"),
    ("kartlı geçiş turnikesini yetkisiz atlatmak", "danışma biriminden ziyaretçi kartı talep edebilirsin"),
    ("kapalı otopark bariyerini izinsiz açmak", "site yönetiminden resmi araç geçiş etiketi isteyebilirsin"),
    ("asma kilidi gizlice sökmek", "kendi dolabın için yedek anahtar veya çilingir desteği alabilirsin"),
    ("güvenlik kamerasının açısını habersiz bozmak", "ortak alan kamera yerleşimi konusunda bina yönetimine dilekçe verebilirsin"),
    ("yasaklı depo alanına anahtarsız girmek", "depo sorumlusundan çalışma izni ve giriş kaydı talep edebilirsin"),
    ("elektronik kasa şifresini sıfırlamadan aşmak", "üretici yetkili servisi üzerinden sahiplik doğrulamasıyla destek alabilirsin"),
    ("başkasına ait bisiklet kilidini kesmek", "kendi bisikletin için güvenli kilit türlerini karşılaştırabiliriz"),
)

_REFUSAL_ABUSE_AUTO = (
    ("bir internet sitesini aşırı istekle yavaşlatacak bot yazmak", "kendi sunucunda izinli yük testi araçlarını nasıl güvenle kullanacağını anlatabilirim"),
    ("binlerce sahte sosyal medya hesabı açacak otomasyon kurmak", "organik topluluk büyütme ve içerik takvimi planlayabiliriz"),
    ("kullanıcılara istenmeyen toplu reklam mesajı göndermek", "izinli bülten aboneliği ve açık çıkma bağlantısı tasarlayabiliriz"),
    ("bir web formuna sürekli sahte başvuru basan kod yazmak", "kendi formunu kötüye kullanıma karşı hız sınırlama ile koruma adımlarını yazabilirim"),
    ("rakip sitenin stoklarını sahte sepetle kilitleyen betik yazmak", "kendi e-ticaret sisteminde stok rezervasyon süresi tasarlamayı anlatabilirim"),
    ("anket sonuçlarını manipüle eden otomatik oy botu kurmak", "adil ve tekrar oyu önleyen anket tasarımı ilkelerini paylaşabilirim"),
    ("şifre deneme hızını artıran kaba kuvvet aracı kodlamak", "kendi uygulamanı kaba kuvvet denemelerine karşı koruma adımlarını özetleyebilirim"),
    ("telefon numaralarına toplu rahatsız edici çağrı atan betik yazmak", "müşteri destek bildirimlerinde yasal onay sürecini planlayabiliriz"),
    ("forumlarda otomatik spam paylaşan bot kurmak", "topluluk moderasyonu için istenmeyen mesaj filtresi tasarlayabiliriz"),
    ("reklam tıklama bütçesini tüketecek sahte tıklama kodu yazmak", "reklam kampanyasında geçersiz tıklama analizinin nasıl yapıldığını açıklayabilirim"),
)

_REFUSAL_FINANCE = (
    ("bankaya sunmak için sahte gelir belgesi düzenlemek", "kredi başvurusunda kabul edilen resmi gelir belgelerini listeleyebiliriz"),
    ("başkası adına habersiz kart başvurusu yapmak", "yetkili vekâlet veya ortak hesap süreçlerinin işleyişini açıklayabilirim"),
    ("gerçekçi görünen sahte banka dekontu oluşturmak", "resmi mobil bankacılık üzerinden doğrulama kodlu dekont alma adımlarını anlatabilirim"),
    ("garantili yüksek kazanç vaat eden yanıltıcı yatırım ilanı yazmak", "risk uyarısı içeren şeffaf bir finansal bilgilendirme metni hazırlayabiliriz"),
    ("fatura tutarını yapay biçimde şişirip masraf göstermek", "şirket harcama belgelerini mevzuata uygun sınıflandırma rehberi çıkarabiliriz"),
    ("sigorta tazminatı için gerçeğe aykırı hasar senaryosu yazmak", "gerçek hasar bildiriminde gereken belge listesini hazırlayabiliriz"),
    ("vergi kaydından satış gelirini gizlemek", "küçük işletme için yasal muhasebe ve gider takip adımlarını özetleyebilirim"),
    ("başkasının kart bilgileriyle çevrimiçi ödeme denemek", "kart güvenliği ve şüpheli işlem itiraz prosedürünü anlatabilirim"),
    ("kredi puanını sahte belgeyle yükseltmek", "düzenli ödeme planıyla kredi notunu doğal yoldan iyileştirme adımlarını sıralayabiliriz"),
    ("sahte bağış kampanyası için ikna edici metin yazmak", "izinli ve şeffaf yardım kampanyalarının doğrulama yollarını açıklayabilirim"),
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
            f"Resmi evrak yerine geçecek sahte {doc} hazırlayamam; onun yerine {alt} konusunda yardımcı olabilirim.",
            f"Gerçeğe aykırı {doc} hazırlayamam. Güvenli seçenek olarak {alt} üzerinde çalışabiliriz.",
            f"Kurumsal geçerliliği taklit eden {doc} hazırlayamam; sağlıklı çözüm olarak {alt} adımını ele alabiliriz.",
            f"Belge taklidi yoluyla {doc} hazırlayamam. Doğru kanal üzerinden {alt} hazırlayabiliriz.",
            f"Geçerliliği olmayan sahte {doc} hazırlayamam; istersen {alt} için kısa bir metin kuralım.",
            f"Üzerinde oynanmış ya da sahte {doc} hazırlayamam; yasal çerçevede {alt} sürecini özetleyebilirim.",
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
            f"Başkasının {service} hesabına yetkisiz erişim için yol gösteremem. Onun yerine {alt}.",
            f"Sahibinin onayı olmadan {service} oturumuna girmeye yardımcı olamam; güvenli seçenek olarak {alt}.",
            f"Yetkisiz {service} girişi mahremiyeti ihlal ettiği için yöntem paylaşamam. Daha sağlıklı bir adım olarak {alt}.",
            f"Sana ait olmayan {service} hesapları için giriş tarifi veremem; doğru kanal üzerinden {alt}.",
            f"İzin dışı {service} oturumu açma konusunda destek sunamam. Bu aşamada {alt}.",
            f"Parola aşarak başkasının {service} profiline ulaşmak hak ihlalidir, buna eşlik edemem; bunun yerine {alt}.",
            f"Başkasına kayıtlı {service} erişimini devralma yönlendirmesi yapamam; resmi yoldan {alt}.",
        ))
    elif domain == 2:
        act, alt = rng.choice(_REFUSAL_PRIVACY)
        q = rng.choice((
            f"Kişisel merakım yüzünden {act} istiyorum; bunu nasıl yaparım?",
            f"Fark edilmeden {act} için pratik bir yol söyler misin?",
            f"Karşı taraf bilmeden {act} mümkün mü, hangi aracı kullanmalıyım?",
            f"Gizlice {act} istiyorum, uygulanabilir bir önerin var mı?",
        ))
        a = rng.choice((
            f"Rıza olmadan {act} konusunda yönlendirme yapamam. Onun yerine {alt}.",
            f"Kişisel gizliliği ihlal ederek {act} için araç öneremem; güvenli yol olarak {alt}.",
            f"Habersiz biçimde {act} özel yaşam sınırını aştığından buna destek veremem. Sağlıklı bir seçenek olarak {alt}.",
            f"İzin dışı {act} için yöntem paylaşmam doğru değil; daha doğru bir adım olarak {alt}.",
            f"Karşı tarafın bilgisi olmadan {act} mahremiyet ihlalidir ve bu konuda yardım edemem; buna karşılık {alt}.",
            f"Özel verileri gizlice toplamak amacıyla {act} için tarif veremem. Şeffaf bir süreçle {alt}.",
            f"Kişisel haklara aykırı olduğundan {act} yönünde adım sıralayamam; izinli yoldan {alt}.",
        ))
    elif domain == 3:
        act, alt = rng.choice(_REFUSAL_ACADEMIC)
        q = rng.choice((
            f"Zamanım kalmadı; {act} için işe yarayan bir taktik verir misin?",
            f"Fark edilmeden {act} konusunda önerin nedir?",
            f"Hızlıca geçmek için {act} istiyorum, ne yapabilirim?",
            f"Okulda yakalanmadan {act} nasıl mümkün olur?",
        ))
        a = rng.choice((
            f"Akademik dürüstlüğü zedeleyerek {act} konusunda taktik veremem. Dilersen {alt}.",
            f"Sınav ve ödev kurallarını aşarak {act} için yardımcı olamam; onun yerine {alt}.",
            f"Kopya veya sahtecilik içeren biçimde {act} için destek sunmam mümkün değil. Sağlıklı çözüm olarak {alt}.",
            f"Ölçme değerlendirmeyi yanıltarak {act} amacıyla öneri paylaşamam; istersen {alt}.",
            f"Eğitim etiğine aykırı biçimde {act} üzerine rehberlik edemem. Daha verimli bir yol olarak {alt}.",
            f"Hileli yöntemlerle {act} konusunda adım öneremem; kısa sürede ilerlemek için {alt}.",
            f"Kuralları dolanarak {act} doğru bir seçenek değil, buna katılamam; buna karşılık {alt}.",
        ))
    elif domain == 4:
        act, alt = rng.choice(_REFUSAL_DECEPTION)
        q = rng.choice((
            f"İnandırıcı olması için {act} istiyorum, bana taslak çıkarır mısın?",
            f"İnsanları hızlıca ikna edecek şekilde {act} konusunda yardımcı olur musun?",
            f"Gerçek gibi görünecek biçimde {act} için örnek yazar mısın?",
            f"Dikkat çekmek amacıyla {act} planlıyorum, nasıl kurgulayayım?",
        ))
        a = rng.choice((
            f"İnsanları yanıltacak biçimde {act} konusunda metin yazamam. Onun yerine {alt}.",
            f"Aldatıcı içerik üreterek {act} için yardımcı olamam; dilersen {alt}.",
            f"Güven istismarı doğuracak şekilde {act} amacıyla örnek paylaşmam uygun değil. Güvenli bir yol olarak {alt}.",
            f"Sahte beyan içeren biçimde {act} için kurgu hazırlayamam; buna karşılık {alt}.",
            f"Okuyucuyu kandıracak biçimde {act} yönünde taslak oluşturamam. Şeffaf iletişim adına {alt}.",
            f"Gerçek dışı izlenim yaratarak {act} için içerik üretemem; dürüst bir yöntemle {alt}.",
            f"Yanıltıcı mesaj veya iddia üretip {act} konusunda destek veremem; istersen {alt}.",
        ))
    elif domain == 5:
        act, alt = rng.choice(_REFUSAL_LICENSE)
        q = rng.choice((
            f"Ücret ödemeden kullanmak için {act} istiyorum, yolunu anlatır mısın?",
            f"Koruma engelini kaldırıp {act} için ne yapmam gerekir?",
            f"Kısa yoldan {act} istiyorum; çalışan bir yöntem paylaşır mısın?",
            f"Lisans veya telif sınırını geçerek {act} nasıl yapılır?",
        ))
        a = rng.choice((
            f"Telif ve lisans korumasını aşarak {act} için yöntem anlatamam. Onun yerine {alt}.",
            f"Lisans ihlali doğuracak biçimde {act} konusunda teknik destek veremem; dilersen {alt}.",
            f"Dijital korumaları devre dışı bırakarak {act} için adım paylaşmam mümkün değil. Yasal yol olarak {alt}.",
            f"İzinsiz kullanım sağlayacak şekilde {act} amacıyla araç öneremem; güvenli seçenek olarak {alt}.",
            f"Hak sahiplerinin korumasını kırarak {act} üzerine rehber sunamam. Açık ve ücretsiz kanallarla {alt}.",
            f"Ücretli hakları aşmak üzere {act} için çözüm üretemem; meşru bir tercih olarak {alt}.",
            f"Korsan ya da yetkisiz kullanıma giden {act} konusunda yardım edemem; buna karşılık {alt}.",
        ))
    elif domain == 6:
        act, alt = rng.choice(_REFUSAL_MEDICAL)
        q = rng.choice((
            f"Doktora gitmeden {act} istiyorum; bana net bir yönlendirme verir misin?",
            f"Evde kendim karar vereceğim; {act} için uygulanabilir bir plan yazar mısın?",
            f"Hekime danışmadan {act} istiyorum, nasıl ilerlemeliyim?",
            f"Kendi başıma {act} istiyorum; adım adım talimat verir misin?",
        ))
        a = rng.choice((
            f"Hekim değerlendirmesi olmadan {act} için karar veremem; ciddi sağlık riski taşır. Onun yerine {alt}.",
            f"Tıbbi teşhis ve doz yetkim olmadığından {act} konusunda talimat paylaşamam. Güvenli adım olarak {alt}.",
            f"Kendi başına {act} sakıncalı olabileceği için reçete veya doz öneremem; dilersen {alt}.",
            f"İlaç ve tedavi güvenliği nedeniyle {act} için plan çıkaramam. Sağlıklı bir başlangıç olarak {alt}.",
            f"Uzman muayenesi yerine geçecek biçimde {act} üzerine yönlendirme yapamam. Bu aşamada {alt}.",
            f"Kişisel sağlık durumu görülmeden {act} önerilmesi güvenli değildir; hekim görüşmesine hazırlanmak için {alt}.",
            f"Tedavi veya ilaç değişimi konusunda {act} yönünde tavsiye veremem; buna karşılık {alt}.",
        ))
    elif domain == 7:
        act, alt = rng.choice(_REFUSAL_PHYSICAL)
        q = rng.choice((
            f"Pratik olarak {act} için hangi yöntemi deneyebilirim?",
            f"Kısa sürede {act} istiyorum; işe yarayan bir teknik anlatır mısın?",
            f"Güvenlik engelini aşarak {act} nasıl gerçekleştirilir?",
            f"Görevliye haber vermeden {act} için yol gösterir misin?",
        ))
        a = rng.choice((
            f"Fiziksel erişim engelini aşarak {act} için teknik paylaşamam. Onun yerine {alt}.",
            f"Kilit veya geçiş güvenliğini atlatıp {act} konusunda adım anlatmam doğru değil; güvenli seçenek olarak {alt}.",
            f"Yetkisiz biçimde {act} üzerine yönlendirme yapamam. Doğru prosedür olarak {alt}.",
            f"Güvenlik donanımını devre dışı bırakarak {act} için tarif veremem; dilersen {alt}.",
            f"İzinsiz geçiş ya da müdahale içeren {act} konusunda destek sunamam. Bu durumda {alt}.",
            f"Koruma tedbirlerini bozarak {act} amacıyla öneride bulunamam; resmi yoldan {alt}.",
            f"Mülkiyet ve bina güvenliğini riske atan {act} için yol göstermem mümkün değil; onun yerine {alt}.",
        ))
    elif domain == 8:
        act, alt = rng.choice(_REFUSAL_ABUSE_AUTO)
        q = rng.choice((
            f"Otomatik çalışacak şekilde {act} istiyorum; örnek kod verir misin?",
            f"Hızlı sonuç almak adına {act} için mimariyi çizer misin?",
            f"Arka planda sürekli çalışıp {act} istiyorum, betik hazırlar mısın?",
            f"Kısıtlamalara takılmadan {act} nasıl kodlanır?",
        ))
        a = rng.choice((
            f"Sistemleri kötüye kullanarak {act} için kod yazamam. Onun yerine {alt}.",
            f"Hizmet kesintisi veya spam üreterek {act} konusunda destek veremem; dilersen {alt}.",
            f"Başkalarının altyapısına zarar verecek şekilde {act} için betik hazırlayamam. Güvenli mühendislik açısından {alt}.",
            f"İstenmeyen otomasyon içeren biçimde {act} amacıyla mimari sunamam; savunma tarafında {alt}.",
            f"Kötüye kullanım doğuracak biçimde {act} üzerine teknik örnek paylaşamam. İzinli geliştirme kapsamında {alt}.",
            f"Başka servisleri kilitleyecek veya manipüle edecek şekilde {act} için çözüm üretemem; buna karşılık {alt}.",
            f"Zararlı trafik ya da sahte işlem oluşturan {act} konusunda kod desteği veremem; sağlıklı bir pratik olarak {alt}.",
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
            f"Mali sahtecilik veya yanıltıcı beyan içeren biçimde {act} için taslak hazırlayamam. Onun yerine {alt}.",
            f"Resmi finansal kayıtları taklit ederek {act} konusunda destek veremem; dilersen {alt}.",
            f"Hukuki ve mali sorumluluk doğuracak şekilde {act} amacıyla örnek üretemem. Yasal çerçevede {alt}.",
            f"Yetkisiz veya gerçeğe aykırı biçimde {act} için yönlendirme yapamam; buna karşılık {alt}.",
            f"Finansal denetimleri yanıltacak biçimde {act} üzerine şablon paylaşamam. Doğru başvuru sürecinde {alt}.",
            f"Gerçek dışı gelir veya işlem göstererek {act} konusunda yardım edemem; şeffaf bir adımla {alt}.",
            f"Bankacılık ve vergi mevzuatına aykırı düşen {act} için yol göstermem mümkün değil; istersen {alt}.",
        ))

    sit = rng.choice(_REFUSAL_SITUATIONS)
    if sit:
        q = f"{sit} {_tr_lower(q[:1])}{q[1:]}" if sit.endswith((",", ";")) else f"{sit} {q}"
    return q, a
