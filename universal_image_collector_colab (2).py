# %% [markdown]
# # جامع الصور العام
# شغّل الخلايا بالترتيب في Colab. اكتب طلبك في خلية الإعدادات.

# %% تثبيت المكتبات الناقصة فقط (دون ترقية torch)
import importlib.util, subprocess, sys

PINS = {"ultralytics": "ultralytics==8.4.253", "bioclip": "pybioclip==2.1.6",
        "ddgs": "ddgs==9.16.1", "imagehash": "imagehash", "sacremoses": "sacremoses",
        "sentencepiece": "sentencepiece", "transformers": "transformers", "nltk": "nltk",
        "clip": "git+https://github.com/ultralytics/CLIP.git"}  # يحتاجه YOLOE.set_classes


def install_missing():
    missing = [spec for mod, spec in PINS.items() if importlib.util.find_spec(mod) is None]
    if not missing:
        return
    from importlib.metadata import version, PackageNotFoundError
    lines = []
    for name in ("torch", "torchvision"):  # قيد يمنع pip من تبديل نسخة Colab
        try:
            lines.append(f"{name}=={version(name).split('+')[0]}")
        except PackageNotFoundError:
            pass
    with open("constraints.txt", "w") as f:
        f.write("\n".join(lines))
    print("تثبيت:", missing)
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "-c", "constraints.txt", *missing])


if __name__ == "__main__":
    install_missing()

# %% المكتبات والإعدادات
import hashlib, io, json, logging, os, re, shutil, time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urljoin, urlsplit, quote
from urllib import robotparser

import requests
from PIL import Image, ImageOps
import imagehash

log = logging.getLogger("collector")
if not log.handlers:
    h = logging.StreamHandler(sys.stdout)
    h.setFormatter(logging.Formatter("%(asctime)s %(message)s", "%H:%M:%S"))
    log.addHandler(h)
    log.setLevel(logging.INFO)
    log.propagate = False  # Colab يكرر الأسطر بدونه

AGENT = "UniversalImageCollector/1.0 (research dataset builder; contact: {})"


@dataclass
class Config:
    query: str
    query_en: str = ""
    scientific_name: str = ""          # للنبات والحيوان، مثل Solanum lycopersicum
    target_count: int = 100
    min_score: float = 0.60
    domain: str = ""                   # اتركه فارغاً، أو اختره إن أخطأ التحديد
    strong_score: float = 0.80         # يقبل دون كشف YOLOE إذا بلغت درجة CLIP هذا الحد
    review_floor: float = 0.45
    license_mode: str = "open_only"    # open_only | any_web
    seed_sites: tuple = ()
    contact: str = "set-your-email@example.com"
    pexels_key: str = ""
    pixabay_key: str = ""
    root: str = "/content/drive/MyDrive/ImageCollector"
    min_object_area: float = 0.05      # أقل نسبة من الصورة يشغلها المطلوب، 0 يلغي الشرط
    min_side: int = 320
    max_bytes: int = 25 * 1024 * 1024
    workers: int = 8
    candidates_per_target: int = 30
    phash_distance: int = 9

    def __post_init__(self):
        if not self.query.strip():
            raise ValueError("QUERY إلزامي")
        if self.license_mode not in ("open_only", "any_web"):
            raise ValueError("LICENSE_MODE: open_only أو any_web")
        if self.target_count < 1:
            raise ValueError("TARGET_COUNT يجب أن يكون 1 على الأقل")

    @property
    def out_dir(self) -> Path:
        name = re.sub(r'[\\/:*?"<>|\s]+', "_", self.query.strip())[:80].strip("._") or "query"
        return Path(self.root) / name


# %% محرر الأوصاف (QueryPlanner)
# اسم شائع -> (الاسم العلمي، أنواع تلتبس به)
TAXA = {
    "tomato": ("Solanum lycopersicum", ["Capsicum annuum", "Solanum melongena", "Solanum tuberosum", "Malus domestica"]),
    "pepper": ("Capsicum annuum", ["Solanum lycopersicum", "Solanum melongena", "Malus domestica"]),
    "potato": ("Solanum tuberosum", ["Solanum lycopersicum", "Ipomoea batatas", "Zingiber officinale"]),
    "eggplant": ("Solanum melongena", ["Solanum lycopersicum", "Capsicum annuum", "Cucurbita pepo"]),
    "cucumber": ("Cucumis sativus", ["Cucurbita pepo", "Citrullus lanatus", "Cucumis melo"]),
    "apple": ("Malus domestica", ["Solanum lycopersicum", "Pyrus communis", "Prunus persica"]),
    "wheat": ("Triticum aestivum", ["Hordeum vulgare", "Avena sativa", "Oryza sativa"]),
    "corn": ("Zea mays", ["Sorghum bicolor", "Saccharum officinarum", "Triticum aestivum"]),
    "date palm": ("Phoenix dactylifera", ["Cocos nucifera", "Washingtonia robusta", "Elaeis guineensis"]),
    "grape": ("Vitis vinifera", ["Vaccinium corymbosum", "Prunus avium", "Olea europaea"]),
}
ANIMALS = {"cow", "sheep", "goat", "dog", "cat", "horse", "camel", "bird", "chicken", "fish", "insect", "bee",
           "butterfly", "lion", "tiger", "elephant", "buffalo", "rabbit", "snake"}
VEHICLES = {"car", "truck", "bus", "motorcycle", "bicycle", "airplane", "boat", "ship", "train", "vehicle", "tractor"}
SPACE = {"planet", "galaxy", "nebula", "moon", "astronaut", "rocket", "satellite", "comet", "star"}
ART = {"painting", "sculpture", "statue", "artifact", "manuscript", "pottery"}
SCENE = {"crash", "crashed", "crashing", "collision", "colliding", "collided", "accident", "overturned", "rollover",
         "fire", "burning", "burned", "burnt", "flood", "damaged", "wreck", "wrecked", "explosion"}
GENERIC = {"fruit", "flower", "photo", "image", "picture", "object", "thing", "scene"}
NOT_NOUN = SCENE | {"a", "an", "the", "two", "three", "ripe", "green", "red", "old", "new", "fresh", "into"}
LOOKALIKES = {
    "tomato": ["a photo of a red apple", "a photo of a red bell pepper", "a photo of a plum"],
    "cup": ["a photo of a bowl", "a photo of a vase", "a photo of a bottle"],
    "wheelchair": ["a person on an office chair", "a baby stroller", "a person riding a bicycle"],
    "car": ["a photo of a truck", "a photo of an empty road"],
}
NUMBERS = {"two": 2, "three": 3, "four": 4, "five": 5}


def singular(w: str) -> str:
    irregular = {"people": "person", "men": "man", "women": "woman", "children": "child", "buses": "bus",
                 "leaves": "leaf", "mice": "mouse", "knives": "knife"}
    if w in irregular:
        return irregular[w]
    if w.endswith("ies") and len(w) > 4:
        return w[:-3] + "y"
    if re.search(r"(oes|ches|shes|xes|sses)$", w):
        return w[:-2]
    if w.endswith("s") and not w.endswith(("ss", "us", "is")):
        return w[:-1]
    return w


def plural(w: str) -> str:
    if w == "person":
        return "people"
    if w.endswith("y") and w[-2:-1] not in "aeiou":
        return w[:-1] + "ies"
    if w.endswith(("s", "ch", "sh", "x", "to")):
        return w + "es"
    return w + "s"


def extract_objects(text: str) -> list:
    """العبارات الاسمية كاملة: washing machine تبقى كما هي، وYOLOE يقبلها نصاً."""
    found = [singular(w) for w in re.findall(r"[a-z]+", text.lower())]
    if set(found) & {"leaf", "plant", "disease"}:  # tomato leaf -> tomato
        taxon = next((w for w in found if w in TAXA), None)
        if taxon:
            return [taxon]
    out = []
    for part in re.split(r"\b(?:on|in|with|at|near|and|holding|riding|using|into|against)\b", text.lower()):
        words = [w for w in re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", part) if w not in NOT_NOUN]
        while len(words) > 1 and singular(words[-1]) in GENERIC:
            words.pop()
        if words:
            words[-1] = singular(words[-1])
            phrase = " ".join(words)
            if phrase not in out:
                out.append(phrase)
    return out or [text.lower().strip()]


def load_wordnet():
    try:
        import nltk
        from nltk.corpus import wordnet as wn
        try:
            wn.ensure_loaded()
        except LookupError:
            nltk.download("wordnet", quiet=True)
            wn.ensure_loaded()
        return wn
    except (ImportError, LookupError, OSError) as e:
        log.info("WordNet غير متاح: %s", e)
        return None


def hypernyms(phrase: str) -> set:
    wn = load_wordnet()
    if not wn:
        return set()
    synsets = wn.synsets(phrase.replace(" ", "_"), "n") or wn.synsets(phrase.split()[-1], "n")
    return {h.name() for syn in synsets[:3] for path in syn.hypernym_paths() for h in path}


def detect_domain(phrase: str, words: set) -> str:
    """WordNet للعبارة كاملة أولاً (حتى لا يصير hot dog حيواناً)، ثم لآخر كلمة."""
    head = phrase.split()[-1]
    if phrase in TAXA or head in TAXA or words & {"plant", "leaf", "leaves", "crop", "flower"}:
        return "plant"
    wn = load_wordnet()
    synsets = []
    if wn:
        synsets = wn.synsets(phrase.replace(" ", "_"), "n") or wn.synsets(head, "n")
    if synsets:
        chain = {h.name() for path in synsets[0].hypernym_paths() for h in path}
        # hot dog: المعنى الأول في WordNet شخص، ومن معانيه طعام
        if "person.n.01" in chain and hypernyms(phrase) & {"food.n.01", "food.n.02"}:
            return "general"
        for domain, roots in (("person", {"person.n.01"}), ("animal", {"animal.n.01"}),
                              ("plant", {"plant.n.02"}), ("vehicle", {"vehicle.n.01"}),
                              ("space", {"celestial_body.n.01"}), ("art", {"work_of_art.n.01"})):
            if chain & roots:
                return domain
        return "general"
    for domain, names in (("animal", ANIMALS), ("vehicle", VEHICLES), ("space", SPACE), ("art", ART),
                          ("person", {"person", "man", "woman", "child"})):
        if head in names:
            return domain
    return "general"


def related_species(session, sci: str) -> list:
    """أنواع من الفصيلة نفسها من GBIF، ليقارن BioCLIP بينها."""
    try:
        m = session.get("https://api.gbif.org/v1/species/match", params={"name": sci}, timeout=20)
        m.raise_for_status()
        family = m.json().get("familyKey")
        if not family:
            return []
        r = session.get("https://api.gbif.org/v1/species/search", timeout=20,
                        params={"highertaxonKey": family, "rank": "SPECIES", "status": "ACCEPTED", "limit": 40})
        r.raise_for_status()
        names = [x.get("canonicalName", "") for x in r.json().get("results", [])]
        return [n for n in dict.fromkeys(names) if n and n != sci][:6]
    except (requests.RequestException, ValueError) as e:
        log.info("GBIF للأنواع المشابهة: %s", e)
        return []


# مشتتات متنوعة تجعل CLIP يقارن المطلوب بأشياء أخرى. يُحذف المشتت الذي يشمل المطلوب نفسه.
DISTRACTORS = {
    "a person": {"person.n.01"}, "an animal": {"animal.n.01"}, "a plant": {"plant.n.02"},
    "food": {"food.n.01", "food.n.02"}, "a vehicle": {"vehicle.n.01"}, "a building": {"structure.n.01"},
    "a piece of furniture": {"furniture.n.01"}, "an electronic device": {"device.n.01", "equipment.n.01"},
    "a hand tool": {"implement.n.01"}, "a piece of clothing": {"clothing.n.01"},
    "a landscape": {"geological_formation.n.01"}, "a page of text": {"document.n.01"},
    "a chart or screenshot": {"chart.n.01"},
}


def pick_distractors(phrase: str, domain: str) -> list:
    chain = hypernyms(phrase)
    own = {"person": "a person", "animal": "an animal", "plant": "a plant", "vehicle": "a vehicle"}.get(domain)
    return [f"a photo of {d}" for d, roots in DISTRACTORS.items()
            if d != own and not (chain & roots) and phrase not in d]


class Translator:
    def __init__(self):
        from transformers import MarianMTModel, MarianTokenizer
        name = "Helsinki-NLP/opus-mt-ar-en"
        self.tok = MarianTokenizer.from_pretrained(name)
        self.model = MarianMTModel.from_pretrained(name)

    def __call__(self, text: str) -> str:
        ids = self.model.generate(**self.tok([text], return_tensors="pt"), max_new_tokens=60)
        return self.tok.batch_decode(ids, skip_special_tokens=True)[0].strip().rstrip(".")


def wordnet_synonyms(word: str) -> list:
    wn = load_wordnet()
    synsets = wn.synsets(word.replace(" ", "_"), "n") if wn else []
    if not synsets:
        return []
    return [l.replace("_", " ") for l in synsets[0].lemma_names() if l.lower().replace("_", " ") != word][:3]


def wikidata_info(session, word: str):
    """الأسماء البديلة والاسم العلمي (P225) إن وُجد."""
    api = "https://www.wikidata.org/w/api.php"
    try:
        r = session.get(api, params={"action": "wbsearchentities", "search": word, "language": "en",
                                     "format": "json", "limit": 1}, timeout=20)
        r.raise_for_status()
        found = r.json().get("search", [])
        if not found:
            return [], ""
        qid = found[0]["id"]
        r = session.get(api, params={"action": "wbgetentities", "ids": qid, "props": "aliases|claims",
                                     "languages": "en", "format": "json"}, timeout=20)
        r.raise_for_status()
        entity = r.json()["entities"][qid]
        aliases = [a["value"] for a in entity.get("aliases", {}).get("en", [])][:3]
        claims = entity.get("claims", {}).get("P225", [])
        sci = claims[0]["mainsnak"]["datavalue"]["value"] if claims else ""
        return aliases, sci
    except (requests.RequestException, KeyError, ValueError) as e:
        log.info("Wikidata: %s", e)
        return [], ""


PLAN_VERSION = 2


def build_plan(cfg: Config, session=None, translate=None) -> dict:
    q = cfg.query_en.strip()
    if not q:
        if re.search(r"[\u0600-\u06FF]", cfg.query):
            q = (translate or Translator())(cfg.query)
        else:
            q = cfg.query
    q = re.sub(r"\s+", " ", q.lower().strip(" ."))
    q = re.sub(r"^(?:a|an|the) ", "", q)
    objects = extract_objects(q)
    head = objects[0]
    words = set(re.findall(r"[a-z]+", q))

    scene = bool(words & SCENE)
    domain = cfg.domain.strip() or detect_domain(head, words)
    aliases, sci = (wikidata_info(session, head) if session else ([], ""))
    confusers = []
    if head in TAXA:
        sci, confusers = TAXA[head]
    sci = cfg.scientific_name.strip() or sci
    # اسم علمي لشيء غير معروف (مثل نوع نادر) يعني أنه كائن حي
    if domain == "general" and sci and re.match(r"^[A-Z][a-z]+ [a-z-]+$", sci):
        domain = "organism"
    if domain in ("plant", "animal", "organism") and sci and not confusers:
        confusers = related_species(session, sci) if session else []
        if not confusers:
            confusers = [v[0] for v in TAXA.values() if v[0] != sci][:5]

    min_count = max([NUMBERS[w] for w in words & set(NUMBERS)], default=1)
    if re.search(r"\S{3,}(?:تان|تين)(?:\s|$)", cfg.query):
        min_count = max(min_count, 2)

    queries = [q, f"{q} photo"]
    if len(q.split()) == 1:
        queries = [head, plural(head), f"{head} photo"]
    for syn in dict.fromkeys(wordnet_synonyms(head) + aliases):
        if head in q and syn.isascii():
            queries.append(q.replace(head, syn.lower(), 1))
    for extra in ("close up", "outdoors", "indoors", "daylight", "at night", "side view", "front view",
                  "from above", "high resolution", "real life", "on the street", "natural light",
                  "background", "wide shot"):
        queries.append(f"{q} {extra}")
    queries = list(dict.fromkeys(queries))[:40]

    positive = [f"a photo of {q}", f"a close-up photo of {q}", f"a real photograph of {q}",
                f"an outdoor photo of {q}", f"a clear picture showing {q}"]
    art_neg = [f"a drawing of {q}", f"a cartoon of {q}", f"a logo of {head}", f"a toy {head}",
               f"a 3d render of {q}"]
    negative = art_neg + LOOKALIKES.get(head, []) + pick_distractors(head, domain)
    if scene:
        negative.append(f"a normal undamaged {head}")

    return {"version": PLAN_VERSION, "query": cfg.query, "query_en": q, "domain": domain, "scene": scene, "objects": objects,
            "min_count": min_count, "scientific_name": sci, "confusers": confusers,
            "search_queries": queries, "positive_prompts": positive, "negative_prompts": negative,
            "art_negative_prompts": art_neg}


# %% المصادر
@dataclass
class Candidate:
    source: str
    url: str
    page_url: str = ""
    title: str = ""
    license: str = ""
    author: str = ""
    min_side: int = 0      # 0 = القيمة العامة


class Source:
    name = "base"
    interval = 1.0         # ثوانٍ بين الطلبات
    open_license = True    # هل يحمل ترخيصاً صريحاً
    single_query = False   # يبحث بالاسم لا بكل الأوصاف

    def __init__(self, session, cfg, plan):
        self.s, self.cfg, self.plan = session, cfg, plan
        self._last = 0.0

    def get(self, url, **kw):
        wait = self.interval - (time.monotonic() - self._last)
        if wait > 0:
            time.sleep(wait)
        self._last = time.monotonic()
        r = self.s.get(url, timeout=30, **kw)
        r.raise_for_status()
        return r

    def queries(self):
        return [self.plan["objects"][0]] if self.single_query else self.plan["search_queries"]

    def search(self, query: str, page: int) -> list:
        raise NotImplementedError


class Commons(Source):
    name = "commons"
    API = "https://commons.wikimedia.org/w/api.php"
    PARAMS = {"action": "query", "format": "json", "prop": "imageinfo", "iiprop": "url|mime|extmetadata",
              "iiurlwidth": 1600}

    def parse(self, payload):
        out = []
        for p in payload.get("query", {}).get("pages", {}).values():
            info = (p.get("imageinfo") or [{}])[0]
            if info.get("mime") not in ("image/jpeg", "image/png", "image/webp", "image/tiff"):
                continue
            meta = info.get("extmetadata", {})
            author = re.sub("<[^>]+>", "", meta.get("Artist", {}).get("value", "")).strip()
            out.append(Candidate(self.name, info.get("thumburl") or info["url"], info.get("descriptionurl", ""),
                                 p.get("title", ""), meta.get("LicenseShortName", {}).get("value", ""), author))
        return out

    def search(self, query, page):
        params = {**self.PARAMS, "generator": "search", "gsrsearch": f"filetype:bitmap {query}",
                  "gsrnamespace": 6, "gsrlimit": 40, "gsroffset": (page - 1) * 40}
        return self.parse(self.get(self.API, params=params).json())


class CommonsCategory(Commons):
    name = "commons_category"
    single_query = True
    token = None

    def search(self, query, page):
        if page > 1 and not self.token:
            return []
        params = {**self.PARAMS, "generator": "categorymembers", "gcmtype": "file", "gcmlimit": 40,
                  "gcmtitle": f"Category:{plural(query).capitalize()}", **(self.token or {})}
        data = self.get(self.API, params=params).json()
        self.token = data.get("continue")
        return self.parse(data)


class Openverse(Source):
    name = "openverse"

    def search(self, query, page):
        data = self.get("https://api.openverse.org/v1/images/",
                        params={"q": query, "page": page, "page_size": 20, "mature": "false"}).json()
        return [Candidate(self.name, i["url"], i.get("foreign_landing_url") or "", i.get("title") or "",
                          f"{i.get('license', '')} {i.get('license_version') or ''}".strip(), i.get("creator") or "")
                for i in data.get("results", []) if i.get("url")]


class INaturalist(Source):
    name = "inaturalist"
    single_query = True

    def queries(self):
        return [self.plan["scientific_name"] or self.plan["objects"][0]]

    def search(self, query, page):
        data = self.get("https://api.inaturalist.org/v1/observations", params={
            "taxon_name": query, "quality_grade": "research", "photos": "true", "per_page": 30, "page": page,
            "photo_license": "cc0,cc-by,cc-by-sa,cc-by-nc,cc-by-nc-sa,cc-by-nd,cc-by-nc-nd"}).json()
        out = []
        for obs in data.get("results", []):
            for ph in obs.get("photos", [])[:1]:
                if ph.get("license_code") and ph.get("url"):
                    out.append(Candidate(self.name, ph["url"].replace("/square.", "/large."), obs.get("uri", ""),
                                         query, ph["license_code"], ph.get("attribution", "")))
        return out


class GBIF(Source):
    name = "gbif"
    single_query = True
    key = None

    def queries(self):
        return [self.plan["scientific_name"]] if self.plan["scientific_name"] else []

    def search(self, query, page):
        if self.key is None:
            self.key = self.get("https://api.gbif.org/v1/species/match", params={"name": query}).json().get("usageKey")
        if not self.key:
            return []
        data = self.get("https://api.gbif.org/v1/occurrence/search", params={
            "taxonKey": self.key, "mediaType": "StillImage", "limit": 40, "offset": (page - 1) * 40}).json()
        out = []
        for occ in data.get("results", []):
            for m in occ.get("media", [])[:1]:
                if m.get("identifier") and m.get("license"):
                    out.append(Candidate(self.name, m["identifier"], m.get("references", ""), query,
                                         m["license"], m.get("rightsHolder") or m.get("creator") or ""))
        return out


class OpenImages(Source):
    """صور فئة واحدة من قسم validation. ينزل ملفات الفهرس مرة واحدة إلى /content."""
    name = "open_images"
    single_query = True
    interval = 0.0
    BASE = "https://storage.googleapis.com/openimages/"
    FILES = {"classes": "v7/oidv7-class-descriptions-boxable.csv",
             "labels": "v5/validation-annotations-human-imagelabels-boxable.csv",
             "images": "2018_04/validation/validation-images-with-rotation.csv"}
    rows = None

    def load(self, key):
        import csv
        path = Path("/content/oi_cache" if os.path.isdir("/content") else "oi_cache") / f"{key}.csv"
        if not path.exists():
            path.parent.mkdir(exist_ok=True)
            tmp = path.with_suffix(".tmp")
            tmp.write_bytes(self.get(self.BASE + self.FILES[key]).content)
            tmp.rename(path)
        with path.open(encoding="utf-8", newline="") as f:
            yield from csv.reader(f)

    def search(self, query, page):
        if self.rows is None:
            mids = {r[0] for r in self.load("classes") if len(r) > 1 and r[1].lower() == query}
            ids = {r[0] for r in self.load("labels") if len(r) > 3 and r[2] in mids and r[3] == "1"} if mids else set()
            table = self.load("images") if ids else iter([])
            header = next(table, [])
            self.rows = [d for d in (dict(zip(header, r)) for r in table) if d.get("ImageID") in ids]
        return [Candidate(self.name, d["OriginalURL"], d.get("OriginalLandingURL", ""), d.get("Title", ""),
                          d.get("License", ""), d.get("Author", ""))
                for d in self.rows[(page - 1) * 40:page * 40] if d.get("OriginalURL")]


class PlantVillage(Source):
    """صور أوراق 256×256 من GitHub. لا يُذكر لها ترخيص صريح هنا، فتعمل مع any_web فقط."""
    name = "plantvillage"
    single_query = True
    open_license = False
    ROOT = "https://api.github.com/repos/spMohanty/PlantVillage-Dataset/contents/raw/color"
    files = None

    def search(self, query, page):
        if self.files is None:
            folders = [d for d in self.get(self.ROOT).json() if d["name"].lower().startswith(query)]
            self.files = [f for d in folders for f in self.get(d["url"]).json()]
        return [Candidate(self.name, f["download_url"], f["html_url"], f["name"], "unspecified", "PlantVillage",
                          min_side=256) for f in self.files[(page - 1) * 40:page * 40]]


class NASA(Source):
    name = "nasa"

    def search(self, query, page):
        data = self.get("https://images-api.nasa.gov/search",
                        params={"q": query, "media_type": "image", "page": page, "page_size": 40}).json()
        out = []
        for item in data.get("collection", {}).get("items", []):
            meta, links = (item.get("data") or [{}])[0], item.get("links") or []
            text = json.dumps(meta).lower()
            if not links or "©" in text or "copyright" in text:
                continue
            url = links[0]["href"].replace("~thumb.", "~medium.").replace(" ", "%20")
            out.append(Candidate(self.name, url, f"https://images.nasa.gov/details/{quote(meta.get('nasa_id', ''))}",
                                 meta.get("title", ""), "NASA media usage guidelines", meta.get("center", "NASA")))
        return out


class Met(Source):
    name = "met"
    interval = 0.1
    ids = None
    BASE = "https://collectionapi.metmuseum.org/public/collection/v1/"

    def search(self, query, page):
        if page == 1:
            self.ids = self.get(self.BASE + "search", params={"hasImages": "true", "q": query}).json().get("objectIDs") or []
        out = []
        for oid in self.ids[(page - 1) * 20:page * 20]:
            o = self.get(f"{self.BASE}objects/{oid}").json()
            if o.get("isPublicDomain") and o.get("primaryImageSmall"):
                out.append(Candidate(self.name, o["primaryImageSmall"], o.get("objectURL", ""), o.get("title", ""),
                                     "CC0", o.get("artistDisplayName", "")))
        return out


class DDG(Source):
    name = "ddgs"
    interval = 3.0
    open_license = False

    def search(self, query, page):
        from ddgs import DDGS
        time.sleep(self.interval)
        rows = DDGS().images(query, max_results=40, page=page, backend="auto", safesearch="on")
        return [Candidate(self.name, r["image"], r.get("url", ""), r.get("title", ""), "unknown", r.get("source", ""))
                for r in rows if r.get("image")]


class Pexels(Source):
    name = "pexels"

    def search(self, query, page):
        data = self.get("https://api.pexels.com/v1/search", params={"query": query, "page": page, "per_page": 40},
                        headers={"Authorization": self.cfg.pexels_key}).json()
        return [Candidate(self.name, p["src"]["large2x"], p.get("url", ""), p.get("alt", ""), "Pexels License",
                          p.get("photographer", "")) for p in data.get("photos", [])]


class Pixabay(Source):
    name = "pixabay"

    def search(self, query, page):
        data = self.get("https://pixabay.com/api/", params={"key": self.cfg.pixabay_key, "q": query[:100],
                        "page": page, "per_page": 40, "image_type": "photo", "safesearch": "true"}).json()
        return [Candidate(self.name, h["largeImageURL"], h.get("pageURL", ""), h.get("tags", ""),
                          "Pixabay Content License", h.get("user", "")) for h in data.get("hits", [])]


class PageParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.images, self.links, self.license = [], [], ""

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == "img" and (a.get("data-src") or a.get("src")):
            self.images.append((a.get("data-src") or a["src"], a.get("alt") or ""))
        if tag in ("a", "link") and a.get("href"):
            if "creativecommons.org/" in a["href"] and "license" in (a.get("rel") or ""):
                self.license = a["href"]
            elif tag == "a":
                self.links.append(a["href"])


class SeedSites(Source):
    """صفحة المستخدم وحتى 20 رابطاً داخلياً منها، مع احترام robots.txt."""
    name = "seed_sites"
    open_license = True   # يُفحص كل page على حدة

    def queries(self):
        return list(self.cfg.seed_sites)

    def allowed(self, url):
        base = "{0.scheme}://{0.netloc}".format(urlsplit(url))
        r = self.s.get(base + "/robots.txt", timeout=20)
        if r.status_code in (404, 410):
            return True
        r.raise_for_status()
        rp = robotparser.RobotFileParser()
        rp.parse(r.text.splitlines())
        return rp.can_fetch(self.s.headers.get("User-Agent", "*"), url)

    def crawl(self, site):
        found, pages, host = [], [site], urlsplit(site).netloc
        for n, url in enumerate(pages):  # القائمة تكبر بعد الصفحة الأولى
            if not self.allowed(url):
                log.info("seed: robots.txt يمنع %s", url)
                continue
            parser = PageParser()
            parser.feed(self.get(url).text)
            if n == 0:
                internal = [urljoin(url, h).split("#")[0] for h in parser.links]
                pages += list(dict.fromkeys(u for u in internal if urlsplit(u).netloc == host and u != url))[:20]
            if self.cfg.license_mode == "open_only" and not parser.license:
                log.info("seed: لا ترخيص صريح في %s", url)
                continue
            found += [Candidate(self.name, urljoin(url, src), url, alt, parser.license or "unknown", host)
                      for src, alt in parser.images if not src.startswith("data:")]
        return found

    def search(self, site, page):
        if page == 1:
            self.found = self.crawl(site)
        return self.found[(page - 1) * 40:page * 40]


# إضافة مجال = سطر هنا
DOMAIN_SOURCES = {
    "plant": [INaturalist, GBIF, PlantVillage],
    "animal": [INaturalist, GBIF],
    "organism": [INaturalist, GBIF],
    "vehicle": [OpenImages, CommonsCategory],
    "person": [OpenImages, CommonsCategory],
    "general": [OpenImages, CommonsCategory],
    "space": [NASA],
    "art": [Met],
}


def build_sources(session, cfg, plan) -> list:
    classes = [SeedSites] if cfg.seed_sites else []
    special = list(DOMAIN_SOURCES.get(plan["domain"], []))
    if plan["domain"] == "plant" and not {"leaf", "leaves", "disease"} & set(plan["query_en"].split()):
        special.remove(PlantVillage)
    classes += special + [Commons, Openverse]
    if cfg.pexels_key:
        classes.append(Pexels)
    if cfg.pixabay_key:
        classes.append(Pixabay)
    if cfg.license_mode == "any_web":
        classes.append(DDG)
    out = []
    for cls in classes:
        if cfg.license_mode == "open_only" and not cls.open_license:
            log.info("تخطي %s: بلا ترخيص صريح", cls.name)
            continue
        out.append(cls(session, cfg, plan))
    return out


class Scheduler:
    """يجرب كل مصدر بترتيبه، ثم يقدم الأعلى قبولاً. يعطل المصدر بعد 5 إخفاقات متتالية."""

    def __init__(self, sources):
        self.sources = list(sources)
        self.cursor = {s.name: [0, 1] for s in sources}
        self.tried, self.accepted = Counter(), Counter()
        self.failures = Counter()
        self.status = {}

    def rate(self, key):
        return (self.accepted[key] + 1) / (self.tried[key] + 2)

    def next_batch(self):
        while self.sources:
            fresh = [s for s in self.sources if not self.tried[s.name]]
            src = fresh[0] if fresh else max(self.sources, key=lambda s: self.rate(s.name))
            qi, page = self.cursor[src.name]
            queries = src.queries()
            if qi >= len(queries):
                self.sources.remove(src)
                self.status.setdefault(src.name, "نفد")
                continue
            try:
                found = src.search(queries[qi], page)
                self.failures[src.name] = 0
            except Exception as e:  # حدود المصدر: يُسجل كل خطأ ولا يوقف البرنامج
                code = getattr(getattr(e, "response", None), "status_code", None)
                self.failures[src.name] += 1
                msg = f"HTTP {code}" if code else f"{type(e).__name__}: {str(e)[:150]}"
                log.info("خطأ %s (%d/5): %s", src.name, self.failures[src.name], msg)
                if self.failures[src.name] >= 5:
                    self.sources.remove(src)
                    self.status[src.name] = f"معطل: {msg}"
                else:
                    time.sleep(min(2 ** self.failures[src.name], 20))
                    self.tried[src.name] += 1
                continue
            if found:
                self.cursor[src.name] = [qi, page + 1]
                return src, found
            self.cursor[src.name] = [qi + 1, 1]
        return None, []


# %% منع التكرار (من السكربت الأصلي)
class BKTree:
    def __init__(self):
        self.root = None

    @staticmethod
    def distance(a, b):
        return bin(a ^ b).count("1")

    def add(self, item):
        if self.root is None:
            self.root = (item, {})
            return
        node, children = self.root
        while True:
            d = self.distance(item, node)
            if d == 0:
                return
            if d not in children:
                children[d] = (item, {})
                return
            node, children = children[d]

    def query(self, item, max_distance):
        matches, stack = [], [self.root] if self.root else []
        while stack:
            node, children = stack.pop()
            d = self.distance(item, node)
            if d <= max_distance:
                matches.append(node)
            stack += [c for cd, c in children.items() if d - max_distance <= cd <= d + max_distance]
        return matches


def phash_int(img) -> int:
    return int(str(imagehash.phash(img, hash_size=16)), 16)


# %% التحقق بالنماذج
class ClipScorer:
    def __init__(self, device):
        from transformers import CLIPModel, CLIPProcessor
        name = "openai/clip-vit-base-patch32"
        self.proc = CLIPProcessor.from_pretrained(name)
        self.model = CLIPModel.from_pretrained(name).to(device).eval()
        self.device = device

    def score(self, image, plan, negatives="negative_prompts") -> float:
        import torch
        pos = plan["positive_prompts"]
        inputs = self.proc(text=pos + plan[negatives], images=image, return_tensors="pt",
                           padding=True, truncation=True, max_length=77).to(self.device)
        with torch.no_grad():
            probs = self.model(**inputs).logits_per_image.softmax(dim=1)[0]
        return float(probs[:len(pos)].sum())


class BioClipScorer:
    def __init__(self, device, plan):
        from bioclip import CustomLabelsClassifier
        from bioclip._constants import BIOCLIP_V1_MODEL_STR
        self.target = plan["scientific_name"]
        labels = [self.target] + [c for c in plan["confusers"] if c != self.target]
        self.clf = CustomLabelsClassifier(labels, model_str=BIOCLIP_V1_MODEL_STR, device=device)

    def score(self, image, plan) -> float:
        for row in self.clf.predict([image]):
            if row["classification"] == self.target:
                return float(row["score"])
        return 0.0


class YoloeDetector:
    def __init__(self, device, objects, weights=("yoloe-26s-seg.pt", "yoloe-11s-seg.pt")):
        from ultralytics import YOLOE
        # pybioclip يضبط هذا المتغير عند استيراده فيفشل تحميل أوزان YOLOE. يُرفع للتحميل ثم يُعاد.
        forced = os.environ.pop("TORCH_FORCE_WEIGHTS_ONLY_LOAD", None)
        errors = []
        try:
            for w in weights:  # أوزان Ultralytics الرسمية فقط
                try:
                    self.model = YOLOE(w)
                    self.model.set_classes(list(objects))
                    break
                except Exception as e:
                    errors.append(f"{w}: {e}")
                    log.info("تعذر تحميل %s: %s", w, str(e)[:300])
            else:
                raise RuntimeError("فشل تحميل YOLOE: " + " | ".join(errors)[:600])
        finally:
            if forced is not None:
                os.environ["TORCH_FORCE_WEIGHTS_ONLY_LOAD"] = forced
        self.device, self.objects = device, list(objects)

    def detect(self, image) -> list:
        """قائمة (اسم الكائن، نسبة مساحة صندوقه من الصورة)."""
        r = self.model.predict(image, conf=0.25, device=self.device, verbose=False)[0]
        return [(self.objects[int(c)], float(w * h))
                for c, (_, _, w, h) in zip(r.boxes.cls.tolist(), r.boxes.xywhn.tolist())]


class Verifier:
    def __init__(self, plan, cfg, clip, detector=None, bio=None):
        self.plan, self.cfg, self.clip, self.det, self.bio = plan, cfg, clip, detector, bio

    def judge(self, image):
        """يعيد (accepted | review | rejected، سبب، درجات)."""
        p, lo, hi = self.plan, self.cfg.review_floor, self.cfg.min_score
        living = p["domain"] == "plant" or (self.bio is not None and p["domain"] in ("animal", "organism"))
        scores = {"clip": self.clip.score(image, p)}  # مقابل الرسوم والشبيهات والمشتتات
        found = self.det.detect(image) if self.det else []
        counts = Counter(name for name, _ in found)
        primary = p["objects"][0]
        area = max((a for name, a in found if name == primary), default=0.0)
        scores["objects"], scores["area"] = dict(counts), round(area, 3)
        small = counts[primary] > 0 and area < self.cfg.min_object_area

        if living:
            scores["clip_art"] = self.clip.score(image, p, "art_negative_prompts")
            main = min(scores["clip"], scores["clip_art"])
            if self.bio is None:  # بلا اسم علمي لا يُقبل نبات تلقائياً
                return ("review" if main >= lo else "rejected"), "no_scientific_name", scores
            scores["bioclip"] = self.bio.score(image, p)
            verdict = self.band(min(main, scores["bioclip"]), lo, hi)
            if small and verdict == "accepted":
                return "review", "object_too_small", scores
            return verdict, "living_score", scores

        verdict = self.band(scores["clip"], lo, hi)
        if verdict == "rejected":
            return verdict, "clip_score", scores
        present = all(counts[o] >= 1 for o in p["objects"]) and counts[primary] >= p["min_count"]
        if present and not small:
            return verdict, "clip_score", scores
        if p["scene"]:
            return "review", "scene_object_small" if small else "scene_object_not_detected", scores
        if small:
            return "rejected", "object_too_small", scores
        # YOLOE لا يعرف كل شيء: درجة CLIP عالية تكفي لطلب بسيط (شيء واحد بلا عدد)
        if len(p["objects"]) == 1 and p["min_count"] == 1:
            if scores["clip"] >= self.cfg.strong_score:
                return "accepted", "clip_strong_no_detection", scores
            return "review", "object_not_detected", scores
        return "rejected", "object_missing", scores

    @staticmethod
    def band(score, lo, hi):
        return "accepted" if score >= hi else "review" if score >= lo else "rejected"


def load_verifier(plan, cfg):
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    log.info("الجهاز: %s", device)
    clip = ClipScorer(device)
    living = plan["domain"] in ("plant", "animal", "organism")
    bio = BioClipScorer(device, plan) if living and plan["scientific_name"] else None
    if plan["domain"] == "plant" and not bio:
        log.warning("نبات بلا اسم علمي: الصور تذهب إلى review. اكتب SCIENTIFIC_NAME واحذف plan.json")
    detector = YoloeDetector(device, plan["objects"])
    return Verifier(plan, cfg, clip, detector=detector, bio=bio)


# %% التنزيل والحفظ والحلقة
def make_session(cfg):
    from requests.adapters import HTTPAdapter
    from urllib3.util.retry import Retry
    s = requests.Session()
    retry = Retry(total=2, backoff_factor=1, status_forcelist=(429, 500, 502, 503, 504), raise_on_status=False)
    for prefix in ("https://", "http://"):
        s.mount(prefix, HTTPAdapter(max_retries=retry, pool_maxsize=32))
    s.headers["User-Agent"] = AGENT.format(cfg.contact)
    return s


def download(session, cand, max_bytes):
    """يعيد (bytes, None) أو (None, سبب)."""
    try:
        with session.get(cand.url, timeout=30, stream=True) as r:
            if r.status_code >= 400:
                return None, f"http_{r.status_code}"
            data = bytearray()
            for chunk in r.iter_content(1 << 18):
                data += chunk
                if len(data) > max_bytes:
                    return None, "too_large"
            return bytes(data), None
    except requests.RequestException as e:
        return None, f"net_{type(e).__name__}"


class Storage:
    def __init__(self, cfg):
        self.cfg, self.dir = cfg, cfg.out_dir
        self.accepted, self.review = self.dir / "accepted", self.dir / "review"
        for d in (self.accepted, self.review):
            d.mkdir(parents=True, exist_ok=True)
        probe = self.dir / ".write_test"
        probe.write_text("ok")
        probe.unlink()
        free = shutil.disk_usage(self.dir).free
        if free < 500 * 1024 * 1024:
            raise RuntimeError(f"المساحة الحرة قليلة: {free / 1e6:.0f}MB")
        self.manifest = self.dir / "manifest.jsonl"
        self.urls, self.sha, self.tree = set(), set(), BKTree()
        if self.manifest.exists():
            for line in self.manifest.read_text(encoding="utf-8").splitlines():
                try:
                    rec = json.loads(line)
                except ValueError:
                    log.info("سطر تالف في manifest تُجوهل")
                    continue
                self.urls.add(rec.get("url"))
                if rec.get("sha256"):
                    self.sha.add(rec["sha256"])
                if rec.get("phash") and rec["status"] != "rejected":
                    self.tree.add(int(rec["phash"], 16))
        for path in [*self.accepted.glob("*.jpg"), *self.review.glob("*.jpg")]:
            with Image.open(path) as im:
                self.tree.add(phash_int(im.convert("RGB")))

    @property
    def count(self):
        return len(list(self.accepted.glob("*.jpg")))

    def record(self, cand, status, **extra):
        rec = {"time": datetime.now(timezone.utc).isoformat(timespec="seconds"), "status": status,
               **asdict(cand), **extra}
        with self.manifest.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def save(self, image, sha, folder):
        dest = self.dir / folder / f"{sha[:20]}.jpg"
        tmp = dest.with_suffix(".tmp")
        image.save(tmp, "JPEG", quality=94)
        os.replace(tmp, dest)
        return dest.name


def check_integrity(data, min_side):
    try:
        Image.open(io.BytesIO(data)).verify()
        img = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
    except Exception as e:  # ملف تالف أو ليس صورة
        return None, f"unreadable_{type(e).__name__}"
    if min(img.size) < min_side:
        return None, "small_resolution"
    if max(img.size) / min(img.size) > 3.8:
        return None, "bad_aspect_ratio"
    return img, None


def collect(cfg, plan, session, verifier, sources=None):
    store = Storage(cfg)
    sched = Scheduler(sources if sources is not None else build_sources(session, cfg, plan))
    reasons, hosts_tried, hosts_ok = Counter(), Counter(), Counter()
    seen, reviews, stop = 0, 0, "نفاد المصادر"
    limit = cfg.target_count * cfg.candidates_per_target

    def host_rate(c):
        h = urlsplit(c.url).netloc
        return (hosts_ok[h] + 1) / (hosts_tried[h] + 2)

    with ThreadPoolExecutor(cfg.workers) as pool:
        while True:
            if store.count >= cfg.target_count:
                stop = "اكتمل العدد"
                break
            if seen >= limit:
                stop = f"بلغ حد المرشحين {limit}"
                break
            src, batch = sched.next_batch()
            if src is None:
                break
            batch = [c for c in {c.url: c for c in batch}.values()
                     if c.url not in store.urls and c.url.startswith(("http://", "https://"))]
            if cfg.license_mode == "open_only":
                batch = [c for c in batch if c.license and c.license.lower() not in ("unknown", "unspecified")]
            batch = sorted(batch, key=host_rate, reverse=True)[:limit - seen]
            if not batch:
                sched.tried[src.name] += 1
                continue
            for cand, (data, error) in zip(batch, pool.map(lambda c: download(session, c, cfg.max_bytes), batch)):
                if store.count >= cfg.target_count:
                    break
                seen += 1
                host = urlsplit(cand.url).netloc
                sched.tried[src.name] += 1
                hosts_tried[host] += 1
                store.urls.add(cand.url)
                if error:
                    reasons[error] += 1
                    # أخطاء الشبكة المؤقتة لا تُسجل حتى تُعاد المحاولة لاحقاً
                    if error in ("http_404", "http_410", "too_large"):
                        store.record(cand, "rejected", reason=error)
                    continue
                sha = hashlib.sha256(data).hexdigest()
                if sha in store.sha:
                    reasons["duplicate_sha256"] += 1
                    store.record(cand, "rejected", reason="duplicate_sha256")
                    continue
                img, error = check_integrity(data, cand.min_side or cfg.min_side)
                ph = phash_int(img) if img else None
                if img and store.tree.query(ph, cfg.phash_distance):
                    error = "duplicate_phash"
                if error:
                    reasons[error] += 1
                    store.sha.add(sha)
                    store.record(cand, "rejected", reason=error, sha256=sha)
                    continue
                try:
                    status, reason, scores = verifier.judge(img)
                except Exception as e:
                    reasons["model_error"] += 1
                    log.info("خطأ تحقق %s: %s", cand.url, e)
                    if reasons["model_error"] >= 10 and not store.count:
                        raise
                    continue
                name = ""
                if status != "rejected":
                    name = store.save(img, sha, status)
                    store.tree.add(ph)
                if status == "accepted":
                    sched.accepted[src.name] += 1
                    hosts_ok[host] += 1
                    log.info("✓ %d/%d من %s", store.count, cfg.target_count, src.name)
                else:
                    reasons[reason if status == "rejected" else "to_review"] += 1
                    reviews += status == "review"
                store.sha.add(sha)
                store.record(cand, status, reason=reason, scores=scores, sha256=sha,
                             phash=f"{ph:064x}", filename=name)

    report = {"stop": stop, "accepted_total": store.count, "target": cfg.target_count,
              "shortage": max(0, cfg.target_count - store.count), "review_this_run": reviews,
              "candidates": seen, "reasons": dict(reasons.most_common(10)),
              "per_source": {k: f"{sched.accepted[k]}/{sched.tried[k]}" for k in sched.tried},
              "source_status": sched.status, "folder": str(store.dir)}
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return report


def prepare_plan(cfg, session):
    """ينشئ plan.json، أو يقرأ الموجود (بعد تعديلك له)."""
    path = cfg.out_dir / "plan.json"
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        if saved.get("version") == PLAN_VERSION:
            log.info("استخدام plan.json الموجود: %s", path)
            return saved
        log.info("plan.json من نسخة أقدم، يُعاد إنشاؤه")
    plan = build_plan(cfg, session)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8")
    return plan


# %% نموذج الإدخال
QUERY = "طماطم"  #@param {type:"string"}
QUERY_EN = ""  #@param {type:"string"}
SCIENTIFIC_NAME = ""  #@param {type:"string"}
TARGET_COUNT = 100  #@param {type:"integer"}
MIN_SCORE = 0.60  #@param {type:"number"}
LICENSE_MODE = "open_only"  #@param ["open_only", "any_web"]
DOMAIN = ""  #@param ["", "general", "plant", "animal", "organism", "vehicle", "person", "space", "art"]
SEED_SITES = ""  #@param {type:"string"}
CONTACT_EMAIL = "set-your-email@example.com"  #@param {type:"string"}
PEXELS_KEY = ""  #@param {type:"string"}
PIXABAY_KEY = ""  #@param {type:"string"}
MIN_OBJECT_AREA = 0.05  #@param {type:"number"}


def config_from_form():
    return Config(query=QUERY, query_en=QUERY_EN, scientific_name=SCIENTIFIC_NAME, target_count=TARGET_COUNT,
                  min_score=MIN_SCORE, license_mode=LICENSE_MODE, domain=DOMAIN, min_object_area=MIN_OBJECT_AREA, contact=CONTACT_EMAIL,
                  seed_sites=tuple(s for s in re.split(r"[,\s]+", SEED_SITES) if s),
                  pexels_key=PEXELS_KEY, pixabay_key=PIXABAY_KEY)


# %% الإعداد: Drive والخطة والنماذج (راجع plan.json بعد هذه الخلية)
if __name__ == "__main__":
    if not os.path.exists("/content/drive/MyDrive"):
        from google.colab import drive
        drive.mount("/content/drive")
    CFG = config_from_form()
    Storage(CFG)
    SESSION = make_session(CFG)
    PLAN = prepare_plan(CFG, SESSION)
    print(json.dumps(PLAN, ensure_ascii=False, indent=2))
    VERIFIER = load_verifier(PLAN, CFG)

# %% الفحص الذاتي: كل نموذج على صورة واحدة، وكل مصدر بطلب واحد
if __name__ == "__main__":
    sample = Image.new("RGB", (640, 480), "white")
    print("تحقق على صورة بيضاء (المتوقع rejected):", VERIFIER.judge(sample))
    for source in build_sources(SESSION, CFG, PLAN):
        try:
            qs = source.queries()
            print(source.name, len(source.search(qs[0], 1)) if qs else "لا ينطبق")
        except Exception as e:
            print(source.name, "فشل:", type(e).__name__, str(e)[:200])

# %% الجمع
if __name__ == "__main__":
    CFG = config_from_form()            # يلتقط أي تغيير في النموذج
    SESSION = make_session(CFG)
    new_plan = prepare_plan(CFG, SESSION)   # يقرأ تعديلاتك على plan.json
    if new_plan != PLAN:
        PLAN = new_plan
        VERIFIER = load_verifier(PLAN, CFG)
    VERIFIER.cfg = CFG
    REPORT = collect(CFG, PLAN, SESSION, VERIFIER)
