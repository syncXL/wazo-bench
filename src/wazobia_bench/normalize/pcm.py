"""Vendored Nigerian Pidgin (pcm) homophone and text normalization.

Vendored from:
- /home/nolimits/wazobia/src/wazobia/workflows/dataprep/text_tools.py
- /home/nolimits/wazobia/src/wazobia/workflows/dataprep/pcm_homophones.yaml
- /home/nolimits/wazobia/src/wazobia/workflows/dataprep/norm_config_module.py
"""

from __future__ import annotations

import re
import unicodedata

APOS_RE = re.compile(r"[\u2018\u2019\u201B\u02BC\u02BB]")
BRACKET_NUM_RE = re.compile(r"\([^\)]*\d[^\)]*\)")
ORPHAN_MARKS_RE = re.compile(r"(^|\s)[\u0300-\u036f]+")
WHITESPACE_RE = re.compile(r"\s+")
ALLOWED_PCM_BASE = frozenset("abcdefghijklmnopqrstuvwxyz' ")
DIGITS = frozenset("0123456789")

RAW_PCM_HOMOPHONES: dict[str, str] = {
    'abof': 'above',
    'afrika': 'africa',
    'after': 'afta',
    'amebob': 'amebo',
    'another': 'anoda',
    'answer': 'ansa',
    'anybody': 'anybodi',
    'anybody’s': 'anybodi’s',
    'anything': 'anytin',
    'anywhere': 'anywia',
    'arund': 'around',
    'bcos': 'becos',
    'because': 'becos',
    'been': 'bin',
    'before': 'bifor',
    'beforebefore': 'bifor  bifor',
    'bege': 'gbege',
    'betta': 'beta',
    'better': 'beta',
    'blak': 'black',
    'blem': 'blame',
    'body': 'bodi',
    'boi': 'boy',
    'brother': 'broda',
    'cari': 'carry',
    'ceres': 'cereals',
    'chewing gum': 'chingum',
    'chick': 'chic',
    'come': 'com',
    'comot': 'commot',
    'concern': 'consign',
    'confirm': 'confam',
    'continue': 'kontinu',
    'coud': 'could',
    'countries': 'kontris',
    'country': 'kontri',
    'd': 'di',
    'de': 'dey',
    'demself': 'demsef',
    'demselves': 'demsefs',
    'denself': 'demsef',
    'don’t': 'don',
    'dort com': 'dot com',
    'doura': 'daura',
    'e day': 'e dey',
    'emo': 'imo',
    'enter': 'enta',
    'eppf': 'epp',
    'everi': 'evri',
    'everibodi': 'evribodi',
    'everitin': 'evritin',
    'everiwia': 'evriwia',
    'every': 'evri',
    'everybody': 'evribodi',
    'everybody’s': 'evribodi’s',
    'everyone': 'evrione',
    'everything': 'evritin',
    'everywhere': 'evriwia',
    'evri where': 'evriwia',
    'evry': 'evri',
    'feah': 'fear',
    'fia': 'fear',
    'film': 'feem',
    'films': 'feems',
    'follo': 'folo',
    'follow': 'folo',
    'folow': 'folo',
    'for in': 'for hin',
    'gather': 'gada',
    'gavernments': 'governments',
    'gbegey': 'gbege',
    'geeg': 'gig',
    'go day': 'go dey',
    'gobernment': 'government',
    'gona': 'gonna',
    'gornment': 'govment',
    'gouverment': 'government',
    'gouvernment': 'government',
    'gouvment': 'govment',
    'gov’nor': 'govnor',
    'govaenment': 'government',
    'govement': 'govment',
    'govenment': 'government',
    'goverment': 'government',
    'goverments': 'governments',
    'governmen': 'government',
    'governmet': 'government',
    'governmint': 'government',
    'govments': 'govment',
    'govnment': 'govment',
    'gowument': 'govment',
    'granpa': 'grandpa',
    'guvment': 'govment',
    'happen': 'hapun',
    'happun': 'hapun',
    'hav': 'have',
    'havnt': 'haven’t',
    'he been': 'e bin',
    'he belong': 'e belong',
    'he fit': 'e fit',
    'he get': 'e get',
    'herself': 'hersef',
    'himself': 'himsef',
    'im': 'him',
    'imsef': 'himsef',
    'insef': 'hinsef',
    'jibutu': 'djibouti',
    'kind': 'kain',
    'kom': 'com',
    'kweshon': 'question',
    'kweshun': 'question',
    'laf': 'laff',
    'laugh': 'laff',
    'majigiri': 'maiduguri',
    'mata': 'matta',
    'mater': 'matta',
    'matter': 'matta',
    'mone': 'moni',
    'money': 'moni',
    'mornin': 'morning',
    'motor': 'moto',
    'myself': 'mysef',
    'naijer': 'naija',
    'naim': 'na him',
    'nain': 'na him',
    'neked': 'naked',
    'never': 'neva',
    'nobody': 'nobodi',
    'nollege': 'knowledge',
    'nor': 'no',
    'nowhere': 'nowia',
    'ogar': 'oga',
    'other': 'oda',
    'outa': 'outta',
    'over': 'ova',
    'palaba': 'palava',
    'peking': 'pikin',
    'peopel': 'pipo',
    'people': 'pipo',
    'peoplu': 'pipo',
    'peopul': 'pipo',
    'persin': 'pesin',
    'person': 'pesin',
    'person’s': 'pesins',
    'phon': 'fone',
    'phone': 'fone',
    'phones': 'fones',
    'pi': 'kpai',
    'picken': 'pikin',
    'pickin': 'pikin',
    'pickin’s': 'pikins',
    'pickins': 'pikins',
    'pidjin': 'pidgin',
    'piple': 'pipo',
    'pipol': 'pipo',
    'pippo': 'pipo',
    'pipu': 'pipo',
    'pipul': 'pipo',
    'plenty': 'plenti',
    'rijon': 'region',
    'rish': 'reach',
    'sabbi': 'sabi',
    'sabby': 'sabi',
    'saby': 'sabi',
    'saman': 'sama',
    'samma': 'sama',
    'scatter': 'scata',
    'se': 'sey',
    'self': 'sef',
    'selfs': 'sefs',
    'seyf': 'sef',
    'seym': 'same',
    'she you': 'shey you',
    'shoud': 'should',
    'shure': 'sure',
    'sidan': 'sidon',
    'siddon': 'sidon',
    'sishta': 'sista',
    'sissta': 'sista',
    'sister': 'sista',
    'soldier': 'soja',
    'soldiers': 'sojas',
    'somebody': 'somebodi',
    'somemon': 'summon',
    'something': 'sometin',
    'somewhere': 'somewia',
    'standnda': 'tanda',
    'stomack': 'stomach',
    'sweety': 'sweeti',
    'takeover': 'takeova',
    'taku': 'takle',
    'talk': 'tok',
    'talks': 'toks',
    'tek': 'take',
    'than': 'dan',
    'that': 'dat',
    'the': 'di',
    'their': 'dia',
    'them': 'dem',
    'themself': 'demsef',
    'themselves': 'demsefs',
    'there': 'dia',
    'they': 'dey',
    'thief': 'tiff',
    'thing': 'tin',
    'things': 'tins',
    'this': 'dis',
    'thoug': 'though',
    'through': 'thru',
    'throw': 'trow',
    'throw way': 'troway',
    'throw wey': 'troway',
    'tief': 'tiff',
    'tif': 'tiff',
    'tlk': 'tok',
    'to they': 'to dey',
    'together': 'togeda',
    'toking': 'token',
    'tomorrow': 'tomoro',
    'tomorrow’s': 'tomoro’s',
    'tory': 'tori',
    'touring': 'tori',
    'twenti': 'twenty',
    'twentie': 'twenty',
    'u': 'you',
    'u sef': 'you sef',
    'unfollow': 'unfolo',
    'ur': 'your',
    'waiting dey': 'wetin  dey',
    'wakar': 'waka',
    'wan welcome to': 'wan  welcome',
    'we de for': 'wey dey for',
    'wela': 'wella',
    'welah': 'wella',
    'welcom': 'welcome',
    'welkom': 'welcome',
    'weyt': 'wait',
    'weytin': 'wetin',
    'whala': 'wahala',
    'when': 'wen',
    'where': 'wia',
    'whether': 'weda',
    'whey': 'wey',
    'whia': 'wia',
    'whyl': 'while',
    'whyt': 'white',
    'with': 'wit',
    'without': 'witout',
    'wori': 'worry',
    'wuna': 'una',
    'yan': 'yarn',
    'yo': 'you',
    'yu': 'you',
}


def _pcm_clean(text: str, remove_digits: bool = True) -> str:
    text = unicodedata.normalize("NFC", text).lower()
    text = BRACKET_NUM_RE.sub(" ", text)
    text = APOS_RE.sub("'", text)
    text = text.replace("&lt;", "").replace("&gt;", "").replace("&nbsp", "")
    # Replace punctuation/symbols with spaces while keeping intra-word apostrophes
    cleaned_chars: list[str] = []
    for ch in text:
        if ch == "'":
            cleaned_chars.append(ch)
        elif unicodedata.category(ch).startswith(("P", "S")):
            cleaned_chars.append(" ")
        elif remove_digits and ch.isdigit():
            cleaned_chars.append(" ")
        else:
            cleaned_chars.append(ch)
    text = "".join(cleaned_chars)
    allowed = ALLOWED_PCM_BASE if remove_digits else (ALLOWED_PCM_BASE | DIGITS)
    text = "".join(
        ch if all(c in allowed for c in unicodedata.normalize("NFD", ch)) else " "
        for ch in text
    )
    text = ORPHAN_MARKS_RE.sub(r"\1", text)
    return WHITESPACE_RE.sub(" ", text).strip()


class _PCMHomophoneMapper:
    def __init__(self, raw_map: dict[str, str]) -> None:
        self.map: dict[str, str] = {}
        for raw_k, raw_v in raw_map.items():
            k = _pcm_clean(raw_k, remove_digits=True)
            v = _pcm_clean(raw_v, remove_digits=True)
            if not k or k == v:
                continue
            self.map[k] = v
        self.max_n = max((len(k.split()) for k in self.map), default=1)

    def __call__(self, text: str) -> str:
        toks = text.split()
        out: list[str] = []
        i = 0
        while i < len(toks):
            for n in range(min(self.max_n, len(toks) - i), 0, -1):
                v = self.map.get(" ".join(toks[i : i + n]))
                if v is not None:
                    out.append(v)
                    i += n
                    break
            else:
                out.append(toks[i])
                i += 1
        return " ".join(out)


_PCM_HOMOPHONE_MAPPER = _PCMHomophoneMapper(RAW_PCM_HOMOPHONES)


def normalize_pcm(text: str, remove_digits: bool = True) -> str:
    """Normalize Nigerian Pidgin (pcm) text and apply vendored homophone mapping."""
    cleaned = _pcm_clean(text, remove_digits=remove_digits)
    if not cleaned:
        return ""
    mapped = _PCM_HOMOPHONE_MAPPER(cleaned)
    return WHITESPACE_RE.sub(" ", mapped).strip()
