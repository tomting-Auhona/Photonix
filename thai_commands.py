"""Photonix Thai command matching v2. No additional packages required."""
import unicodedata

THAI_OBJECTS = {
    "keys": ["กุญแจ", "พวงกุญแจ", "ลูกกุญแจ"],
    "glasses": ["แว่นตา", "แว่น", "แว่นสายตา"],
    "scissors": ["กรรไกร"],
    "hair clips": ["กิ๊บติดผม", "กิ๊บ", "ที่หนีบผม"],
    "lipstick": ["ลิปสติก", "ลิปบาล์ม", "ลิปมัน", "ลิป"],
    "headphones": ["หูฟัง", "เฮดโฟน"],
    "remote": ["รีโมท", "รีโมต", "รีโมททีวี", "รีโมตทีวี"],
    "notebook": ["สมุด", "หนังสือ", "สมุดโน้ต", "สมุดจด"],
    "phone": ["โทรศัพท์มือถือ", "โทรศัพท์", "มือถือ", "สมาร์ทโฟน"],
    "keyboard": ["คีย์บอร์ด", "แป้นพิมพ์"],
    "purse": ["กระเป๋าสตางค์", "กระเป๋าถือ", "กระเป๋าเงิน"],
    "bottle": ["ขวดยา", "ขวดน้ำ", "ขวด"],
    "pen": ["ปากกา", "ไฮไลท์", "ไฮไลต์", "ปากกาเน้นข้อความ", "ดินสอ"],
    "mouse": ["เมาส์", "เมาส์คอมพิวเตอร์"],
    "laptop": ["แล็ปท็อป", "แล็ปท็อปคอมพิวเตอร์", "โน้ตบุ๊ก", "โน้ตบุ๊ค", "โน๊ตบุ๊ค"],
    "calculator": ["เครื่องคิดเลข"],
    "cup": ["แก้วน้ำ", "แก้ว"],
    "charger": ["ที่ชาร์จ", "หัวชาร์จ", "เครื่องชาร์จ"],
    "watch": ["นาฬิกาข้อมือ", "นาฬิกา", "สมาร์ทวอทช์"],
    "spoon": ["ช้อน"],
    "ruler": ["ไม้บรรทัด"],
    "usb cable": ["สายยูเอสบี", "สายUSB", "สายยูเอสบีซี"],
    "stapler": ["ที่เย็บกระดาษ", "แม็กเย็บกระดาษ", "แม็กซ์เย็บกระดาษ"],
    "eraser": ["ยางลบ"],
}


def normalize_thai(text):
    text = unicodedata.normalize("NFC", text).casefold()
    # Keep Thai vowel/tone marks; remove punctuation and invisible separators.
    return "".join(c for c in text if unicodedata.category(c)[0] in "LMN")


PREFIXES = ("โฟตอนิกซ์", "โฟโทนิกซ์", "photonix", "ช่วยหา", "ช่วยบอกหน่อยว่า", "ช่วยบอกทีว่า", "ช่วยบอกว่า", "ช่วย", "ตามหา", "ขอหา", "หา", "อยากหา", "เอ่อ", "อืม")
SUFFIXES = ("อยู่ที่ไหน", "อยู่ตรงไหน", "อยู่ไหน", "ไปไหน", "อยู่ที่ใด", "ให้หน่อย", "ให้ที", "หน่อย", "ของฉัน", "ของผม", "ของเรา", "ของหนู", "ครับผม", "นะครับ", "นะคะ", "ครับ", "ค่ะ", "คะ", "จ๊ะ", "จ้ะ", "นะ", "ที", "ไหม")


def strip_command(text):
    # Remove common sentence framing repeatedly, longest phrases first.
    for _ in range(12):
        previous = text
        for p in sorted(PREFIXES, key=len, reverse=True):
            p = normalize_thai(p)
            if text.startswith(p) and len(text) > len(p):
                text = text[len(p):]
                break
        for s in sorted(SUFFIXES, key=len, reverse=True):
            s = normalize_thai(s)
            if text.endswith(s) and len(text) > len(s):
                text = text[:-len(s)]
                break
        if text == previous:
            break
    return text


ALIASES = [(name, normalize_thai(alias))
           for name, words in THAI_OBJECTS.items() for alias in words]


def edit_distance(a, b):
    """Levenshtein distance: insertions, deletions or substitutions."""
    previous = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        current = [i]
        for j, y in enumerate(b, 1):
            current.append(min(current[-1] + 1, previous[j] + 1,
                               previous[j - 1] + (x != y)))
        previous = current
    return previous[-1]


def match_thai_command(text):
    """Return (target, method); uncertain/multiple targets return None."""
    text = normalize_thai(text)
    if not text:
        return None, "no match"
    core = strip_command(text)
    # Bare object or normal command with a recognized object after stripping.
    direct = {name for name, word in ALIASES if word == core}
    if len(direct) == 1:
        return next(iter(direct)), "exact"
    if len(direct) > 1:
        return None, "ambiguous"

    # Keep the original ability to find object names inside natural sentences.
    # Ignore shorter matches wholly inside a longer match (e.g. pen in a highlighter).
    hits = []
    for name, word in ALIASES:
        start = text.find(word)
        while start >= 0:
            hits.append((start, start + len(word), name))
            start = text.find(word, start + 1)
    targets = {name for start, end, name in hits
               if not any(a <= start and end <= b and (a < start or end < b)
                          for a, b, _ in hits)}
    if len(targets) == 1:
        return next(iter(targets)), "exact"
    if len(targets) > 1:
        return None, "ambiguous"

    # Fuzzy matching only on the remaining object phrase, not arbitrary
    # windows in a long sentence. Short aliases must match exactly.
    if len(core) < 4 or len(core) > 40:
        return None, "no match"
    scores = {}
    for name, word in ALIASES:
        if len(word) < 5:
            continue
        maximum = 2 if len(word) >= 9 else 1
        if abs(len(core) - len(word)) > maximum:
            continue
        distance = edit_distance(core, word)
        score = 1 - distance / max(len(core), len(word))
        if distance <= maximum and score >= 0.78:
            scores[name] = max(scores.get(name, 0.0), score)
    ranked = sorted(scores.items(), key=lambda x: (-x[1], x[0]))
    if not ranked:
        return None, "no match"
    if len(ranked) > 1 and ranked[0][1] - ranked[1][1] < 0.10:
        return None, "ambiguous"
    return ranked[0][0], "fuzzy"


def parse_thai_command(text):
    # Same interface as the existing typhoon_decode.py integration.
    return match_thai_command(text)[0]


if __name__ == "__main__":
    print("Photonix Thai vocabulary v2 ready!")
    print("Supported categories:", len(THAI_OBJECTS))
    while True:
        try:
            text = input("\nEnter Thai command (Q to quit): ")
        except (EOFError, KeyboardInterrupt):
            break
        if text.strip().lower() == "q":
            break
        target, method = match_thai_command(text)
        if target:
            print(f"Photonix target: {target} ({method} match)")
        else:
            print(f"Object not recognized ({method}). Please try again.")
