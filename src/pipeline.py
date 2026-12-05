"""
Przygotowanie zdjec na wejscie modelu MobileNet.
 
preview_single(path)  - podglad jednego zdjecia: oryginal + detekcja (DEBUG_PREVIEW = True) + wykadrowana twarz na wejscie modelu
scan_folder(folder)   - przechodzi caly folder i zlicza, na ilu zdjeciach nie wykryto twarzy (z założenia na wszystkich zddjęciach jest twarz)
  
Detekcja twarzy: YuNet (OpenCV). Gdy zawiedzie przy standardowych ustawieniach, skrypt probuje ponownie z obrotami zdjecia (przechylona glowa), nizszym progiem pewnosci i mniejszej skali. W przypadku zdjęcia grupowego pod uwage brana jest twarz o najwiekszej ramce (pierwszy plan).

YuNet gubi sie przy zdjeciach na ktorych twarz wypelnia caly kadr. W takim wypadku zdjecie na wejsciu jest gorsze niz orginal.
Aby temu zapobiec przed detekcja dodawana jest czarna ramka do okola orginalnego zdjecia, a prostowanie zachodzi tylko dla wysokiej pewnosci detekcji i malych katow.

Python3.12
Wymagane pakiety: numpy, pillow, matplotlib, opencv-python (requirements.txt)
Przy pierwszym uruchomieniu pobiera maly plik modelu detektora (~230 KB).
"""
 
import math
import os
import urllib.request
 
import cv2
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageOps
 
# ======================= KONFIGURACJA =======================
#IMAGE_PATH = "dataset/train/tongue_out/tongue_out_635.jpg"          # zdjecie do podgladu (preview_single)
#IMAGE_PATH = "dataset/train/tongue_out/tongue_out_920.jpg"
IMAGE_PATH = "dataset/train/tongue_out/tongue_out_347.jpg" # dobry przyklad
#IMAGE_PATH = "dataset/train/tongue_out/tongue_out_1407.jpg"
#IMAGE_PATH = "dataset/train/tongue_out/tongue_out_1102.jpg"
#IMAGE_PATH = "dataset/train/tongue_out/tongue_out_1585.jpg"
#IMAGE_PATH = "dataset/train/open_mouth/open_mouth_85.jpg"
#IMAGE_PATH = "dataset/train/open_mouth/open_mouth_495.jpg"
#IMAGE_PATH = "dataset/train/duckface/duckface_243.jpg" # dobry przyklad
#IMAGE_PATH = "dataset/train/duckface/duckface_1129.jpg"
#IMAGE_PATH = "dataset/train/duckface/duckface_17.jpg"

FOLDER_PATH = "dataset/train/duckface"             # folder do przeskanowania (scan_folder)
 
INPUT_SIZE = 224                    # rozmiar wejscia modelu (224 -> 224x224)
FACE_MARGIN = 0.2                  # margines wokol twarzy (% rozmiaru twarzy z kazdej strony)
ALIGN_FACE = True                   # prostowanie przechylonej twarzy (wg linii oczu)
 
# Strategia detekcji: najpierw wszystkie skale przy pierwszym kacie i pierwszym progu, potem przy kolejnym kacie, po wszystkich katach kolejny prog.
SCORE_THRESHOLDS = (0.6, 0.3)       # progi pewnosci detekcji (0-1)
ROTATION_ANGLES = (0, 30, -30, 60, -60, 90, -90, 180)  # proby obrotu zdjecia (stopnie)
DETECT_SCALES = (1.0, 0.5, 0.3)     # skale obrazu przy detekcji (1.0 = oryginalny rozmiar)
 
IMAGE_EXTENSIONS = (".jpg")


PAD_RATIO = 0.4                     # czarna ramka przed detekcja (0.4 = 40% dluzszego boku z kazdej strony)

CROP_MIN_SCORE = 0.6                # kadruj wg detekcji tylko gdy pewnosc >= tej wartosci, w przeciwnym razie uzyj calego zdjecia
ALIGN_MIN_SCORE = 0.6               # prostuj tylko, gdy pewnosc detekcji >= tej wartosci
ALIGN_MAX_ANGLE = 45                # nie prostuj, gdy wyliczony kat przekracza te wartosc (stopnie)

DEBUG_PREVIEW = True                # w preview_single pokaz dodatkowy panel z wykryta ramka i oczami
# ============================================================
 
YUNET_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/"
    "face_detection_yunet/face_detection_yunet_2023mar.onnx"
)
YUNET_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "face_detection_yunet_2023mar.onnx"
)
 
_detector = None
 
 
# ----------------------------- detekcja -----------------------------
 
def ensure_model():

    if not os.path.exists(YUNET_PATH):
        print("Pobieram model detektora twarzy (jednorazowo)...")
        urllib.request.urlretrieve(YUNET_URL, YUNET_PATH)
    return YUNET_PATH
 
 
def get_detector():

    global _detector
    if _detector is None:
        _detector = cv2.FaceDetectorYN.create(
            ensure_model(), "", (320, 320), SCORE_THRESHOLDS[0], 0.3, 5000
        )
    return _detector
 
 
def load_image(path):

    img = Image.open(path)
    img = ImageOps.exif_transpose(img)  # poprawna orientacja zdjec
    return img.convert("RGB")

def pad_image(img, ratio):
    """Dodaje czarna ramke wokol zdjecia."""

    border = int(max(img.size) * ratio)
    return ImageOps.expand(img, border=border, fill=(0, 0, 0)) if border > 0 else img


def _detect_once(img, threshold, scale=1.0):
    """Jedna proba detekcji. Zwraca najwieksza twarz (wiersz YuNet) albo None.
    Wiersz YuNet: [x, y, w, h, oko_prawe(x,y), oko_lewe(x,y), nos(x,y), kaciki ust lewy(x,y) prawy(x,y), pewnosc]"""

    bgr = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
    if scale != 1.0:
        bgr = cv2.resize(bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

    h, w = bgr.shape[:2]
    detector = get_detector()
    detector.setInputSize((w, h))
    detector.setScoreThreshold(threshold)
    _, faces = detector.detect(bgr) # faces to tablica wierszy YuNet
    if faces is None or len(faces) == 0:
        return None
    
    face = max(faces, key=lambda f: f[2] * f[3]).copy() # twarz z największą ramką w*h
    face[:14] /= scale  # ramka i punkty z powrotem do skali oryginalu (ostatnia wartosc to pewnosc)
    return face
 
 
def detect_face(img):
    """Szuka twarzy z uzyciem strategii zapasowej (obroty + nizszy prog).
 
    Zwraca (obraz_uzyty, twarz, opis) gdzie obraz_uzyty to zdjecie, na ktorym twarz
    znaleziono (moze byc obrocone), a wspolrzedne twarzy odnosza sie wlasnie do niego.
    Gdy nie znaleziono: (img, None, None).
    """

    img = pad_image(img, PAD_RATIO)
    for threshold in SCORE_THRESHOLDS:
        for angle in ROTATION_ANGLES:
            candidate = img if angle == 0 else img.rotate(angle, expand=True)
            for scale in DETECT_SCALES:
                face = _detect_once(candidate, threshold, scale)
                if face is not None:
                    standard = angle == 0 and threshold == SCORE_THRESHOLDS[0] and scale == 1.0
                    note = ("standardowa" if standard else f"zapasowa (obrot {angle} st., prog {threshold}, skala {scale})")
                    return candidate, face, note
                
    return img, None, None
 
 
def align_and_crop(img, face, margin, align=True):
    """Obraca głowe na podstawie lini oczy, oraz wycina kwadratowy kadr dookola twarzy. 
    """
    x, y, w, h = face[:4]
    cx, cy = x + w / 2, y + h / 2  # srodek twarzy
 
    if align:
        rex, rey, lex, ley = face[4:8]  # oczy
        angle = math.degrees(math.atan2(ley - rey, lex - rex)) # kat nachylenia lini laczacej oczy
        if abs(angle) <= ALIGN_MAX_ANGLE:
            pivot = ((rex + lex) / 2, (rey + ley) / 2) # srodek lini laczacej oczy, w okol ktorego obracane jest zdjecie
            img = img.rotate(angle, resample=Image.BICUBIC, center=pivot)
    
            # przesuniecie srodka twarzy po obrocie
            t = math.radians(angle)
            dx, dy = cx - pivot[0], cy - pivot[1]
            cx = pivot[0] + dx * math.cos(t) + dy * math.sin(t)
            cy = pivot[1] - dx * math.sin(t) + dy * math.cos(t)
 
    half = max(w, h) * (1 + 2 * margin) / 2  # kwadratowy wycinek
    box = (int(cx - half), int(cy - half), int(cx + half), int(cy + half))
    # crop() dopelnia czernia, gdy wycinek wychodzi poza zdjecie
    return img.crop(box)
 
 
def prepare_face(img):
    """Pelny pipeline dla jednego zdjecia PIL.
    Zwraca (twarz_na_wejscie_modelu, opis_detekcji, zdjecie_uzyte_do_detekcji, wiersz YuNet)."""

    used, face, note = detect_face(img)
    if face is None or face[14] < CROP_MIN_SCORE:
        # brak pewnej detekcji kwadrat ze srodka calego zdjecia
        side = min(img.size)
        left, top = (img.width - side) // 2, (img.height - side) // 2
        crop = img.crop((left, top, left + side, top + side))
        return crop.resize((INPUT_SIZE, INPUT_SIZE), Image.BILINEAR), "BRAK_PEWNEJ", used, face
    
    # prostowanie tylko przy pewnej detekcji, przy niskiej pewnosci oczy sa niedokladne
    align = ALIGN_FACE and face[14] >= ALIGN_MIN_SCORE
    crop = align_and_crop(used, face, FACE_MARGIN, align)
    return crop.resize((INPUT_SIZE, INPUT_SIZE), Image.BILINEAR), note, used, face
 
def draw_detection(img, face):
    """Rysuje ramke twarzy i punkty (oczy, nos, usta) na kopii obrazu."""

    out = img.copy()
    d = ImageDraw.Draw(out)
    x, y, w, h = face[:4]
    d.rectangle([x, y, x + w, y + h], outline=(0, 255, 0), width=3)
    colors = [(255, 0, 0), (255, 0, 0), (255, 255, 0), (255, 0, 255), (255, 0, 255)]
    r = max(3, int(w * 0.03))
    for i, col in enumerate(colors):
        px, py = face[4 + 2 * i], face[5 + 2 * i]
        d.ellipse([px - r, py - r, px + r, py + r], fill=col)

    return out
 
# ----------------------------- funkcje uzytkowe -----------------------------
 
def preview_single(path):
    """Podglad jednego zdjecia: oryginal + detekcja (DEBUG_PREVIEW = True) + twarz przygotowana na wejscie modelu."""
    
    original = load_image(path)
    face_ready, note, used, face = prepare_face(original)

    if note == "BRAK_PEWNEJ":
        score = f"{face[14]:.2f}" if face is not None else "brak detekcji"
        print(f"Brak pewnej detekcji (pewnosc: {score}) - uzyto calego zdjecia.")
    else:
        aligned = ALIGN_FACE and face[14] >= ALIGN_MIN_SCORE
        print(f"Wykryto twarz, detekcja: {note}, pewnosc: {face[14]:.2f}, "
              f"prostowanie: {'tak' if aligned else 'nie'}")

    panels = 3 if DEBUG_PREVIEW else 2
    _, axes = plt.subplots(1, panels, figsize=(5 * panels, 5))

    axes[0].imshow(original)
    axes[0].set_title(f"Oryginal ({original.width}x{original.height})")

    if DEBUG_PREVIEW:
        if face is not None:
            axes[1].imshow(draw_detection(used, face))
            axes[1].set_title(f"Detekcja (pewnosc {face[14]:.2f})")
        else:
            axes[1].text(0.5, 0.5, "Brak detekcji", ha="center", va="center")
            axes[1].set_title("Detekcja")

    last = axes[-1]
    if face_ready is not None:
        last.imshow(face_ready)
        last.set_title(f"Twarz na wejscie modelu ({INPUT_SIZE}x{INPUT_SIZE})")
    else:
        last.text(0.5, 0.5, "Nie wykryto twarzy", ha="center", va="center")
        last.set_title("Brak twarzy")

    for ax in axes:
        ax.axis("off")
    plt.tight_layout()
    plt.show()
 
 
def scan_folder(folder):
    """Przechodzi caly folder i zlicza zdjecia, na ktorych nie wykryto twarzy.
    Zwraca liste nazw plikow bez wykrytej twarzy."""

    files = sorted(
        f for f in os.listdir(folder) if f.lower().endswith(IMAGE_EXTENSIONS)
    )
    if not files:
        print(f"Brak zdjec w folderze: {folder}")
        return []
 
    standard, fallback, failed, errors = 0, 0, [], []
    for i, name in enumerate(files, 1):
        path = os.path.join(folder, name)
        try:
            face_ready, note, _, _ = prepare_face(load_image(path))
        except Exception as e:  # uszkodzony plik itp.
            errors.append((name, str(e)))
            print(f"[{i}/{len(files)}] {name}: BLAD PLIKU ({e})")
            continue
 
        if note == "BRAK_PEWNEJ":
            failed.append(name)
            print(f"[{i}/{len(files)}] {name}: BRAK PEWNEJ DETEKCJI")
        elif note == "standardowa":
            standard += 1
        else:
            fallback += 1
            print(f"[{i}/{len(files)}] {name}: wykryto strategia {note}")
 
    total = len(files) - len(errors)
    print("\n================ PODSUMOWANIE ================")
    print(f"Zdjec w folderze:                 {len(files)}")
    print(f"Wykryto standardowo:              {standard}")
    print(f"Wykryto strategia zapasowa:       {fallback}")
    print(f"NIE wykryto:                      {len(failed)}"
          + (f"  ({100 * len(failed) / total:.1f}% z {total})" if total else ""))
    if errors:
        print(f"Pliki z bledem odczytu:           {len(errors)}")
    if failed:
        print("\nZdjecia bez wykrytej twarzy:")
        for name in failed:
            print(f"  - {name}")
    if errors:
        print("\nPliki, ktorych nie udalo sie odczytac:")
        for name, msg in errors:
            print(f"  - {name}: {msg}")
    return failed
 
 
if __name__ == "__main__":
    preview_single(IMAGE_PATH)
    #scan_folder(FOLDER_PATH)
 