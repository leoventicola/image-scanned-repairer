#!/usr/bin/env python3
"""Endereza páginas escaneadas, recorta, normaliza y limpia la tabla.

Uso:
  python preparar.py rotar
  python preparar.py recortar --debug
  python preparar.py ambos --padding 2
  python preparar.py normalizar
  python preparar.py mejorar --debug

Flujo por carpetas (los nombres de archivo se conservan en cada paso):
  imagenes/ --rotar--> rotadas/ --recortar--> recortadas/
  recortadas/ --normalizar--> normalizadas/ (2070 × 3000 px)
  normalizadas/ --mejorar--> validadas/ (blanco y negro limpios)
  Los diagnósticos (--debug) se guardan en debug/.

Antes de recortar se valida la relación de aspecto contra RATIO_REF (±2%,
ajustable con --tolerancia; --sin-validar lo saltea). El gate es estricto:
el rectángulo conserva la tabla completa hasta el pie MODELO, incluida la
publicidad de pie si la hay.

Requiere: opencv-python, numpy. No utiliza OCR ni API.
"""
import argparse
from pathlib import Path
import cv2
import numpy as np

EXTS = {'.png', '.jpg', '.jpeg', '.tif', '.tiff', '.webp'}
DIR_IMAGENES = Path('imagenes')
DIR_ROTADAS = Path('rotadas')
DIR_RECORTADAS = Path('recortadas')
DIR_NORMALIZADAS = Path('normalizadas')
DIR_VALIDADAS = Path('validadas')
DIR_DEBUG = Path('debug')
ANCHO_NORMALIZADO = 2070
ALTO_NORMALIZADO = 3000
# Relación ancho/alto de referencia: mediana de las tablas aprobadas
# (0.6889-0.6919, desvío ±0.13%). Constante fija: validadas/ ahora también
# recibe las salidas de mejorar.
RATIO_REF = 0.690
# Parámetros de mejorar (heurísticos sobre el lienzo 2070 × 3000).
AREA_MIN_RUIDO = 8          # px de tinta: componentes menores son granulado
AREA_MAX_HUECO = 25         # px de fondo: micro-huecos a rellenar en bloques
AREA_MIN_PUBLICIDAD = 20000  # px del núcleo sólido de un bloque de publicidad
AREA_MIN_RUIDO_PUBLICIDAD = 20   # granulado dentro de bloques (texto grueso)


def groups(indices):
    if len(indices) == 0:
        return []
    cuts = np.where(np.diff(indices) > 1)[0] + 1
    return [a for a in np.split(indices, cuts) if len(a)]


def binary_ink(gray):
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    return cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]


def line_masks(gray):
    h, w = gray.shape
    ink = binary_ink(gray)
    # El escaneo corta las líneas en trazos discontinuos: cerrar los huecos
    # horizontales antes de abrir para recuperar los separadores completos.
    ink_h = cv2.morphologyEx(ink, cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_RECT, (max(15, w // 60), 1)))
    horizontal = cv2.morphologyEx(ink_h, cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (max(35, w // 25), 1)))
    vertical = cv2.morphologyEx(ink, cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(35, h // 28))))
    return horizontal, vertical


def angulos_por_banda(gray):
    """Estima la inclinación que concentra la tinta en filas de cada banda."""
    h, w = gray.shape
    if w < 800:
        return []
    escala = 800 / w
    reducida = cv2.resize(gray, (800, max(1, round(h * escala))),
                          interpolation=cv2.INTER_AREA)
    tinta = binary_ink(reducida)
    h = tinta.shape[0]
    angulos = []
    for inicio, fin in ((.10, .35), (.35, .65), (.65, .93)):
        banda = tinta[round(inicio*h):round(fin*h), 96:720]
        alto, ancho = banda.shape
        if alto < 10 or not np.any(banda):
            continue
        margen = int(np.ceil(ancho * np.tan(np.deg2rad(5))))

        def concentracion(angulo):
            pendiente = -np.tan(np.deg2rad(angulo))
            matriz = np.array([[1, 0, 0], [pendiente, 1, margen]])
            alineada = cv2.warpAffine(banda, matriz, (ancho, alto + 2*margen))
            return alineada.sum(axis=1).var()

        grueso = max(np.linspace(-5, 5, 41), key=concentracion)
        finos = np.linspace(max(-5, grueso-.25), min(5, grueso+.25), 21)
        angulos.append(float(max(finos, key=concentracion)))
    return angulos


def detect_angle(gray):
    angulos = angulos_por_banda(gray)
    if len(angulos) == 3 and max(angulos) - min(angulos) <= .15:
        angulo = float(np.median(angulos))
        return angulo if abs(angulo) >= .08 else 0.0

    return detectar_angulo_hough(gray)


def detectar_angulo_hough(gray):
    h, w = gray.shape
    horizontal, _ = line_masks(gray)
    segments = cv2.HoughLinesP(horizontal, 1, np.pi / 1800,
                               threshold=max(50, w // 12),
                               minLineLength=max(80, w // 7), maxLineGap=25)
    angles, weights = [], []
    if segments is not None:
        for x1, y1, x2, y2 in segments[:, 0]:
            angle = np.degrees(np.arctan2(y2-y1, x2-x1))
            length = np.hypot(x2-x1, y2-y1)
            if abs(angle) <= 5:
                angles.append(angle)
                weights.append(length)
    if not angles:
        return 0.0
    # Mediana robusta: las líneas de una publicidad no deben dominar.
    order = np.argsort(angles)
    sorted_angles = np.asarray(angles)[order]
    sorted_weights = np.asarray(weights)[order]
    angle = float(sorted_angles[np.searchsorted(np.cumsum(sorted_weights), sum(weights)/2)])
    return angle if abs(angle) >= 0.08 else 0.0


def rotate_keep_canvas(image, angle):
    if abs(angle) < 0.001:
        return image.copy()
    h, w = image.shape[:2]
    matrix = cv2.getRotationMatrix2D((w/2, h/2), angle, 1)
    cosine, sine = abs(matrix[0, 0]), abs(matrix[0, 1])
    new_w = int(np.ceil(h*sine + w*cosine))
    new_h = int(np.ceil(h*cosine + w*sine))
    matrix[0, 2] += (new_w-w)/2
    matrix[1, 2] += (new_h-h)/2
    return cv2.warpAffine(image, matrix, (new_w, new_h),
                          flags=cv2.INTER_CUBIC, borderValue=(255,255,255))


def strongest_peaks(profile, threshold, min_width=1):
    candidates = np.flatnonzero(profile >= threshold)
    return [(int(np.round(g.mean())), float(profile[g].max()))
            for g in groups(candidates) if len(g) >= min_width]


def horizontal_table_bounds(gray, h, w):
    """Límites de la grilla a partir de las filas horizontales anchas.

    El escaneo degrada las líneas en trazos discontinuos, así que se prueban
    cierres horizontales crecientes hasta recuperar suficientes separadores.
    Devuelve el rectángulo completo de la tabla (hasta el pie MODELO), incluyendo
    cualquier publicidad intercalada o de pie: el gate de aspecto exige que la
    tabla esté completa. Las bandas gruesas (>80 filas: publicidad o ruido de
    escaneo tenue) no aportan bordes laterales; el borde superior sale de la
    primera banda y el inferior de la última banda fina (pie MODELO).
    """
    ink = binary_ink(gray)
    for gap in (max(15, w // 60), max(30, w // 32), max(50, w // 20)):
        closed = cv2.morphologyEx(ink, cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_RECT, (gap, 1)))
        horizontal = cv2.morphologyEx(closed, cv2.MORPH_OPEN,
            cv2.getStructuringElement(cv2.MORPH_RECT, (max(35, w // 25), 1)))
        profile = (horizontal > 0).sum(axis=1)
        rows = np.flatnonzero(profile > w * .70)
        rows = rows[(rows > .015 * h) & (rows < .995 * h)]
        bands = groups(rows)
        thin = [b for b in bands if len(b) <= 80]
        if len(thin) < 20 or not bands:
            continue
        mins, maxs = [], []
        for band in thin:
            for y in band:
                xs = np.flatnonzero(horizontal[y] > 0)
                x0, x1 = int(xs.min()), int(xs.max())
                # Descartar filas puenteada hasta el borde de la hoja.
                if .025 * w < x0 and x1 < .985 * w:
                    mins.append(x0)
                    maxs.append(x1)
        if not mins:
            continue
        left = int(np.percentile(mins, 10))
        right = int(np.percentile(maxs, 90))
        top = int(bands[0].min())
        bottom = int(thin[-1].max())
        if right - left >= w * .60 and bottom - top >= h * .55:
            return left, top, right, bottom
    return None


def detect_bounds(gray):
    h, w = gray.shape
    horizontal, vertical = line_masks(gray)
    bounds = horizontal_table_bounds(gray, h, w)
    if bounds is not None:
        return bounds, horizontal, vertical
    # Camino alternativo: bordes verticales largos + separadores horizontales.
    # Buscar los bordes verticales largos, ignorando los bordes de la hoja.
    x_profile = (vertical > 0).sum(axis=0)
    x_peaks = strongest_peaks(x_profile, h * .36)
    x_peaks = [(x, score) for x, score in x_peaks if .025*w < x < .985*w]
    if len(x_peaks) < 2:
        raise ValueError('No se identificaron ambos bordes verticales de la tabla')
    # La primera y última línea larga son los límites de la grilla.
    left = min(x for x, _ in x_peaks)
    right = max(x for x, _ in x_peaks)
    if right-left < w*.70:
        if right - left < w * 0.6:
            print(
                "ADVERTENCIA: Bordes verticales incorrectos. "
                "Intentando detección alternativa..."
            )

            left, right = fallback_vertical_bounds(gray)

            if right - left < w * 0.6:
                raise ValueError(
                    "No se pudieron recuperar los bordes verticales"
                )

    # Buscar separadores horizontales largos dentro de los bordes.
    band = horizontal[:, left:right+1]
    y_profile = (band > 0).sum(axis=1)
    y_peaks = strongest_peaks(y_profile, (right-left)*.48)
    y_peaks = [(y, score) for y, score in y_peaks if .015*h < y < .995*h]
    if len(y_peaks) < 2:
        raise ValueError('No se encontraron límites horizontales de la tabla')
    top = min(y for y, _ in y_peaks)
    bottom = max(y for y, _ in y_peaks)
    # El borde derecho puede ser discontinuo; recuperarlo de la línea superior
    # completa, que incluye la última columna (2007).
    for yy in range(max(0, top-5), min(h, top+6)):
        xs = np.flatnonzero(horizontal[yy] > 0)
        if len(xs) > w * .55:
            candidate_left, candidate_right = int(xs.min()), int(xs.max())
            if .025*w < candidate_left < .15*w:
                left = min(left, candidate_left)
            if .85*w < candidate_right < .995*w:
                right = max(right, candidate_right)
    if bottom-top < h*.55:
        raise ValueError('La altura detectada es demasiado pequeña')
    return (left, top, right, bottom), horizontal, vertical


def fallback_vertical_bounds(gray):
    """
    Estima los bordes izquierdo y derecho utilizando
    las líneas horizontales de la tabla.
    """
    h, w = gray.shape

    binary = cv2.threshold(
        gray, 0, 255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )[1]

    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (max(50, w // 4), 1)
    )

    horizontal = cv2.morphologyEx(
        binary,
        cv2.MORPH_OPEN,
        kernel
    )

    contours, _ = cv2.findContours(
        horizontal,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    candidates = []

    for contour in contours:
        x, y, cw, ch = cv2.boundingRect(contour)

        if cw >= w * 0.65:
            candidates.append((x, x + cw))

    if not candidates:
        raise ValueError(
            "No se pudieron estimar los bordes de la tabla"
        )

    left = int(np.median([x0 for x0, _ in candidates]))
    right = int(np.median([x1 for _, x1 in candidates]))

    return left, right


def listar_imagenes(carpeta):
    if not carpeta.is_dir():
        return []
    return sorted(x for x in carpeta.iterdir() if x.suffix.lower() in EXTS)


def marcar_angulo(image, angle):
    """Dibuja en azul el ángulo aplicado: texto, línea horizontal de
    referencia, línea inclinada y arco entre ambas."""
    azul = (255, 0, 0)
    h, w = image.shape[:2]
    cv2.putText(image, f'angulo={angle:+.3f} deg', (40, 90),
                cv2.FONT_HERSHEY_SIMPLEX, 1.8, azul, 4, cv2.LINE_AA)
    cx, cy = w // 2, 200
    largo = 350
    cv2.line(image, (cx - largo, cy), (cx + largo, cy), azul, 3, cv2.LINE_AA)
    if abs(angle) >= 0.001:
        rad = np.radians(angle)
        x2 = int(cx + largo * np.cos(rad))
        y2 = int(cy + largo * np.sin(rad))
        cv2.line(image, (cx, cy), (x2, y2), azul, 3, cv2.LINE_AA)
        cv2.ellipse(image, (cx, cy), (220, 220), 0,
                    min(0.0, angle), max(0.0, angle), azul, 3, cv2.LINE_AA)


def rotar_imagen(path, outdir, angle_override=None, debug=False):
    """Endereza una imagen y la guarda en outdir con el mismo nombre."""
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError('No se pudo leer la imagen')
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    angle = detect_angle(gray) if angle_override is None else angle_override
    rotated = rotate_keep_canvas(image, angle)
    outdir.mkdir(parents=True, exist_ok=True)
    target = outdir / path.name
    cv2.imwrite(str(target), rotated)
    if debug:
        DIR_DEBUG.mkdir(exist_ok=True)
        marked = rotated.copy()
        marcar_angulo(marked, angle)
        cv2.imwrite(str(DIR_DEBUG / (path.stem + '_angulo.png')), marked)
    print(f'{path.name}: rotación={angle:+.3f}° -> {target}')
    return target


def validar_relacion_aspecto(bounds, tolerancia):
    """Gate previo al recorte: la relación ancho/alto debe coincidir con la de
    las tablas aprobadas (validadas/). Estricto para todas las páginas."""
    left, top, right, bottom = bounds
    ratio = (right - left) / (bottom - top)
    desvio = abs(ratio - RATIO_REF) / RATIO_REF
    if desvio > tolerancia:
        raise ValueError(
            f'relación de aspecto fuera de rango: {ratio:.4f}, '
            f'esperado {RATIO_REF:.3f} ±{tolerancia:.0%} (desvío {desvio:.1%})'
        )
    return ratio


def recortar_tabla(path, outdir, debug=False, padding=2,
                   top_offset=0, bottom_offset=0, tolerancia=0.02, validar=True):
    """Recorta la tabla de una imagen ya enderezada, conservando el nombre."""
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError('No se pudo leer la imagen')
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    bounds, _, _ = detect_bounds(gray)
    if validar:
        validar_relacion_aspecto(bounds, tolerancia)
    left, top, right, bottom = bounds
    h, w = gray.shape
    x0, y0 = max(0, left-padding), max(0, top-padding+top_offset)
    x1, y1 = min(w, right+padding+1), min(h, bottom+padding+1+bottom_offset)
    if x1 <= x0 or y1 <= y0:
        raise ValueError('Recorte vacío: revisá los offsets')
    outdir.mkdir(parents=True, exist_ok=True)
    target = outdir / path.name
    cv2.imwrite(str(target), image[y0:y1, x0:x1])
    if debug:
        DIR_DEBUG.mkdir(exist_ok=True)
        marked = image.copy()
        cv2.rectangle(marked, (x0, y0), (x1-1, y1-1), (0, 0, 255), 3)
        cv2.imwrite(str(DIR_DEBUG / (path.stem + '_limites.png')), marked)
    print(f'{path.name}: límites={bounds}, recorte={x1-x0}x{y1-y0} -> {target}')


def normalizar_imagen(path, outdir):
    """Ajusta el tamaño del recorte y lo centra sobre un fondo blanco."""
    imagen = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if imagen is None:
        raise ValueError('No se pudo leer la imagen')
    alto, ancho = imagen.shape[:2]
    escala = min(ANCHO_NORMALIZADO / ancho, ALTO_NORMALIZADO / alto)
    ancho_ajustado = max(1, round(ancho * escala))
    alto_ajustado = max(1, round(alto * escala))
    interpolacion = cv2.INTER_AREA if escala <= 1 else cv2.INTER_CUBIC
    ajustada = cv2.resize(imagen, (ancho_ajustado, alto_ajustado),
                          interpolation=interpolacion)
    x = (ANCHO_NORMALIZADO - ancho_ajustado) // 2
    y = (ALTO_NORMALIZADO - alto_ajustado) // 2
    forma = (ALTO_NORMALIZADO, ANCHO_NORMALIZADO) + imagen.shape[2:]
    blanco = 1.0 if np.issubdtype(imagen.dtype, np.floating) else np.iinfo(imagen.dtype).max
    lienzo = np.full(forma, blanco, dtype=imagen.dtype)
    lienzo[y:y + alto_ajustado, x:x + ancho_ajustado] = ajustada
    outdir.mkdir(parents=True, exist_ok=True)
    destino = outdir / path.name
    if not cv2.imwrite(str(destino), lienzo):
        raise ValueError(f'No se pudo guardar la imagen en {destino}')
    print(f'{path.name}: normalizada a {ANCHO_NORMALIZADO}x{ALTO_NORMALIZADO} -> {destino}')


def aplanar_fondo(gray):
    """Fondo de papel uniforme: divide por el fondo estimado del escaneo.

    Dentro de los bloques negros (publicidad) el fondo estimado también es
    negro: allí se conserva el gris original para no invertir el bloque.
    """
    h, w = gray.shape
    lado = max(15, w // 40) | 1
    fondo = cv2.morphologyEx(gray, cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_RECT, (lado, lado)))
    plano = cv2.divide(gray, fondo, scale=255)
    plano[fondo < 128] = gray[fondo < 128]
    return plano


def binarizar_mejorada(gray):
    """Blanco/negro puros: papel blanco y tinta negra definidos."""
    plano = aplanar_fondo(gray)
    mask = cv2.threshold(plano, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]
    return mask, plano


def limpiar_ruido(mask, min_area=AREA_MIN_RUIDO, max_hueco=AREA_MAX_HUECO):
    """Quita el granulado del escaneo y rellena micro-huecos de los bloques."""
    n, etiquetas, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    areas = stats[:, cv2.CC_STAT_AREA]
    conserva = areas >= min_area
    conserva[0] = False
    limpia = np.where(conserva, 255, 0).astype(np.uint8)[etiquetas]
    # Micro-huecos: fondo encerrado y diminuto (grano dentro del negro).
    # Los huecos grandes (celdas, textos blancos de publicidad) se conservan.
    n2, etiquetas2, stats2, _ = cv2.connectedComponentsWithStats(
        cv2.bitwise_not(limpia), 4)
    h, w = mask.shape
    x, y, bw, bh, area = (stats2[:, i] for i in range(5))
    borde = (x == 0) | (y == 0) | (x + bw >= w) | (y + bh >= h)
    hueco = (~borde) & (area <= max_hueco)
    hueco[0] = False
    relleno = np.where(hueco, 255, 0).astype(np.uint8)[etiquetas2]
    return np.maximum(limpia, relleno)


def reconstruir_textos(mask):
    """Reconecta los trazos cortados por el escaneo sin engordar caracteres."""
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((2, 2), np.uint8))


def mascara_lineas(mask, horizontal, gap, largo=None):
    """Separadores largos de la grilla, puenteando los cortes del escaneo."""
    h, w = mask.shape
    if largo is None:
        largo = max(35, (w // 25) if horizontal else (h // 28))
    cierre = (gap, 1) if horizontal else (1, gap)
    apertura = (largo, 1) if horizontal else (1, largo)
    cerrada = cv2.morphologyEx(mask, cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_RECT, cierre)) if gap else mask
    return cv2.morphologyEx(cerrada, cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, apertura))


def bandas_separadores(perfil, umbral, max_grosor):
    """Bandas finas de líneas: (centro, grosor, cobertura máxima)."""
    bandas = groups(np.flatnonzero(perfil >= umbral))
    return [(int(round(g.mean())), len(g), float(perfil[g].max()))
            for g in bandas if len(g) <= max_grosor]


def paso_reticula(perfil, lo=20, hi=150):
    """Paso de la retícula: desplazamiento que maximiza la autocorrelación.

    Usa el perfil continuo (no los centros candidatos) para que los trazos
    de texto, que repiten el mismo paso que las líneas, no lo falseen.
    """
    perfil = perfil.astype(float)
    perfil = perfil - perfil.mean()
    scores = {}
    for s in range(lo, hi + 1):
        scores[s] = float(np.dot(perfil[:-s], perfil[s:])) / (len(perfil) - s)
    maximo = max(scores.values())
    # El menor desplazamiento con autocorrelación casi máxima: el paso
    # fundamental, no un armónico (que duplicaría el paso y rayaría el texto).
    paso = min(s for s in scores if scores[s] >= .95 * maximo)
    # Interpolación parabólica: el paso real es fraccionario y el error debe
    # no acumularse a lo largo de la tabla.
    if lo < paso < hi:
        a, b, c = scores[paso - 1], scores[paso], scores[paso + 1]
        denominador = a - 2 * b + c
        if denominador < 0:
            paso += 0.5 * (a - c) / denominador
    return float(paso)


def fusionar(centros, tol):
    """Une candidatos a distancia <= tol (una misma línea partida)."""
    fusion = []
    for c in sorted(centros):
        if fusion and c - fusion[-1] <= tol:
            fusion[-1] = (fusion[-1] + c) // 2
        else:
            fusion.append(c)
    return fusion


def reticula(centros, extremos, paso):
    """Ajusta la retícula regular de la grilla.

    Los candidatos espurios (trazos de texto) quedan fuera de fase y se
    descartan; los separadores perdidos por el escaneo se completan en los
    huecos de la retícula. No se agregan filas/columnas fuera de los extremos.
    """
    centros = sorted(centros)
    if paso is None or len(centros) < 3:
        return sorted(set(centros) | set(extremos))
    fases = np.mod(centros, paso)
    angulos = fases / paso * 2 * np.pi
    fase = float(np.angle(np.mean(np.exp(1j * angulos)))) / (2 * np.pi) * paso % paso

    def desvio(c):
        d = (c - fase) % paso
        return min(d, paso - d)

    ajustados = [c for c in centros if desvio(c) <= 6]
    if not ajustados:
        return sorted(set(centros) | set(extremos))
    if len(ajustados) >= 3:
        # Regresión centro = fase + k * paso: afina el paso fraccionario y
        # evita que el error se acumule a lo largo de la tabla.
        ks = np.round((np.asarray(ajustados) - fase) / paso)
        paso, fase = (float(v) for v in np.polyfit(ks, ajustados, 1))
    k0 = int(round((ajustados[0] - fase) / paso))
    k1 = int(round((ajustados[-1] - fase) / paso))
    salida = []
    for k in range(k0, k1 + 1):
        pos = fase + k * paso
        cercano = min(ajustados, key=lambda c: abs(c - pos))
        salida.append(int(round(cercano if abs(cercano - pos) <= 3 else pos)))
    return fusionar(sorted(set(salida) | set(extremos)), 6)


def bloques_publicidad(mask):
    """Rectángulos de los bloques negros sólidos (publicidad, encabezados).

    La apertura con un núcleo cuadrado grande solo sobrevive en zonas macizas:
    ni la grilla ni los textos la pasan. Sus bounding boxes marcan dónde pegar
    el original limpio para que ninguna línea redibujada cruce la publicidad.
    """
    h, w = mask.shape
    lado = max(15, w // 100) | 1
    nucleo = cv2.morphologyEx(mask, cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (lado, lado)))
    n, _, stats, _ = cv2.connectedComponentsWithStats(nucleo, 8)
    bloques = []
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < AREA_MIN_PUBLICIDAD:
            continue
        x, y, bw, bh = (int(v) for v in stats[i, :4])
        margen = lado // 2
        x0, y0 = max(0, x - margen), max(0, y - margen)
        x1, y1 = min(w, x + bw + margen), min(h, y + bh + margen)
        bloques.append((x0, y0, x1 - x0, y1 - y0))
    return bloques


def reconstruir_grilla(mask, plano):
    """Redibuja rectas las filas y columnas detectadas, sin inventar ninguna.

    Las horizontales del escaneo son tenues: se detectan sobre el fondo
    aplanado con umbral permisivo; las verticales, sobre la máscara limpia.
    Cada separador se limpia de su versión degradada (solo donde había
    trazos) y se repinta como una línea recta de ~3 px en la zona libre:
    fuera de los bloques macizos y de los recuadros blancos de publicidad,
    que no reciben líneas. Al final se pegan los bloques de publicidad.
    """
    h, w = mask.shape
    tenue = np.where(plano < 200, 255, 0).astype(np.uint8)
    horiz = mascara_lineas(tenue, True, max(15, w // 80))
    vert = mascara_lineas(mask, False, 0)
    vert_tenue = mascara_lineas(tenue, False, max(9, h // 300))
    perfil_h = (horiz > 0).sum(axis=1)
    perfil_v = (vert > 0).sum(axis=0)
    # Filas macizas (encabezado, publicidad): la grilla no las raya, para no
    # cortar los textos blancos sobre negro.
    macizas = (cv2.morphologyEx(mask, cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (max(150, w // 14), 1))) > 0
        ).sum(axis=1) >= max(150, w // 14)
    centros_h = [c for c, gr, _ in bandas_separadores(perfil_h, w * .6, 6) if gr >= 2]
    filas = reticula(centros_h,
                     [c for c, _, _ in bandas_separadores(perfil_h, w * .9, 10)],
                     paso_reticula(perfil_h, 25, 60))
    # Una columna de la grilla cruza la mayoría de los separadores: eso
    # descarta trazos de texto y módulos de QR que solo viven en el medio.
    # Trazos verticales de al menos media fila: los caracteres (~20 px) y los
    # módulos de QR no los alcanzan; las columnas de la grilla sí.
    vert_largas = cv2.morphologyEx(vert_tenue, cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(60, h // 50))))
    cand_v = []
    for c, _, _ in bandas_separadores((vert_tenue > 0).sum(axis=0), h * .4, 8):
        cruces = sum(vert_largas[max(0, y - 2):y + 3, c].any() for y in filas)
        if cruces >= len(filas) * .5:
            cand_v.append(c)
    extremos_v = [c for c, _, _ in bandas_separadores(perfil_v, h * .75, 10)]
    # Bordes laterales: extremos de las horizontales del cuerpo (la mediana
    # ignora el pie MODELO y los bloques, que llegan al borde de la hoja).
    # Con un tramo mínimo más corto se recupera el último segmento de cada
    # horizontal (el borde derecho), que el kernel de detección descarta.
    horiz_ext = mascara_lineas(tenue, True, max(15, w // 80),
                               largo=max(35, w // 30))
    mins, maxs = [], []
    for y, _, _ in bandas_separadores(perfil_h, w * .6, 6):
        if macizas[y]:
            continue
        xs = np.flatnonzero(horiz_ext[y] > 0)
        if len(xs):
            mins.append(int(xs.min()))
            maxs.append(int(xs.max()))
    if len(mins) >= 5:
        extremos_v += [int(np.median(mins)), int(np.median(maxs))]
    elif cand_v:
        extremos_v += [min(cand_v), max(cand_v)]
    bordes = []
    for e in sorted(extremos_v):
        if not bordes or e - bordes[-1] > 15:
            bordes.append(e)
    extremos_v = bordes
    # Los bordes entran como extremos, no como candidatos: si no, la retícula
    # rellenaría la columna ancha de modelos con columnas inventadas.
    cand_v = [c for c in cand_v
              if all(abs(c - e) > 5 for e in extremos_v)]
    columnas = reticula(cand_v, extremos_v, paso_reticula(perfil_v, 40, 150))
    if len(filas) < 20:
        raise ValueError('No se detectó la grilla de la tabla')
    # Si las verticales no se recuperan con confianza (escaneo muy degradado),
    # se conservan las originales en vez de inventar una grilla.
    if not 12 <= len(columnas) <= 30:
        columnas = []
    top, bottom = filas[0], filas[-1]
    if columnas:
        left, right = columnas[0], columnas[-1]
    elif mins:
        left, right = int(np.median(mins)), int(np.median(maxs))
    else:
        left, right = 0, w - 1
    compuerta_h = cv2.dilate(horiz, np.ones((9, 9), np.uint8)) > 0
    compuerta_v = cv2.dilate(vert_tenue, np.ones((9, 9), np.uint8)) > 0
    compuerta_v[macizas] = False
    # Recuadros blancos de publicidad (QR, avisos): huecos grandes y macizos
    # de fondo; la grilla no debe rayarlos.
    libre = np.broadcast_to(~macizas[:, None], (h, w)).copy()
    n_h, _, st_h, _ = cv2.connectedComponentsWithStats(cv2.bitwise_not(mask), 4)
    for i in range(1, n_h):
        x, y, bw, bh, area = st_h[i]
        if (x > 0 and y > 0 and x + bw < w and y + bh < h
                and area >= w * h * .008 and area >= bw * bh * .5):
            libre[y:y + bh, x:x + bw] = False
    salida = mask.copy()
    for yc in filas:
        y0, y1 = max(0, yc - 3), min(h, yc + 4)
        zona = compuerta_h[y0:y1, left:right + 1] & libre[y0:y1, left:right + 1]
        salida[y0:y1, left:right + 1][zona] = 0
        salida[yc - 1:yc + 2, left:right + 1][
            libre[yc - 1:yc + 2, left:right + 1]] = 255
    for xc in columnas:
        x0, x1 = max(0, xc - 3), min(w, xc + 4)
        zona = compuerta_v[top:bottom + 1, x0:x1] & libre[top:bottom + 1, x0:x1]
        salida[top:bottom + 1, x0:x1][zona] = 0
        salida[top:bottom + 1, xc - 1:xc + 2][
            libre[top:bottom + 1, xc - 1:xc + 2]] = 255
    for x, y, bw, bh in bloques_publicidad(mask):
        # Dentro del bloque el texto es grueso: se puede limpiar más fuerte.
        salida[y:y + bh, x:x + bw] = limpiar_ruido(
            mask[y:y + bh, x:x + bw], AREA_MIN_RUIDO_PUBLICIDAD)
    return salida, filas, columnas


def mejorar_imagen(path, outdir, debug=False):
    """Limpia y reconstruye una imagen normalizada; la guarda en outdir."""
    gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise ValueError('No se pudo leer la imagen')
    mask, plano = binarizar_mejorada(gray)
    limpia = reconstruir_textos(limpiar_ruido(mask))
    salida, filas, columnas = reconstruir_grilla(limpia, plano)
    outdir.mkdir(parents=True, exist_ok=True)
    target = outdir / path.name
    cv2.imwrite(str(target), cv2.bitwise_not(salida))
    if debug:
        DIR_DEBUG.mkdir(exist_ok=True)
        marcado = cv2.cvtColor(cv2.bitwise_not(salida), cv2.COLOR_GRAY2BGR)
        for yc in filas:
            cv2.line(marcado, (0, yc), (marcado.shape[1] - 1, yc), (0, 0, 255), 1)
        for xc in columnas:
            cv2.line(marcado, (xc, 0), (xc, marcado.shape[0] - 1), (0, 0, 255), 1)
        cv2.imwrite(str(DIR_DEBUG / (path.stem + '_grilla.png')), marcado)
    print(f'{path.name}: grilla={len(filas)} filas x {len(columnas)} columnas -> {target}')
    return target


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('accion', choices=['rotar', 'recortar', 'ambos', 'normalizar', 'mejorar'],
                   help='rotar: imagenes/ -> rotadas/; recortar: rotadas/ -> recortadas/; '
                        'ambos: rotar y recortar; normalizar: recortadas/ -> normalizadas/; '
                        'mejorar: normalizadas/ -> validadas/')
    p.add_argument('--debug', action='store_true',
                   help='Guardar diagnósticos en debug/ (rectángulo de recorte, ángulo de rotación en azul y grilla de mejorar)')
    p.add_argument('--angle', type=float, help='Ángulo manual en grados (rotar/ambos); omitir para autodetección')
    p.add_argument('--padding', type=int, default=2, help='Margen alrededor de la tabla en píxeles')
    p.add_argument('--top-offset', type=int, default=0, help='Ajuste manual del borde superior en píxeles')
    p.add_argument('--bottom-offset', type=int, default=0, help='Ajuste manual del borde inferior en píxeles')
    p.add_argument('--tolerancia', type=float, default=0.02,
                   help='Tolerancia relativa de la relación de aspecto (default 0.02 = ±2%%)')
    p.add_argument('--sin-validar', action='store_true', help='Saltear la validación de relación de aspecto')
    args = p.parse_args()
    if args.angle is not None and args.accion == 'recortar':
        print('ADVERTENCIA: --angle se ignora en recortar; las imágenes de rotadas/ ya están enderezadas')
    errors = 0
    if args.accion == 'normalizar':
        paths = listar_imagenes(DIR_RECORTADAS)
        if not paths:
            p.error('No hay imágenes en recortadas/, ejecutá primero: python preparar.py recortar')
        for path in paths:
            try:
                normalizar_imagen(path, DIR_NORMALIZADAS)
            except Exception as exc:
                errors += 1
                print(f'ERROR {path.name}: {exc}')
    elif args.accion == 'mejorar':
        paths = listar_imagenes(DIR_NORMALIZADAS)
        if not paths:
            p.error('No hay imágenes en normalizadas/, ejecutá primero: python preparar.py normalizar')
        for path in paths:
            try:
                mejorar_imagen(path, DIR_VALIDADAS, args.debug)
            except Exception as exc:
                errors += 1
                print(f'ERROR {path.name}: {exc}')
    elif args.accion == 'recortar':
        paths = listar_imagenes(DIR_ROTADAS)
        if not paths:
            p.error('No hay imágenes en rotadas/, ejecutá primero: python preparar.py rotar')
        for path in paths:
            try:
                recortar_tabla(path, DIR_RECORTADAS, args.debug, args.padding,
                               args.top_offset, args.bottom_offset,
                               args.tolerancia, not args.sin_validar)
            except Exception as exc:
                errors += 1
                print(f'ERROR {path.name}: {exc}')
    else:
        paths = listar_imagenes(DIR_IMAGENES)
        if not paths:
            p.error(f'No se encontraron imágenes en {DIR_IMAGENES}/')
        for path in paths:
            try:
                rotada = rotar_imagen(path, DIR_ROTADAS, args.angle, args.debug)
                if args.accion == 'ambos':
                    recortar_tabla(rotada, DIR_RECORTADAS, args.debug, args.padding,
                                   args.top_offset, args.bottom_offset,
                                   args.tolerancia, not args.sin_validar)
            except Exception as exc:
                errors += 1
                print(f'ERROR {path.name}: {exc}')
    if errors:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
