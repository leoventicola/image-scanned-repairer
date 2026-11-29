# AGENTS.md

## Proyecto
Recortador de tablas: endereza páginas escaneadas y recorta la tabla
de precios usando OpenCV (sin OCR ni APIs externas). Todo el código, comentarios
y mensajes de usuario están en español; mantener ese idioma.

## Entorno
- Python 3.12 con venv local: usar `.venv/bin/python` (no el python del sistema).
- Dependencias: `requirements.txt` (opencv-python >=4.8,<5; numpy >=1.24,<3).
- Instalar: `.venv/bin/pip install -r requirements.txt`
- Repositorio git con commits; las carpetas de datos se trackean solo mediante
  sus `.gitignore` internos (el contenido gráfico no se commitea).

## Ejecución
La acción es un argumento posicional; las carpetas son fijas (relativas al
directorio de trabajo) y los nombres de archivo se conservan en cada paso:

    .venv/bin/python preparar.py rotar      # imagenes/ -> rotadas/
    .venv/bin/python preparar.py recortar   # rotadas/ -> recortadas/
    .venv/bin/python preparar.py normalizar # recortadas/ -> normalizadas/
    .venv/bin/python preparar.py mejorar    # normalizadas/ -> validadas/
    .venv/bin/python preparar.py ambos --debug  # rotar + recortar

Opciones: `--angle` (ángulo manual, solo rotar/ambos; se ignora con advertencia
en recortar), `--padding`, `--top-offset`, `--bottom-offset`, `--debug`
(guarda en `debug/`: `<stem>_limites.png` con el rectángulo de recorte,
`<stem>_angulo.png` con el ángulo de rotación marcado en azul y
`<stem>_grilla.png` con la grilla detectada por `mejorar` en rojo),
`--tolerancia` (tolerancia relativa del gate de aspecto, default 0.02 = ±2%)
y `--sin-validar` (saltea el gate).

## Validación de relación de aspecto
- `validar_relacion_aspecto` corre en `recortar_tabla` después de
  `detect_bounds` y antes de cortar/escribir: relación ancho/alto de los
  límites detectados contra `RATIO_REF = 0.690` (mediana de las tablas
  aprobadas, rango 0.6889-0.6919). Constante fija: `validadas/` ahora también
  recibe las salidas de `mejorar`.
- Gate estricto para todas las páginas, sin exenciones. Fuera de tolerancia:
  `ValueError`, no se escribe el recorte, `main()` reporta `ERROR` y continúa
  (código de salida 1).
- Para que el gate sea satisfacible, el recorte es el rectángulo completo de la
  tabla hasta el pie MODELO: la publicidad de pie o intercalada queda dentro
  del recorte (no se corta). Política decidida tras el caso 005, donde el corte
  de publicidad perdía la última fila y la exención del gate lo dejaba pasar.
- `validadas/` — salidas de `mejorar` (sobrescribe todo, incluido el trabajo
  manual previo); históricamente fuente de `RATIO_REF`.

## Estructura de carpetas
- `imagenes/` — escaneos de entrada (no modificar ni borrar).
- `rotadas/` — imágenes enderezadas; salida de `rotar`, entrada de `recortar`.
- `recortadas/` — tablas recortadas; entrada de `normalizar`.
- `normalizadas/` — salidas de `normalizar` (lienzo canónico uniforme);
  entrada de `mejorar`.
- `debug/` — diagnósticos: `<stem>_limites.png` (rectángulo de recorte),
  `<stem>_angulo.png` (ángulo aplicado en azul: texto, línea horizontal de
  referencia, línea inclinada y arco) y `<stem>_grilla.png` (grilla de
  `mejorar` en rojo).
- `validadas/` — salidas de `mejorar`: blanco/negro limpios, mismo lienzo
  2070 × 3000 y mismo nombre.
- `tablas/` — salidas del flujo antiguo (legacy, no se usa ni se borra).
- `preparar.py` — script único (CLI + pipeline).

## Pipeline (orden de funciones)
- `rotar_imagen`: detect_angle → rotate_keep_canvas → guarda en `rotadas/` con
  el mismo nombre; con `--debug` guarda además la guía de ángulo en azul
  (`marcar_angulo`).
- `recortar_tabla`: detect_bounds (con fallback_vertical_bounds) → gate de
  aspecto → recorte con padding/offsets → guarda en `recortadas/`.
- `normalizar_imagen`: lienzo canónico uniforme sobre las recortadas.
- `mejorar_imagen`: binarizar_mejorada (aplanar_fondo + Otsu) → limpiar_ruido →
  reconstruir_textos → reconstruir_grilla → guarda en `validadas/`.
- `ambos` procesa imagen por imagen: rotar → guardar → recortar lo guardado.

Detalles de `mejorar`:
- `aplanar_fondo`: cierre morfológico grande estima el fondo grisáceo; dividir
  por él deja el papel blanco. Dentro de bloques negros (fondo estimado negro)
  se conserva el gris original para no invertir la publicidad.
- `limpiar_ruido`: elimina componentes de tinta < `AREA_MIN_RUIDO` (granulado) y
  rellena huecos de fondo < `AREA_MAX_HUECO` (micro-huecos del negro). Dentro de
  los bloques de publicidad se usa `AREA_MIN_RUIDO_PUBLICIDAD` (texto grueso).
- `reconstruir_textos`: cierre 2×2 para reconectar trazos cortados.
- `reconstruir_grilla`: horizontales sobre el fondo aplanado con umbral
  permisivo (<200), verticales sobre la máscara limpia; candidatos = bandas
  finas; `reticula` ajusta paso (autocorrelación, `paso_reticula`) y fase,
  descarta espurios y completa huecos sin salir de los extremos. Cada
  separador se limpia de su versión degradada y se repinta recto (~3 px) solo
  en zona `libre` (fuera de filas macizas y recuadros blancos de publicidad).
  Los bloques negros (`bloques_publicidad`) se pegan al final. Si las
  verticales no se recuperan con confianza (12-30 columnas), se conservan las
  originales (`columnas = []`) en vez de inventar grilla.

Detalles de detección:
- `detect_angle`: consenso de `angulos_por_banda` (concentración de tinta por
  cizalla en tres bandas verticales de la página, búsqueda gruesa ±5° y fina
  ±0.25°); si las tres bandas coinciden dentro de 0.15° usa su mediana, si no
  cae a `detectar_angulo_hough` (HoughLinesP sobre máscara horizontal, mediana
  ponderada por longitud, ±5°, ignora < 0.08°).
- `rotate_keep_canvas`: expande el lienzo para no perder contenido, fondo
  blanco, interpolación cúbica.
- `line_masks`: cierre horizontal previo (gap ~w/60) para puentear los trazos
  discontinuos del escaneo antes de la apertura morfológica.
- `detect_bounds`: intenta primero `horizontal_table_bounds`; si falla, usa el
  camino alternativo de bordes verticales + `fallback_vertical_bounds`.
- `horizontal_table_bounds`: prueba cierres horizontales crecientes
  (w/60, w/32, w/20) hasta recuperar ≥20 bandas finas de filas anchas (>70% del
  ancho). Rectángulo completo hasta el pie MODELO: las bandas gruesas (>80
  filas: publicidad o ruido de escaneo tenue) no aportan bordes laterales ni el
  inferior; la primera banda aporta el borde superior y la última banda fina el
  inferior. Bordes laterales: percentil 10 de los mínimos y 90 de los máximos
  por fila, descartando filas puenteadas hasta el borde de la hoja. Exige
  ancho ≥60% y alto ≥55% de la página.

## Convenciones
- Estilo funcional: funciones pequeñas, sin clases; snake_case.
- Errores por imagen: `raise ValueError` con mensaje en español; `main()` los
  captura, imprime `ERROR <archivo>: ...` y termina con código 1 si hubo fallos
  (pero continúa procesando el resto).
- `recortar` sin imágenes en `rotadas/` es un error de CLI: pide ejecutar
  `rotar` primero. `mejorar` sin imágenes en `normalizadas/` pide ejecutar
  `normalizar` primero.
- Rutas con `pathlib.Path`; extensiones válidas en la constante `EXTS`
  (.png, .jpg, .jpeg, .tif, .tiff, .webp); carpetas en constantes `DIR_*`.
- Parámetros de detección son heurísticos (fracciones de w/h); al ajustarlos,
  verificar con `--debug` sobre varias imágenes de `imagenes/`.
