# Perfiles de detalle 0.1.1

| Perfil | Tiempo (ms) | PSNR ↑ | SSIM ↑ | LPIPS ↓ |
|---|---:|---:|---:|---:|
| Portrait anterior | 39,5 | 30,67 | 0,8865 | 0,1455 |
| Portrait detalle | 143,8 | 29,31 | 0,8687 | 0,1184 |
| x4plus en retratos | 3008,4 | 25,08 | 0,7959 | 0,1872 |
| Anime anterior | 39,4 | 30,40 | 0,8608 | 0,1733 |
| Anime detalle nuevo | 145,1 | 29,69 | 0,8483 | 0,1425 |
| x4plus anime | 703,6 | 26,29 | 0,8053 | 0,1888 |
| Photo anterior | 102,1 | 27,06 | 0,7269 | 0,3698 |
| Photo detalle | 206,5 | 26,27 | 0,7187 | 0,2397 |
| x4plus en fotos | 3008,4 | 24,63 | 0,6824 | 0,2365 |

Los perfiles 0.1.1 mezclan Portrait, AnimeRefined o Photo de 0.1.0 con SPAN-JPEG al 61 %, 74 % o 70 %, respectivamente. Se realza la luminancia respecto a una media local de 5 × 5 y se limita la corrección a ±0,042 en una escala de 0 a 1. Se reutilizan las redes entrenadas. La mejora perceptual puede acentuar ruido y textura artificial.

Se compararon 100 retratos LFW, 100 muestras de anime y 80 fotos DIV2K a 4×. Se repitieron los conjuntos de pruebas anteriores. En cada grupo la mitad recibió JPEG 75 adicional. Una distancia LPIPS menor indica mayor similitud perceptual. PSNR y SSIM disminuyeron respecto a los perfiles anteriores. El contraste medio de bordes subió 13 %, 18 % y 27 %, respectivamente. El error medio en zonas lisas también aumentó, de 2,02 a 3,12 en retratos, 1,60 a 2,96 en anime y 3,12 a 4,11 en fotos sobre 255. Para este cálculo se usó la magnitud Sobel 3 × 3 sobre gris con umbral superior a 100 en bordes e inferior a 8 en superficies lisas de la referencia. Se omitieron cuatro recortes con menos de diez píxeles de borde.

Tiempo medido por separado en Radeon integrada del Ryzen 7 5700G con DirectML FP16, 512 × 256 a 2048 × 1024, mediana de siete pasadas tras un calentamiento, sin bloques ni carga y guardado. Las cifras del visor pueden variar con el tamaño de bloque y el arranque del motor.

Para reconstruir los grafos usa Python con onnx 1.23.2 y ejecuta python tools/build_detail.py baseline destination. Cada raíz debe tener las carpetas models y fp16 con las redes de partida en precisión completa y media. La inferencia sigue funcionando sin Python. Para medir velocidad ejecuta .\benchmarks\MeasureDetail.ps1 -Baseline baseline con benchmark.exe compilado en release. Los CSV detail-* contienen las mediciones. Consulta PROFILES.md y RESULTS.md para las fuentes.
