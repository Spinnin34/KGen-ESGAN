# Anime 4× en Radeon

| Modelo | ms | PSNR ↑ | SSIM ↑ | LPIPS ↓ |
|---|---:|---:|---:|---:|
| AnimeVideo v3 | 107,94 | 29,0117 | 0,8539 | 0,1991 |
| AnimeDetail | 45,94 | 30,2617 | 0,8574 | 0,1733 |
| AnimeLite | 46,78 | 30,2620 | 0,8570 | 0,1890 |
| Anime 6B | 725,38 | 26,2879 | 0,8053 | 0,1888 |
| SPAN-JPEG | — | 29,1621 | 0,8466 | 0,1513 |
| Photo | — | 30,4780 | 0,8571 | 0,2184 |

Se usaron 3.442 recortes de Hayao y Shinkai para entrenar, 24 de Paprika para validar y 100 de SummerWar para probar. En la prueba se redujeron imágenes de 256 × 256 a 64 × 64 por área y se aplicó JPEG 75 a la mitad. Son fotogramas de una colección, con posible similitud entre escenas. No se midió la estabilidad temporal en vídeo.

En JPEG 75, AnimeDetail mejora el PSNR de AnimeVideo de 28,61 a 29,07 dB y LPIPS de 0,2292 a 0,2268, aunque SSIM cae de 0,8358 a 0,8283. En los 100 ejemplos, el error absoluto medio de luminancia en contornos Canny (60 y 120) baja de 11,40 a 9,59 con Detail y a 9,14 con Lite. El realce puede crear halos. SPAN conserva ventaja en LPIPS y Photo en PSNR.

Velocidad en la Radeon integrada del Ryzen 7 5700G con DirectML FP16, 512 × 256 a 2048 × 1024. Mediana de 21 inferencias en tres procesos, con un calentamiento por proceso y entrenamiento simultáneo en CPU. Se excluyen carga, lectura y guardado. El percentil 95 fue de 51,88 ms en Detail, 55,68 en Lite y 113,20 en AnimeVideo.

AnimeEco usa Lite por bloques de 256 con margen de seis píxeles. Tardó 50,01 ms y su pico de memoria fue de 124,4 MiB frente a 151,7 MiB de Lite y 153,4 de AnimeVideo. Son medianas de los picos del conjunto de trabajo del proceso, sin medir la memoria de GPU ni los vatios. Los pesos FP16 de Lite o Detail ocupan 105.225 bytes frente a 1.246.487 de AnimeVideo.

## Reproducción

Ejecuta .\benchmarks\MeasureAnime.ps1 desde PowerShell. Los CSV con el nombre de cada red contienen las métricas por muestra. El registro anime-before.csv excluye la conversión final a bytes y no sirve para comparar tiempos directamente con el nuevo motor. El cambio a escritura directa de RGB8 redujo el pico de Lite de 193,8 a 151,7 MiB. Se verificaron 400 salidas idénticas antes y después.

[Datos de AnimeGAN en Kaggle](https://www.kaggle.com/datasets/dysonsphere90/animegan). Las carpetas style se separaron por colección. Consulta los derechos de los materiales antes de redistribuir. Los ejemplos se incluyen para comparación local. La preparación de pares y la evaluación usaron Python. La aplicación y el entrenador usan Rust.
