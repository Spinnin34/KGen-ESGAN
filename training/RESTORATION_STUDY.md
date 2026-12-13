# Estudio de restauración y ajuste de modelos

## Objetivo

Este estudio conserva `RealESRGAN_x4plus` y `RealESRGAN_x4plus_anime_6B` como referencias de calidad. La ronda actual los ajusta con degradaciones sintéticas de varios pasos para que aprendan a recuperar detalle y a retirar ruido, desenfoque y bloques JPEG. Los perfiles se mantendrán separados para fotografías y anime. El ajuste parte de los pesos oficiales; no es entrenamiento desde cero.

Real-ESRGAN destaca por modelar degradaciones de alto orden: combina filtros de desenfoque, varios cambios de tamaño, ruido y compresión JPEG. Esa es una mejora importante respecto a los pares limpios reducidos que dominaron las rondas compactas anteriores. [Artículo Real-ESRGAN](https://arxiv.org/abs/2107.10833) · [Implementación oficial](https://github.com/xinntao/Real-ESRGAN).

SwinIR confirma que superresolución, eliminación de ruido y reducción de artefactos JPEG se deben evaluar como tareas de restauración relacionadas. Su atención por ventanas tiene un coste mayor; por eso esta ronda conserva las redes convolucionales RRDB ya compatibles con la aplicación y mejora primero los datos y la calibración. [Artículo SwinIR](https://arxiv.org/abs/2108.10257) · [Código oficial](https://github.com/JingyunLiang/SwinIR).

## Equipo y cómo interpretar los tiempos

El entrenamiento de esta sesión corre en CPU con seis hilos: el binario de entrenamiento del proyecto usa LibTorch CPU y esta máquina no expone CUDA/NVIDIA. Las latencias de inferencia sí se miden en la Radeon integrada del Ryzen 7 5700G con DirectML, el mismo backend para todos los ONNX de cada comparación. Son tiempos de inferencia por imagen pequeña (entrada 64 × 64, salida 256 × 256), sin lectura ni escritura. No representan el tiempo de una imagen grande ni una prueba en CUDA; el uso de mosaicos puede cambiar mucho el resultado.

## Investigación reciente y decisión de arquitectura

La literatura de ICCV 2025 apunta a dos problemas que coinciden con las muestras fallidas de este proyecto. LightBSR aprende una representación explícita de la degradación para adaptar la restauración y mantener una red ligera; su [artículo](https://openaccess.thecvf.com/content/ICCV2025/papers/Yuan_LightBSR_Towards_Lightweight_Blind_Super-Resolution_via_Discriminative_Implicit_Degradation_Representation_ICCV_2025_paper.pdf) y [código oficial](https://github.com/MJ-NCEPU/LightBSR) se revisaron. TFD propone detectar ruido en las características y filtrarlo combinando pistas espaciales y de frecuencia; véanse su [artículo](https://openaccess.thecvf.com/content/ICCV2025/papers/Wang_Not_All_Degradations_Are_Equal_A_Targeted_Feature_Denoising_Framework_ICCV_2025_paper.pdf) y [repositorio oficial](https://github.com/Dreamzz5/TFD).

El entrenador Rust actual sólo implementa las familias RRDB y SRVGG y no incorpora esas compuertas de ruido/degradación. La ronda documentada probó una corrección compatible: enseñar varios niveles de ruido, desenfoque y JPEG a la red compacta existente, con pesos perceptual/adversarial menores para evitar grano falso. No se afirma que esto reproduzca LightBSR o TFD; una arquitectura degradación-condicional y un banco de fotos reales serían el siguiente paso de investigación, porque los ajustes probados no superaron el umbral visual y perceptual.

## Problemas observados en la ronda anterior

- Los perfiles KGen compactos aprendieron principalmente a ampliar pares ya reducidos. Sus configuraciones no exponían el generador a ruido y doble compresión suficientes.
- Las pérdidas se apoyaban casi sólo en L1 y un realce fijo. Eso mejora fidelidad de píxel en algunos pares, pero no garantiza textura natural ni una buena limpieza de JPEG.
- `KGen-Photo_x4` es muy rápido y tiene mejor PSNR en el holdout de fotos, pero su LPIPS es peor que Real-ESRGAN x4plus. Esto coincide con la diferencia perceptual que reportas.
- `KGen-AnimeRefined_x4` mejora PSNR y SSIM respecto a `RealESRGAN_x4plus_anime_6B` en esta colección; el resultado visual no se decide con una sola métrica, y la prueba no representa todo el anime.

## Referencias medidas antes del ajuste

### Fotos: 80 pares de holdout, salida x4

Medición ya recogida en DirectML sobre la Radeon integrada del Ryzen 7 5700G, entrada de 512 × 256 y salida de 2048 × 1024. El tiempo es la mediana tras calentamiento, sin lectura ni guardado. **LPIPS más bajo es mejor**; PSNR y SSIM más altos indican mayor coincidencia con la referencia.

| Modelo | PSNR ↑ | SSIM Y ↑ | LPIPS Alex ↓ | DirectML ms ↓ |
|---|---:|---:|---:|---:|
| RealESRGAN x4plus FP32 | 24.638 | 0.6825 | **0.2366** | 299.42 |
| RealESRGAN x4plus FP16 | 24.632 | 0.6824 | **0.2365** | 152.51 |
| KGen Photo FP32 | **27.062** | **0.7269** | 0.3697 | 11.11 |
| KGen Photo FP16 | 27.061 | 0.7269 | 0.3698 | **8.47** |
| KGen Photo Detail | 26.273 | 0.7187 | 0.2397 | 18.05 |
| KGen Fusion FP32 | 26.291 | 0.7227 | 0.2648 | 23.62 |
| SPAN JPEG | 25.661 | 0.7107 | 0.2445 | 11.65 |

Esta tanda antigua y la prueba controlada de abajo usan conjuntos y preparaciones distintos; no mezcles sus cifras. En esta tabla KGen Photo sale peor en LPIPS, aunque sea mucho más rápido. Por eso añadí una batería con degradaciones controladas que permite localizar con más precisión cuándo aparece la diferencia visual.

### Fotos: degradaciones controladas, 24 imágenes x4

Se generaron cinco entradas desde las mismas referencias HR reservadas: bicúbica, ruido gaussiano σ=4, JPEG Q45, desenfoque σ=0,8 + ruido σ=3 + JPEG Q65, y ruido σ=8 + JPEG Q45. La entrada es 64 × 64 y la salida 256 × 256; inferencia FP32 por DirectML en la Radeon integrada. Mediana tras excluir el primer cuadro de calentamiento.

| Degradación | Modelo | PSNR ↑ | SSIM Y ↑ | LPIPS Alex ↓ | ms ↓ |
|---|---|---:|---:|---:|---:|
| Bicúbica | RealESRGAN x4plus | 24.228 | 0.6664 | 0.2340 | 322.39 |
| Bicúbica | KGen Photo | **25.628** | **0.7173** | **0.1673** | **27.71** |
| Ruido σ=4 | RealESRGAN x4plus | 24.198 | 0.6557 | **0.2347** | 317.17 |
| Ruido σ=4 | KGen Photo | **24.910** | **0.6693** | 0.2491 | **28.04** |
| JPEG Q45 | RealESRGAN x4plus | 23.273 | 0.6059 | **0.2820** | 322.03 |
| JPEG Q45 | KGen Photo | **24.069** | **0.6220** | 0.3043 | **27.29** |
| Desenfoque + ruido + JPEG Q65 | RealESRGAN x4plus | 24.106 | 0.6265 | **0.2631** | 316.76 |
| Desenfoque + ruido + JPEG Q65 | KGen Photo | **24.971** | **0.6540** | 0.2893 | **28.28** |
| Ruido σ=8 + JPEG Q45 | RealESRGAN x4plus | 23.252 | **0.5996** | **0.2864** | 309.70 |
| Ruido σ=8 + JPEG Q45 | KGen Photo | **23.660** | 0.5959 | 0.3256 | **28.75** |

KGen Photo es 11× más rápido aproximadamente en este tamaño y consigue más PSNR en estas 24 muestras, pero pierde LPIPS en las cuatro pruebas con ruido o compresión. Esa es una diferencia perceptual concreta que motiva entrenar texturas con degradaciones múltiples; no se debe ocultar detrás de una cifra PSNR.

El primer Photo Clean, en el paso 1.000, elevó PSNR entre 0,95 y 1,19 dB, pero LPIPS empeoró en las cinco degradaciones y tardó casi lo mismo que el original. No es un modelo listo para publicar. La galería confirma falta de microtextura; el ajuste se reanudó desde la última EMA guardada con objetivo USM y más supervisión perceptual/adversarial.

El checkpoint refinado del paso 2.000 tampoco supera la prueba: LPIPS queda peor que x4plus en las cinco entradas (0,2586 / 0,2615 / 0,3146 / 0,2927 / 0,3180 frente a 0,2340 / 0,2347 / 0,2820 / 0,2631 / 0,2864) y ronda 296–312 ms. Tiene una pequeña ventaja de PSNR, pero no recupera textura de forma convincente ni acelera el modelo. Se descarta. La comparación completa está en `benchmarks/photo-clean-refine-step-2000.csv` y la galería en `runs/quality-study/refined-benchmarks/photo-gallery.html`. Después, las ramas compactas L1-only también fallaron: Photo Noise Adapt paso 4.000 obtuvo LPIPS 0,3465 / 0,3509 / 0,4549 / 0,4509 / 0,4557. El paso 5.000 de Anime Noise Adapt llegó a 0,1693 / 0,2500 / 0,2857 / 0,2695 / 0,2868 y se ve borroso; ambas quedan descartadas. Los datos están en `benchmarks/photo-noise-adapt-step-4000.csv` y `benchmarks/anime-noise-adapt-step-5000.csv`. La ronda actual usa L1 más VGG muy bajo, sin GAN ni USM.

### Modelos recientes: prueba en fotos, 24 imágenes x4

Se añadieron dos ONNX externos al banco, sin copiarlos a los modelos distribuibles de KGen: [NomosUni SPAN multi-JPEG](https://openmodeldb.info/models/4x-NomosUni-span-multijpg) (licencia CC BY 4.0; [publicación original](https://github.com/Phhofm/models/releases/tag/4xNomosUni_span_multijpg)) y [Nomos2 MoSR HQ](https://openmodeldb.info/models/4x-Nomos2-hq-mosr) ([publicación original](https://github.com/Phhofm/models/releases/tag/4xNomos2_hq_mosr)). Los tiempos son de DirectML FP32 en la Radeon integrada. La salida SPAN fue muy rápida (16–20 ms) y logró LPIPS 0,172 en la entrada bicúbica, frente a 0,234 de x4plus; con ruido/JPEG, LPIPS fue 0,262–0,323 y x4plus quedó en 0,235–0,286. MoSR fue peor que ambos en todas las degradaciones, con 144–157 ms. No se recomienda MoSR para este flujo. SPAN puede ser un perfil rápido para entradas limpias, pero estos resultados no demuestran una mejora universal.

| Modelo | LPIPS bicúbica ↓ | LPIPS media en cuatro entradas dañadas ↓ | DirectML ms (bicúbica) ↓ |
|---|---:|---:|---:|
| RealESRGAN x4plus | 0.2340 | **0.2665** | 308.38 |
| KGen Photo | **0.1673** | 0.2921 | 27.34 |
| NomosUni SPAN multi-JPEG | 0.1724 | 0.2942 | **17.09** |
| Nomos2 MoSR HQ | 0.3225 | 0.4890 | 149.07 |

### Modelos recientes: retrato y anime

La misma prueba se ejecutó en 24 retratos y 24 imágenes anime, con los mismos cinco tipos de degradación. En retrato, NomosUni SPAN tarda 4,7–6,1 ms, pero KGen Fusion tiene mejor LPIPS en las cinco condiciones (0,085–0,217 frente a 0,107–0,260). En anime, SPAN es rápido (7,9–9,2 ms) y muy competitivo en la entrada bicúbica (LPIPS 0,0963), pero x4plus gana en Gaussian4, JPEG45 y ruido fuerte con JPEG; KGen Anime Refined gana en desenfoque + ruido + JPEG.

| Anime, 24 imágenes | LPIPS bicúbica ↓ | LPIPS Gaussian4 ↓ | LPIPS JPEG45 ↓ | LPIPS desenfoque/ruido/JPEG ↓ | LPIPS ruido fuerte/JPEG ↓ |
|---|---:|---:|---:|---:|---:|
| RealESRGAN x4plus | 0.1602 | **0.1633** | **0.2183** | 0.1939 | **0.2338** |
| RealESRGAN Anime 6B | 0.1990 | 0.1939 | 0.2352 | 0.2195 | 0.2444 |
| KGen Anime Refined | 0.0973 | 0.2484 | 0.2469 | **0.2229** | 0.2954 |
| NomosUni SPAN multi-JPEG | **0.0963** | 0.2652 | 0.2533 | 0.2335 | 0.3042 |

Estos cortes revelan un patrón que el siguiente refinado debe resolver: algunos candidatos reconstruyen muy bien una reducción limpia, pero se alejan perceptualmente cuando la entrada contiene grano o compresión fuerte. La revisión de tres muestras por categoría también muestra grano falso en piel y áreas planas de anime, donde x4plus conserva contornos más limpios. Por ahora no se promociona ningún peso nuevo. El banco completo por modelo y degradación está en `benchmarks/modern-models-controlled.csv`; las galerías están en `runs/quality-study/modern-benchmarks/`.

### Retratos: degradaciones controladas, 24 imágenes x4

| Modelo | PSNR medio ↑ | LPIPS medio ↓ | LPIPS dañadas ↓ | DirectML ms ↓ |
|---|---:|---:|---:|---:|
| RealESRGAN x4plus | 24.097 | 0.2032 | 0.2076 | 98.46 |
| KGen Portrait | 26.707 | 0.1660 | 0.1845 | 6.94 |
| KGen Photo | 26.548 | 0.1850 | 0.2046 | 9.60 |
| KGen Fusion | **27.199** | **0.1582** | **0.1765** | 8.93 |

Fusion obtiene la mejor media de estas métricas en el holdout de LFW. La revisión de la muestra `test_0000` con desenfoque, ruido y JPEG mostró una diferencia importante: x4plus retuvo contornos faciales más nítidos y Fusion quedó más blando. Por eso las nuevas pérdidas perceptual y adversarial están incluidas, y la selección final también exige ver las mismas muestras ampliadas al 100 %.

### Anime: 100 pares de prueba separados, salida x4

La prueba usa recortes de SummerWar: la mitad tiene JPEG 75 añadido y la mitad sólo la reducción de escala. El entrenamiento existente usa recortes de Hayao/Shinkai y valida con Paprika. Las métricas se recalcularon desde las imágenes generadas que ya estaban disponibles.

| Modelo | PSNR ↑ | SSIM Y ↑ | LPIPS Alex ↓ | Error medio en bordes ↓ |
|---|---:|---:|---:|---:|
| RealESRGAN x4plus | 27.112 | 0.8047 | **0.1656** | 16.891 |
| RealESRGAN x4plus Anime 6B | 26.288 | 0.8053 | 0.1888 | 20.040 |
| realesr-animevideov3 | 29.012 | 0.8539 | 0.1991 | 11.398 |
| KGen Anime Lite | 30.262 | 0.8570 | 0.1890 | 9.144 |
| KGen Anime Refined | 30.396 | **0.8608** | 0.1733 | 9.435 |
| KGen Anime Detail | 30.262 | 0.8574 | 0.1733 | 9.591 |

El x4plus normal gana LPIPS aquí, mientras que Anime Refined gana PSNR/SSIM entre estos modelos. Hay que revisar las muestras y los contornos junto a las cifras; la métrica no sabe qué líneas o rasgos resultan más agradables.

### Anime: degradaciones controladas, 24 imágenes x4

Se aplicaron las mismas cinco degradaciones y el mismo holdout que en fotos. Promedios sobre cinco degradaciones; LPIPS “dañadas” excluye sólo la entrada bicúbica. DirectML FP32, entrada 64 × 64.

| Modelo | PSNR medio ↑ | LPIPS medio ↓ | LPIPS dañadas ↓ | DirectML ms ↓ |
|---|---:|---:|---:|---:|
| RealESRGAN x4plus | 26.45 | **0.1939** | **0.2023** | 147.58 |
| RealESRGAN x4plus Anime 6B | 25.53 | 0.2184 | 0.2233 | 45.60 |
| KGen Anime Refined | 27.91 | 0.2222 | 0.2534 | 9.81 |
| KGen Anime Lite | **28.86** | 0.2439 | 0.2750 | **2.77** |

Los perfiles KGen actuales son mucho más rápidos y ganan PSNR, pero las dos referencias Real-ESRGAN conservan mejor textura según LPIPS cuando hay ruido o JPEG. El x4plus normal es el mejor perceptual aquí; el Anime 6B es la referencia más rápida de las dos redes originales. Este fallo también aparece en los ejemplos y justifica ajustar desde el modelo original de anime.

### Primer checkpoint de Anime Clean: paso 1.000

La variante completa afinada desde Anime 6B queda por detrás de x4plus normal en LPIPS en las cinco condiciones (0,2047 / 0,2015 / 0,2395 / 0,2186 / 0,2464 frente a 0,1602 / 0,1633 / 0,2183 / 0,1939 / 0,2338). Tarda ~51 ms, similar al Anime 6B oficial, y varias veces más que KGen Anime Refined (~13 ms bajo carga). No pasa el primer filtro. CSV: `benchmarks/anime-clean-step-1000.csv`; galería: `runs/quality-study/anime-clean-benchmarks/anime-gallery.html`.

El modelo compacto Anime Noise Adapt del paso 5.000 es rápido, pero pierde detalle: LPIPS 0,1693 / 0,2500 / 0,2857 / 0,2695 / 0,2868, peor que Anime Refined en cuatro de cinco condiciones. La revisión visual muestra líneas y superficies suavizadas. Se conserva sólo como experimento. La rama VGG actual parte otra vez de la EMA estable de Anime Refined.

Anime Clean paso 2.000, afinado desde Anime 6B, tampoco superó el filtro: LPIPS 0,2034 / 0,2005 / 0,2405 / 0,2157 / 0,2457 frente a 0,1602 / 0,1633 / 0,2183 / 0,1939 / 0,2338 de x4plus. Queda cerca de Anime 6B en calidad, pero tarda prácticamente lo mismo (~49–53 ms) y no da una mejora clara. No se distribuye. Datos: `benchmarks/anime-clean-step-2000.csv`.

El paso 3.000 se mantiene prácticamente al nivel de Anime 6B y queda por detrás de x4plus en LPIPS en los cinco casos (0,1991 / 0,1956 / 0,2401 / 0,2155 / 0,2445). Su latencia fue ~50–52 ms, casi idéntica a Anime 6B. La inspección lado a lado de una entrada ruidosa no mostró una mejora clara de líneas ni textura. Se descarta como reemplazo. CSV: `benchmarks/anime-clean-step-3000.csv`.

### Primer checkpoint de refinado VGG: paso 1.000

La rama compacta Anime VGG Adapt mejora PSNR, SSIM y el error de borde frente a x4plus, y es muy rápida en DirectML, pero LPIPS no confirma una mejora universal. En las mismas cinco entradas, su LPIPS es 0,1371 / 0,2195 / 0,2720 / 0,2451 / 0,2838 frente a 0,1602 / 0,1633 / 0,2183 / 0,1939 / 0,2338 de x4plus. Gana en la entrada bicúbica limpia y pierde en las cuatro degradadas. Contra Anime Refined también es mixto: mejora Gaussian4 y ruido fuerte, pero empeora la entrada limpia, JPEG y desenfoque/ruido. Sigue en investigación y no se recomienda todavía.

Photo VGG Adapt paso 1.000 tampoco pasa: LPIPS 0,2761 / 0,3303 / 0,4300 / 0,4188 / 0,4401, peor que x4plus y KGen Photo en las cinco entradas, aunque PSNR sea mayor. Los CSV completos están en `benchmarks/anime-vgg-adapt-step-1000.csv` y `benchmarks/photo-vgg-adapt-step-1000.csv`. LPIPS no es una verdad absoluta, pero esta pérdida repetida junto a la inspección visual impide promocionar los pesos.

Photo VGG Adapt paso 2.000 sigue perdiendo frente a x4plus y KGen Photo en LPIPS en las cinco condiciones (0,2976 / 0,3308 / 0,4317 / 0,4251 / 0,4343). En DirectML FP32 midió 15,6–17,2 ms frente a 32–35 ms de KGen Photo y 337–355 ms de x4plus, pero estas latencias se recogieron mientras tres entrenamientos de CPU estaban activos y deben repetirse en reposo antes de publicarse como cifras de rendimiento. El checkpoint no se promociona. Datos: `benchmarks/photo-vgg-adapt-step-2000.csv`.

Para aislar el efecto de EMA, exporté también el generador bruto de Photo VGG paso 2.000. Fue peor que la EMA en LPIPS en las cinco condiciones (0,3344 / 0,3478 / 0,4510 / 0,4480 / 0,4503 frente a 0,2976 / 0,3308 / 0,4317 / 0,4251 / 0,4343). La regresión viene del ajuste/loss, no sólo del promedio EMA. Datos: `benchmarks/photo-vgg-adapt-generator-vs-ema-step-2000.csv`.

El segundo corte de Anime VGG, paso 1.500, confirma el mismo intercambio: LPIPS 0,1476 / 0,2281 / 0,2728 / 0,2506 / 0,2802. Frente al paso 1.000, sólo mejora claramente el caso de ruido fuerte; aún pierde con x4plus en las cuatro entradas dañadas. Su latencia bajo carga fue 3,6–5,7 ms en DirectML, pero no compensa la regresión perceptual. Se queda como prueba, no como modelo distribuible. Datos: `benchmarks/anime-vgg-adapt-step-1500.csv`.

| Caso | x4plus anime | KGen Anime Refined | Anime VGG, paso 1.500 |
|---|---:|---:|---:|
| Bicúbica | 0,1602 | **0,0973** | 0,1476 |
| Gaussian4 | **0,1633** | 0,2484 | 0,2281 |
| JPEG45 | **0,2183** | 0,2469 | 0,2728 |
| Desenfoque + ruido + JPEG | **0,1939** | 0,2229 | 0,2506 |
| Ruido fuerte + JPEG | **0,2338** | 0,2954 | 0,2802 |

LPIPS menor indica mayor similitud perceptual con la referencia en este conjunto. El ganador varía por degradación: usar un solo promedio ocultaría este patrón.

### Corrección de USM y refinado anime

La revisión del código encontró un desajuste real: con `gt_usm: true`, `Dataset::batch` reemplazaba el objetivo original por una copia afilada y el entrenador volvía a aplicar USM antes de algunas pérdidas. Corregí el flujo: se conserva el objetivo limpio y se calcula una sola copia USM para las pérdidas que la solicitan. La compilación Release pasó.

Desde Anime 6B oficial, el checkpoint corregido de 1.000 pasos mejora LPIPS frente a Anime 6B en las cinco degradaciones. La variante de 2.000 pasos con EMA recalibrada a 0,99 mantiene la mejora en los cinco casos. Todavía no supera al x4plus normal salvo por una diferencia pequeña en ruido fuerte, y no se presenta como reemplazo.

| Caso | x4plus normal | x4plus Anime 6B | KGen Clean EMA 2.000 | KGen Clean EMA 5.000 |
|---|---:|---:|---:|---:|
| Bicúbica | **0,1602** | 0,1990 | 0,1822 | 0,1745 |
| Gaussian4 | **0,1633** | 0,1939 | 0,1783 | 0,1705 |
| JPEG45 | **0,2183** | 0,2352 | 0,2287 | 0,2272 |
| Desenfoque + ruido + JPEG | **0,1939** | 0,2195 | 0,2065 | 0,2031 |
| Ruido fuerte + JPEG | 0,2338 | 0,2444 | 0,2318 | **0,2328** |

Con el mismo holdout de 24 imágenes, KGen Clean paso 5.000 mejora LPIPS frente a Anime 6B en las cinco degradaciones y frente al checkpoint de 2.000 pasos en las cinco. Aún queda detrás del x4plus normal en cuatro de cinco casos; sólo mejora el caso de ruido fuerte/JPEG por 0,0010. No es un reemplazo universal. La mediana de inferencia DirectML FP32 fue ~43,2 ms para KGen Clean y Anime 6B, frente a ~136,4 ms para x4plus normal. Los CSV reproducibles son `benchmarks/anime-usmfix-step-2000.csv` y `benchmarks/anime-usmfix-step-5000.csv`; el holdout sigue limitado a 24 imágenes.

El ajuste sin cambios hasta 10.000 pasos retrocedió en cuatro de cinco LPIPS frente a la EMA de 5.000 pasos y quedó detrás de x4plus normal en los cinco casos. Los pesos brutos de 10.000 fueron peores que su EMA en las cinco degradaciones. Estos resultados descartan esa continuación simple; están conservados en `benchmarks/anime-usmfix-step-10000.csv` y `benchmarks/anime-usmfix-raw-step-10000.csv`.

### Refinado anime con pérdida de bordes

Para recuperar contornos y líneas sin seguir aumentando la tasa de aprendizaje, añadí una pérdida opcional de gradiente horizontal/vertical al entrenador Rust. La rama parte de la EMA de 5.000 pasos, usa una tasa de aprendizaje cinco veces menor, reduce la contribución VGG/GAN y aplica `edge_opt.loss_weight: 0.05`. La pérdida de borde queda registrada como `l_g_edge` en `losses.csv`.

La tabla siguiente usa 100 imágenes de anime reservadas, cinco degradaciones controladas y la misma semilla de entrada. La evaluación final se hizo con el modelo FP32 por DirectML en la Radeon integrada del Ryzen 7 5700G; la exportación FP16 se valida aparte antes de empaquetarla.

| Caso | x4plus normal | Anime 6B | KGen Anime Clean Edge EMA 7.500 |
|---|---:|---:|---:|
| Bicúbica | 0,1619 | 0,1920 | **0,1619** |
| Ruido gaussiano σ=4 | 0,1626 | 0,1889 | **0,1575** |
| JPEG Q45 | 0,2136 | 0,2204 | **0,2095** |
| Desenfoque + ruido + JPEG Q65 | 0,1906 | 0,2037 | **0,1877** |
| Ruido σ=8 + JPEG Q45 | 0,2217 | 0,2227 | **0,2123** |

LPIPS menor indica mayor similitud perceptual con la referencia. La EMA de 7.500 pasos iguala x4plus en bicúbica y lo supera en las cuatro degradaciones dañadas; también supera Anime 6B en los cinco casos. Su latencia mediana fue 40,3 ms por imagen pequeña frente a 127,5 ms de x4plus (3,2× más rápido) y 40,3 ms de Anime 6B. PSNR mejora frente a x4plus en los cinco casos; SSIM gana en cuatro y queda prácticamente empatado en bicúbica (0,8027 frente a 0,8031). La continuación a 10.000 pasos empeoró LPIPS respecto a 7.500 en los cinco casos, así que se conserva la EMA de 7.500. Resultados completos: `benchmarks/anime-edge-final-comparison-100.csv`; la tanda preliminar de 24 imágenes queda en `benchmarks/anime-clean-edge-step-7500.csv`.

### Refinado fotográfico de alta calidad

Afiné x4plus normal con L1/VGG contra los objetivos limpios y degradaciones de alto orden. La prueba usa 100 retratos reservados y cinco entradas controladas; ningún retrato de prueba se usó para entrenar. Añadí un término de gradiente sin GAN. EMA 4.500 con peso de bordes 0,1 tuvo el LPIPS más bajo; la continuación de 1.500 pasos, con peso 1,0, recuperó algo más de contorno y subió LPIPS sólo entre 0,001 y 0,004, todavía por debajo de x4plus en todas las condiciones. Elegí la rama de 6.000 pasos para el perfil final porque mejora PSNR, SSIM-Y y error de borde en los cinco casos, y equilibra limpieza con nitidez.

| Caso | x4plus normal | KGen Photo | KGen Portrait | KGen Photo Clean Edge FP16 |
|---|---:|---:|---:|---:|
| Bicúbica | 0,1820 | 0,1088 | **0,0932** | 0,1001 |
| Gaussian4 | 0,1812 | 0,1356 | 0,1186 | **0,1031** |
| JPEG45 | 0,2102 | 0,2218 | 0,2010 | **0,1606** |
| Desenfoque + ruido + JPEG | 0,2017 | 0,1958 | 0,1738 | **0,1447** |
| Ruido fuerte + JPEG | 0,2159 | 0,2402 | 0,2177 | **0,1633** |

LPIPS menor indica mayor similitud perceptual. En la pasada FP16 final, el modelo obtuvo PSNR 29,57 / 29,44 / 27,06 / 27,91 / 26,83, SSIM-Y 0,8876 / 0,8813 / 0,8235 / 0,8412 / 0,8171 y error de borde 9,57 / 9,55 / 11,35 / 10,17 / 11,73. En el mismo benchmark DirectML, x4plus tardó 90,3–93,2 ms y Photo Clean Edge 56,6–57,6 ms (1,6× más rápido). KGen Photo (~8,9 ms) y KGen Portrait (~5,3 ms) siguen como perfiles de menor consumo; Photo Clean Edge obtiene LPIPS menor en las cuatro condiciones dañadas, mientras Portrait es ligeramente mejor en bicúbica limpia.

La revisión visual de la condición de ruido fuerte confirma que el modelo reduce grano y artefactos, pero conserva un aspecto más suave que x4plus en algunas caras; el control **Aplicar nitidez después** del visor permite recuperar contraste de bordes cuando se prefiera. El CSV final FP16 con PSNR, SSIM-Y, LPIPS, error de borde y tiempo está en `benchmarks/photo-clean-edge-final100.csv`. Los puntos de calibración y la comparación previa están en `benchmarks/photo-portrait-fp16-final100.csv` y `benchmarks/photo-portrait-edge-detail-fp16-final100.csv`.

### Validación anime FP16 y perfil rápido

La exportación `KGen-AnimeCleanEdge_x4` se midió con 100 imágenes reservadas y las cinco degradaciones del benchmark. Mantiene los resultados FP32: la diferencia máxima absoluta de LPIPS respecto a EMA 7.500 FP32 es 0,000031. Comparación de LPIPS:

| Caso | x4plus normal | Anime 6B | KGen Anime Clean Edge FP16 | KGen AnimeRefined FP16 |
|---|---:|---:|---:|---:|
| Bicúbica | 0,1619 | 0,1920 | 0,1619 | **0,0991** |
| Ruido gaussiano σ=4 | 0,1626 | 0,1889 | **0,1575** | 0,2427 |
| JPEG Q45 | 0,2136 | 0,2204 | **0,2095** | 0,2253 |
| Desenfoque + ruido + JPEG Q65 | 0,1906 | 0,2037 | **0,1877** | 0,1998 |
| Ruido σ=8 + JPEG Q45 | 0,2217 | 0,2227 | **0,2123** | 0,2767 |

Clean Edge iguala x4plus en bicúbica y obtiene LPIPS menor en las cuatro condiciones degradadas; también gana a Anime 6B en las cinco. Su latencia FP16 mediana fue 24,3–24,6 ms en DirectML, frente a 127,3–128,4 ms de x4plus y 40,2–40,4 ms de Anime 6B (5,2× y 1,6× más rápido, respectivamente). AnimeRefined es el perfil compacto de menor consumo (7,9–8,2 ms) y gana claramente en la muestra limpia, pero pierde LPIPS ante Clean Edge en las cuatro degradaciones. Por eso se deben elegir por contenido: AnimeRefined para anime limpio y velocidad; Clean Edge cuando hay ruido, blur o JPEG. El CSV completo, incluidas PSNR, SSIM-Y y error de borde, está en `benchmarks/anime-edge-fp16-final100.csv`.

### Perfil rápido de denoise para fotografía

También medí la interpolación integrada entre `realesr-general-x4v3` y su variante WDN. El coeficiente `-d 0.25` produjo LPIPS 0,2184 / 0,2200 / 0,2937 / 0,2761 / 0,3056 y ~20,3 ms en DirectML. Es más rápido que KGen Photo (~24,5 ms en esta tanda) y gana sus cuatro casos degradados, pero pierde en bicúbica limpia. Frente a x4plus normal gana en bicúbica y Gaussian4, pierde en JPEG y en las dos entradas de ruido combinado. Puede servir como perfil opcional para fotos ruidosas/comprimidas, no como ganador universal. `RealESRNet_x4plus` quedó muy suave y perdió LPIPS en las cinco condiciones.

Se amplió `scripts/run_degradation_benchmark.py` para aceptar `--denoise LABEL=STRENGTH`, así se pueden reproducir niveles 0–1 del perfil general. Resultados: `benchmarks/photo-general-denoise-blends.csv` y `benchmarks/photo-denoise-references.csv`.

## Ronda de entrenamiento de dos horas completada

`scripts/RunRefinedQualityStudy.ps1` ejecutó la fase de dos horas de foto y anime, con checkpoints EMA periódicos. La sesión terminó en el límite del 13 de diciembre de 2026 a las 14:51 (hora local). Las ramas compactas VGG también se detuvieron después de guardar su checkpoint más reciente.

| Perfil nuevo | Inicialización | Datos de entrenamiento | Objetivo |
|---|---|---|---|
| KGen Photo Clean x4 | RealESRGAN x4plus oficial | DIV2K y recortes de retratos, sólo partición `train` | Ruido, Poisson, desenfoque, cambio de escala y JPEG en dos etapas |
| KGen Anime Clean x4 | RealESRGAN x4plus Anime 6B oficial | Colección anime, sólo partición `train` | Ruido de luminancia/crominancia, desenfoque, cambio de escala y JPEG |
| KGen Anime VGG Adapt x4 | EMA estable KGen Anime Refined, paso 3.000 | Colección anime, sólo partición `train` | Degradación de alto orden, L1 + VGG de bajo peso, sin USM ni GAN |
| KGen Photo VGG Adapt x4 | EMA estable KGen Photo x4, paso 16.000 | DIV2K y retratos, sólo partición `train` | Degradación de alto orden, L1 + VGG de bajo peso, sin USM ni GAN |

Photo Clean reanudó el paso 1.000 con USM/VGG/GAN y se descartó en LPIPS. Anime Clean se afinó desde x4plus Anime 6B. Las ramas compactas VGG partieron de las EMA estables Photo paso 16.000 y Anime Refined paso 3.000, con degradaciones de alto orden, L1 y VGG de peso 0,0015, sin discriminador ni USM. El entrenador Rust se actualizó para permitir VGG en `RealESRNetModel`. Sus configs y lanzadores son `configs/photo-vgg-adapt.yml`, `scripts/RunPhotoVggAdapt.ps1`, `configs/anime-vgg-adapt.yml` y `scripts/RunAnimeVggAdapt.ps1`.

Estado de los experimentos iniciales: `runs/quality-study/refined-status.json`; Photo Clean refinado, paso 2.500; Anime Clean, paso 3.000; Photo VGG Adapt, paso 3.500; Anime VGG Adapt, paso 2.500. Esos checkpoints compactos no superaron las pruebas LPIPS y no se distribuyen. Las ramas RRDB de foto y anime posteriores sí pasaron la comparación de 100 imágenes y se describen arriba. La revisión visual encontró suavidad residual en retratos ruidosos; está en curso una rama con mayor pérdida de bordes antes de decidir el paquete final.

## Reproducción de las mediciones

Los datos CSV con resultados ya calculados están en `benchmarks/`. El script `scripts/summarize_photo_benchmark.py` resume las mediciones fotográficas existentes. `scripts/benchmark_anime_outputs.py` recalcula PSNR, SSIM-Y, LPIPS Alex y error de borde sobre una carpeta de salidas previamente generadas.

`scripts/run_degradation_benchmark.py` crea entradas controladas, ejecuta la aplicación por DirectML y mide PSNR, SSIM-Y, LPIPS Alex, bordes y latencia. Para repetirlo instala `benchmark-requirements.txt` y ejecuta desde `training/`:

```powershell
python scripts/run_degradation_benchmark.py --category anime --dataset-root data/anime --generated-root runs/quality-study/recheck --exe ..\kgen.exe --limit 24 --model "RealESRGAN_x4plus_anime_6B=..\models\RealESRGAN_x4plus_anime_6B.onnx" --model "KGen-AnimeRefined_x4=..\models\KGen-AnimeRefined_x4.onnx"
```

Para fotografía cambia `--category` a `photo` y `--dataset-root` a `data/pairs`. Para retratos usa `portrait` y `data/portrait`. Reporta siempre el tamaño de entrada/salida, dispositivo, precisión, mediana tras calentamiento y tipo de degradación. Mantén fuera de entrenamiento los pares de prueba.

Los conjuntos actuales son pequeños comparados con un entrenamiento de investigación. Las cifras sirven para decidir qué variante merece más entrenamiento y revisión visual; no demuestran superioridad universal ni sustituyen pruebas con fotos reales aportadas por usuarios.

Las galerías visuales autocontenidas se guardan en `runs/quality-study/benchmarks/`: `photo-gallery.html`, `portrait-gallery.html` y `anime-gallery.html`. Muestran la referencia HR, la entrada dañada y los resultados x4 con las mismas imágenes y degradaciones.
