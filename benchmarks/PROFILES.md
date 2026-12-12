# Perfiles 4×

## Retratos

| Modelo | ms | PSNR ↑ | SSIM ↑ | LPIPS ↓ |
|---|---:|---:|---:|---:|
| x4plus | 3072,78 | 25,0822 | 0,7959 | 0,1872 |
| Portrait | 39,78 | 30,6660 | 0,8865 | 0,1455 |
| x4plus anime | 720,54 | 23,5992 | 0,7540 | 0,2732 |
| Photo | 105,47 | 30,3290 | 0,8819 | 0,1478 |
| Fusion | 205,93 | 29,0673 | 0,8728 | 0,1267 |

## Anime

| Modelo | ms | PSNR ↑ | SSIM ↑ | LPIPS ↓ |
|---|---:|---:|---:|---:|
| x4plus | 3072,78 | 27,1122 | 0,8047 | 0,1656 |
| AnimeRefined | 50,29 | 30,3965 | 0,8608 | 0,1733 |
| x4plus anime | 720,54 | 26,2879 | 0,8053 | 0,1888 |
| Photo | 105,47 | 30,4780 | 0,8571 | 0,2184 |
| AnimeDetail | — | 30,2617 | 0,8574 | 0,1733 |

Los tiempos en milisegundos se midieron aparte sobre la misma entrada de 512 × 256 con salida de 2048 × 1024, en Radeon integrada del Ryzen 7 5700G con DirectML FP16, sin bloques ni restauración facial. Mediana de siete pasadas después de una de calentamiento. Se excluyen arranque, lectura y guardado. Había entrenamiento en CPU. En 128 × 96 se realizaron tres series de siete pasadas y las medianas fueron 6,18 ms en Portrait, 6,12 en AnimeRefined, 219,45 en x4plus y 69,60 en x4plus anime.

Cada tabla resume 100 pruebas a 4×. En retratos se usaron recortes LFW de 192 × 192 reducidos a 48 × 48. En anime se usaron recortes SummerWar de 256 × 256 reducidos a 64 × 64. La reducción fue por área y la mitad recibió JPEG 75 adicional. Las pruebas de anime se reutilizaron para comparar versiones. Las cifras no miden estabilidad temporal ni conservación de identidad.

PSNR mide fidelidad RGB y SSIM estructura de luminancia. En LPIPS Alex interesa una distancia baja. En retratos Portrait mejora PSNR y SSIM, mientras que Fusion obtiene menor LPIPS. En JPEG 75 Portrait alcanza 0,1950 de LPIPS frente a 0,1823 de x4plus. Para anime, x4plus normal obtiene menor LPIPS que AnimeRefined, aunque pierde fidelidad de píxel. Evita la restauración facial si necesitas preservar los rasgos.

## Entrenamiento y calibración

- [LFW funneled](https://www.kaggle.com/datasets/atulanandjha/lfwpeople). Se usó una foto por identidad con 5.617 personas en entrenamiento, 32 en validación y 100 en prueba. El registro local data/portrait/manifest.csv documenta los pares. Portrait parte del paso 46.000 de la red compacta, con objetivo realzado 0,32 y 12.000 pasos de ajuste. Cada 500 pasos se calculó PSNR y LPIPS sobre validación. Se eligió el paso 11.000 con el criterio experimental PSNR menos 20 veces LPIPS. Consulta portrait-validation.csv.
- [AnimeGAN](https://www.kaggle.com/datasets/dysonsphere90/animegan). AnimeRefined parte del mismo paso 46.000, con realce 0,30 y otros 3.000 pasos sobre 3.442 recortes de Hayao y Shinkai. Se eligió el paso 2.500 por PSNR en los 24 ejemplos de Paprika. Ambos perfiles comparten la arquitectura KGen-AnimeLite_x4 y usan los pesos EMA.
- Las configuraciones están en training/configs/portrait.yml y anime-refined.yml. Los pesos iniciales se conservan en training/runs/anime/step-46000. Se usó Python para preparar pares, métricas y empaquetado. El entrenamiento y la aplicación funcionan en Rust.
- Consulta profiles-performance.csv y large-performance.csv. Para repetir las mediciones usa MeasureProfiles.ps1 y MeasureLarge.ps1. Las muestras del visor se incluyen para comparación local. Verifica los derechos de cada fuente antes de redistribuir.
