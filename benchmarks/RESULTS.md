# Comparación en GPU

| Modelo | Tiempo FP16 (ms) | PSNR ↑ | SSIM ↑ | LPIPS ↓ |
|---|---:|---:|---:|---:|
| Python General | 773,6 | 24,8527 | 0,7041 | 0,3085 |
| Rust General | 179,4 | 24,8527 | 0,7041 | 0,3085 |
| SPAN-JPEG FP16 | 121,1 | 25,6606 | 0,7107 | 0,2445 |
| KGen-Photo FP16 | 115,3 | 27,0609 | 0,7269 | 0,3698 |
| KGen-Fusion FP16 | 206,2 | 26,2792 | 0,7226 | 0,2651 |
| Rust Plus | — | 24,6381 | 0,6825 | 0,2366 |
| RealESRGAN x2 | 523,4 | 27,7841 | 0,8098 | 0,1516 |
| Paragon Nano | 99,8 | 30,4128 | 0,8545 | 0,1297 |

Los tiempos corresponden a entradas de 512 × 256 en la Radeon integrada del Ryzen 7 5700G con DirectML. Se midió la mediana de siete pasadas tras una de calentamiento, sin bloques, lectura, escritura ni carga del modelo. Las dos últimas filas amplían 2× y el resto 4×.

La calidad se midió por separado sobre 80 recortes de DIV2K (821–900) de 384 × 384, reducidos por área a 96 × 96 o 192 × 192 para 2×. La mitad pasó además por JPEG a calidad 75. General y Plus se evaluaron en FP32 y los perfiles nuevos y ambos modelos 2× en FP16. PSNR mide fidelidad RGB y SSIM la estructura de luminancia. En LPIPS Alex, una distancia menor indica mayor similitud perceptual. Los resultados pueden cambiar con ruido real, ilustraciones y vídeo.

Para ejecutar General con torch-directml se sustituyó PReLU por una expresión equivalente con dos ReLU y los mismos pesos debido a un error del operador. En 128 × 96 también se probó RealESRGAN_x4plus sin modificar. En FP16 tardó 880,3 ms en PyTorch y 212,5 ms en Rust. No se midió Plus en la entrada grande.

Con los mismos grafos FP16 en Python y ONNX Runtime DirectML 1.24.4 se midieron 199,1 ms para General y 136,0 ms para SPAN. La diferencia frente a PyTorch incluye motor, operaciones, conversión RGB y modelo. No se puede atribuir solo a Rust.

Consulta gpu.csv, control.csv y quality.csv para ver las mediciones individuales. Para repetir una prueba desde la raíz usa

~~~powershell
.\benchmark.exe -i tests/benchmark.png -n fp16/SPAN-JPEG_x4.onnx --runs 7 --warmup 1
~~~

## Pesos y cambios

- [Philip Hofmann, 4xLSDIRCompactR](https://github.com/Phhofm/models/releases/tag/4xLSDIRCompactC), CC BY 4.0. KGen Photo añade 16.000 pasos de ajuste sobre [DIV2K](https://data.vision.ee.ethz.ch/cvl/DIV2K/).
- [4xNomosUni SPAN multijpg](https://github.com/Phhofm/models/releases/tag/4xNomosUni_span_multijpg) de Philip Hofmann. SPAN-JPEG usa lote unitario y el recorte final del motor. Fusion combina sus valores RGB limitados a [0,1] al 75 % con los de Photo al 25 % en un grafo ONNX.
- [2xParagonSR Nano GAN](https://github.com/Phhofm/models/releases/tag/2xParagonSR_Nano_gan) de Philip Hofmann. Se adaptó a ONNX con tamaños dinámicos. Se incluyen versiones FP32 y FP16 de los cuatro perfiles.
- Se usó Python fuera de la aplicación para preparar datos, adaptar grafos, montar Fusion y evaluar. El ajuste y la aplicación se ejecutan desde Rust. Consulta las condiciones de cada fuente antes de redistribuir pesos o imágenes.
