# Migración de Real-ESRGAN a Rust

El origen es [Spinnin34/Real-ESRGAN-Rust](https://github.com/Spinnin34/Real-ESRGAN-Rust/tree/a4abfb2979a7bbff3f69f58f58ae324608821e27). Pese al nombre, la revisión de referencia está escrita en Python. Se conserva su licencia BSD en LICENSE. Se compiló [Rust Anything](https://github.com/erkamyaman/rust-anything) 5.3.1 y se ejecutó su análisis sobre la copia de origen. Detectó 20 archivos de código Python, cuatro archivos de pruebas y ocho unidades. Las pruebas de equivalencia se hicieron por separado con los pesos originales.

## Correspondencia del código

| Componente de origen | Implementación en KGen ESGAN |
|---|---|
| inference_realesrgan.py y realesrgan/utils.py | src/lib.rs y src/tensors.rs, con CLI en src/main.rs |
| inference_realesrgan_video.py | src/video.rs, con FFmpeg para códecs y audio |
| Integración de GFPGAN | src/faces.rs, con detección, alineación por cinco puntos, restauración y mezcla mediante máscara |
| cog_predict.py | src/api.rs, API local para los ocho perfiles de imagen |
| scripts de preparación de datos | src/bin/dataset.rs |
| scripts/pytorch2onnx.py | training/src/weights.rs y training/src/onnx.rs |
| Redes y discriminador | training/src/networks.rs |
| Conjuntos de datos | training/src/dataset.rs |
| train.py y modelos de entrenamiento | training/src/main.rs y training/src/train.rs |
| Configuraciones y pruebas | training/configs, training/fixtures, tests y pruebas integradas en los módulos Rust |

La distribución utiliza Cargo en lugar de la instalación de paquetes de Python. El código de la aplicación es Rust y se apoya en motores nativos de cálculo. ONNX Runtime ejecuta la inferencia y LibTorch realiza las operaciones tensoriales de entrenamiento. El entrenador genera los grafos ONNX desde Rust con las arquitecturas y los pesos. No necesita ejecutar un exportador de Python.

Consulta [las pruebas en GPU](benchmarks/RESULTS.md) y [el ajuste de Photo](training/TRAINING.md). La API es local y no incluye el despliegue en Replicate.

## Procedencia

- Los pesos clásicos de superresolución y de inicio de entrenamiento proceden de las [publicaciones de Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN/releases) utilizadas en la implementación original.
- Los modelos de restauración facial proceden de [FaceFusion Assets, models-3.0.0](https://github.com/facefusion/facefusion-assets/releases/tag/models-3.0.0). Se verificaron los tres CRC32 publicados. Las carpetas de modelos también incluyen sumas SHA-256 locales.
- Para entrenamiento se incluyen las capas de características de [VGG19 de PyTorch](https://download.pytorch.org/models/vgg19-dcbb9e9d.pth) y los pesos iniciales de ESRGAN en safetensors. La preparación inicial de estos dos recursos se efectuó con PyTorch. Los comandos de uso y compilación de esta distribución no lo requieren como paquete de Python.
