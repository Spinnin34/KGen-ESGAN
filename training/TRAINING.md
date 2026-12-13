# Entrenamiento y conversión

Este módulo contiene el generador RRDBNet, SRVGGNetCompact, el discriminador U-Net con normalización espectral, la preparación de lotes, Adam, la media móvil exponencial de los pesos y el exportador ONNX. Usa LibTorch 2.9.0 para operaciones tensoriales y diferenciación automática en CPU. El ejecutable de inferencia utiliza DirectML por separado.

Usa PowerShell desde la carpeta de entrenamiento. El lanzador configura el acceso a las DLL solo durante el comando.

```powershell
Set-Location '.\training'
.\train.cmd --help
.\train.cmd fit --help
```

## Prueba breve

```powershell
.\train.cmd fit fixtures\mini.yml sample-run --validate fixtures\pairs.txt
..\kgen.exe -i ..\tests\sample.png -o sample-run\preview.png -n sample-run\step-2\KGen_x4.onnx
```

Este ejemplo utiliza dos pasos de una red diminuta iniciada al azar para comprobar el funcionamiento. La imagen resultante tendrá mala calidad. Para ampliar fotos usa los modelos ya entrenados de la carpeta principal. Cada ejecución de entrenamiento debe usar una carpeta de salida nueva.

## Preparar datos

Coloca tus originales en una carpeta llamada originals. Las imágenes de baja resolución, si existen, deben tener el ancho y la altura del original divididos por la escala. Mantén separados los datos de entrenamiento y validación.

```powershell
..\dataset.exe scales originals scales
..\dataset.exe patches originals patches --size 480 --step 240 --threshold 0 --threads 4
..\dataset.exe list patches list.txt --extra scales --root . --verify
..\dataset.exe list originals pairs.txt --pairs degraded --root . --low-root . --verify
```

Los parches eliminan los marcadores x2, x3, x4 y x8 del nombre de DIV2K. La lista simple tiene una ruta por línea. La lista emparejada utiliza dos rutas separadas por coma, primero el original. Al generar parejas se ordenan ambas carpetas por nombre. Revisa antes que ese orden corresponda a las mismas escenas.

Si usas --gt y --lq sin --list, se buscan imágenes del mismo nombre en las dos carpetas. También se aceptan directorios .lmdb de BasicSR con data.mdb y meta_info.txt. Los datos se leen en modo de solo lectura.

## Elegir una configuración

| Archivo de opciones | Función |
|---|---|
| train_realesrnet_x4plus.yml | Primera fase 4× con pérdida L1 y pesos ESRGAN iniciales |
| train_realesrnet_x2plus.yml | Primera fase 2× con pesos compatibles del modelo 4× |
| train_realesrgan_x4plus.yml | Fase adversarial 4× con RealESRNet como punto de partida |
| train_realesrgan_x2plus.yml | Fase adversarial 2× con la salida de la primera fase |
| finetune_realesrgan_x4plus.yml | Ajuste con originales y degradación sintética |
| finetune_realesrgan_x4plus_pairdata.yml | Ajuste con parejas reales |

Las configuraciones de producción heredan cientos de miles de iteraciones del proyecto original. En este equipo comienza con un lote pequeño y un límite explícito de pasos. Los comandos siguientes sirven para comprobar tus datos antes de un entrenamiento largo.

```powershell
.\train.cmd fit configs\train_realesrnet_x2plus.yml phase1 --gt . --list list.txt --steps 10 --batch 1 --size 64
.\train.cmd fit configs\train_realesrgan_x2plus.yml phase2 --gt . --list list.txt --initial phase1\step-10\KGen_x2.onnx --steps 10 --batch 1 --size 64
.\train.cmd fit configs\finetune_realesrgan_x4plus_pairdata.yml tune --gt . --lq . --list pairs.txt --steps 10 --batch 1 --size 64 --save 5
.\train.cmd fit configs\finetune_realesrgan_x4plus_pairdata.yml continued --gt . --lq . --list pairs.txt --steps 20 --batch 1 --size 64 --resume tune\step-10
```

- El lado del recorte debe ser múltiplo de ocho y al menos 32. El tamaño de la cola debe ser múltiplo del lote. Usa --queue 0 para desactivarla.
- Si solo hay originales, se generan recortes con reflexión, desenfoque, cambios de tamaño, ruido gaussiano o Poisson, JPEG y filtrado sinc. La compresión se realiza con el codificador JPEG de Rust. El muestreo y la compresión pueden dar resultados diferentes de BasicSR.
- Usa --from-scratch para ignorar pesos previos. Con --initial y --discriminator puedes cargar pesos propios compatibles. Para entrenar una arquitectura SRVGG selecciona su nombre con -n y aporta sus pesos correspondientes.
- Puedes ajustar num_feat, num_block y num_grow_ch en network_g para crear una RRDBNet propia. Con dimensiones distintas utiliza --from-scratch o pesos de la misma arquitectura.
- La pérdida perceptual se calcula con las capas convolucionales de VGG19. El archivo vgg19.safetensors contiene los parámetros de features del modelo oficial vgg19-dcbb9e9d.pth de PyTorch.
- Cada instantánea incluye generador, EMA, momentos de Adam, discriminador si procede, paso y modelo ONNX. El registro losses.csv separa las pérdidas del generador y las respuestas del discriminador. Al reanudar, --steps indica el total acumulado. La cola de imágenes y la secuencia aleatoria se reinician.
- --validate recibe una lista de parejas. Se evalúan las imágenes enteras con la red EMA sin aplicar las degradaciones. Se guardan PNG y el PSNR promedio en RGB. También se admite datasets.val con dataroot_gt y dataroot_lq.
- Los ajustes de infraestructura del YAML original para NCCL, TensorBoard y W&B no se utilizan. Este entrenador ejecuta un proceso local y escribe CSV. No transmite datos ni métricas a servicios externos.

## Conversión de pesos

```powershell
.\train.cmd convert model.pth photo_x4.onnx -n RealESRGAN_x4plus
.\train.cmd convert model.pth fast_x4.onnx -n RealESRGAN_x4plus --fp16
.\train.cmd convert ..\models\realesr-general-x4v3.onnx compact.onnx -n realesr-general-x4v3
```

El lector PTH admite contenedores ZIP de PyTorch con tensores FP32 contiguos. Lee los datos sin ejecutar Python. Elige params_ema y después params, o especifica --key params. Los archivos antiguos sin contenedor ZIP deben estar en formato safetensors. También admite los ONNX FP32 de estas arquitecturas. Incluye x2 en el nombre de salida de los modelos 2× para que el programa de inferencia detecte la escala.

## Compilación

Ejecuta .\build.cmd para compilar y probar con Cargo. El directorio libtorch incluido procede de la [distribución CPU para Windows x64 de PyTorch](https://download.pytorch.org/libtorch/cpu/libtorch-win-shared-with-deps-2.9.0%2Bcpu.zip). Si necesitas restaurarlo, extrae el ZIP en esta carpeta. Conserva la carpeta src del proyecto principal porque ambos programas comparten el lector de tensores ONNX.

## Ajuste realizado de KGen Photo

Se partió de 4xLSDIRCompactR. Se prepararon ocho recortes de 192 × 192 por cada una de las 800 imágenes de entrenamiento de DIV2K. Las entradas miden 48 × 48 y combinan reducción por área, cúbica o Lanczos y JPEG en aproximadamente una cuarta parte. El entrenamiento en CPU tomó recortes de 64 × 64 de la referencia con rotaciones y volteos.

SRVGGNetCompact tiene 16 convoluciones intermedias de 64 canales. Se optimizó la pérdida L1 con Adam en 16.000 pasos de cuatro muestras, con EMA de 0,995. La tasa inicial de 0,00001 se redujo a la mitad en los pasos 8.000 y 13.000. El paso final obtuvo el mayor PSNR y SSIM en las primeras 20 imágenes de validación. Las 80 siguientes se reservaron para evaluar. Es un ajuste supervisado sin fase adversarial adicional.

Desde training puedes repetir el ajuste o exportar los pesos ya entrenados.

~~~powershell
.\train.cmd fit configs\photo.yml new-run --threads 5
.\train.cmd convert runs\photo\step-16000\ema.safetensors photo_x4.onnx -n KGen-Photo_x4 --fp16
~~~

El directorio runs/photo contiene el estado final y el historial. Los datos y las ejecuciones locales quedan fuera de Git.

## AnimeLite y AnimeDetail 4×

El perfil KGen-AnimeLite_x4 usa 32 canales, una convolución de entrada, cuatro intermedias y una de salida, PReLU, PixelShuffle y conexión residual. Se entrena desde cero sobre 3.442 pares de anime con recortes de 64 píxeles de alta resolución, aumentos, Adam, pérdida L1 y EMA de 0,97. La procedencia, el recorte, el filtro y la compresión de cada par se registran en data/anime/manifest.csv. Los datos locales quedan fuera de Git.

Anime.cmd usa la EMA del paso 10.500 de runs/anime. AnimeDetail.cmd usa una rama que parte del paso 8.000 y se ajustó 3.000 pasos adicionales con otra semilla. Se exportó el paso 2.500 de la rama. El parámetro detail_gain añade al objetivo un 45 % de su diferencia con una media local de 5 × 5 y limita los valores a [0,1]. Con cero se conserva el objetivo normal. Las dos variantes usan el mismo perfil de conversión.

La ejecución principal llega a 120.000 pasos con cuatro hilos y valida cada 500. Los archivos runs/anime.log y runs/anime/losses.csv muestran el progreso. SelectAnime.ps1 sigue el proceso indicado por TrainerId hasta su salida, exporta la mejor EMA por PSNR a FP16 y actualiza runs/anime/best.txt. AnimePreview.cmd consulta ese archivo al arrancar. La selección automática no sustituye los modelos estables ni garantiza la mejor calidad perceptual. Tras reiniciar Windows se puede ejecutar el selector una vez sin argumentos para recuperar el mejor estado completo.

Desde training, para reproducir cada fase en una carpeta nueva o reanudar desde un ejemplo de estado guardado, elige el comando correspondiente.

~~~powershell
.\train.cmd fit configs/anime.yml new-anime --from-scratch --threads 4 --validate data/anime/val.txt
.\train.cmd fit configs/anime-detail.yml new-detail --threads 3 --validate data/anime/val.txt
.\train.cmd fit configs/anime.yml resumed-anime --resume runs/anime/step-30000 --threads 4 --validate data/anime/val.txt
~~~

El selector actual lee runs/anime. Si se reanuda en otro directorio, exporta sus pesos con train.cmd convert y el perfil KGen-AnimeLite_x4. Los pesos de la rama de detalle se pueden reproducir con train.cmd, que ejecuta TrainDetail.exe para que una compilación nueva no interfiera con el proceso original.

## Ajuste de restauración KGen Clean

Consulta [RESTORATION_STUDY.md](RESTORATION_STUDY.md) para el diagnóstico, las métricas de referencia, el método y los límites de esta ronda. Las opciones `configs/photo-clean.yml` y `configs/anime-clean.yml` parten de los pesos Real-ESRGAN x4plus y x4plus Anime 6B, respectivamente, y entrenan con desenfoque, reescalado aleatorio, ruido gaussiano/Poisson y JPEG en dos etapas.

Las listas `data/photo-clean-gt.txt` y `data/anime-clean-gt.txt` contienen sólo la partición de entrenamiento. El entrenador sintetiza una entrada degradada en cada iteración, así que para esta ronda no se pasa `--lq`. Photo Clean mezcla recortes fotográficos y de retratos; Anime Clean usa sólo el conjunto de anime. Las particiones de prueba se reservan para la comparación.

El objetivo GT limpio se conserva en todos los lotes. `gt_usm` sólo controla el afilado usado al sintetizar la entrada degradada; las pérdidas `l1_gt_usm`, `percep_gt_usm` y `gan_gt_usm` reciben una sola copia USM cuando se activan. Esta separación evita afilar dos veces los objetivos L1/perceptuales.

La sesión refinada de dos horas terminó en el límite previsto y guarda su estado local en `runs/quality-study/refined-status.json`. Para una ronda nueva con carpetas de salida vacías, el lanzador es:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\RunRefinedQualityStudy.ps1 -BudgetMinutes 91 -PhotoMinutes 30
```

El entrenamiento de esta ronda usó CPU; el equipo no dispone de CUDA. DirectML se usó para inferencia y medición de velocidad. Photo Clean Edge EMA 4.500 y Anime Clean Edge EMA 7.500 pasaron una comparación FP16/DirectML de 100 imágenes y cinco degradaciones: ambos superan LPIPS de las referencias x4plus oficiales en todos los casos degradados y sus exportaciones FP16 conservan las métricas FP32. La revisión visual todavía muestra suavidad en retratos con daño fuerte; hay una rama de entrenamiento con mayor pérdida de bordes para decidir si mejora ese equilibrio antes de incluir el perfil fotográfico en el paquete. Consulta [RESTORATION_STUDY.md](RESTORATION_STUDY.md) para los CSV, las métricas completas y los límites.


## Refinado perceptual sin GAN

El entrenador permite calcular VGG19 también con `RealESRNetModel`, sin activar el discriminador. Esto permite ajustar una red compacta con L1 contra el objetivo limpio y una pérdida perceptual pequeña, sin USM ni GAN. Las configuraciones `photo-vgg-adapt.yml` y `anime-vgg-adapt.yml` sintetizan degradaciones de varias etapas y usan VGG con peso 0,0015.

Los lanzadores parten de las EMAs estables y requieren una carpeta de salida nueva:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\RunPhotoVggAdapt.ps1 -Output runs/quality-study/photo-vgg-local -Threads 6 -Steps 100000
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\RunAnimeVggAdapt.ps1 -Output runs/quality-study/anime-vgg-local -Threads 4 -Steps 100000
```

La sesión completada guardó sus checkpoints en `runs/quality-study/photo-vgg-adapt/` y `runs/quality-study/anime-vgg-adapt/`. Los primeros checkpoints medidos no pasaron LPIPS bajo ruido/JPEG. El ejecutable experimental se reconstruyó desde `training/src/train.rs`; para usar estos lanzadores después de descargar el código, recompila con `build.cmd` y las DLL locales de LibTorch. No reemplaces los modelos estables hasta que las comparaciones de LPIPS, nitidez y ruido, además de la revisión visual, pasen.

## Refinado con pérdida de bordes

El entrenador admite `train.edge_opt.loss_weight` para sumar una pérdida L1 de gradientes horizontal y vertical. El valor real aplicado queda en `l_g_edge` de `losses.csv`; si no se define, el término permanece desactivado. Los perfiles incluyen `configs/anime-clean-edge.yml`, `configs/photo-clean-edge.yml`, `configs/photo-clean-edge-detail.yml` (0,3) y `configs/photo-clean-edge-strong.yml` (1,0).

Los lanzadores necesitan una carpeta de checkpoint local y una carpeta de salida nueva:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\RunAnimeCleanEdge.ps1 -Resume runs/quality-study/anime-clean-usmfix-ema99-5k/step-5000 -Output runs/quality-study/anime-edge-next -Steps 10000
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\RunPhotoCleanEdge.ps1 -Resume runs/quality-study/photo-clean-perceptual-3000/step-3000 -Output runs/quality-study/photo-edge-next -Steps 4500

.\train.cmd fit configs/photo-clean-edge-detail.yml runs/quality-study/photo-clean-edge-detail --gt data --list data/photo-clean-gt.txt --vgg vgg19.safetensors --size 96 --batch 1 --save 250 --steps 5500 --model RealESRGAN_x4plus --resume runs/quality-study/photo-clean-edge-4500/step-4500

.\train.cmd fit configs/photo-clean-edge-strong.yml runs/quality-study/photo-clean-edge-strong --gt data --list data/photo-clean-gt.txt --vgg vgg19.safetensors --size 96 --batch 1 --save 250 --steps 6000 --model RealESRGAN_x4plus --resume runs/quality-study/photo-clean-edge-detail/step-5500
```

La referencia, los degradados y las salidas se comparan con `scripts/run_degradation_benchmark.py`. La rama de foto a 6.000 pasos y peso de borde 1,0 es el perfil distribuible `KGen-PhotoCleanEdge_x4`; la rama anime de 7.500 pasos conserva su peso 0,05. Las ramas de entrenamiento existentes no cambian al añadir estos perfiles: la pérdida de borde sólo afecta a la ejecución cuya configuración la incluya.
