# KGen ESGAN

Superresolución local en Rust para Windows x64. Amplía imágenes con DirectML y modelos ONNX. Puedes instalar un solo modelo sin descargar el entorno de entrenamiento ni enviar tus fotos a un servidor.

**[Descargas y versiones](https://github.com/Spinnin34/KGen-ESGAN/releases/latest)** · [Integración y API](INTEGRATION.md) · [Mediciones 4×](benchmarks/PROFILES.md) · [Entrenamiento](training/TRAINING.md)

## Perfiles de detalle 0.1.1

Portrait, Photo y AnimeRefined combinan dos redes con realce de luminancia limitado. Ofrecen mayor contraste de bordes y menor LPIPS, a cambio de más tiempo y menor PSNR. [Ver comparativa](benchmarks/DETAIL.md) · [Descargar la versión ligera anterior](https://github.com/Spinnin34/KGen-ESGAN/releases/tag/v0.1.0).

## Inicio rápido

**[Descargar el paquete inicial de Windows x64](https://github.com/Spinnin34/KGen-ESGAN/releases/download/v0.1.1/KGen-Starter-Windows-x64.zip)**

Descomprime el ZIP y arrastra una foto a Portrait.cmd o una ilustración a AnimeRefined.cmd. Este paquete incluye únicamente esos dos perfiles y el motor. Para añadir un modelo coloca su ONNX de la misma versión en fp16.

En KGen View abre el diálogo de tamaño, elige un perfil KGen ESGAN y acepta la instalación indicada. El modo local sigue disponible sin conexión.

Para usar el motor por separado descarga Install.ps1 desde la publicación. Desde PowerShell en esa carpeta ejecuta

~~~powershell
.\Install.ps1 -Model KGen-Portrait_x4
& "$env:LOCALAPPDATA\KGenESGAN\v0.1.1\kgen.exe" --fast -n KGen-Portrait_x4 -i input.png -o result.png -s 4 -t 256
~~~

El instalador descarga el motor, DirectML y solo los pesos FP16 del perfil. Usa siempre --fast con esta instalación. Para instalar otro perfil repite el comando cambiando -Model. Para actualizar repite la instalación y usa la ruta de versión que imprime. El instalador comprueba tamaño y SHA-256. No hay firma Authenticode. Eliminar la carpeta de la versión desinstala esa copia.

| Identificador | Escala nativa | Uso recomendado |
|---|---|---|
| KGen-Portrait_x4 | 4× | Retratos y equipos modestos |
| KGen-AnimeRefined_x4 | 4× | Ilustración y líneas |
| KGen-Photo_x4 | 4× | Fotografía suave |
| KGen-Fusion_x4 | 4× | Detalles de textura con mayor consumo |
| Paragon-Nano_x2 | 2× | Doble resolución |

La salida puede ir de 0,1× a 8× mediante remuestreo tras la red. Con poca memoria prueba -t 128. Usa rutas de salida nuevas. La restauración facial puede cambiar rasgos y requiere pesos adicionales. Para vídeo instala FFmpeg y ffprobe.

## Actualizaciones

El visor anuncia las versiones aprobadas mediante su propio canal de actualización. El instalador independiente consulta la última publicación estable de GitHub al ejecutarlo. Consulta [cómo publicar nuevos modelos](RELEASING.md).

## Desarrollo

Clona el repositorio y ejecuta cargo build --release --locked con Rust estable en Windows x64. Los archivos grandes se distribuyen por separado. Copia DirectML.dll junto al ejecutable y los pesos de media precisión en fp16. La ejecución --cpu y el modo de precisión completa requieren los pesos FP32 en models. Las pruebas completas requieren los modelos de referencia locales. Los conjuntos de entrenamiento, LibTorch, resultados visuales y pesos faciales no están en Git.

Consulta [la migración y procedencia](MIGRATION.md), [los modelos de fotografía](benchmarks/RESULTS.md) y [las pruebas de anime](benchmarks/ANIME.md). Se mantienen la licencia Apache del repositorio y los avisos BSD del proyecto original en LICENSE-BSD. Los pesos y dependencias conservan sus condiciones de origen.
