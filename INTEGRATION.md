# KGen en aplicaciones locales

La instalación mínima de GitHub incluye solo el motor, DirectML y los perfiles FP16 seleccionados. Usa --fast. Los ejemplos con lanzadores, perfiles JSON, FP32 y restauración facial presuponen una distribución completa o un entorno de desarrollo con los archivos indicados.

Windows x64. Descomprime el paquete en una carpeta con permisos de lectura. Mantén juntos kgen.exe, DirectML.dll, models, fp16, profiles y faces. La aplicación no necesita Python, conexión a Internet ni los archivos de entrenamiento. Usa DirectML por defecto. Añade --cpu para equipos sin GPU compatible. Para vídeo instala FFmpeg y ffprobe en PATH.

## Uso inmediato

Arrastra una imagen o carpeta a Portrait.cmd o AnimeRefined.cmd. Ambos amplían 4× con bloques de 256 y conservan el original. La restauración facial generativa queda desactivada porque puede alterar los rasgos. Usa un destino nuevo en cada ejecución.

~~~powershell
.\kgen.exe models
.\kgen.exe --config profiles\portrait.json -i input.png -o result.png
.\kgen.exe --config profiles\anime.json -i input.png -o result3.png -s 3
.\kgen.exe --config profiles\double.json -i input.png -o result2.png --cpu
.\Enhance.ps1 -Source input.png -Destination result8.png -Profile portrait -Scale 8
~~~

El archivo JSON admite model, scale, tile, fast y face_enhance. El nombre del modelo y la escala son obligatorios. Las opciones explícitas -n, -s y -t tienen prioridad. Usa --fp32 para desactivar FP16. Con poca memoria prueba tile de 128. Cero procesa la imagen entera. La salida completa también ocupa memoria.

Las dimensiones de salida son las de entrada multiplicadas por scale, redondeadas hacia abajo con un mínimo de un píxel. Portrait, AnimeRefined y Photo son redes 4×. Double usa Paragon Nano 2×. Las demás escalas se obtienen mediante Lanczos después de la red. Una ampliación de 8× contiene 64 veces más píxeles que la entrada.

## Integración HTTP

Abre Server.cmd una vez. Escucha solo en 127.0.0.1. Cierra la consola para detenerlo. La API procesa una solicitud cada vez y reutiliza la sesión si se mantienen modelo y restauración facial. Evita arrancar un proceso nuevo por fotograma. Consulta GET /models para listar identificadores, escalas nativas y límites. GET /health-check comprueba disponibilidad.

~~~powershell
$base = 'http://127.0.0.1:5000'
$catalog = Invoke-RestMethod "$base/models"
$bytes = [IO.File]::ReadAllBytes((Resolve-Path input.png).Path)
$request = @{input=@{img='data:image/png;base64,'+[Convert]::ToBase64String($bytes);version='KGen-Portrait_x4';scale=4;tile=256;face_enhance=$false}}
$response = Invoke-RestMethod "$base/predictions" -Method Post -ContentType application/json -Body ($request|ConvertTo-Json)
[IO.File]::WriteAllBytes((Join-Path $PWD 'result.png'),[Convert]::FromBase64String($response.output.Split(',')[1]))
~~~

Para anime usa KGen-AnimeRefined_x4. La respuesta incluye model, native_scale, scale, width, height y output en PNG base64. El servidor acepta los identificadores y los alias de /models. Si omites la versión y la escala, conserva General v3 y 2× por compatibilidad. Límite de 32 MiB de petición, 8 megapíxeles de entrada y 64 de salida. Los errores de predicción devuelven 422 y un campo error. La API no descarga imágenes y procesa los bytes en memoria.

Los perfiles opcionales `KGen-PhotoCleanEdge_x4` y `KGen-AnimeCleanEdge_x4` aparecen en GET /models. Instala el ONNX de cada perfil junto a `kgen.exe` en `fp16/`; la API los ejecuta en FP16 automáticamente y no descarga pesos por sí sola. El instalador independiente puede añadir un solo perfil:

~~~powershell
.\Install.ps1 -Model KGen-PhotoCleanEdge_x4
.\Install.ps1 -Model KGen-AnimeCleanEdge_x4
~~~

## Integración directa

En una aplicación compatible con ONNX Runtime puedes cargar los archivos de models (FP32) o fp16 (pesos de media precisión). Los nuevos modelos esperan un lote de una imagen RGB NCHW en float32 normalizado a [0,1]. Devuelven RGB NCHW float32 a 4×. Limita la salida a [0,1] antes de convertirla. Conserva el orden RGB, el alfa aparte y al menos seis píxeles de contexto si divides la entrada para Portrait o AnimeRefined. Los SHA256.txt permiten comprobar los pesos.

Este paquete se ha preparado para uso local. Comprueba las licencias y los derechos de cada modelo, biblioteca y conjunto de datos antes de redistribuir. Consulta MIGRATION.md y los informes de benchmarks.
