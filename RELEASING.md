# Publicar modelos y actualizar el visor

1. Guarda los pesos FP16 en fp16 y los FP32 de referencia en models. Conserva el nombre y la escala si el perfil sigue siendo compatible. Verifica permisos de distribución y documenta procedencia y cambios.
2. Compila el ejecutable de Windows con cargo build --release --locked. Copia kgen.exe y DirectML.dll al directorio principal. Ejecuta las pruebas con cargo test --release --locked y cargo test --release --test models -- --ignored --test-threads=1. Compara velocidad y calidad con la versión anterior.
3. Ejecuta .\BuildCatalog.ps1 -Version v0.1.1 sustituyendo la versión por una nueva. Revisa catalog.json y confirma en Git el catálogo y los cambios de código. No añadas los pesos ni los datos.
4. Crea una publicación de GitHub con esa etiqueta y adjunta catalog.json, Install.ps1, kgen.exe, DirectML.dll y cada ONNX de fp16 como archivos individuales. Comprueba los nombres, tamaños y SHA-256 antes de marcarla como última versión estable. No reemplaces archivos de una versión publicada.
5. Para que el visor anuncie el cambio, actualiza src/imaging/esgan.json en KGen View con una copia revisada del catálogo. Añade al selector los identificadores nuevos si procede. Prueba la descarga con cargo test --locked esgan_install_check -- --ignored. Publica el visor mediante su flujo normal de beta. Su botón Actualizar aparece al seleccionar un perfil de una versión anterior. Esta vinculación evita que un cambio remoto de catálogo autorice por sí solo un ejecutable nuevo.
6. El instalador independiente consulta la última versión estable al ejecutarse. Las versiones conviven en %LOCALAPPDATA%\KGenESGAN. Conserva la versión previa hasta validar la nueva. Para volver atrás utiliza el ejecutable de la carpeta anterior o publica una corrección con una versión superior.

El catálogo no es una firma digital. Protege las cuentas de publicación y comprueba la integridad de los paquetes antes de distribuirlos.
