// Keep clap identifiers in English while localizing the text displayed by the CLI.
pub fn parse<T: clap::Parser>(args: impl IntoIterator<Item = std::ffi::OsString>) -> T {
    T::try_parse_from(args).unwrap_or_else(|e| {
        let mut message = e.to_string();
        for (from, to) in [
            ("[OPTIONS]", "[OPCIONES]"),
            ("<COMMAND>", "<COMANDO>"),
            ("Usage:", "Uso:"),
            ("Options:", "Opciones:"),
            ("Arguments:", "Argumentos:"),
            ("Commands:", "Comandos:"),
            ("Print help (see more with ''--help'')", "Mostrar la ayuda"),
            ("Print help", "Mostrar la ayuda"),
            (
                "Print this message or the help of the given subcommand(s)",
                "Mostrar ayuda general o de un subcomando",
            ),
            ("[default:", "[por defecto:"),
            ("[possible values:", "[valores posibles:"),
            (
                "For more information, try '--help'.",
                "Para más información, utiliza '--help'.",
            ),
            (
                "the following required arguments were not provided:",
                "faltan los siguientes argumentos obligatorios:",
            ),
            ("unexpected argument", "argumento inesperado"),
            (" found\n", "\n"),
            ("invalid value", "valor no válido"),
            ("cannot be used with", "no se puede usar con"),
            ("unrecognized subcommand", "subcomando desconocido"),
            ("tip:", "sugerencia:"),
            ("a similar argument exists:", "hay un argumento similar:"),
            ("a value is required for", "se necesita un valor para"),
            ("but none was supplied", "pero no se proporcionó ninguno"),
            ("invalid digit found in string", "se esperaba un número"),
            ("invalid float literal", "se esperaba un número decimal"),
        ] {
            message = message.replace(from, to);
        }
        if e.use_stderr() {
            eprint!("{message}");
        } else {
            print!("{message}");
        }
        std::process::exit(e.exit_code())
    })
}
