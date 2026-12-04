//! Вывести вспомогательный файл бандла в stdout.
//! cargo run --profile fast-release -p synaptix-cli --example bundle_cat -- MODEL.syn quant_manifest.json
fn main() {
    let mut a = std::env::args().skip(1);
    let (path, name) = (a.next().expect("MODEL.syn"), a.next().expect("файл"));
    let b = synaptix_bundle::Bundle::open(std::path::Path::new(&path)).expect("open bundle");
    let bytes = b.read_file(&name).expect("нет такого файла");
    use std::io::Write;
    std::io::stdout().write_all(&bytes).unwrap();
}
