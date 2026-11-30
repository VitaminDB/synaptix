//! Упаковка моделей `synaptix` в пакеты `pacman` (`.pkg.tar.zst`) для системной службы
//! `synaptixd` (x86_64, aarch64, предсобранный кэш графов NPU Hexagon, MFA `any`).
//!
//! Заменяет старый bash-скрипт `packaging/models/build.sh` и принимает рецепты в TOML
//! (а также совместим с прежним форматом `.conf`). Все параметры задаются аргументами CLI
//! и полями рецепта без переменных окружения.

use std::collections::HashMap;
use std::fs;
use std::os::unix::fs::symlink;
use std::path::{Path, PathBuf};
use std::process::Command;

use serde::Deserialize;

/// Встроенный калибровочный корпус для NPU-квантизации TTS (24 фразы: ru / en / kk).
/// Подключается в рецепте через `calib = "builtin:tts"`.
pub const BUILTIN_TTS_CALIB: &str = "\
ru|Привет! Сегодня отличный день, чтобы начать что-то новое.
ru|Пожалуйста, повторите это слово медленно и чётко.
ru|Ближайшая станция метро находится в пяти минутах ходьбы отсюда.
ru|Мы встретимся в среду в половине восьмого вечера у входа в библиотеку.
ru|Температура воздуха днём поднимется до двадцати трёх градусов.
ru|Как вы думаете, почему этот вопрос оказался таким сложным?
ru|Отлично! Ты сделал это без единой ошибки.
ru|Нейросеть работает прямо на телефоне, без подключения к интернету.
en|Hello! Today is a great day to start something new.
en|Please repeat this word slowly and clearly.
en|The nearest subway station is a five minute walk from here.
en|We will meet on Wednesday at half past seven near the library entrance.
en|She sells sea shells by the sea shore, and the shells she sells are surely seashells.
en|Could you tell me why this question turned out to be so difficult?
en|Great job! You did it without a single mistake.
en|The weather will be sunny with a light breeze in the afternoon.
kk|Сәлеметсіз бе! Бүгін жаңа нәрсе бастауға тамаша күн.
kk|Осы сөзді баяу әрі анық қайталаңызшы.
kk|Ең жақын метро бекеті осы жерден бес минуттық жерде.
kk|Біз сәрсенбі күні кешкі сағат жеті жарымда кітапхана кіреберісінде кездесеміз.
kk|Керемет! Сіз бір де бір қатесіз орындадыңыз.
kk|Ауа райы түстен кейін ашық, әлсіз жел болады.
kk|Бұл сұрақ неге соншалықты қиын болды деп ойлайсыз?
kk|Нейрожелі интернетсіз, тікелей телефонда жұмыс істейді.
";

pub struct PackageModelArgs {
    pub recipes: Vec<PathBuf>,
    pub out_dir: PathBuf,
    pub work_dir: PathBuf,
    pub targets: Vec<String>,
    pub npu_arch: String,
    pub npu_device: String,
    pub npu_cache_script: Option<PathBuf>,
    pub packager: String,
    pub no_repo_add: bool,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Recipe {
    pub id: String,
    pub title: String,
    pub kind: String,
    #[serde(alias = "model_arch")]
    pub arch: String,
    #[serde(default)]
    pub languages: Vec<String>,
    #[serde(default = "default_license")]
    pub license: String,
    #[serde(default)]
    pub description: String,
    pub src: String,
    #[serde(default)]
    pub calib: Option<String>,
    #[serde(default = "default_calib_limit")]
    pub calib_limit: usize,
    #[serde(default = "default_ver")]
    pub ver: String,
    #[serde(default = "default_rel")]
    pub rel: String,
    #[serde(default)]
    pub npu: bool,
    #[serde(default)]
    pub int8: bool,
    #[serde(default)]
    pub int8_devices: Option<Vec<String>>,
    #[serde(default)]
    pub quant_args: Vec<String>,
    #[serde(default = "default_precision")]
    pub precision: String,
}

fn default_license() -> String { "Apache-2.0".into() }
fn default_calib_limit() -> usize { 256 }
fn default_ver() -> String { "1".into() }
fn default_rel() -> String { "1".into() }
fn default_precision() -> String { "f16".into() }

impl Recipe {
    pub fn load(path: &Path) -> Result<Self, String> {
        let text = fs::read_to_string(path)
            .map_err(|e| format!("{}: {e}", path.display()))?;
        if path.extension().and_then(|e| e.to_str()) == Some("conf") {
            Self::parse_legacy_conf(&text)
        } else {
            toml::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))
        }
    }

    fn parse_legacy_conf(text: &str) -> Result<Self, String> {
        let mut map: HashMap<String, String> = HashMap::new();
        for raw in text.lines() {
            let line = raw.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let Some((k, v)) = line.split_once('=') else { continue };
            let v = v.trim();
            let unquoted = v
                .strip_prefix('"')
                .and_then(|s| s.strip_suffix('"'))
                .or_else(|| v.strip_prefix('\'').and_then(|s| s.strip_suffix('\'')))
                .unwrap_or(v);
            map.insert(k.trim().to_string(), expand_home(unquoted));
        }
        let req = |k: &str| -> Result<String, String> {
            map.get(k)
                .cloned()
                .ok_or_else(|| format!("в рецепте отсутствует поле {k}"))
        };
        let langs = map
            .get("LANGS")
            .map(|s| s.split_whitespace().map(String::from).collect())
            .unwrap_or_default();
        let quant_args = map
            .get("QUANT_ARGS")
            .map(|s| s.split_whitespace().map(String::from).collect())
            .unwrap_or_default();
        Ok(Self {
            id: req("ID")?,
            title: req("TITLE")?,
            kind: req("KIND")?,
            arch: req("MODEL_ARCH")?,
            languages: langs,
            license: map.get("LICENSE").cloned().unwrap_or_else(default_license),
            description: map.get("DESC").cloned().unwrap_or_default(),
            src: req("SRC")?,
            calib: map.get("CALIB").cloned().filter(|s| !s.is_empty()),
            calib_limit: map
                .get("CALIB_LIMIT")
                .and_then(|s| s.parse().ok())
                .unwrap_or_else(default_calib_limit),
            ver: map.get("VER").cloned().unwrap_or_else(default_ver),
            rel: map.get("REL").cloned().unwrap_or_else(default_rel),
            npu: map.get("NPU").map(|s| s == "1" || s == "true").unwrap_or(false),
            int8: map.get("INT8").map(|s| s == "1" || s == "true").unwrap_or(false),
            int8_devices: None,
            quant_args,
            precision: map.get("PRECISION").cloned().unwrap_or_else(default_precision),
        })
    }
}

fn expand_home(s: &str) -> String {
    if let Ok(home) = std::env::var("HOME") {
        if let Some(rest) = s.strip_prefix("~/") {
            return format!("{home}/{rest}");
        }
        if s.contains("$HOME") {
            return s.replace("$HOME", &home);
        }
    }
    s.to_string()
}

fn toml_string_list(items: &[String]) -> String {
    let parts: Vec<String> = items.iter().map(|s| format!("{s:?}")).collect();
    format!("[{}]", parts.join(", "))
}

pub fn render_manifest(r: &Recipe, file: &str, devices: &[&str], precision: &str) -> String {
    let devs: Vec<String> = devices.iter().map(|s| s.to_string()).collect();
    format!(
        "id = {id:?}\n\
         title = {title:?}\n\
         kind = {kind:?}\n\
         arch = {arch:?}\n\
         languages = {langs}\n\
         license = {lic:?}\n\
         description = {desc:?}\n\
         package = \"synaptix-model-{id}\"\n\
         \n\
         [[variant]]\n\
         file = {file:?}\n\
         devices = {devs}\n\
         precision = {prec:?}\n",
        id = r.id,
        title = r.title,
        kind = r.kind,
        arch = r.arch,
        langs = toml_string_list(&r.languages),
        lic = r.license,
        desc = r.description,
        file = file,
        devs = toml_string_list(&devs),
        prec = precision,
    )
}

fn is_newer(a: &Path, b: &Path) -> bool {
    let Ok(ma) = fs::metadata(a).and_then(|m| m.modified()) else { return true };
    let Ok(mb) = fs::metadata(b).and_then(|m| m.modified()) else { return true };
    ma > mb
}

fn build_pacman_pkg(
    work: &Path,
    out: &Path,
    name: &str,
    ver: &str,
    rel: &str,
    arch: &str,
    license: &str,
    tree: &Path,
    desc: &str,
    deps: &[&str],
    packager: &str,
) -> Result<(), String> {
    let b = work.join(format!("pkg-{name}-{arch}"));
    if b.exists() {
        fs::remove_dir_all(&b).map_err(|e| format!("rm {}: {e}", b.display()))?;
    }
    fs::create_dir_all(&b).map_err(|e| format!("mkdir {}: {e}", b.display()))?;
    symlink(tree, b.join("tree")).map_err(|e| format!("symlink tree: {e}"))?;

    let deps_str = deps
        .iter()
        .map(|d| format!("'{d}'"))
        .collect::<Vec<_>>()
        .join(" ");
    let pkgbuild = format!(
        "pkgname={name}\n\
         pkgver={ver}\n\
         pkgrel={rel}\n\
         pkgdesc={desc:?}\n\
         arch=('{arch}')\n\
         license=('{license}')\n\
         depends=({deps_str})\n\
         options=('!strip' '!debug')\n\
         package() {{\n\
             cp -a --dereference \"$startdir/tree/.\" \"$pkgdir/\"\n\
         }}\n"
    );
    fs::write(b.join("PKGBUILD"), pkgbuild).map_err(|e| format!("write PKGBUILD: {e}"))?;

    let status = Command::new("makepkg")
        .args(["-f", "-d", "--nocheck"])
        .current_dir(&b)
        .env("CARCH", arch)
        .env("PKGDEST", out)
        .env("PACKAGER", packager)
        .env("PKGEXT", ".pkg.tar.zst")
        .env("COMPRESSZST", "zstd -c -T0 -10 -")
        .status()
        .map_err(|e| format!("makepkg: {e}"))?;
    if !status.success() {
        return Err(format!("makepkg failed для {name} ({arch}): {status}"));
    }
    println!("  пакет {name} ({arch})");
    Ok(())
}

fn resolve_npu_script(explicit: Option<&Path>) -> Option<PathBuf> {
    if let Some(p) = explicit {
        return Some(p.to_path_buf());
    }
    if let Ok(cwd) = std::env::current_dir() {
        let cand = cwd.join("../synmobile/hw/npu/npu-cache-build.sh");
        if cand.is_file() {
            return Some(cand);
        }
    }
    None
}

pub fn run(args: PackageModelArgs) -> Result<(), Box<dyn std::error::Error>> {
    run_inner(args).map_err(|e| e.into())
}

fn run_inner(args: PackageModelArgs) -> Result<(), String> {
    if args.recipes.is_empty() {
        return Err("укажите хотя бы один рецепт (.toml / .conf)".into());
    }
    let self_bin = std::env::current_exe().map_err(|e| format!("current_exe: {e}"))?;
    fs::create_dir_all(&args.out_dir)
        .map_err(|e| format!("mkdir {}: {e}", args.out_dir.display()))?;
    fs::create_dir_all(&args.work_dir)
        .map_err(|e| format!("mkdir {}: {e}", args.work_dir.display()))?;
    let out_abs = fs::canonicalize(&args.out_dir).unwrap_or(args.out_dir.clone());
    let work_abs = fs::canonicalize(&args.work_dir).unwrap_or(args.work_dir.clone());

    for rpath in &args.recipes {
        let r = Recipe::load(rpath)?;
        println!("== {}", r.id);
        let src_raw = expand_home(&r.src);
        let src = fs::canonicalize(&src_raw)
            .map_err(|e| format!("исходник {}: {e}", src_raw))?;
        let ext = src
            .extension()
            .and_then(|s| s.to_str())
            .unwrap_or("syn");
        let w = work_abs.join(&r.id);
        fs::create_dir_all(&w).map_err(|e| format!("mkdir {}: {e}", w.display()))?;

        let npu_syn = w.join("model-npu.syn");
        let npu_cache_dir = w.join(format!("npu-{}", args.npu_arch));

        if (r.npu || r.int8) && (!npu_syn.is_file() || is_newer(&src, &npu_syn)) {
            let mut calib_path_out: Option<PathBuf> = None;
            if let Some(calib_spec) = &r.calib {
                let calib_input = if calib_spec == "builtin:tts" {
                    let p = w.join("tts-calib.txt");
                    fs::write(&p, BUILTIN_TTS_CALIB)
                        .map_err(|e| format!("write tts-calib.txt: {e}"))?;
                    p
                } else {
                    PathBuf::from(expand_home(calib_spec))
                };
                let cfile = w.join("model.calib");
                let st = Command::new(&self_bin)
                    .arg("calibrate")
                    .arg(&src)
                    .arg(&calib_input)
                    .arg("-o")
                    .arg(&cfile)
                    .arg("--limit")
                    .arg(r.calib_limit.to_string())
                    .status()
                    .map_err(|e| format!("calibrate: {e}"))?;
                if !st.success() {
                    return Err(format!("calibrate завершился с ошибкой: {st}"));
                }
                calib_path_out = Some(cfile);
            }
            let mut qcmd = Command::new(&self_bin);
            qcmd.arg("quantize")
                .arg(&src)
                .arg(&npu_syn)
                .args(["--format", "q8row", "--device", "cpu"]);
            if let Some(cf) = &calib_path_out {
                qcmd.arg("--calib").arg(cf);
            }
            for qa in &r.quant_args {
                qcmd.arg(qa);
            }
            let st = qcmd.status().map_err(|e| format!("quantize: {e}"))?;
            if !st.success() {
                return Err(format!("quantize завершился с ошибкой: {st}"));
            }
            if npu_cache_dir.exists() {
                let _ = fs::remove_dir_all(&npu_cache_dir);
            }
        }

        if r.npu && !npu_cache_dir.is_dir() {
            let script = resolve_npu_script(args.npu_cache_script.as_deref()).ok_or_else(|| {
                "не найден скрипт npu-cache-build.sh (укажите --npu-cache-script)".to_string()
            })?;
            let st = Command::new(&script)
                .arg(&npu_cache_dir)
                .arg("warmup")
                .arg(&npu_syn)
                .env("DEVICE", &args.npu_device)
                .status()
                .map_err(|e| format!("{}: {e}", script.display()))?;
            if !st.success() {
                return Err(format!("npu-cache-build.sh завершился с ошибкой: {st}"));
            }
        }

        let arches: Vec<String> = if r.kind == "mfa" {
            vec!["any".into()]
        } else {
            args.targets.clone()
        };

        for arch in &arches {
            let tree = w.join(format!("tree-{arch}"));
            if tree.exists() {
                fs::remove_dir_all(&tree).map_err(|e| format!("rm tree: {e}"))?;
            }
            let dst = tree.join("usr/share/synaptix/models").join(&r.id);
            fs::create_dir_all(&dst).map_err(|e| format!("mkdir dst: {e}"))?;

            let manifest = if r.npu && arch == "aarch64" {
                symlink(&npu_syn, dst.join("model.syn")).map_err(|e| format!("symlink: {e}"))?;
                render_manifest(&r, "model.syn", &["npu", "cpu"], "w8a16")
            } else if r.int8 && arch == "aarch64" {
                symlink(&npu_syn, dst.join("model.syn")).map_err(|e| format!("symlink: {e}"))?;
                let devs: Vec<&str> = r
                    .int8_devices
                    .as_ref()
                    .map(|v| v.iter().map(|s| s.as_str()).collect())
                    .unwrap_or_else(|| vec!["cpu"]);
                render_manifest(&r, "model.syn", &devs, "w8")
            } else if r.kind == "mfa" {
                let fname = format!("model.{ext}");
                symlink(&src, dst.join(&fname)).map_err(|e| format!("symlink: {e}"))?;
                render_manifest(&r, &fname, &["cpu"], "f32")
            } else {
                let fname = format!("model.{ext}");
                symlink(&src, dst.join(&fname)).map_err(|e| format!("symlink: {e}"))?;
                render_manifest(&r, &fname, &["cuda", "cpu", "npu"], &r.precision)
            };
            fs::write(dst.join("model.toml"), manifest)
                .map_err(|e| format!("write model.toml: {e}"))?;

            build_pacman_pkg(
                &work_abs,
                &out_abs,
                &format!("synaptix-model-{}", r.id),
                &r.ver,
                &r.rel,
                arch,
                &r.license,
                &tree,
                &format!("{} — модель synaptix для службы synaptixd", r.title),
                &[],
                &args.packager,
            )?;
        }

        if r.npu && args.targets.iter().any(|t| t == "aarch64") {
            let tree = w.join("tree-npu");
            if tree.exists() {
                fs::remove_dir_all(&tree).map_err(|e| format!("rm tree-npu: {e}"))?;
            }
            let cache_dst = tree.join("usr/lib/synaptix/npu-cache");
            fs::create_dir_all(&cache_dst).map_err(|e| format!("mkdir npu-cache: {e}"))?;
            symlink(&npu_cache_dir, cache_dst.join(&r.id))
                .map_err(|e| format!("symlink npu-cache: {e}"))?;

            let dep = format!("synaptix-model-{}", r.id);
            build_pacman_pkg(
                &work_abs,
                &out_abs,
                &format!("synaptix-model-{}-npu-{}", r.id, args.npu_arch),
                &r.ver,
                &r.rel,
                "aarch64",
                &r.license,
                &tree,
                &format!("{} — предсобранные графы NPU (Hexagon {})", r.title, args.npu_arch),
                &[&dep],
                &args.packager,
            )?;
        }
    }

    if !args.no_repo_add {
        for arch in &args.targets {
            let arch_dir = out_abs.join(arch);
            fs::create_dir_all(&arch_dir)
                .map_err(|e| format!("mkdir {}: {e}", arch_dir.display()))?;
            let mut pkgs: Vec<PathBuf> = Vec::new();
            let suffix_arch = format!("-{arch}.pkg.tar.zst");
            for entry in fs::read_dir(&out_abs).map_err(|e| format!("readdir out: {e}"))? {
                let Ok(ent) = entry else { continue };
                let p = ent.path();
                if !p.is_file() {
                    continue;
                }
                let Some(fname) = p.file_name().and_then(|s| s.to_str()) else { continue };
                if fname.starts_with("synaptix-model-")
                    && (fname.ends_with(&suffix_arch) || fname.ends_with("-any.pkg.tar.zst"))
                {
                    let dst = arch_dir.join(fname);
                    let _ = fs::remove_file(&dst);
                    fs::hard_link(&p, &dst)
                        .or_else(|_| fs::copy(&p, &dst).map(|_| ()))
                        .map_err(|e| format!("link {fname}: {e}"))?;
                    pkgs.push(dst);
                }
            }
            if !pkgs.is_empty() {
                let mut cmd = Command::new("repo-add");
                cmd.args(["-q", "-n", "-R", "synaptix.db.tar.zst"])
                    .current_dir(&arch_dir);
                for p in &pkgs {
                    cmd.arg(p.file_name().unwrap());
                }
                let _ = cmd.status();
            }
        }
    }

    println!("готово: {}", out_abs.display());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_toml_recipe_and_renders_manifest() {
        let toml = r#"
id = "omnivoice"
title = "OmniVoice (синтез речи)"
kind = "tts"
arch = "omnivoice"
languages = ["ru", "en", "kk"]
license = "Apache-2.0"
description = "Многоязычный синтез речи"
src = "~/Storage/Нейросети/Модели/omnivoice.syn"
calib = "builtin:tts"
calib_limit = 24
quant_args = ["--include", "llm.layers."]
precision = "f32"
ver = "1"
npu = true
"#;
        let r: Recipe = toml::from_str(toml).unwrap();
        assert_eq!(r.id, "omnivoice");
        assert!(r.npu);
        assert_eq!(r.calib.as_deref(), Some("builtin:tts"));
        let m = render_manifest(&r, "model.syn", &["npu", "cpu"], "w8a16");
        assert!(m.contains("package = \"synaptix-model-omnivoice\""));
        assert!(m.contains("devices = [\"npu\", \"cpu\"]"));
        assert!(m.contains("precision = \"w8a16\""));
    }

    #[test]
    fn parses_legacy_conf_recipe() {
        let conf = r#"
ID=w2v2-lv60-espeak
TITLE="wav2vec2 LV-60 (фонемы IPA)"
KIND=ctc
MODEL_ARCH=wav2vec2
LANGS="en"
LICENSE=Apache-2.0
DESC="Фонемное распознавание"
SRC=models/w2v2-lv60-espeak.syn
VER=1
NPU=1
"#;
        let r = Recipe::parse_legacy_conf(conf).unwrap();
        assert_eq!(r.id, "w2v2-lv60-espeak");
        assert_eq!(r.languages, vec!["en"]);
        assert!(r.npu);
    }
}
