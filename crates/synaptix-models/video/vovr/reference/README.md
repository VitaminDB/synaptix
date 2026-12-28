# VOVR: конвертация и эталон

Источник — [VCLab-PolyU/VOVR](https://huggingface.co/VCLab-PolyU/VOVR), код — [PolyU-VCLab/VOVR](https://github.com/PolyU-VCLab/VOVR)
(MIT; части Wan — Apache-2.0, TAEHV — MIT). DINOv2 ViT-B/14 — facebookresearch (Apache-2.0).
Портирован вариант «Fast» с декодером `lrdec` (по умолчанию у авторов); полный FC-VAE и вариант из статьи
с оптическим потоком не перенесены.

```sh
python -I convert.py RELEASE_DIR CONFIG.json dinov2_vitb14_pretrain.pth OUT_DIR
syn-pack OUT_DIR -o vovr-fast.syn --id vovr-fast --arch vovr --purpose vfx
python vovr_ref.py REPO RELEASE_DIR ВИДЕО ref.safetensors 17 3000 256 2   # torch на CPU, F32
cargo run --profile fast-release -p synaptix-video-vovr --example vovr_check -- vovr-fast.syn ref.safetensors
```

Отличия от кода авторов: видео идёт потоком, а не целиком в памяти; плитки DiT — равномерным шагом; декодер
считает кадр целиком, а не плитками; ключи внимания хранятся до RoPE (результат тот же, длина не ограничена).
