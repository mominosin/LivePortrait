# AWS EC2 でのLivePortrait セットアップガイド

このガイドでは、AWS EC2インスタンス上でLivePortraitを実行するための完全なセットアップ手順を説明します。

## 目次
1. [EC2インスタンスの選択](#1-ec2インスタンスの選択)
2. [インスタンスの起動と接続](#2-インスタンスの起動と接続)
3. [システム依存関係のインストール](#3-システム依存関係のインストール)
4. [Python環境のセットアップ](#4-python環境のセットアップ)
5. [LivePortraitのインストール](#5-liveportraitのインストール)
6. [事前学習済みモデルのダウンロード](#6-事前学習済みモデルのダウンロード)
7. [動作確認](#7-動作確認)
8. [Gradio Webインターフェースの起動](#8-gradio-webインターフェースの起動)
9. [カスタマイズポイント](#9-カスタマイズポイント)
10. [パフォーマンス最適化](#10-パフォーマンス最適化)
11. [トラブルシューティング](#11-トラブルシューティング)

---

## 1. EC2インスタンスの選択

### 推奨インスタンスタイプ

| インスタンス | GPU | VRAM | 用途 | 月額概算 |
|------------|-----|------|------|---------|
| **g4dn.xlarge** | T4 | 16GB | 開発・テスト | ~$400 |
| **g5.xlarge** | A10G | 24GB | 本番運用（推奨） | ~$800 |
| **p3.2xlarge** | V100 | 16GB | 高速処理 | ~$2,200 |
| **p4d.24xlarge** | A100 x8 | 320GB | 大規模バッチ処理 | ~$25,000 |

### 最小要件
- **GPU**: NVIDIA GPU（CUDA 11.1以上対応）
- **VRAM**: 8GB以上（16GB推奨）
- **RAM**: 16GB以上
- **ストレージ**: 50GB以上（モデル約3GB + データ）

### AMI選択
- **推奨**: Deep Learning AMI (Ubuntu 22.04) - CUDAとドライバがプリインストール済み
- **代替**: Ubuntu 22.04 LTS + 手動でCUDAインストール

---

## 2. インスタンスの起動と接続

### セキュリティグループ設定
```
インバウンドルール:
- SSH (22): 自分のIPのみ
- Custom TCP (8890): Gradio UI用（必要に応じて）
```

### 接続
```bash
# SSHで接続
ssh -i your-key.pem ubuntu@<EC2_PUBLIC_IP>

# Gradio用にポートフォワーディング（ローカルからアクセスする場合）
ssh -i your-key.pem -L 8890:localhost:8890 ubuntu@<EC2_PUBLIC_IP>
```

---

## 3. システム依存関係のインストール

### 3.1 パッケージ更新
```bash
sudo apt update && sudo apt upgrade -y
```

### 3.2 FFmpegインストール
```bash
sudo apt install -y ffmpeg

# バージョン確認
ffmpeg -version
ffprobe -version
```

### 3.3 CUDAの確認（Deep Learning AMI使用時は不要）
```bash
# CUDAバージョン確認
nvcc -V

# GPUが認識されているか確認
nvidia-smi
```

### 3.4 CUDAが入っていない場合のインストール
```bash
# CUDA 11.8の例
wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-keyring_1.1-1_all.deb
sudo dpkg -i cuda-keyring_1.1-1_all.deb
sudo apt update
sudo apt install -y cuda-toolkit-11-8

# 環境変数設定
echo 'export PATH=/usr/local/cuda-11.8/bin:$PATH' >> ~/.bashrc
echo 'export LD_LIBRARY_PATH=/usr/local/cuda-11.8/lib64:$LD_LIBRARY_PATH' >> ~/.bashrc
source ~/.bashrc
```

---

## 4. Python環境のセットアップ

### 4.1 Minicondaインストール
```bash
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
bash Miniconda3-latest-Linux-x86_64.sh -b -p $HOME/miniconda
eval "$($HOME/miniconda/bin/conda shell.bash hook)"
conda init
source ~/.bashrc
```

### 4.2 仮想環境作成
```bash
conda create -n LivePortrait python=3.10 -y
conda activate LivePortrait
```

---

## 5. LivePortraitのインストール

### 5.1 リポジトリクローン
```bash
cd ~
git clone https://github.com/KlingTeam/LivePortrait
cd LivePortrait
```

### 5.2 PyTorchインストール（CUDAバージョンに合わせる）
```bash
# CUDA 11.8の場合
pip install torch==2.3.0 torchvision==0.18.0 torchaudio==2.3.0 --index-url https://download.pytorch.org/whl/cu118

# CUDA 12.1の場合
pip install torch==2.3.0 torchvision==0.18.0 torchaudio==2.3.0 --index-url https://download.pytorch.org/whl/cu121
```

### 5.3 依存パッケージインストール
```bash
pip install -r requirements.txt
```

### 5.4 Animalsモード用のX-Poseビルド（オプション）
```bash
cd src/utils/dependencies/XPose/models/UniPose/ops
python setup.py build install
cd ~/LivePortrait
```

---

## 6. 事前学習済みモデルのダウンロード

### HuggingFace経由（推奨）
```bash
pip install -U "huggingface_hub[cli]"
huggingface-cli download KlingTeam/LivePortrait --local-dir pretrained_weights --exclude "*.git*" "README.md" "docs"
```

### ダウンロード確認
```bash
# ディレクトリ構造確認
ls -la pretrained_weights/
ls -la pretrained_weights/liveportrait/base_models/
ls -la pretrained_weights/insightface/models/buffalo_l/
```

期待される構造:
```
pretrained_weights/
├── insightface/
│   └── models/
│       └── buffalo_l/
│           ├── 2d106det.onnx
│           └── det_10g.onnx
├── liveportrait/
│   ├── base_models/
│   │   ├── appearance_feature_extractor.pth
│   │   ├── motion_extractor.pth
│   │   ├── spade_generator.pth
│   │   └── warping_module.pth
│   ├── retargeting_models/
│   │   └── stitching_retargeting_module.pth
│   └── landmark.onnx
└── liveportrait_animals/
    └── ...
```

---

## 7. 動作確認

### 基本テスト
```bash
cd ~/LivePortrait
conda activate LivePortrait

# デフォルトのサンプルで実行
python inference.py

# 成功すると animations/s6--d0_concat.mp4 が生成される
ls -la animations/
```

### カスタム入力でテスト
```bash
# 画像ソース
python inference.py -s assets/examples/source/s9.jpg -d assets/examples/driving/d0.mp4

# 動画ソース
python inference.py -s assets/examples/source/s13.mp4 -d assets/examples/driving/d0.mp4
```

### Animalsモードテスト
```bash
python inference_animals.py -s assets/examples/source/s39.jpg -d assets/examples/driving/wink.pkl --driving_multiplier 1.75 --no_flag_stitching
```

---

## 8. Gradio Webインターフェースの起動

### ローカルアクセス用
```bash
# SSHポートフォワーディング経由でアクセス
python app.py --server_port 8890 --server_name 127.0.0.1
```

### 外部アクセス用（セキュリティグループ設定必要）
```bash
# 全IPからアクセス可能（本番環境では非推奨）
python app.py --server_port 8890 --server_name 0.0.0.0
```

### 公開URL生成（Gradio Share機能）
```bash
python app.py --share
```

### Animalsモード
```bash
python app_animals.py --server_port 8891 --server_name 0.0.0.0
```

---

## 9. カスタマイズポイント

### 9.1 推論パラメータ（`inference.py`実行時）

| パラメータ | デフォルト | 説明 |
|-----------|-----------|------|
| `-s, --source` | サンプル画像 | ソース画像/動画のパス |
| `-d, --driving` | サンプル動画 | ドライビング動画/テンプレートのパス |
| `-o, --output_dir` | `animations/` | 出力ディレクトリ |
| `--device_id` | 0 | 使用するGPU ID（マルチGPU時） |
| `--flag_use_half_precision` | True | FP16使用（メモリ節約） |

### 9.2 モーション制御

| パラメータ | デフォルト | 説明 |
|-----------|-----------|------|
| `--driving_option` | "expression-friendly" | モーション適応モード |
| `--driving_multiplier` | 1.0 | モーションの強度倍率 |
| `--animation_region` | "all" | アニメーション領域 ("exp", "pose", "lip", "eyes", "all") |
| `--flag_relative_motion` | True | 相対モーション使用 |
| `--flag_stitching` | True | 顔のスティッチング有効化 |

**使用例:**
```bash
# 表情を強調
python inference.py -s source.jpg -d driving.mp4 --driving_multiplier 1.5

# 目の動きのみ
python inference.py -s source.jpg -d driving.mp4 --animation_region eyes

# 大きな頭の動きがある場合（スティッチングOFF）
python inference.py -s source.jpg -d driving.mp4 --no_flag_stitching
```

### 9.3 クロップ設定

| パラメータ | デフォルト | 説明 |
|-----------|-----------|------|
| `--flag_do_crop` | True | ソースの顔クロップ |
| `--scale` | 2.3 | クロップスケール（大きいほど顔が小さく） |
| `--vx_ratio` | 0 | 水平位置調整 |
| `--vy_ratio` | -0.125 | 垂直位置調整 |
| `--det_thresh` | 0.15 | 顔検出閾値 |
| `--source_max_dim` | 1280 | 最大入力解像度 |

**使用例:**
```bash
# 顔検出感度を上げる
python inference.py -s source.jpg -d driving.mp4 --det_thresh 0.1

# 高解像度入力対応
python inference.py -s source.jpg -d driving.mp4 --source_max_dim 1920
```

### 9.4 ドライビング動画のクロップ

| パラメータ | デフォルト | 説明 |
|-----------|-----------|------|
| `--flag_crop_driving_video` | False | ドライビング動画の自動クロップ |
| `--scale_crop_driving_video` | 2.2 | クロップスケール |
| `--vx_ratio_crop_driving_video` | 0 | 水平オフセット |
| `--vy_ratio_crop_driving_video` | -0.1 | 垂直オフセット |

**使用例:**
```bash
# 自前の動画をドライビングに使用
python inference.py -s source.jpg -d my_video.mp4 --flag_crop_driving_video
```

### 9.5 出力設定（`src/config/inference_config.py`で変更）

| 設定 | デフォルト | 説明 |
|-----|-----------|------|
| `output_format` | 'mp4' | 出力形式 ('mp4' または 'gif') |
| `crf` | 15 | 品質（小さいほど高品質） |
| `output_fps` | 25 | 出力FPS |
| `input_shape` | (256, 256) | 内部処理解像度 |

### 9.6 Gradioサーバー設定

| パラメータ | デフォルト | 説明 |
|-----------|-----------|------|
| `--server_port` | 8890 | サーバーポート |
| `--server_name` | "127.0.0.1" | バインドアドレス |
| `--share` | False | 公開URL生成 |
| `--flag_do_torch_compile` | False | torch.compileで高速化 |
| `--gradio_temp_dir` | None | 一時ファイルディレクトリ |

---

## 10. パフォーマンス最適化

### 10.1 torch.compileによる高速化（20-30%向上）
```bash
# 初回は最適化に約1分かかる
python app.py --flag_do_torch_compile

# CLIでも使用可能
python inference.py -s source.jpg -d driving.mp4 --flag_do_torch_compile
```
※ Linux専用。Windows/macOSでは非対応

### 10.2 バッチ処理スクリプト例
```bash
#!/bin/bash
# batch_process.sh

SOURCE_DIR="./sources"
DRIVING_VIDEO="./driving.mp4"
OUTPUT_DIR="./outputs"

for source in $SOURCE_DIR/*.jpg; do
    filename=$(basename "$source" .jpg)
    python inference.py \
        -s "$source" \
        -d "$DRIVING_VIDEO" \
        -o "$OUTPUT_DIR" \
        --flag_do_torch_compile
done
```

### 10.3 マルチGPU活用
```bash
# GPU 0で実行
python inference.py --device_id 0 -s source1.jpg -d driving.mp4

# GPU 1で実行（別ターミナル）
python inference.py --device_id 1 -s source2.jpg -d driving.mp4
```

### 10.4 メモリ最適化
```bash
# VRAMが不足する場合はFP32に切り替え（処理は遅くなる）
python inference.py --no_flag_use_half_precision
```

### 10.5 ベンチマーク実行
```bash
python speed.py
```

参考値（RTX 4090）:
- 1フレームあたり約14ms
- torch.compile使用時: 約10ms

---

## 11. トラブルシューティング

### 問題: 黒い画面が出力される
```bash
# FP16互換性の問題。FP32に切り替え
python inference.py --no_flag_use_half_precision
```

### 問題: CUDA out of memory
```bash
# 解像度を下げる
python inference.py --source_max_dim 720

# または小さいバッチのGPUインスタンスにアップグレード
```

### 問題: 顔が検出されない
```bash
# 検出閾値を下げる
python inference.py --det_thresh 0.05
```

### 問題: X-Poseビルドエラー（Animalsモード）
```bash
# CUDAバージョンとPyTorchバージョンの整合性を確認
nvcc -V
python -c "import torch; print(torch.version.cuda)"

# 一致しない場合はPyTorchを再インストール
```

### 問題: FFmpegエラー
```bash
# FFmpegが正しくインストールされているか確認
which ffmpeg
ffmpeg -version

# パスが通っていない場合
sudo apt install --reinstall ffmpeg
```

### 問題: モデルファイルが見つからない
```bash
# pretrained_weightsディレクトリの構造を確認
find pretrained_weights -name "*.pth" -o -name "*.onnx"

# 不足している場合は再ダウンロード
huggingface-cli download KlingTeam/LivePortrait --local-dir pretrained_weights --exclude "*.git*" "README.md" "docs"
```

---

## クイックリファレンス

### 基本コマンド
```bash
# 環境有効化
conda activate LivePortrait

# 推論実行
python inference.py -s <source> -d <driving> -o <output_dir>

# Gradio起動
python app.py --server_port 8890 --server_name 0.0.0.0

# ベンチマーク
python speed.py
```

### よく使うオプション組み合わせ
```bash
# 高品質出力
python inference.py -s source.jpg -d driving.mp4 --source_max_dim 1920 --flag_do_torch_compile

# 表情強調
python inference.py -s source.jpg -d driving.mp4 --driving_multiplier 1.5 --animation_region exp

# 動物モード
python inference_animals.py -s animal.jpg -d driving.pkl --driving_multiplier 1.75 --no_flag_stitching
```

---

## 参考リンク

- [LivePortrait公式リポジトリ](https://github.com/KlingTeam/LivePortrait)
- [論文 (arXiv)](https://arxiv.org/pdf/2407.03168)
- [HuggingFace Space（オンラインデモ）](https://huggingface.co/spaces/KlingTeam/LivePortrait)
- [FFmpegインストールガイド](./how-to-install-ffmpeg.md)
