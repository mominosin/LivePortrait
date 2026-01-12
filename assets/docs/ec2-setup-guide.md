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

### 方法1: Pythonスクリプト経由（推奨）

`huggingface-cli`コマンドがバージョンによって動作しない場合があるため、Pythonスクリプトでのダウンロードを推奨します。

```bash
pip install huggingface_hub

python -c "
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id='KlingTeam/LivePortrait',
    local_dir='pretrained_weights',
    ignore_patterns=['*.git*', 'README.md', 'docs/*']
)
print('Download complete!')
"
```

### 方法2: huggingface-cli経由

huggingface_hub v0.x 系を使用する場合:
```bash
# バージョン指定でインストール（transformersとの互換性維持）
pip install "huggingface_hub>=0.19.3,<1.0"
huggingface-cli download KlingTeam/LivePortrait --local-dir pretrained_weights --exclude "*.git*" "README.md" "docs"
```

### 方法3: gitでクローン

```bash
# Git LFSが必要
sudo apt install git-lfs
git lfs install

git clone https://huggingface.co/KlingTeam/LivePortrait pretrained_weights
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

### 10.1 パフォーマンス関連パラメータ詳細

#### 精度設定（VRAM使用量・速度）

| パラメータ | デフォルト | 範囲 | 説明 |
|-----------|-----------|------|------|
| `--flag_use_half_precision` | `True` | True/False | FP16(半精度)使用 |

**効果:**
- `True` (FP16): VRAM約250MB、高速処理、一部の古いGPUで黒画面になる可能性
- `False` (FP32): VRAM約500MB、処理速度約1.5倍遅い、互換性高い

```bash
# FP16（デフォルト・高速）
python inference.py -s source.jpg -d driving.mp4

# FP32（互換性重視・黒画面対策）
python inference.py -s source.jpg -d driving.mp4 --no_flag_use_half_precision
```

---

#### 入力解像度設定

| パラメータ | デフォルト | 推奨範囲 | 説明 |
|-----------|-----------|---------|------|
| `--source_max_dim` | `1280` | 512〜1920 | 入力画像/動画の最大辺 |
| `--source_division` | `2` | 2 | 解像度の割り切れる数 |

**効果:**
| 値 | VRAM使用量 | 処理速度 | 出力品質 |
|----|-----------|---------|---------|
| 512 | 最小 | 最速 | 低（テスト向け） |
| 720 | 少 | 速い | 中 |
| **1280** | 中 | 標準 | 高（推奨） |
| 1920 | 多 | 遅い | 最高（4K素材向け） |

```bash
# 低VRAM環境（T4等）
python inference.py -s source.jpg -d driving.mp4 --source_max_dim 720

# 高品質出力（A100/V100）
python inference.py -s source.jpg -d driving.mp4 --source_max_dim 1920
```

---

#### torch.compile最適化

| パラメータ | デフォルト | 範囲 | 説明 |
|-----------|-----------|------|------|
| `--flag_do_torch_compile` | `False` | True/False | PyTorch 2.0コンパイル最適化 |

**効果:**
- `False`: 初回起動が速い、標準速度
- `True`: 初回に約60秒のコンパイル時間、以降20-30%高速化

**制限事項:**
- Linux専用（Windows/macOS非対応）
- CUDA 11.7以上推奨
- 初回実行時のみコンパイルが発生

```bash
# バッチ処理時に有効（初回コストを償却）
python inference.py -s source.jpg -d driving.mp4 --flag_do_torch_compile
```

---

#### 顔検出パラメータ

| パラメータ | デフォルト | 推奨範囲 | 説明 |
|-----------|-----------|---------|------|
| `--det_thresh` | `0.15` | 0.05〜0.5 | 顔検出の信頼度閾値 |
| `--scale` | `2.3` | 1.5〜3.0 | クロップ領域のスケール |

**det_thresh の効果:**
| 値 | 検出感度 | 誤検出リスク | 用途 |
|----|---------|-------------|------|
| 0.05 | 最高 | 高 | 小さい顔、横顔、遮蔽あり |
| **0.15** | 高 | 中 | 標準（推奨） |
| 0.3 | 中 | 低 | 正面顔のみ、高精度 |
| 0.5 | 低 | 最低 | 非常にクリアな正面顔のみ |

**scale の効果:**
| 値 | クロップ範囲 | 用途 |
|----|------------|------|
| 1.5 | 顔を大きくクロップ | クローズアップ |
| **2.3** | 標準 | 一般的な用途 |
| 3.0 | 顔を小さくクロップ | 首や肩も含める |

```bash
# 小さい顔や横顔を検出
python inference.py -s source.jpg -d driving.mp4 --det_thresh 0.05

# 顔周辺を広くクロップ
python inference.py -s source.jpg -d driving.mp4 --scale 3.0
```

---

#### スムージング設定

| パラメータ | デフォルト | 推奨範囲 | 説明 |
|-----------|-----------|---------|------|
| `--driving_smooth_observation_variance` | `3e-7` | 1e-8〜1e-5 | 動画のスムージング強度 |

**効果:**
| 値 | スムージング | モーション精度 | 用途 |
|----|-------------|---------------|------|
| 1e-8 | 弱 | 高 | 細かい動きを維持 |
| **3e-7** | 中 | 中 | 標準（推奨） |
| 1e-6 | 強 | 低 | ジッター低減 |
| 1e-5 | 最強 | 最低 | 非常に滑らか（動き鈍化） |

```bash
# ジッターを抑制したい場合
python inference.py -s source.mp4 -d driving.mp4 --driving_smooth_observation_variance 1e-6

# 細かい動きを維持したい場合
python inference.py -s source.mp4 -d driving.mp4 --driving_smooth_observation_variance 1e-8
```

---

#### 出力品質設定（inference_config.py で変更）

| 設定 | デフォルト | 推奨範囲 | 説明 |
|-----|-----------|---------|------|
| `crf` | `15` | 0〜51 | 動画品質（低いほど高品質） |
| `output_fps` | `25` | 15〜60 | 出力フレームレート |

**crf の効果:**
| 値 | ファイルサイズ | 品質 | 用途 |
|----|--------------|------|------|
| 0 | 最大 | ロスレス | アーカイブ |
| **15** | 大 | 高品質 | 本番用（推奨） |
| 23 | 中 | 良好 | Web配信 |
| 28 | 小 | 標準 | プレビュー |
| 35+ | 最小 | 低 | テスト用 |

---

#### モーション強度設定

| パラメータ | デフォルト | 推奨範囲 | 説明 |
|-----------|-----------|---------|------|
| `--driving_multiplier` | `1.0` | 0.5〜2.0 | モーション強度倍率 |

**効果:**
| 値 | 動きの強さ | 用途 |
|----|-----------|------|
| 0.5 | 控えめ | 微細な表情変化 |
| **1.0** | 標準 | 一般用途 |
| 1.5 | 強調 | 表情を目立たせたい |
| 2.0 | 最大 | 誇張表現（Animalsモード向け） |

```bash
# 表情を強調
python inference.py -s source.jpg -d driving.mp4 --driving_multiplier 1.5

# 控えめな動き
python inference.py -s source.jpg -d driving.mp4 --driving_multiplier 0.7
```

---

### 10.2 GPU別推奨設定

| GPU | VRAM | source_max_dim | half_precision | torch_compile |
|-----|------|---------------|----------------|---------------|
| T4 | 16GB | 720〜1280 | True | True |
| A10G | 24GB | 1280〜1920 | True | True |
| V100 | 16GB | 1280 | True | True |
| A100 | 40GB | 1920 | True | True |

### 10.3 torch.compileによる高速化（20-30%向上）
```bash
# 初回は最適化に約1分かかる
python app.py --flag_do_torch_compile

# CLIでも使用可能
python inference.py -s source.jpg -d driving.mp4 --flag_do_torch_compile
```
※ Linux専用。Windows/macOSでは非対応

### 10.4 バッチ処理スクリプト例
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

### 10.5 マルチGPU活用
```bash
# GPU 0で実行
python inference.py --device_id 0 -s source1.jpg -d driving.mp4

# GPU 1で実行（別ターミナル）
python inference.py --device_id 1 -s source2.jpg -d driving.mp4
```

### 10.6 メモリ最適化
```bash
# VRAMが不足する場合はFP32に切り替え（処理は遅くなる）
python inference.py --no_flag_use_half_precision
```

### 10.7 ベンチマーク実行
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
