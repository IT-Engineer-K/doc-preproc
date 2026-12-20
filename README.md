# doc-preproc

Python (`>=3.10`) 向けの軽量・外部依存ゼロ・非破壊なドキュメント画像品質診断、適応的前処理、および厳密 2D 座標マッピングライブラリです。

- [English README](./README.en.md)
- [要件・アーキテクチャ仕様 (REQUIREMENTS)](./docs/REQUIREMENTS.md)
- [ライセンス (LICENSE)](./LICENSE)

## 設計方針

- **Pure Python コア・必須ランタイム依存ゼロ**: 軽量な 2D グレースケール格子 `GrayImage`（`0..255`）上で動作し、2D グレースケールや 3D RGB の `numpy` 配列が渡された場合もダックタイピングでシームレスに扱えます。
- **既定で非破壊**: 入力画像を一切改変せず、破壊的なハード二値化も適用しません。
- **No-op 高速パス**: 傾きが微小でコントラストや照度が健全な画像に対してはピクセル変換を行いません（`is_noop=True`、恒等 `AffineTransform2D`）。
- **厳密に可逆な幾何変換**: すべての幾何変換は厳密な 2x3 `AffineTransform2D` を返し、元画像座標と前処理後座標の相互変換（`forward(x, y)` / `inverse(x', y')`）を保持します。
- **厳格な安全境界**: 決定的な信号処理のみを実行します。OCR 推論、生成型超解像・画像合成、外部ネットワーク通信は一切行いません。

## インストール

ローカルチェックアウトから editable モードでインストールします：

```bash
pip install -e .
# オプションのベクトル化高速バックエンド (numpy + Pillow):
pip install -e ".[fast]"
```

## クイックスタート

```python
from doc_preproc import GrayImage, compute_crop_plan, diagnose, preprocess

# ネストしたリストから構築（2D/3D numpy 配列を直接渡すことも可能）
image = GrayImage.filled(120, 80, value=250.0)

# 1. 画像品質を診断する
report = diagnose(image)
print(report.skew_angle_deg, report.blur_score, report.contrast_score)

# 2. 適応的・非破壊の前処理を実行する
result = preprocess(image, profile="receipt")
print(result.is_noop, result.applied_transforms)

# 前処理後の座標を元画像の座標へ逆写像する
orig_x, orig_y = result.transform.inverse(50.0, 30.0)

# 3. 厳密な座標変換つきの局所再読込クロップ計画を算出する
plan = compute_crop_plan(
    bbox=(10.0, 20.0, 90.0, 45.0),
    image_size=(image.width, image.height),
    estimated_char_height_px=14.0,
    target_char_height_px=28.0,
)
print(plan.scale_factor, plan.output_size)
```

## 公開 API

- `GrayImage`: 行優先（row-major）2D グレースケールコンテナ。`from_nested`, `from_any`, `to_nested`, `copy` およびバイリニアサンプリングを提供。
- `AffineTransform2D`: 合成可能な 2x3 アフィン行列（`identity`, `translation`, `scale`, `rotation`, `forward`, `inverse`, `invert`, `compose`）。
- `diagnose(image, config=None) -> QualityReport`: `skew_angle_deg`, `blur_score`, `contrast_score`, `illumination_unevenness`, `estimated_char_height_px`, `aspect_ratio` および助言フラグ `unreadable_flag` / `unreadable_reasons` を算出。
- `preprocess(image, profile="receipt"|"invoice"|"crop", config=None) -> PreprocessResult`: 品質診断を実行し必要な変換（`deskew`, `illumination_normalization`, `contrast_normalization`）のみを適用して `(image, report, transform, applied_transforms, is_noop)` を返却。
- `compute_crop_plan(...) -> CropPlan` & `apply_crop_plan(image, plan) -> GrayImage`: 局所再読込領域のパディング付きクロップ範囲、最適スケール係数、および厳密な座標変換を算出・適用。

## テストの実行

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```
