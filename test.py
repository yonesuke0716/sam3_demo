import os
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import gradio as gr
from sam3.model_builder import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor
from sam3.visualization_utils import COLORS

# グローバル変数でモデルとプロセッサーを保持
model = None
processor = None

# チェックポイントパス（環境変数から取得、またはNoneでHugging Faceからダウンロード）
CHECKPOINT_PATH = os.getenv("SAM3_CHECKPOINT_PATH", None)


def load_model(checkpoint_path=None):
    """モデルをロード（初回のみ）"""
    global model, processor
    if model is None:
        print("モデルをロード中...")
        # CPUで動作するように明示的に指定（macOS ARM64ではCUDAが利用できないため）
        # MPS（Metal）も使用しないようにCPUを強制
        import torch

        # MPSが利用可能でもCPUを使用するように強制
        if torch.backends.mps.is_available():
            print("注意: MPS（Metal）は利用可能ですが、CPUを使用します")
        # チェックポイントパスが指定されている場合は、Hugging Faceからダウンロードしない
        if checkpoint_path is None:
            checkpoint_path = CHECKPOINT_PATH
        load_from_HF = checkpoint_path is None
        try:
            model = build_sam3_image_model(
                device="cpu", checkpoint_path=checkpoint_path, load_from_HF=load_from_HF
            )
            # モデルを確実にCPUに配置
            model = model.cpu()
            processor = Sam3Processor(model, device="cpu")
            print("モデルのロードが完了しました")
        except Exception as e:
            error_msg = str(e)
            if (
                "GatedRepoError" in error_msg
                or "401" in error_msg
                or "403" in error_msg
                or "Cannot access gated repo" in error_msg
                or "not in the authorized list" in error_msg
            ):
                print("\n" + "=" * 70)
                print("エラー: Hugging Faceモデルへのアクセス権限が必要です")
                print("=" * 70)
                print("\n以下の手順で解決できます：")
                print("\n【手順1】Hugging Faceでアクセスをリクエストする")
                print("  1. 以下のURLにアクセスしてください：")
                print("     https://huggingface.co/facebook/sam3")
                print("  2. 「Request access」ボタンをクリックしてアクセスをリクエスト")
                print("  3. 承認を待つ（通常、すぐに承認されます）")
                print("\n【手順2】Hugging Faceにログインする")
                print("  huggingface-cli login")
                print("  その後、アクセストークンを入力してください")
                print(
                    "  （トークンは https://huggingface.co/settings/tokens で取得できます）"
                )
                print(
                    "\n【代替方法】チェックポイントファイルを手動でダウンロードして指定する"
                )
                print("  環境変数を設定: export SAM3_CHECKPOINT_PATH=/path/to/sam3.pt")
                print("=" * 70 + "\n")
            raise
    return model, processor


def visualize_segmentation(image, masks, boxes, scores):
    """
    セグメンテーション結果を画像に可視化
    """
    # 画像をnumpy配列に変換
    img_array = np.array(image.convert("RGB"))
    h, w = img_array.shape[:2]

    # 各マスクとバウンディングボックスを描画
    for i in range(len(scores)):
        color = COLORS[i % len(COLORS)]
        color_rgb = (np.array(color) * 255).astype(np.uint8)

        # マスクを描画
        mask = masks[i].squeeze(0).cpu().numpy()
        if mask.shape != (h, w):
            # マスクのサイズを画像サイズにリサイズ
            from PIL import Image as PILImage

            mask_img = PILImage.fromarray((mask * 255).astype(np.uint8))
            mask_img = mask_img.resize((w, h), PILImage.NEAREST)
            mask = np.array(mask_img) / 255.0

        # マスクをオーバーレイ
        mask_bool = mask > 0.5
        alpha = 0.5
        for c in range(3):
            img_array[..., c][mask_bool] = (
                alpha * color_rgb[c] + (1 - alpha) * img_array[..., c][mask_bool]
            ).astype(np.uint8)

        # バウンディングボックスを描画
        box = boxes[i].cpu().numpy()
        x1, y1, x2, y2 = box.astype(int)
        x1 = max(0, min(x1, w))
        y1 = max(0, min(y1, h))
        x2 = max(0, min(x2, w))
        y2 = max(0, min(y2, h))

        # バウンディングボックスの枠を描画
        thickness = 2
        img_array[y1 : y1 + thickness, x1:x2] = color_rgb  # 上
        img_array[y2 - thickness : y2, x1:x2] = color_rgb  # 下
        img_array[y1:y2, x1 : x1 + thickness] = color_rgb  # 左
        img_array[y1:y2, x2 - thickness : x2] = color_rgb  # 右

        # スコアのテキストを描画
        score = scores[i].item()
        text = f"id={i}, score={score:.2f}"

        # PIL Imageに変換してテキストを描画
        pil_img = Image.fromarray(img_array)
        draw = ImageDraw.Draw(pil_img)
        try:
            font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 16)
        except Exception:
            font = ImageFont.load_default()

        # テキストの背景を描画
        bbox = draw.textbbox((x1, y1 - 20), text, font=font)
        draw.rectangle(bbox, fill=(255, 255, 255, 200))
        draw.text((x1, y1 - 20), text, fill=tuple(color_rgb), font=font)
        img_array = np.array(pil_img)

    return Image.fromarray(img_array)


def segment_image(image, text_prompt):
    """
    画像とテキストプロンプトからセグメンテーションを実行
    """
    if image is None:
        return None, "画像をアップロードしてください"

    if not text_prompt or text_prompt.strip() == "":
        return None, "テキストプロンプトを入力してください"

    try:
        # モデルをロード
        _, proc = load_model()

        # デバイス確認
        import torch

        if hasattr(proc.model, "device"):
            print(f"モデルのデバイス: {proc.model.device}")
        print(f"プロセッサーのデバイス: {proc.device}")
        print(f"CUDA利用可能: {torch.cuda.is_available()}")

        # 画像を設定
        inference_state = proc.set_image(image)

        # テキストプロンプトでセグメンテーション
        output = proc.set_text_prompt(state=inference_state, prompt=text_prompt)

        # 結果を取得
        masks = output["masks"]
        boxes = output["boxes"]
        scores = output["scores"]

        if len(scores) == 0:
            return image, "検出されたオブジェクトがありませんでした。"

        # 可視化
        visualized_image = visualize_segmentation(image, masks, boxes, scores)

        result_text = f"検出されたオブジェクト数: {len(scores)}\n"
        for i, score in enumerate(scores):
            result_text += f"オブジェクト {i}: スコア = {score.item():.3f}\n"

        return visualized_image, result_text

    except Exception as e:
        import traceback

        error_detail = traceback.format_exc()
        return None, f"エラーが発生しました: {str(e)}\n\n詳細:\n{error_detail}"


# Gradioインターフェースを作成
with gr.Blocks(title="SAM3 セグメンテーション") as demo:
    gr.Markdown("# SAM3 画像セグメンテーション")
    gr.Markdown(
        "画像をアップロードし、テキストプロンプトを入力してセグメンテーションを実行します。"
    )

    with gr.Row():
        with gr.Column():
            image_input = gr.Image(type="pil", label="画像をアップロード")
            text_prompt = gr.Textbox(
                label="テキストプロンプト", placeholder="例: 犬、車、人など", value=""
            )
            segment_btn = gr.Button("セグメンテーション実行", variant="primary")

        with gr.Column():
            output_image = gr.Image(type="pil", label="セグメンテーション結果")
            output_text = gr.Textbox(label="結果情報", lines=5)

    # イベントハンドラー
    segment_btn.click(
        fn=segment_image,
        inputs=[image_input, text_prompt],
        outputs=[output_image, output_text],
    )

    # 例
    gr.Markdown("### 使用例")
    gr.Markdown("- 画像をアップロード")
    gr.Markdown("- テキストプロンプトを入力（例: 'dog', 'car', 'person'）")
    gr.Markdown("- 「セグメンテーション実行」ボタンをクリック")

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", share=False, inbrowser=True)
