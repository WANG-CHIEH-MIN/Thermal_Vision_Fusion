from rknn.api import RKNN
import os

# --- 檔案路徑設定 ---
ONNX_MODEL = 'yolov4_1_3_512_512_static.onnx'
RKNN_MODEL = 'yolov4_tiny_viaqua.rknn'
DATASET = 'dataset.txt'

def main():
    # 1. 建立 RKNN 物件 (開啟 verbose 可以看詳細轉換日誌)
    rknn = RKNN(verbose=True)

    # 2. 設定模型組態 (極度重要！)
    print('--> 步驟一：設定 RKNN 組態')
    # YOLO 網路的預設輸入是將像素除以 255 (也就是 0~1 的範圍)。
    # RKNN 的計算公式是: (輸入值 - mean) / std。
    # 設定 mean=0, std=255，剛好能完美還原這個特徵正規化。
    rknn.config(
        mean_values=[[0, 0, 0]], 
        std_values=[[255, 255, 255]], 
        target_platform='rk3576' # 精準對接你的強力 NPU！
    )

    # 3. 載入 ONNX 模型
    print('--> 步驟二：載入 ONNX 模型')
    ret = rknn.load_onnx(model=ONNX_MODEL)
    if ret != 0:
        print(' 載入 ONNX 失敗！請檢查檔案名稱與路徑。')
        exit(ret)

    # 4. 建立 RKNN 模型 (啟動 INT8 量化)
    print('--> 步驟三：開始編譯並進行 INT8 量化 (正在分析 dataset.txt)...')
    # do_quantization=True 代表啟用量化，dataset 指定了你剛精挑細選的 20 張照片
    ret = rknn.build(do_quantization=True, dataset=DATASET)
    if ret != 0:
        print(' 編譯與量化失敗！請檢查 dataset 裡面的圖片是否正常。')
        exit(ret)

    # 5. 匯出 RKNN 模型
    print('--> 步驟四：匯出專屬 RKNN 模型')
    ret = rknn.export_rknn(RKNN_MODEL)
    if ret != 0:
        print(' 匯出 RKNN 失敗！')
        exit(ret)

    print('=========================================')
    print(' 轉換大成功！')
    print(f'您的模型已準備就緒：{RKNN_MODEL}')
    print('=========================================')
    
    # 釋放資源
    rknn.release()

if __name__ == '__main__':
    main()