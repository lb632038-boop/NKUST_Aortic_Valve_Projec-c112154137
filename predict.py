from ultralytics import YOLO
import os

def main():
    # 1. 載入訓練好的最佳權重
    # 請確認路徑指向你訓練出來的 best.pt
    model_path = 'runs/detect/aortic_valve_train/weights/best.pt'
    if not os.path.exists(model_path):
        print(f"找不到模型權重: {model_path}，將使用預訓練權重測試。")
        model_path = 'yolo11n.pt' # 僅供測試用
        
    model = YOLO(model_path)

    # 2. 設定測試圖片路徑 (對應 PDF [cite: 36])
    source_path = r'C:\Users\user\Desktop\ML11412\datasets\test\images'

    # 3. 執行預測 (Inference)
    # 參數設定依據報告 
    # conf=0.25: 置信度閾值
    # iou=0.5: NMS IoU 閾值
    # save_txt=True: 儲存標註檔 (用於提交)
    results = model.predict(
        source=source_path,
        conf=0.25,
        iou=0.5,
        save=True,
        save_txt=True,
        name='val',  # 輸出資料夾名稱，對應 PDF [cite: 38] "runs/detect/val"
        exist_ok=True
    )

    print("預測完成。")
    print(f"預測標註路徑: runs/detect/val/labels") # 對應 PDF [cite: 38]

if __name__ == '__main__':
    main()