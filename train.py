from ultralytics import YOLO

if __name__ == '__main__':
    model = YOLO("yolo11n.pt") 

    results = model.train(
        data="aortic_valve_colab.yaml", 
        epochs=5,       # 只跑 5 輪，保證 30 分鐘內收工看結果
        imgsz=320,      # 圖片縮小一半，速度提升 3-4 倍
        device=0,       # 使用 RTX 3060
        batch=32,       # 增加批次大小，壓榨顯卡效能
        workers=0,      # Windows 穩定設定
        amp=True        # 加速運算
    )