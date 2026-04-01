from ultralytics import YOLO

def train():
    print("Loading YOLOv8n model...")
    model = YOLO('yolov8n.pt') 

    print("Starting training on CPU (this might take a while)...")
    results = model.train(
        data='data.yaml',   
        epochs=10,          # REDUCED to 10 for testing (CPU is slow)
        imgsz=640,
        batch=8,            # REDUCED batch size to prevent crashing
        mosaic=1.0,         
        name='helmet_model_v1', 
        device='cpu'        # <--- FIXED: Changed from 0 to 'cpu'
    )

    print("✅ Training Complete!")
    print(f"Best model saved at: {results.save_dir}/weights/best.pt")

if __name__ == '__main__':
    train()