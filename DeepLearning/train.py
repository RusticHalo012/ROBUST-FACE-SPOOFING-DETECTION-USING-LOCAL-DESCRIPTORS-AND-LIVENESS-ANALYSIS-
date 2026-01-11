from ultralytics import YOLO

# Load the model
model = YOLO('yolov8n.pt')  # Correct filename is 'yolov8n.pt', not 'yoloy8n.pt'
#C:\Users\Desktop\PycharmProjects\FSD_YOLO\SplitData\data.yaml
def main():
    # Train the model
    model.train(data=r'C:\Users\SAYAN SARKAR\PycharmProjects\Hybrid FSD (DL + LD)\DeepLearning\SplitData\data.yaml', epochs=35,batch=8,  device=0,
    workers=2,             # reduce workers
    mosaic=0,              # disable mosaic
    cache=False ,project=r'C:\Users\SAYAN SARKAR\PycharmProjects\Hybrid FSD (DL + LD)\DeepLearning\Runs')  # Fixed parameter names

if __name__ == '__main__':
    main()