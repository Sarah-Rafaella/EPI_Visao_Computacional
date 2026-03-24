from ultralytics import YOLO

# carrega modelo pronto
model = YOLO("yolov8n.pt")

# roda em uma imagem
results = model("https://ultralytics.com/images/bus.jpg")

# mostra resultado
results[0].show()