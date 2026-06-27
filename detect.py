import cv2
from ultralytics import YOLO

model = YOLO("models/yolov8n.pt")
cap = cv2.VideoCapture("dataset/crowd.mp4")
while True:
    ret, frame = cap.read()
    if not ret:
        break
    results = model(frame)
    count = 0
    for box in results[0].boxes:
        cls = int(box.cls)
        if cls == 0:
            count += 1
    cv2.putText(frame,
                f"People Count : {count}",
                (20,40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0,255,0),
                2)
    if count > 50:
        cv2.putText(frame,
                    "ALERT : HIGH CROWD DENSITY",
                    (20,80),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0,0,255),
                    2)
    results[0].plot()
    cv2.imshow("Crowd Monitoring", results[0].plot())
    if cv2.waitKey(1)==27:
        break
cap.release()
cv2.destroyAllWindows()