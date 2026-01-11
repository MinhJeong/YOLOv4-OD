import cv2
import numpy as np

# ===== Load class names =====
with open("obj.names", "r") as f:
    classes = [line.strip() for line in f.readlines()]

# ===== Load YOLO model =====
net = cv2.dnn.readNet(
    "yolov4_tiny_lp_best.weights",
    "yolov4_tiny_custom.cfg"
)

# Nếu có GPU
# net.setPreferableBackend(cv2.dnn.DNN_BACKEND_CUDA)
# net.setPreferableTarget(cv2.dnn.DNN_TARGET_CUDA)

layer_names = net.getLayerNames()
output_layers = [layer_names[i - 1] for i in net.getUnconnectedOutLayers().flatten()]

def build_license_plate(detections):
    """Sắp xếp các ký tự thành biển số hoàn chỉnh"""
    if not detections:
        return ""
    
    # Lọc chỉ lấy các detection có confidence cao
    high_conf_detections = [d for d in detections if d['confidence'] > 0.6]
    
    if not high_conf_detections:
        # Fallback nếu không có detection nào >0.6
        high_conf_detections = detections
    
    # Tính chiều cao trung bình của các ký tự để phân dòng
    avg_height = sum(d['h'] for d in high_conf_detections) / len(high_conf_detections)
    
    # Ngưỡng để phân biệt 2 dòng
    line_threshold = avg_height * 0.6
    
    # Sắp xếp theo y trước
    sorted_by_y = sorted(high_conf_detections, key=lambda d: d['center_y'])
    
    # Phân nhóm thành các dòng
    lines = []
    current_line = [sorted_by_y[0]]
    
    for i in range(1, len(sorted_by_y)):
        if sorted_by_y[i]['center_y'] - current_line[-1]['center_y'] > line_threshold:
            # Dòng mới
            lines.append(current_line)
            current_line = [sorted_by_y[i]]
        else:
            current_line.append(sorted_by_y[i])
    lines.append(current_line)
    
    # Sắp xếp mỗi dòng theo x (trái -> phải)
    result_chars = []
    for line in lines:
        sorted_line = sorted(line, key=lambda d: d['center_x'])
        for d in sorted_line:
            result_chars.append(d['char'])
    
    # LUÔN đặt dấu gạch ngang sau 2 ký tự đầu tiên
    if len(result_chars) >= 3:
        # Format: XX-XXXXX (2 ký tự đầu + gạch ngang + phần còn lại)
        result = ''.join(result_chars[:2]) + '-' + ''.join(result_chars[2:])
    elif len(result_chars) == 2:
        # Chỉ có 2 ký tự
        result = ''.join(result_chars)
    else:
        # 1 ký tự hoặc không có
        result = ''.join(result_chars)
    
    return result

# ===== Load image / video =====
cap = cv2.VideoCapture(0)  # webcam
# cap = cv2.VideoCapture("video.mp4")

# Check if camera opened successfully
if not cap.isOpened():
    print("Error: Could not open camera. Trying alternative camera indices...")
    # Try other camera indices
    for i in range(1, 5):
        cap = cv2.VideoCapture(i)
        if cap.isOpened():
            print(f"Found camera at index {i}")
            break
    else:
        print("Error: No camera found. Please check if a camera is connected.")
        exit(1)

print("Camera opened successfully. Press ESC to exit.")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to read frame from camera")
        break

    h, w, _ = frame.shape

    blob = cv2.dnn.blobFromImage(
        frame, 1/255.0, (416, 416),
        swapRB=True, crop=False
    )
    net.setInput(blob)
    outputs = net.forward(output_layers)

    boxes, confidences, class_ids = [], [], []
    detections = []

    for output in outputs:
        for det in output:
            scores = det[5:]
            class_id = np.argmax(scores)
            confidence = scores[class_id]

            if confidence > 0.5:
                cx, cy, bw, bh = det[0:4]
                x = int((cx - bw/2) * w)
                y = int((cy - bh/2) * h)
                bw = int(bw * w)
                bh = int(bh * h)

                boxes.append([x, y, bw, bh])
                confidences.append(float(confidence))
                class_ids.append(class_id)

    indexes = cv2.dnn.NMSBoxes(boxes, confidences, 0.5, 0.4)

    if len(indexes) > 0:
        for i in indexes.flatten():
            x, y, bw, bh = boxes[i]
            char = classes[class_ids[i]]
            conf = confidences[i]
            
            # Lưu thông tin detection để xử lý biển số
            detections.append({
                'char': char,
                'confidence': conf,
                'x': x,
                'y': y,
                'w': bw,
                'h': bh,
                'center_x': x + bw//2,
                'center_y': y + bh//2
            })
            
            label = f"{char}: {conf:.2f}"
            cv2.rectangle(frame, (x, y), (x+bw, y+bh), (0,255,0), 2)
            cv2.putText(frame, label, (x, y-5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)
    
    # Tạo và hiển thị biển số hoàn chỉnh
    license_plate = build_license_plate(detections)
    if license_plate:
        # Vẽ khung nền cho biển số
        plate_text = f"License: {license_plate}"
        text_size = cv2.getTextSize(plate_text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)[0]
        
        # Vị trí góc dưới bên trái
        bg_x = 10
        bg_y = h - 60
        bg_w = text_size[0] + 20
        bg_h = 40
        
        # Vẽ nền đen với viền
        cv2.rectangle(frame, (bg_x, bg_y), (bg_x + bg_w, bg_y + bg_h), (0, 0, 0), -1)
        cv2.rectangle(frame, (bg_x, bg_y), (bg_x + bg_w, bg_y + bg_h), (0, 255, 255), 2)
        
        # Vẽ text biển số
        cv2.putText(frame, plate_text, (bg_x + 10, bg_y + 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

    cv2.imshow("YOLOv4", frame)
    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()