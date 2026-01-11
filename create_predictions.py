import cv2
import numpy as np
import os

# Load class names và model - giống hệt image.py
with open("obj.names", "r") as f:
    classes = [line.strip() for line in f.readlines()]

net = cv2.dnn.readNet(
    "yolov4_tiny_lp_best.weights",
    "yolov4_tiny_custom.cfg"
)

layer_names = net.getLayerNames()
output_layers = [layer_names[i - 1] for i in net.getUnconnectedOutLayers().flatten()]

# Tham số - giống hệt image.py
CONFIDENCE_THRESHOLD = 0.5
NMS_THRESHOLD = 0.4
INPUT_SIZE = (416, 416)

def detect_objects(frame):
    """Function detect objects - copy từ image.py"""
    h, w, _ = frame.shape

    blob = cv2.dnn.blobFromImage(
        frame, 1/255.0, INPUT_SIZE,
        swapRB=True, crop=False
    )
    net.setInput(blob)
    outputs = net.forward(output_layers)

    boxes, confidences, class_ids = [], [], []

    for output in outputs:
        for det in output:
            scores = det[5:]
            class_id = np.argmax(scores)
            confidence = scores[class_id]

            if confidence > CONFIDENCE_THRESHOLD:
                cx, cy, bw, bh = det[0:4]
                x = int((cx - bw/2) * w)
                y = int((cy - bh/2) * h)
                box_w = int(bw * w)
                box_h = int(bh * h)
                
                # Lọc bỏ các box quá nhỏ hoặc quá lớn
                if box_w < 5 or box_h < 5:
                    continue
                if box_w > w * 0.5 or box_h > h * 0.5:
                    continue
                
                # Lọc bỏ các box có tỷ lệ không hợp lý
                aspect_ratio = box_w / max(box_h, 1)
                if aspect_ratio > 3 or aspect_ratio < 0.2:
                    continue

                boxes.append([x, y, box_w, box_h])
                confidences.append(float(confidence))
                class_ids.append(class_id)

    # NMS
    indexes = cv2.dnn.NMSBoxes(boxes, confidences, CONFIDENCE_THRESHOLD, NMS_THRESHOLD)
    detections = []

    if len(indexes) > 0:
        for i in indexes.flatten():
            x, y, bw, bh = boxes[i]
            char = classes[class_ids[i]]
            conf = confidences[i]
            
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

    license_plate = build_license_plate(detections)
    return license_plate

def build_license_plate(detections):
    """Build license plate - copy từ image.py với logic mới"""
    if not detections:
        return ""
    
    # Lọc chỉ lấy các detection có confidence cao
    high_conf_detections = [d for d in detections if d['confidence'] > 0.6]
    
    if not high_conf_detections:
        high_conf_detections = detections
    
    # Tính chiều cao trung bình
    avg_height = sum(d['h'] for d in high_conf_detections) / len(high_conf_detections)
    line_threshold = avg_height * 0.6
    
    # Sắp xếp theo y
    sorted_by_y = sorted(high_conf_detections, key=lambda d: d['center_y'])
    
    # Phân nhóm thành các dòng
    lines = []
    current_line = [sorted_by_y[0]]
    
    for i in range(1, len(sorted_by_y)):
        if sorted_by_y[i]['center_y'] - current_line[-1]['center_y'] > line_threshold:
            lines.append(current_line)
            current_line = [sorted_by_y[i]]
        else:
            current_line.append(sorted_by_y[i])
    lines.append(current_line)
    
    # Sắp xếp mỗi dòng theo x
    result_chars = []
    for line in lines:
        sorted_line = sorted(line, key=lambda d: d['center_x'])
        for d in sorted_line:
            result_chars.append(d['char'])
    
    # Tạo biển số với format chuẩn: XX-XXXXX (dấu gạch ngang luôn sau 2 ký tự đầu)
    if len(result_chars) >= 3:
        result = ''.join(result_chars[:2]) + '-' + ''.join(result_chars[2:])
    elif len(result_chars) == 2:
        result = ''.join(result_chars) + '-'
    else:
        result = ''.join(result_chars)
    
    return result

def create_prediction_file(folder_path, output_file="predictions.txt"):
    """Tạo file prediction từ model detection"""
    # Tìm tất cả file ảnh
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif', '.webp'}
    image_files = []
    
    for file in os.listdir(folder_path):
        if os.path.splitext(file.lower())[1] in image_extensions:
            image_files.append(os.path.join(folder_path, file))
    
    print(f"[INFO] Tim thay {len(image_files)} anh trong folder")
    
    predictions = []
    processed = 0
    
    for image_path in image_files:
        # Đọc ảnh
        frame = cv2.imread(image_path)
        if frame is None:
            print(f"[ERROR] Khong the doc: {os.path.basename(image_path)}")
            continue
        
        # Detect license plate
        license_plate = detect_objects(frame.copy())
        
        # Lưu kết quả
        image_name = os.path.basename(image_path)
        if license_plate:
            predictions.append(f"{image_name}: {license_plate}")
        else:
            predictions.append(f"{image_name}: ")
            
        processed += 1
        
        if processed % 100 == 0:
            print(f"[PROGRESS] Da xu ly {processed}/{len(image_files)} anh")
    
    # Ghi file prediction
    with open(output_file, 'w', encoding='utf-8') as f:
        for pred in predictions:
            f.write(pred + '\n')
    
    print(f"\n[COMPLETED] Tao prediction thanh cong!")
    print(f"File: {output_file}")
    print(f"Tong so anh xu ly: {len(predictions)}")

if __name__ == "__main__":
    folder_path = "C:/Users/Admin/Downloads/adad/2_hang"
    output_file = "C:/Users/Admin/Downloads/dêtct/predictions_2hang.txt"
    
    create_prediction_file(folder_path, output_file)