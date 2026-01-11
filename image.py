import cv2
import numpy as np
import os

# ===== Load class names =====
with open("obj.names", "r") as f:
    classes = [line.strip() for line in f.readlines()]

# ===== Load YOLO model =====
net = cv2.dnn.readNet(
    "yolov4_tiny_lp_best.weights",
    "yolov4_tiny_custom.cfg"
)


layer_names = net.getLayerNames()
output_layers = [layer_names[i - 1] for i in net.getUnconnectedOutLayers().flatten()]

# ===== CÁC THAM SỐ ĐIỀU CHỈNH =====
CONFIDENCE_THRESHOLD = 0.5      # Ngưỡng cân bằng
NMS_THRESHOLD = 0.4             # NMS threshold
INPUT_SIZE = (416, 416)         # Dùng 416x416 cho YOLOv4-tiny (chuẩn training)

def draw_license_plate_text(img, license_plate):
    """Helper function để vẽ license plate text lên ảnh"""
    if license_plate:
        cv2.putText(img, f"License: {license_plate}", (10, img.shape[0]-20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 3)
        cv2.putText(img, f"License: {license_plate}", (10, img.shape[0]-20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

def detect_objects(frame):
    """Function để detect objects trong frame"""
    h, w, _ = frame.shape

    # Dùng đúng input size như khi training model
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

            # Chỉ lấy detection có confidence cao
            if confidence > CONFIDENCE_THRESHOLD:
                cx, cy, bw, bh = det[0:4]
                x = int((cx - bw/2) * w)
                y = int((cy - bh/2) * h)
                box_w = int(bw * w)
                box_h = int(bh * h)
                
                # Lọc bỏ các box quá nhỏ hoặc quá lớn (noise)
                if box_w < 5 or box_h < 5:  # Quá nhỏ
                    continue
                if box_w > w * 0.5 or box_h > h * 0.5:  # Quá lớn (>50% ảnh)
                    continue
                
                # Lọc bỏ các box có tỷ lệ không hợp lý cho ký tự
                aspect_ratio = box_w / max(box_h, 1)
                if aspect_ratio > 3 or aspect_ratio < 0.2:  # Ký tự thường có tỷ lệ 0.2-3
                    continue

                boxes.append([x, y, box_w, box_h])
                confidences.append(float(confidence))
                class_ids.append(class_id)

    # NMS để loại bỏ các box trùng lặp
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
            
            # Vẽ bbox với độ dày dựa trên confidence
            thickness = 2 if conf > 0.7 else 1
            color = (0, 255, 0) if conf > 0.7 else (0, 255, 255)  # Xanh nếu >70%, vàng nếu thấp hơn
            cv2.rectangle(frame, (x, y), (x+bw, y+bh), color, thickness)
            
            # Hiển thị label trên bbox
            label = f"{char}: {conf:.2f}"
            cv2.putText(frame, label, (x, y-5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    
    # Tạo biển số hoàn chỉnh
    license_plate = build_license_plate(detections)
    
    return frame, detections, license_plate

def build_license_plate(detections):
    """Sắp xếp các ký tự thành biển số hoàn chỉnh - phiên bản cải tiến"""
    if not detections:
        return ""
    
    # Lọc chỉ lấy các detection có confidence cao
    high_conf_detections = [d for d in detections if d['confidence'] > 0.6]
    
    if not high_conf_detections:
        # Fallback nếu không có detection nào >0.6
        high_conf_detections = detections
    
    # Tính chiều cao trung bình của các ký tự để phân dòng
    avg_height = sum(d['h'] for d in high_conf_detections) / len(high_conf_detections)
    
    # Ngưỡng để phân biệt 2 dòng (nếu khoảng cách y > 0.5 * chiều cao trung bình = dòng khác)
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
    
    # Tạo biển số với format chuẩn: XX-XXXXX (dấu gạch ngang luôn sau 2 ký tự đầu)
    if len(result_chars) >= 3:
        # Luôn đặt dấu gạch ngang sau 2 ký tự đầu tiên
        result = ''.join(result_chars[:2]) + '-' + ''.join(result_chars[2:])
    elif len(result_chars) == 2:
        result = ''.join(result_chars) + '-'
    else:
        result = ''.join(result_chars)
    
    return result

def process_image():
    """Chế độ 1: OCR ảnh có sẵn hoặc folder chứa nhiều ảnh"""
    print("\n=== CHON ANH HOAC FOLDER DE XU LY ===")
    image_path = input("Nhap duong dan anh/folder (hoac Enter de dung 'test.jpg'): ").strip()
    
    if not image_path:
        image_path = "test.jpg"
    
    if not os.path.exists(image_path):
        print(f"[ERROR] Khong tim thay file/folder: {image_path}")
        return
    
    # Kiểm tra là file hay folder
    if os.path.isfile(image_path):
        # Xử lý file đơn lẻ
        process_single_image(image_path)
    elif os.path.isdir(image_path):
        # Xử lý folder
        process_folder(image_path)
    else:
        print(f"[ERROR] Duong dan khong hop le: {image_path}")

def process_single_image(image_path):
    """Xử lý một ảnh đơn lẻ"""
    print(f"[INFO] Xu ly anh: {os.path.basename(image_path)}")
    
    # Đọc ảnh
    frame = cv2.imread(image_path)
    if frame is None:
        print(f"[ERROR] Khong the doc anh: {image_path}")
        return False
    
    # Detect objects
    result_frame, detections, license_plate = detect_objects(frame.copy())
    
    # Thêm biển số hoàn chỉnh vào góc ảnh
    draw_license_plate_text(result_frame, license_plate)
    
    # Hiển thị kết quả
    window_name = f"YOLO Detection - {os.path.basename(image_path)}"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 800, 600)
    cv2.imshow(window_name, result_frame)
    
    print(f"[OK] Hoan thanh anh: {os.path.basename(image_path)}")
    print("Nhan SPACE de tiep tuc, ESC de thoat")
    
    while True:
        key = cv2.waitKey(1) & 0xFF
        if key == 27:  # ESC
            cv2.destroyAllWindows()
            return False  # Dừng xử lý
        elif key == 32:  # SPACE
            cv2.destroyWindow(window_name)
            return True  # Tiếp tục
        if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
            return True

def process_folder(folder_path):
    """Xử lý tất cả ảnh trong folder"""
    # Các định dạng ảnh được hỗ trợ
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif', '.webp'}
    
    # Tìm tất cả file ảnh trong folder
    image_files = []
    for file in os.listdir(folder_path):
        if os.path.splitext(file.lower())[1] in image_extensions:
            image_files.append(os.path.join(folder_path, file))
    
    if not image_files:
        print(f"[ERROR] Khong tim thay anh nao trong folder: {folder_path}")
        return
    
    print(f"[INFO] Tim thay {len(image_files)} anh trong folder")
    
    # Hỏi chế độ xử lý
    auto_mode = input("Xu ly tu dong? (y = tu dong, n = thu cong): ").strip().lower() == 'y'
    
    # Hỏi có muốn lưu kết quả không
    save_results = input("Ban co muon luu ket qua? (y/n): ").strip().lower() == 'y'
    output_folder = None
    
    if save_results:
        output_folder = os.path.join(folder_path, "detected_results")
        os.makedirs(output_folder, exist_ok=True)
        print(f"[INFO] Ket qua se duoc luu vao: {output_folder}")
    
    if auto_mode:
        print("[INFO] Che do tu dong - xu ly tat ca anh lien tuc")
        display_time = 1  # 1ms - TOC DO TOI DA!
        
        # Tạo 1 cửa sổ duy nhất cho tất cả ảnh
        window_name = "YOLO Detection - Auto Processing"
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window_name, 800, 600)
    else:
        print("[INFO] Che do thu cong - nhan SPACE de tiep tuc, ESC de thoat")
    
    # Xử lý từng ảnh
    for i, image_path in enumerate(image_files):
        print(f"\n[{i+1}/{len(image_files)}] Xu ly: {os.path.basename(image_path)}")
        
        # Đọc và xử lý ảnh
        frame = cv2.imread(image_path)
        if frame is None:
            print(f"[ERROR] Khong the doc anh: {image_path}")
            continue
        
        result_frame, detections, license_plate = detect_objects(frame.copy())
        
        # Thêm biển số lên ảnh (cho cả save và display)
        draw_license_plate_text(result_frame, license_plate)
        
        # Lưu kết quả nếu được yêu cầu
        if save_results:
            output_path = os.path.join(output_folder, f"detected_{os.path.basename(image_path)}")
            cv2.imwrite(output_path, result_frame)
            print(f"[SAVED] {output_path}")
            if license_plate:
                print(f"[LICENSE] {license_plate}")
        
        if auto_mode:
            # Chế độ tự động: cùng 1 cửa sổ, ảnh nhảy cực nhanh
            # Thêm text thông tin lên ảnh
            text = f"[{i+1}/{len(image_files)}] {os.path.basename(image_path)}"
            cv2.putText(result_frame, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(result_frame, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 1)
            
            cv2.imshow(window_name, result_frame)
            key = cv2.waitKey(display_time) & 0xFF
            if key == 27:  # ESC - cho phép thoát sớm
                print("\n[INFO] Dung xu ly theo yeu cau user")
                cv2.destroyAllWindows()
                return
        else:
            # Chế độ thủ công: tạo cửa sổ riêng cho mỗi ảnh
            manual_window = f"YOLO Detection [{i+1}/{len(image_files)}] - {os.path.basename(image_path)}"
            cv2.namedWindow(manual_window, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(manual_window, 800, 600)
            cv2.imshow(manual_window, result_frame)
            
            # Chế độ thủ công: chờ input từ user
            while True:
                key = cv2.waitKey(1) & 0xFF
                if key == 27:  # ESC - thoát hoàn toàn
                    print("\n[INFO] Dung xu ly theo yeu cau user")
                    cv2.destroyAllWindows()
                    return
                elif key == 32:  # SPACE - ảnh tiếp theo
                    cv2.destroyWindow(manual_window)
                    break
                if cv2.getWindowProperty(manual_window, cv2.WND_PROP_VISIBLE) < 1:
                    break
    
    print(f"\n[OK] Hoan thanh xu ly {len(image_files)} anh!")
    if save_results:
        print(f"Ket qua da duoc luu vao folder: {output_folder}")
    cv2.destroyAllWindows()

def main():
    """App chuyên xử lý ảnh và thư mục ảnh"""
    print("===== YOLO IMAGE DETECTION APP =====")
    print("Chuyen xu ly anh va thu muc anh")
    print("=====================================")
    
    process_image()

if __name__ == "__main__":
    main()

