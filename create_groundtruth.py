import os
import cv2

# Load class names từ obj.names
def load_classes():
    with open("obj.names", "r") as f:
        classes = [line.strip() for line in f.readlines()]
    return classes

def parse_yolo_annotation(txt_file, classes):
    """Đọc file .txt YOLO và trả về danh sách các detection"""
    detections = []
    
    if not os.path.exists(txt_file):
        return detections
    
    with open(txt_file, 'r') as f:
        lines = f.readlines()
    
    for line in lines:
        parts = line.strip().split()
        if len(parts) >= 5:
            class_id = int(parts[0])
            x_center = float(parts[1])
            y_center = float(parts[2])
            width = float(parts[3])
            height = float(parts[4])
            
            if class_id < len(classes):
                char = classes[class_id]
                detections.append({
                    'char': char,
                    'x_center': x_center,
                    'y_center': y_center,
                    'width': width,
                    'height': height
                })
    
    return detections

def build_license_plate_from_detections(detections, img_width=416, img_height=416):
    """Tạo biển số từ các detection - tương tự logic trong image.py"""
    if not detections:
        return ""
    
    # Convert normalized coordinates to absolute coordinates
    for det in detections:
        det['abs_x'] = int(det['x_center'] * img_width)
        det['abs_y'] = int(det['y_center'] * img_height)
        det['abs_w'] = int(det['width'] * img_width)
        det['abs_h'] = int(det['height'] * img_height)
    
    # Tính chiều cao trung bình để phân dòng
    avg_height = sum(det['abs_h'] for det in detections) / len(detections)
    line_threshold = avg_height * 0.6
    
    # Sắp xếp theo y trước (top to bottom)
    sorted_by_y = sorted(detections, key=lambda d: d['abs_y'])
    
    # Phân nhóm thành các dòng
    lines = []
    if sorted_by_y:
        current_line = [sorted_by_y[0]]
        
        for i in range(1, len(sorted_by_y)):
            if sorted_by_y[i]['abs_y'] - current_line[-1]['abs_y'] > line_threshold:
                # Dòng mới
                lines.append(current_line)
                current_line = [sorted_by_y[i]]
            else:
                current_line.append(sorted_by_y[i])
        lines.append(current_line)
    
    # Sắp xếp mỗi dòng theo x (trái -> phải)
    result_chars = []
    for line in lines:
        sorted_line = sorted(line, key=lambda d: d['abs_x'])
        for det in sorted_line:
            result_chars.append(det['char'])
    
    # Tạo biển số với format phù hợp - logic giống image.py
    if len(lines) == 2:
        # Biển 2 dòng: áp dụng logic mới
        line1_chars = [d['char'] for d in sorted(lines[0], key=lambda d: d['abs_x'])]
        line2_chars = [d['char'] for d in sorted(lines[1], key=lambda d: d['abs_x'])]
        
        if len(line1_chars) == 4:
            # Dòng trên có 4 ký tự: XX-XXXXX (gạch ngang sau 2 ký tự đầu)
            result = ''.join(line1_chars[:2]) + '-' + ''.join(line1_chars[2:]) + ''.join(line2_chars)
        elif len(line1_chars) == 3:
            # Dòng trên có 3 ký tự: XXX-xxxxx (gạch ngang sau 3 ký tự)
            result = ''.join(line1_chars) + '-' + ''.join(line2_chars)
        else:
            # Fallback: kết hợp 2 dòng với logic cũ
            all_chars = line1_chars + line2_chars
            result = ''.join(all_chars[:2]) + '-' + ''.join(all_chars[2:])
    else:
        # Biển 1 dòng: logic cũ
        if len(result_chars) >= 3:
            result = ''.join(result_chars[:2]) + '-' + ''.join(result_chars[2:])
        elif len(result_chars) == 2:
            result = ''.join(result_chars) + '-'
        else:
            result = ''.join(result_chars)
    
    return result

def create_groundtruth_file(folder_path, output_file="groundtruth.txt"):
    """Tạo file groundtruth từ tất cả ảnh trong folder"""
    classes = load_classes()
    
    # Tìm tất cả file ảnh
    image_files = []
    for file in os.listdir(folder_path):
        if file.lower().endswith(('.jpg', '.jpeg', '.png')):
            image_files.append(file)
    
    print(f"[INFO] Tim thay {len(image_files)} anh trong folder")
    
    groundtruths = []
    processed = 0
    
    for image_file in image_files:
        # Tương ứng file .txt annotation
        txt_file = os.path.join(folder_path, os.path.splitext(image_file)[0] + '.txt')
        
        # Đọc annotations
        detections = parse_yolo_annotation(txt_file, classes)
        
        # Tạo biển số từ detections
        license_plate = build_license_plate_from_detections(detections)
        
        # Lưu kết quả
        if license_plate:
            groundtruths.append(f"{image_file}: {license_plate}")
            processed += 1
            
            if processed % 100 == 0:
                print(f"[PROGRESS] Da xu ly {processed}/{len(image_files)} anh")
    
    # Ghi file groundtruth
    with open(output_file, 'w', encoding='utf-8') as f:
        for gt in groundtruths:
            f.write(gt + '\n')
    
    print(f"\n[COMPLETED] Tao groundtruth thanh cong!")
    print(f"File: {output_file}")
    print(f"Tong so anh co bien so: {len(groundtruths)}/{len(image_files)}")

if __name__ == "__main__":
    folder_path = "C:/Users/Admin/Downloads/adad/2_hang"
    output_file = "C:/Users/Admin/Downloads/dêtct/groundtruth_2hang.txt"
    
    create_groundtruth_file(folder_path, output_file)